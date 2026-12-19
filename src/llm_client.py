"""Provider-agnostic LLM client for ForgeAI.

Cleanly separates three execution modes:
- ``local``: Deterministic offline engine (no external LLM calls; reports 0 LLM tokens).
- ``ollama``: Local open models via Ollama's OpenAI-compatible API (e.g. ``qwen2.5:3b``).
- ``openai``: Any OpenAI-compatible cloud provider (Groq, Gemini OpenAI-compat, OpenRouter, OpenAI).

Includes strict configuration validation, non-crashing endpoint/model health checks,
SHA-256 disk caching, token/latency budget accounting, and resilient JSON parsing.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv

from src.schemas import BudgetConfig, BudgetState

load_dotenv()

VALID_PROVIDERS = ("local", "ollama", "openai")

PROVIDER_DEFAULTS: Dict[str, Dict[str, str]] = {
    "local": {
        "model": "",
        "base_url": "",
        "label": "Deterministic Local Engine (No External LLM)",
    },
    "ollama": {
        "model": "qwen2.5:3b",
        "base_url": "http://localhost:11434/v1",
        "label": "Ollama (Local Open Model)",
    },
    "openai": {
        "model": "llama-3.1-8b-instant",
        "base_url": "https://api.groq.com/openai/v1",
        "label": "Cloud OpenAI-Compatible API (Groq / Gemini / OpenRouter / OpenAI)",
    },
}

CLOUD_PRESETS: Dict[str, Dict[str, str]] = {
    "Groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.1-8b-instant",
        "env_var": "GROQ_API_KEY",
    },
    "Gemini (OpenAI-compat)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-3.1-flash-lite",
        "env_var": "GEMINI_API_KEY",
    },
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "meta-llama/llama-3.1-8b-instruct:free",
        "env_var": "OPENROUTER_API_KEY",
    },
    "Custom OpenAI-Compatible": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "env_var": "OPENAI_API_KEY",
    },
}


def estimate_tokens(text: str) -> int:
    """Rough token count heuristic (~4 chars/token) when a live provider omits usage."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def extract_json(text: str) -> Optional[Any]:
    """Robustly extract a JSON object/array from imperfect small-model outputs."""
    if not text:
        return None
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    for open_ch, close_ch in [("{", "}"), ("[", "]")]:
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end != -1 and end > start:
            snippet = cleaned[start : end + 1]
            snippet = re.sub(r",\s*([}\]])", r"\1", snippet)
            try:
                return json.loads(snippet)
            except json.JSONDecodeError:
                continue
    return None


def _resolve_api_key_from_env(base_url: str) -> str:
    """Read API key strictly from environment variables (never hardcoded or logged)."""
    if os.getenv("FORGEAI_API_KEY"):
        return os.getenv("FORGEAI_API_KEY", "").strip()
    low = base_url.lower()
    if "groq.com" in low and os.getenv("GROQ_API_KEY"):
        return os.getenv("GROQ_API_KEY", "").strip()
    if "googleapis.com" in low and os.getenv("GEMINI_API_KEY"):
        return os.getenv("GEMINI_API_KEY", "").strip()
    if "openrouter.ai" in low and os.getenv("OPENROUTER_API_KEY"):
        return os.getenv("OPENROUTER_API_KEY", "").strip()
    for var in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        val = os.getenv(var, "").strip()
        if val:
            return val
    return ""


class BudgetExceededError(RuntimeError):
    """Raised when a live run exceeds its configured token or wall-clock latency budget."""


class InvalidProviderConfigError(ValueError):
    """Raised when provider/model/endpoint/credentials configuration is invalid."""


class LLMClient:
    """Unified chat-completion client with validation, health checks, caching, and budget guard."""

    def __init__(
        self,
        provider: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        budget: Optional[BudgetConfig] = None,
        timeout: float = 45.0,
    ) -> None:
        raw_provider = (provider or os.getenv("FORGEAI_PROVIDER", "local")).strip().lower()
        if raw_provider not in VALID_PROVIDERS:
            raise InvalidProviderConfigError(
                f"Unsupported provider '{raw_provider}'. Choose one of: {', '.join(VALID_PROVIDERS)}."
            )
        self.provider = raw_provider
        self.timeout = timeout
        self.budget = budget or BudgetConfig()
        self.state = BudgetState(execution_mode=self.execution_mode)
        self._start_time = time.monotonic()

        if self.provider == "local":
            # Strictly separate deterministic local mode from generative model identifiers
            self.model = None
            self.base_url = ""
            self.api_key = ""
        elif self.provider == "ollama":
            self.model = (model or os.getenv("FORGEAI_OLLAMA_MODEL") or PROVIDER_DEFAULTS["ollama"]["model"]).strip()
            self.base_url = (
                base_url or os.getenv("FORGEAI_OLLAMA_BASE_URL") or PROVIDER_DEFAULTS["ollama"]["base_url"]
            ).strip().rstrip("/")
            self.api_key = "ollama"
        else:
            env_base = os.getenv("FORGEAI_BASE_URL", "").strip()
            self.base_url = (base_url or env_base or PROVIDER_DEFAULTS["openai"]["base_url"]).strip().rstrip("/")
            env_model = os.getenv("FORGEAI_MODEL", "").strip()
            default_cloud_model = (
                "gemini-3.1-flash-lite" if "googleapis.com" in self.base_url.lower() else PROVIDER_DEFAULTS["openai"]["model"]
            )
            self.model = (model or env_model or default_cloud_model).strip()
            self.api_key = (api_key or _resolve_api_key_from_env(self.base_url)).strip()

        self.cache_path: Optional[Path] = None
        if cache_dir is not None and self.is_live:
            cache_dir.mkdir(parents=True, exist_ok=True)
            self.cache_path = cache_dir / "llm_cache.json"
            self._cache: Dict[str, str] = self._load_cache()
        else:
            self._cache = {}

    @property
    def is_live(self) -> bool:
        """True when configured to call a live generative model (Ollama or Cloud API)."""
        return self.provider in {"ollama", "openai"}

    @property
    def execution_mode(self) -> str:
        return "deterministic_local" if not self.is_live else f"live_{self.provider}"

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key) if self.provider == "openai" else True

    def validate_config(self) -> Tuple[bool, str]:
        """Validate provider/model/endpoint/credential combination without making network calls."""
        if self.provider == "local":
            return True, "Deterministic local mode configured (no external LLM calls)."

        if not self.model:
            return False, f"Provider '{self.provider}' requires a non-empty model identifier."

        if not self.base_url.startswith(("http://", "https://")):
            return False, f"Invalid base URL '{self.base_url}'. Must start with http:// or https://."

        if self.provider == "ollama":
            # Guard against accidentally passing a cloud-only identifier to Ollama
            if self.model.startswith(("gpt-", "gemini-", "claude-")):
                return (
                    False,
                    f"Model '{self.model}' looks like a cloud model, not a local Ollama tag (e.g. 'qwen2.5:3b' or 'llama3.2:3b').",
                )
            return True, f"Ollama configuration valid ({self.model} @ {self.base_url})."

        # Cloud OpenAI-compatible provider
        if not self.api_key:
            return (
                False,
                "Missing API key. Set FORGEAI_API_KEY (or GROQ_API_KEY / GEMINI_API_KEY / OPENAI_API_KEY) "
                "in your local .env file or environment variables.",
            )
        if ":" in self.model and not ("openrouter.ai" in self.base_url.lower()):
            return (
                False,
                f"Model '{self.model}' looks like an Ollama tag. Use a cloud model ID (e.g. 'llama-3.1-8b-instant' or 'gemini-2.0-flash').",
            )
        return True, f"Cloud configuration valid ({self.model} @ {self.base_url})."

    def health_check(self, timeout: float = 6.0) -> Dict[str, Any]:
        """Safely probe the configured provider/endpoint/model without crashing the app."""
        valid, msg = self.validate_config()
        if not valid:
            return {
                "ok": False,
                "provider": self.provider,
                "model": self.model or "none (deterministic)",
                "endpoint": self.base_url or "local-in-process",
                "status": "invalid_config",
                "message": msg,
            }

        if self.provider == "local":
            return {
                "ok": True,
                "provider": "local",
                "model": "none (deterministic)",
                "endpoint": "local-in-process",
                "status": "ready",
                "message": "Deterministic offline engine ready (0 external LLM tokens).",
            }

        if self.provider == "ollama":
            ollama_root = re.sub(r"/v1/?$", "", self.base_url)
            try:
                with httpx.Client(timeout=timeout) as client:
                    resp = client.get(f"{ollama_root}/api/tags")
                    resp.raise_for_status()
                    models = [m.get("name", "") for m in resp.json().get("models", [])]
                if not models:
                    return {
                        "ok": False,
                        "provider": "ollama",
                        "model": self.model,
                        "endpoint": self.base_url,
                        "status": "no_models_installed",
                        "message": f"Ollama is running, but no models are pulled yet. Run: ollama pull {self.model}",
                        "available_models": [],
                    }
                matched = any(m == self.model or m.startswith(f"{self.model}:") for m in models)
                if not matched:
                    return {
                        "ok": False,
                        "provider": "ollama",
                        "model": self.model,
                        "endpoint": self.base_url,
                        "status": "model_not_found",
                        "message": f"Ollama is running, but '{self.model}' is not installed. Available: {', '.join(models[:6])}",
                        "available_models": models,
                    }
                return {
                    "ok": True,
                    "provider": "ollama",
                    "model": self.model,
                    "endpoint": self.base_url,
                    "status": "connected",
                    "message": f"Connected to Ollama with local model '{self.model}'.",
                    "available_models": models,
                }
            except Exception as exc:
                return {
                    "ok": False,
                    "provider": "ollama",
                    "model": self.model,
                    "endpoint": self.base_url,
                    "status": "unreachable",
                    "message": f"Ollama server not reachable at {ollama_root}: {exc}",
                }

        # Cloud OpenAI-compatible provider check (never exposes API key)
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.get(f"{self.base_url}/models", headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    model_ids = [
                        m.get("id", "").replace("models/", "")
                        for m in (data.get("data") or [])
                        if isinstance(m, dict)
                    ]
                    if model_ids and self.model not in model_ids and f"models/{self.model}" not in model_ids:
                        return {
                            "ok": False,
                            "provider": "openai",
                            "model": self.model,
                            "endpoint": self.base_url,
                            "status": "model_not_found",
                            "message": (
                                f"Endpoint reachable, but model '{self.model}' was not listed. "
                                f"Sample available models: {', '.join(model_ids[:5])}"
                            ),
                        }
                    return {
                        "ok": True,
                        "provider": "openai",
                        "model": self.model,
                        "endpoint": self.base_url,
                        "status": "connected",
                        "message": f"Connected to {self.base_url} with model '{self.model}'.",
                    }
                if resp.status_code in {401, 403}:
                    return {
                        "ok": False,
                        "provider": "openai",
                        "model": self.model,
                        "endpoint": self.base_url,
                        "status": "auth_failed",
                        "message": f"Authentication failed (HTTP {resp.status_code}). Check your API key in local .env.",
                    }
                return {
                    "ok": False,
                    "provider": "openai",
                    "model": self.model,
                    "endpoint": self.base_url,
                    "status": f"http_{resp.status_code}",
                    "message": f"Endpoint returned HTTP {resp.status_code}: {resp.text[:180]}",
                }
        except Exception as exc:
            return {
                "ok": False,
                "provider": "openai",
                "model": self.model,
                "endpoint": self.base_url,
                "status": "unreachable",
                "message": f"Cloud endpoint unreachable ({self.base_url}): {exc}",
            }

    def _load_cache(self) -> Dict[str, str]:
        if self.cache_path and self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_cache(self) -> None:
        if self.cache_path:
            self.cache_path.write_text(json.dumps(self._cache, indent=2), encoding="utf-8")

    def _cache_key(self, messages: List[Dict[str, str]], temperature: float, max_tokens: int) -> str:
        payload = json.dumps(
            {
                "provider": self.provider,
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def check_budget(self, upcoming_input_tokens: int = 0) -> None:
        """Enforce cumulative run-wide token and latency budgets (including pre-flight check)."""
        self.state.elapsed_seconds = round(time.monotonic() - self._start_time, 3)
        remaining = self.budget.max_tokens - self.state.tokens_used
        if self.state.tokens_used > self.budget.max_tokens or (
            upcoming_input_tokens > 0 and upcoming_input_tokens > remaining
        ):
            self.state.stopped_early = True
            self.state.stop_reason = (
                f"Run token budget insufficient/exceeded "
                f"(used={self.state.tokens_used}, upcoming_est={upcoming_input_tokens}, "
                f"limit={self.budget.max_tokens})"
            )
            raise BudgetExceededError(self.state.stop_reason)
        if self.state.elapsed_seconds > self.budget.max_latency_seconds:
            self.state.stopped_early = True
            self.state.stop_reason = (
                f"Latency budget exceeded ({self.state.elapsed_seconds:.1f}s > "
                f"{self.budget.max_latency_seconds:.1f}s)"
            )
            raise BudgetExceededError(self.state.stop_reason)

    def record_local_usage(self, prompt_text: str, output_text: str, latency_ms: float = 0.0) -> None:
        """Record a deterministic local operation WITHOUT fabricating LLM token counts."""
        _ = (prompt_text, output_text, latency_ms)
        self.state.deterministic_ops += 1
        self.state.elapsed_seconds = round(time.monotonic() - self._start_time, 3)

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        json_mode: bool = False,
        max_retries: int = 2,
    ) -> Optional[str]:
        """Call the configured live LLM with bounded retry on transient errors, or return None in ``local`` mode."""
        if not self.is_live:
            return None

        valid, msg = self.validate_config()
        if not valid:
            raise InvalidProviderConfigError(msg)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        key = self._cache_key(messages, temperature, max_tokens)
        if key in self._cache:
            return self._cache[key]

        # Pre-flight cumulative run budget check before sending a new live request
        self.check_budget(upcoming_input_tokens=estimate_tokens(system_prompt + user_prompt))

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        body: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode and self.provider == "openai":
            body["response_format"] = {"type": "json_object"}

        transient_statuses = {429, 500, 502, 503, 504}
        data: Optional[Dict[str, Any]] = None
        last_exc: Optional[Exception] = None

        for attempt in range(max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=body)
                    if resp.status_code in transient_statuses and attempt < max_retries:
                        time.sleep(1.0 * (2**attempt))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    break
            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                last_exc = exc
                if attempt < max_retries:
                    time.sleep(1.0 * (2**attempt))
                    continue
                raise RuntimeError(f"LLM call failed after {attempt + 1} attempt(s) ({self.provider}/{self.model}): {exc}") from exc
            except Exception as exc:
                raise RuntimeError(f"LLM call failed ({self.provider}/{self.model}): {exc}") from exc

        if data is None:
            raise RuntimeError(f"LLM call returned no data ({self.provider}/{self.model}): {last_exc}")

        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("completion_tokens") or 0)
        total_tok = int(usage.get("total_tokens") or (p_tok + c_tok))
        if total_tok == 0:
            # Explicitly labeled fallback estimate ONLY when a live provider omits usage metadata
            p_tok = estimate_tokens(system_prompt + user_prompt)
            c_tok = estimate_tokens(content)
            total_tok = p_tok + c_tok
            self.state.usage_source = "estimated_fallback"
        else:
            if self.state.usage_source != "estimated_fallback":
                self.state.usage_source = "provider_reported"

        self.state.prompt_tokens += p_tok
        self.state.completion_tokens += c_tok
        self.state.tokens_used += total_tok
        self.state.llm_calls += 1
        self.state.elapsed_seconds = round(time.monotonic() - self._start_time, 3)

        self._cache[key] = content
        self._save_cache()
        self.check_budget()
        return content

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 1500,
    ) -> Optional[Any]:
        """Request structured JSON output and parse robustly."""
        raw = self.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        if raw is None:
            return None
        return extract_json(raw)
