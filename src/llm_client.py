"""Provider-agnostic LLM client for ForgeAI.

Supports:
- ``ollama``: Local open models via Ollama's OpenAI-compatible API.
- ``openai``: Any OpenAI-compatible endpoint (Groq, OpenRouter, Gemini, OpenAI, Together).
- ``local``: Zero-network deterministic mode (used for offline testing & CI).

Includes SHA-256 disk caching, token/latency budget accounting, and resilient JSON parsing
tuned for small open models.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv

from src.schemas import BudgetConfig, BudgetState

load_dotenv()


def estimate_tokens(text: str) -> int:
    """Rough token count heuristic (~4 chars/token) when provider omits usage."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def extract_json(text: str) -> Optional[Any]:
    """Robustly extract JSON object/array from imperfect small-model outputs."""
    if not text:
        return None
    cleaned = text.strip()
    # Strip markdown code fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    # Try direct parse
    for candidate in [cleaned]:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Find first {...} or [...]
    for open_ch, close_ch in [("{", "}"), ("[", "]")]:
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end != -1 and end > start:
            snippet = cleaned[start : end + 1]
            # Remove trailing commas before } or ]
            snippet = re.sub(r",\s*([}\]])", r"\1", snippet)
            try:
                return json.loads(snippet)
            except json.JSONDecodeError:
                continue
    return None


class BudgetExceededError(RuntimeError):
    """Raised when a run exceeds its configured token or wall-clock latency budget."""


class LLMClient:
    """Unified chat-completion client with caching and budget enforcement."""

    def __init__(
        self,
        provider: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        budget: Optional[BudgetConfig] = None,
        timeout: float = 60.0,
    ) -> None:
        self.provider = (provider or os.getenv("FORGEAI_PROVIDER", "local")).strip().lower()
        self.model = model or os.getenv("FORGEAI_MODEL") or (
            "qwen2.5:3b" if self.provider == "ollama" else "llama-3.1-8b-instant"
        )
        default_url = (
            "http://localhost:11434/v1"
            if self.provider == "ollama"
            else "https://api.groq.com/openai/v1"
        )
        self.base_url = (base_url or os.getenv("FORGEAI_BASE_URL") or default_url).rstrip("/")
        self.api_key = api_key or os.getenv("FORGEAI_API_KEY") or ("ollama" if self.provider == "ollama" else "")
        self.timeout = timeout
        self.budget = budget or BudgetConfig()
        self.state = BudgetState()
        self._start_time = time.monotonic()

        self.cache_path: Optional[Path] = None
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            self.cache_path = cache_dir / "llm_cache.json"
            self._cache: Dict[str, str] = self._load_cache()
        else:
            self._cache = {}

    @property
    def is_live(self) -> bool:
        """True when configured to call a live model (Ollama or OpenAI-compatible API)."""
        return self.provider in {"ollama", "openai"}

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

    def check_budget(self) -> None:
        """Update elapsed time and raise BudgetExceededError if limits are exceeded."""
        self.state.elapsed_seconds = round(time.monotonic() - self._start_time, 3)
        if self.state.tokens_used > self.budget.max_tokens:
            self.state.stopped_early = True
            self.state.stop_reason = (
                f"Token budget exceeded ({self.state.tokens_used} > {self.budget.max_tokens})"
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
        """Account for local deterministic operations in the shared budget state."""
        self.state.tokens_used += estimate_tokens(prompt_text) + estimate_tokens(output_text)
        self.state.elapsed_seconds = round(time.monotonic() - self._start_time, 3)
        self.state.llm_calls += 1

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> Optional[str]:
        """Call the configured LLM, or return None in ``local`` offline mode."""
        if not self.is_live:
            return None

        self.check_budget()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        key = self._cache_key(messages, temperature, max_tokens)
        if key in self._cache:
            return self._cache[key]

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

        t0 = time.monotonic()
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=body)
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            # Graceful degradation: let callers fall back to deterministic logic if desired
            raise RuntimeError(f"LLM call failed ({self.provider}/{self.model}): {exc}") from exc

        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        tokens = usage.get("total_tokens") or (
            estimate_tokens(system_prompt + user_prompt) + estimate_tokens(content)
        )
        self.state.tokens_used += int(tokens)
        self.state.llm_calls += 1
        self.state.elapsed_seconds = round(time.monotonic() - self._start_time, 3)
        _ = (time.monotonic() - t0) * 1000.0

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
