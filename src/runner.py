"""Stage 8: Generic FastAPI Chat Runner.

Loads ANY generated agent_definition.json + docs folder and serves a clean REST API.
Run with: uvicorn src.runner:app --reload
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent_runtime import run_agent
from src.llm_client import LLMClient
from src.retriever import HybridRetriever, load_documents
from src.schemas import AgentDefinition, AgentResponse


class ChatInput(BaseModel):
    message: str = Field(..., min_length=1)
    history: List[str] = Field(default_factory=list)
    definition_path: Optional[str] = None
    docs_dir: Optional[str] = None


class ReloadInput(BaseModel):
    definition_path: str
    docs_dir: str
    provider: str = "local"


class AgentRunnerSession:
    """Reusable generic runner class for loading and chatting with any AgentDefinition."""

    def __init__(
        self,
        definition_path: str | Path,
        docs_dir: str | Path,
        provider: str = "local",
    ) -> None:
        self.definition_path = Path(definition_path)
        self.docs_dir = Path(docs_dir)
        self.definition = load_agent_definition(self.definition_path)
        self.docs = load_documents(self.docs_dir)
        self.retriever = HybridRetriever(self.docs, config=self.definition.retrieval_config)
        self.llm = LLMClient(provider=provider)

    def chat(self, message: str, history: Optional[List[str]] = None) -> AgentResponse:
        return run_agent(
            definition=self.definition,
            query=message,
            docs_dir=self.docs_dir,
            history=history,
            llm=self.llm,
            retriever=self.retriever,
        )


def load_agent_definition(path: str | Path) -> AgentDefinition:
    """Load and validate an AgentDefinition JSON artifact."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Agent definition not found: {p}")
    return AgentDefinition.model_validate(json.loads(p.read_text(encoding="utf-8")))


app = FastAPI(
    title="ForgeAI Generic Chat Runner",
    version="1.0.0",
    description="Loads any ForgeAI-generated agent_definition.json and answers grounded queries.",
)

_STATE: Dict[str, Any] = {
    "definition_path": os.getenv("FORGEAI_DEFINITION_PATH", "agent_definition.json"),
    "docs_dir": os.getenv("FORGEAI_DOCS_DIR", "demos/demo1/docs"),
    "provider": os.getenv("FORGEAI_PROVIDER", "local"),
    "session": None,
}


def _get_session(definition_path: Optional[str] = None, docs_dir: Optional[str] = None) -> AgentRunnerSession:
    d_path = definition_path or _STATE["definition_path"]
    doc_path = docs_dir or _STATE["docs_dir"]
    current: Optional[AgentRunnerSession] = _STATE.get("session")
    if (
        current is None
        or str(current.definition_path) != str(Path(d_path))
        or str(current.docs_dir) != str(Path(doc_path))
    ):
        current = AgentRunnerSession(d_path, doc_path, provider=_STATE["provider"])
        _STATE["session"] = current
    return current


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "definition_path": _STATE["definition_path"],
        "docs_dir": _STATE["docs_dir"],
        "provider": _STATE["provider"],
    }


@app.get("/definition")
def get_definition() -> Dict[str, Any]:
    try:
        session = _get_session()
        return session.definition.model_dump()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/reload")
def reload_agent(payload: ReloadInput) -> Dict[str, Any]:
    _STATE["definition_path"] = payload.definition_path
    _STATE["docs_dir"] = payload.docs_dir
    _STATE["provider"] = payload.provider
    _STATE["session"] = None
    try:
        session = _get_session()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"status": "reloaded", "agent_name": session.definition.name, "tools": session.definition.tools}


@app.post("/chat", response_model=AgentResponse)
def chat_endpoint(payload: ChatInput) -> AgentResponse:
    try:
        session = _get_session(payload.definition_path, payload.docs_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return session.chat(payload.message, history=payload.history)
