"""Pydantic data contracts and interfaces for the ForgeAI pipeline."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class QAPair(BaseModel):
    """A single clarifying question and requester answer from the intake stage."""
    question: str
    answer: str


class Requirements(BaseModel):
    """Structured requirements produced by the Intake Interviewer (Stage 1)."""
    brief: str = ""
    scope: str = Field(..., min_length=3)
    audience: str = Field(..., min_length=2)
    tone: str = Field(..., min_length=2)
    must_answer: List[str] = Field(default_factory=list)
    must_refuse: List[str] = Field(default_factory=list)
    clarifying_questions: List[str] = Field(default_factory=list, max_length=5)
    qa_pairs: List[QAPair] = Field(default_factory=list)
    document_inventory: List[str] = Field(default_factory=list)


class TopicGrounding(BaseModel):
    """Grounding check result for a single must-answer topic."""
    topic: str
    supported: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence_sources: List[str] = Field(default_factory=list)
    evidence_snippets: List[str] = Field(default_factory=list)
    reason: str = ""


class GroundabilityReport(BaseModel):
    """Output of the Groundability Guard (Stage 2)."""
    is_groundable: bool
    supported_topics: List[str] = Field(default_factory=list)
    unsupported_topics: List[str] = Field(default_factory=list)
    issues: List[str] = Field(default_factory=list)
    topic_details: List[TopicGrounding] = Field(default_factory=list)
    recommended_action: Literal["proceed", "revise_requirements", "block"] = "proceed"


class RetrievalConfig(BaseModel):
    """Chunking and retrieval configuration inside an AgentDefinition."""
    chunk_size: int = Field(default=450, ge=100, le=2000)
    chunk_overlap: int = Field(default=80, ge=0, le=500)
    top_k: int = Field(default=4, ge=1, le=15)
    strategy: Literal["hybrid_bm25_tfidf", "tfidf", "bm25"] = "hybrid_bm25_tfidf"
    min_score_threshold: float = Field(default=0.12, ge=0.0, le=1.0)
    keyword_boost: float = Field(default=0.35, ge=0.0, le=2.0)
    embedding_model: str = "local-hybrid-bm25-tfidf-v1"


class ToolCallRecord(BaseModel):
    """Record of a tool invocation during agent execution."""
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    error: Optional[str] = None


class AgentResponse(BaseModel):
    """Output contract enforced for every generated agent response."""
    answer: str
    sources: List[str] = Field(default_factory=list)
    citations: List[str] = Field(default_factory=list)
    refused: bool = False
    tool_calls: List[ToolCallRecord] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class AgentDefinition(BaseModel):
    """Complete declarative specification of a generated agent (Stage 3)."""
    name: str = "ForgeAI Generated Agent"
    version: str = "1.0.0"
    system_prompt: str = Field(..., min_length=10)
    retrieval_config: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tools: List[str] = Field(default_factory=list)
    output_contract: Dict[str, Any] = Field(
        default_factory=lambda: AgentResponse.model_json_schema()
    )
    must_answer: List[str] = Field(default_factory=list)
    must_refuse: List[str] = Field(default_factory=list)
    prompt_strategy: str = "default"
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TestCase(BaseModel):
    """Single auto-generated evaluation test case (Stage 4)."""
    __test__ = False
    id: str
    question: str
    expected_answer: str
    expected_sources: List[str] = Field(default_factory=list)
    expected_facts: List[str] = Field(default_factory=list)
    should_refuse: bool = False
    category: Literal["answerable", "out_of_scope", "ambiguous", "multi_doc", "tool_use"] = "answerable"
    difficulty: Literal["easy", "medium", "hard"] = "medium"


class CaseEvaluation(BaseModel):
    """Judge scoring result for a single test case (Stage 5)."""
    test_id: str
    category: str
    question: str
    should_refuse: bool
    agent_answer: str
    agent_sources: List[str] = Field(default_factory=list)
    agent_refused: bool = False
    tool_calls: List[ToolCallRecord] = Field(default_factory=list)
    grounded: bool
    correct: bool
    refusal_ok: bool
    schema_ok: bool = True
    passed: bool
    failure_category: Optional[
        Literal[
            "retrieval_miss",
            "prompt_defect",
            "hallucination",
            "wrong_refusal",
            "tool_error",
            "output_contract_defect",
        ]
    ] = None
    reason: str = ""
    latency_ms: float = 0.0


class Scorecard(BaseModel):
    """Aggregate Judge scorecard for an evaluation iteration."""
    iteration: int
    total_cases: int
    passed_cases: int
    pass_rate: float
    groundedness_rate: float
    correctness_rate: float
    refusal_accuracy: float
    schema_compliance_rate: float
    failure_breakdown: Dict[str, int] = Field(default_factory=dict)
    cases: List[CaseEvaluation] = Field(default_factory=list)
    tokens_used: int = 0
    latency_ms: float = 0.0


class IterationLogEntry(BaseModel):
    """Audit record for a single Critic-Optimizer iteration (Stage 6)."""
    iteration: int
    target_category: str
    change_description: str
    rationale: str
    failures_addressed: List[str] = Field(default_factory=list)
    score_before: float
    score_after: float
    delta: float
    tokens_used: int = 0
    latency_ms: float = 0.0


class TournamentCandidate(BaseModel):
    """Prompt tournament candidate evaluation summary (Stretch Goal)."""
    name: str
    strategy: str
    system_prompt: str
    pass_rate: float
    groundedness_rate: float
    correctness_rate: float
    refusal_accuracy: float
    passed_cases: int
    total_cases: int


class BudgetConfig(BaseModel):
    """Token and latency budget controls for early stopping (Stretch Goal)."""
    max_tokens: int = 120_000
    max_latency_seconds: float = 300.0
    max_iterations: int = 3
    min_improvement_delta: float = 0.01


class BudgetState(BaseModel):
    """Live tracking of tokens and elapsed wall time across a factory run."""
    tokens_used: int = 0
    elapsed_seconds: float = 0.0
    llm_calls: int = 0
    stopped_early: bool = False
    stop_reason: Optional[str] = None


class RegressionCaseDiff(BaseModel):
    """Per-case regression comparison when documents change (Stretch Goal)."""
    test_id: str
    question: str
    category: str
    baseline_passed: bool
    new_passed: bool
    status: Literal["regressed", "fixed", "unchanged_pass", "unchanged_fail"]
    baseline_reason: str = ""
    new_reason: str = ""


class RegressionReport(BaseModel):
    """Summary of regression testing after document updates."""
    baseline_pass_rate: float
    new_pass_rate: float
    delta: float
    regressed_cases: List[RegressionCaseDiff] = Field(default_factory=list)
    fixed_cases: List[RegressionCaseDiff] = Field(default_factory=list)
    unchanged_fail_cases: List[RegressionCaseDiff] = Field(default_factory=list)
    total_cases: int = 0
