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
    original_must_answer: List[str] = Field(default_factory=list)
    unsupported_must_answer: List[str] = Field(default_factory=list)
    must_refuse: List[str] = Field(default_factory=list)
    clarifying_questions: List[str] = Field(default_factory=list, max_length=5)
    qa_pairs: List[QAPair] = Field(default_factory=list)
    document_inventory: List[str] = Field(default_factory=list)


class TopicGrounding(BaseModel):
    """Grounding check result for a single must-answer topic."""
    topic: str
    status: Literal["supported", "partially_supported", "unsupported"] = "supported"
    supported: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    document: Optional[str] = None
    page_or_chunk_refs: List[str] = Field(default_factory=list)
    evidence_sources: List[str] = Field(default_factory=list)
    evidence_snippets: List[str] = Field(default_factory=list)
    recommended_action: str = "proceed"
    reason: str = ""


class GroundabilityReport(BaseModel):
    """Output of the Groundability Guard (Stage 2)."""
    is_groundable: bool
    supported_topics: List[str] = Field(default_factory=list)
    partially_supported_topics: List[str] = Field(default_factory=list)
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
    citation_requirements: str = (
        "Every factual claim must cite an exact retrieved document filename and page/section or CSV row."
    )
    refusal_policy: str = (
        "Explicitly refuse any request matching must_refuse or lacking retrieved documentary evidence; "
        "set refused=true and return an empty sources list."
    )
    document_identifiers: List[str] = Field(default_factory=list)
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
    category: Literal[
        "answerable",
        "out_of_scope",
        "ambiguous",
        "multi_doc",
        "tool_use",
        "false_refusal_trap",
    ] = "answerable"
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    provenance: Dict[str, Any] = Field(default_factory=dict)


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
    citation_valid: bool = True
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
    citation_validity_rate: float = 1.0
    refusal_accuracy: float
    schema_compliance_rate: float
    failure_breakdown: Dict[str, int] = Field(default_factory=dict)
    cases: List[CaseEvaluation] = Field(default_factory=list)
    tokens_used: int = 0
    latency_ms: float = 0.0
    execution_mode: str = "local"


class IterationLogEntry(BaseModel):
    """Audit record for a single Critic-Optimizer iteration (Stage 6)."""
    iteration: int
    target_category: str
    original_failure: str = ""
    diagnosis: str = ""
    change_description: str
    rationale: str
    failures_addressed: List[str] = Field(default_factory=list)
    score_before: float
    score_after: float
    delta: float
    retained: bool = True
    decision: Literal["retained", "reverted", "stopped"] = "retained"
    tokens_used: int = 0
    latency_ms: float = 0.0


class TournamentCandidate(BaseModel):
    """Prompt tournament candidate evaluation summary (Optional Stretch Goal)."""
    name: str
    strategy: str
    system_prompt: str
    pass_rate: float
    groundedness_rate: float
    correctness_rate: float
    citation_validity_rate: float = 1.0
    refusal_accuracy: float
    passed_cases: int
    total_cases: int


class BudgetConfig(BaseModel):
    """Token and latency budget controls for early stopping."""
    max_tokens: int = Field(default=25_000, ge=500, le=500_000)
    max_latency_seconds: float = Field(default=180.0, ge=5.0, le=1800.0)
    max_iterations: int = Field(default=3, ge=1, le=3)
    min_improvement_delta: float = Field(default=0.01, ge=0.0, le=0.5)


class BudgetState(BaseModel):
    """Live tracking of tokens and elapsed wall time across a factory run."""
    execution_mode: str = "local"
    tokens_used: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usage_source: Literal["none_deterministic", "provider_reported", "estimated_fallback"] = "none_deterministic"
    elapsed_seconds: float = 0.0
    llm_calls: int = 0
    deterministic_ops: int = 0
    stopped_early: bool = False
    stop_reason: Optional[str] = None


class DocumentManifestEntry(BaseModel):
    """Hash and ingestion provenance for a single input document."""
    filename: str
    relative_path: str
    doc_type: str
    size_bytes: int
    sha256: str
    status: Literal["loaded", "duplicate_skipped", "empty_skipped", "parse_error"] = "loaded"
    pages_or_rows: int = 0
    note: str = ""


class DocumentManifest(BaseModel):
    """Complete input document manifest for reproducible runs."""
    docs_dir: str
    total_files_scanned: int
    loaded_count: int
    skipped_count: int
    entries: List[DocumentManifestEntry] = Field(default_factory=list)


class RunConfig(BaseModel):
    """Immutable configuration snapshot recorded with every ForgeAI run."""
    run_id: str
    timestamp_utc: str
    provider: str
    model: Optional[str] = None
    base_url: Optional[str] = None
    execution_mode: str
    enable_tournament: bool
    use_llm_judge: bool
    strict_groundability_block: bool
    min_eval_cases: int
    budget: BudgetConfig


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
