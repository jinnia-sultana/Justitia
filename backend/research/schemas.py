"""Pydantic schemas for Phase 4 research state machine, arguments, and argument map."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ResearchState = Literal[
    "PLAN_SEARCHES",
    "HYBRID_RETRIEVE",
    "FOLLOW_CITATIONS_AND_GRAPH",
    "SEARCH_CONTRARY_AUTHORITY",
    "ASSESS_SUFFICIENCY",
    "STOP",
]

ResearchTaskStatus = Literal["queued", "running", "finished", "stopped", "failed"]

ResearchStopReason = Literal["sufficient", "step_limit", "budget", "cancelled"]

ArgumentSide = Literal["prosecution", "defence"]

SupportLabel = Literal["supports", "partially_supports", "does_not_support"]

ImpactStatus = Literal["unaffected", "weakened", "compromised", "rechecked"]

PremiseRelType = Literal["RELIES_ON", "COUNTERS"]

PremiseTargetType = Literal["claim", "evidence", "document", "passage", "argument"]

AnalysisTriggerKind = Literal[
    "full_research",
    "incremental_recheck",
    "premise_change",
    "document_update",
]


class ResearchBudgetSettings(BaseModel):
    """Persisted or effective research budget configuration (FR-45, NFR-12)."""

    model_config = ConfigDict(extra="forbid")

    setting_id: str
    case_id: str | None = None
    max_steps: int = Field(default=12, ge=1, le=100)
    max_tokens: int = Field(default=120000, ge=1000)
    max_cost_usd: Decimal = Field(default=Decimal("1.500000"), ge=Decimal("0"))
    updated_by: str | None = None
    updated_at: datetime | None = None


class ResearchBudgetUpdate(BaseModel):
    """Admin update payload for global or per-case research budgets."""

    model_config = ConfigDict(extra="forbid")

    max_steps: int | None = Field(default=None, ge=1, le=100)
    max_tokens: int | None = Field(default=None, ge=1000)
    max_cost_usd: Decimal | None = Field(default=None, ge=Decimal("0"))


class ResearchTaskRecord(BaseModel):
    """Row model for `research_tasks` including Phase 4 budget & partial-result fields."""

    model_config = ConfigDict(extra="ignore")

    task_id: str
    case_id: str
    started_by: str | None = None
    status: ResearchTaskStatus = "queued"
    current_step: str | None = None
    steps_used: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: Decimal = Decimal("0")
    latency_ms: int = 0
    stop_reason: ResearchStopReason | None = None
    query: str | None = None
    analysis_version: int | None = None
    max_steps_budget: int | None = None
    max_tokens_budget: int | None = None
    max_cost_usd_budget: Decimal | None = None
    cancel_requested: bool = False
    is_partial: bool = False
    unresolved_gaps: list[Any] = Field(default_factory=list)
    error_message: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    finished_at: datetime | None = None


class ResearchCheckpointRecord(BaseModel):
    """Per-step serialized state machine checkpoint (FR-42–FR-46, NFR-11)."""

    model_config = ConfigDict(extra="ignore")

    checkpoint_id: str
    task_id: str
    case_id: str
    step_index: int = Field(ge=0)
    state_name: ResearchState
    next_state: ResearchState | None = None
    state_payload: dict[str, Any] = Field(default_factory=dict)
    context_snapshot: dict[str, Any] = Field(default_factory=dict)
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: Decimal = Decimal("0")
    latency_ms: int = 0
    created_at: datetime | None = None


class CaseAnalysisVersionRecord(BaseModel):
    """Immutable analysis version snapshot metadata (FR-55)."""

    model_config = ConfigDict(extra="ignore")

    version_id: str
    case_id: str
    version_number: int = Field(ge=1)
    task_id: str | None = None
    trigger_kind: AnalysisTriggerKind
    trigger_detail: dict[str, Any] = Field(default_factory=dict)
    is_partial: bool = False
    summary_stats: dict[str, Any] = Field(default_factory=dict)
    created_by: str | None = None
    created_at: datetime | None = None


class CaseArgumentRecord(BaseModel):
    """Persisted prosecution or defence argument with verification metadata."""

    model_config = ConfigDict(extra="ignore")

    argument_id: str
    case_id: str
    version_id: str
    task_id: str | None = None
    side: ArgumentSide
    title: str
    summary: str
    charged_section: str | None = None
    statute_version_note: str | None = None
    claims: list[dict[str, Any]] = Field(default_factory=list)
    support_label: SupportLabel = "partially_supports"
    insufficient_material: bool = False
    impact_status: ImpactStatus = "unaffected"
    affected_by_premise_ids: list[str] = Field(default_factory=list)
    context_snapshot: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None
    updated_at: datetime | None = None


class ArgumentPremiseLinkRecord(BaseModel):
    """RELIES_ON or COUNTERS edge in the Argument Map (FR-52)."""

    model_config = ConfigDict(extra="ignore")

    link_id: str
    case_id: str
    version_id: str
    argument_id: str
    rel_type: PremiseRelType
    target_type: PremiseTargetType
    target_id: str
    is_essential: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None


class ArgumentCriticalReviewRecord(BaseModel):
    """Single-pass critical review & optional escalation verdict (FR-49, FR-60)."""

    model_config = ConfigDict(extra="ignore")

    review_id: str
    case_id: str
    argument_id: str
    version_id: str
    support_label: SupportLabel
    unsupported_assumptions: list[Any] = Field(default_factory=list)
    weak_citations: list[Any] = Field(default_factory=list)
    unaddressed_contrary: list[Any] = Field(default_factory=list)
    review_notes: str = ""
    reviewer_model: str
    escalated: bool = False
    escalation_provider: str | None = None
    escalation_verdict: dict[str, Any] | None = None
    context_snapshot: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None


class CaseAnalysisDiffRecord(BaseModel):
    """Structured diff between two analysis versions (FR-55)."""

    model_config = ConfigDict(extra="ignore")

    diff_id: str
    case_id: str
    from_version_id: str | None = None
    to_version_id: str
    trigger_premise_type: str | None = None
    trigger_premise_id: str | None = None
    diff_payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None


# =============================================================================
# Milestone 4.2: Research State Machine Models
# =============================================================================


class ResearchSubQuery(BaseModel):
    """Planned or executed English/Bangla legal or factual sub-query (FR-43, FR-44)."""

    model_config = ConfigDict(extra="ignore")

    query_id: str
    query: str
    language: Literal["en", "bn", "mixed"] = "en"
    focus: Literal["statutory", "precedent", "factual", "procedural", "contrary"] = "statutory"
    target_sections: list[str] = Field(default_factory=list)
    rationale: str = ""
    iteration: int = 1


class RetrievedPassageItem(BaseModel):
    """Normalized passage stored inside a checkpointed research evidence bundle."""

    model_config = ConfigDict(extra="ignore")

    passage_id: str
    doc_id: str
    source_type: str
    library_scope: str = "shared_base"
    jurisdiction: str = "BD"
    authority_tier: str = ""
    language: str = "en"
    chunk_role: str = ""
    source_field: str = "body"
    is_authoritative_court_text: bool = True
    citation_display: str = ""
    citation_meta: dict[str, Any] = Field(default_factory=dict)
    provision_id: str | None = None
    version_id: str | None = None
    canonical_section_keys: list[str] = Field(default_factory=list)
    cited_cases_chunk: list[str] = Field(default_factory=list)
    outcome_tags: list[str] = Field(default_factory=list)
    year: int | None = None
    char_start: int = 0
    char_end: int | None = None
    text_sha256: str = ""
    text: str = ""
    final_score: float = 0.0
    channels: list[str] = Field(default_factory=list)
    retrieval_origin: Literal["hybrid", "citation_graph", "concordance", "contrary"] = "hybrid"
    contrary_polarity: str | None = None
    is_headnote: bool = False
    editorial_warning: str | None = None
    matched_query_ids: list[str] = Field(default_factory=list)


class UnresolvedGapItem(BaseModel):
    """Explicit gap surfaced during research or early stop (FR-45, FR-46, NFR-12)."""

    model_config = ConfigDict(extra="ignore")

    gap_id: str
    category: Literal[
        "element_coverage",
        "missing_document",
        "procedural_authority",
        "contrary_authority",
        "statute_version",
        "budget_incomplete",
        "other",
    ] = "other"
    description: str
    target_section: str | None = None
    severity: Literal["high", "medium", "low"] = "medium"


class ResearchEvidenceBundle(BaseModel):
    """Checkpointed evidence bundle produced by the Milestone 4.2 state machine."""

    model_config = ConfigDict(extra="ignore")

    task_id: str
    case_id: str
    query: str
    charged_sections: list[str] = Field(default_factory=list)
    jurisdiction: str = "BD"
    incident_date: str | None = None
    iterations_completed: int = 0
    queries_executed: list[ResearchSubQuery] = Field(default_factory=list)
    primary_passages: list[RetrievedPassageItem] = Field(default_factory=list)
    graph_passages: list[RetrievedPassageItem] = Field(default_factory=list)
    contrary_passages: list[RetrievedPassageItem] = Field(default_factory=list)
    statute_provisions: list[dict[str, Any]] = Field(default_factory=list)
    concordance_links: list[dict[str, Any]] = Field(default_factory=list)
    citation_graph_edges: list[dict[str, Any]] = Field(default_factory=list)
    unresolved_gaps: list[UnresolvedGapItem] = Field(default_factory=list)
    coverage_assessment: dict[str, Any] = Field(default_factory=dict)


class ResearchRunResult(BaseModel):
    """Final or partial outcome returned by `ResearchStateMachine` (FR-45, FR-46, NFR-12)."""

    model_config = ConfigDict(extra="ignore")

    task: ResearchTaskRecord
    status: ResearchTaskStatus
    stop_reason: ResearchStopReason | None = None
    is_partial: bool = False
    steps_used: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: Decimal = Decimal("0")
    latency_ms: int = 0
    unresolved_gaps: list[UnresolvedGapItem] = Field(default_factory=list)
    evidence: ResearchEvidenceBundle
    checkpoints_count: int = 0
    resumed_from_step: int | None = None


class ResearchStepTelemetryRecord(BaseModel):
    """Zero-case-text structured telemetry log record (FR-73, NFR-05).

    Strictly IDs, counts, timings, token/cost metrics, model metadata, and stop reason.
    Never contains query text, passage text, or prompt contents.
    """

    model_config = ConfigDict(extra="ignore")

    event: str
    task_id: str
    case_id: str
    step_index: int | None = None
    state_name: str | None = None
    next_state: str | None = None
    status: str = "running"
    stop_reason: str | None = None
    model: str = ""
    provider_host: str = ""
    prompt_version: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    total_tokens: int = 0
    cost_usd: str = "0.000000"
    latency_ms: int = 0
    retries: int = 0
    queries_count: int = 0
    passages_retrieved_count: int = 0
    passage_ids: list[str] = Field(default_factory=list)
    contrary_count: int = 0
    unresolved_gaps_count: int = 0


# =============================================================================
# Milestone 4.3: Dual-Side Argument Synthesis & Verification Models
# =============================================================================

AdvocateDecisionType = Literal["pending", "accepted", "rejected"]

StatuteVersionStatus = Literal[
    "applicable",
    "post_incident",
    "superseded_before_incident",
    "foreign_persuasive",
    "unversioned",
]


class PremiseRefInput(BaseModel):
    """Input premise link reference for arguments (FR-47, FR-51, FR-52)."""

    model_config = ConfigDict(extra="ignore")

    target_type: Literal["claim", "evidence", "document", "passage"]
    target_id: str
    is_essential: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class StatuteVersionFinding(BaseModel):
    """Per-citation FR-64 statute version and jurisdiction compliance finding."""

    model_config = ConfigDict(extra="ignore")

    passage_id: str
    provision_id: str | None = None
    version_id: str | None = None
    jurisdiction: str = ""
    authority_tier: str = ""
    status: StatuteVersionStatus
    note: str


class StatuteVersionCheckResult(BaseModel):
    """Aggregate FR-64 compliance check across all verified citations in an argument."""

    model_config = ConfigDict(extra="ignore")

    incident_date: str | None = None
    case_jurisdiction: str = "BD"
    has_inapplicable_statute: bool = False
    has_foreign_persuasive: bool = False
    findings: list[StatuteVersionFinding] = Field(default_factory=list)
    summary_note: str = ""


class ArgumentDecisionRequest(BaseModel):
    """Senior advocate accept/reject decision payload (FR-50)."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["accepted", "rejected"]
    reason: str | None = None


class UserWrittenArgumentCreate(BaseModel):
    """Advocate-authored argument or counter-argument payload (FR-51)."""

    model_config = ConfigDict(extra="forbid")

    side: ArgumentSide
    title: str
    summary: str
    charged_section: str | None = None
    claims: list[dict[str, Any]] = Field(default_factory=list)
    relies_on: list[PremiseRefInput] = Field(default_factory=list)
    counters_argument_ids: list[str] = Field(default_factory=list)
    version_id: str | None = None


class ArgumentWithLinksView(BaseModel):
    """Argument hydrated with its premise/counter links and FR-50 decision overlay."""

    model_config = ConfigDict(extra="ignore")

    argument: CaseArgumentRecord
    links: list[ArgumentPremiseLinkRecord] = Field(default_factory=list)
    is_user_written: bool = False
    advocate_decision: AdvocateDecisionType = "pending"
    decision_reason: str | None = None
    decided_by: str | None = None
    decided_at: datetime | None = None
    nfr08_flags: list[str] = Field(default_factory=list)
    statute_version_check: StatuteVersionCheckResult | None = None


class ArgumentSynthesisResult(BaseModel):
    """Persisted output of dual-side argument synthesis for one analysis version."""

    model_config = ConfigDict(extra="ignore")

    version: CaseAnalysisVersionRecord
    prosecution_arguments: list[ArgumentWithLinksView] = Field(default_factory=list)
    defence_arguments: list[ArgumentWithLinksView] = Field(default_factory=list)
    links: list[ArgumentPremiseLinkRecord] = Field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: Decimal = Decimal("0")
    latency_ms: int = 0
    verification_summary: dict[str, Any] = Field(default_factory=dict)


class ArgumentTelemetryRecord(BaseModel):
    """Zero-case-text structured telemetry log record for argument synthesis (FR-73, NFR-05)."""

    model_config = ConfigDict(extra="ignore")

    event: str
    case_id: str
    version_id: str | None = None
    task_id: str | None = None
    model: str = ""
    provider_host: str = ""
    prompt_version: str | None = None
    prosecution_count: int = 0
    defence_count: int = 0
    insufficient_count: int = 0
    verified_citations: int = 0
    rejected_citations: int = 0
    nfr08_blocked_count: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: str = "0.000000"
    latency_ms: int = 0
    retries: int = 0


# =============================================================================
# Milestone 4.4: Critical Review Pass & High-Stakes Escalation Models (FR-49, 60)
# =============================================================================


class EscalationCandidate(BaseModel):
    """Claim qualifying for optional high-stakes escalation (FR-60)."""

    model_config = ConfigDict(extra="ignore")

    case_id: str
    argument_id: str
    side: ArgumentSide
    charged_section: str | None = None
    claim_index: int = Field(ge=0)
    claim_text: str
    claim_type: str = "legal_holding"
    current_support_label: SupportLabel
    reviewer_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    trigger_reasons: list[str] = Field(default_factory=list)
    cited_passages: list[dict[str, Any]] = Field(default_factory=list)
    contrary_passages: list[dict[str, Any]] = Field(default_factory=list)


class EscalationDecision(BaseModel):
    """Result returned by a pluggable `EscalationDecider` (FR-60)."""

    model_config = ConfigDict(extra="ignore")

    claim_index: int = Field(ge=0)
    support_label: SupportLabel
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    rationale: str = ""
    provider: str
    model: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: Decimal = Decimal("0")
    applied: bool = True


class ArgumentReviewOutcome(BaseModel):
    """Calibrated outcome of one critical-review pass on a single argument."""

    model_config = ConfigDict(extra="ignore")

    review: ArgumentCriticalReviewRecord
    previous_support_label: SupportLabel
    calibrated_support_label: SupportLabel
    downgraded: bool = False
    escalation_decisions: list[EscalationDecision] = Field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: Decimal = Decimal("0")
    latency_ms: int = 0


class VersionCriticalReviewResult(BaseModel):
    """Aggregate result of reviewing an analysis version or targeted argument subset."""

    model_config = ConfigDict(extra="ignore")

    case_id: str
    version_id: str
    outcomes: list[ArgumentReviewOutcome] = Field(default_factory=list)
    arguments_reviewed: int = 0
    downgraded_count: int = 0
    escalated_count: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: Decimal = Decimal("0")
    latency_ms: int = 0


class ReviewTelemetryRecord(BaseModel):
    """Zero-case-text structured telemetry log record for critical review (FR-73, NFR-05)."""

    model_config = ConfigDict(extra="ignore")

    event: str
    case_id: str
    version_id: str | None = None
    argument_id: str | None = None
    model: str = ""
    provider_host: str = ""
    prompt_version: str | None = None
    arguments_reviewed: int = 0
    downgraded_count: int = 0
    escalated_count: int = 0
    assumptions_flagged: int = 0
    weak_citations_flagged: int = 0
    unaddressed_contrary_flagged: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: str = "0.000000"
    latency_ms: int = 0
    retries: int = 0


# =============================================================================
# Milestone 4.5: Argument Map, Premise Exclusion, Re-Check & Diffs (FR-52–55)
# =============================================================================

PremiseStatus = Literal["active", "disputed", "excluded"]


class ArgumentMapPremiseNode(BaseModel):
    """Premise node in the FR-52 Argument Map with FR-41/FR-53 correction overlay."""

    model_config = ConfigDict(extra="ignore")

    premise_type: Literal["document", "claim", "evidence", "passage"]
    premise_id: str
    label: str
    doc_id: str | None = None
    passage_id: str | None = None
    source_type: str | None = None
    status: PremiseStatus = "active"
    is_transitively_affected: bool = False
    correction_ids: list[str] = Field(default_factory=list)
    note: str | None = None
    dependent_argument_ids: list[str] = Field(default_factory=list)


class ArgumentMapArgumentNode(BaseModel):
    """Argument node in the FR-52 Argument Map."""

    model_config = ConfigDict(extra="ignore")

    argument_id: str
    side: ArgumentSide
    title: str
    summary: str
    charged_section: str | None = None
    support_label: SupportLabel
    insufficient_material: bool = False
    impact_status: ImpactStatus = "unaffected"
    affected_by_premise_ids: list[str] = Field(default_factory=list)
    is_user_written: bool = False
    advocate_decision: AdvocateDecisionType = "pending"
    latest_review_id: str | None = None
    relies_on_premise_ids: list[str] = Field(default_factory=list)
    remaining_independent_premise_ids: list[str] = Field(default_factory=list)
    counters_argument_ids: list[str] = Field(default_factory=list)


class ArgumentMapResponse(BaseModel):
    """Full Argument Map graph snapshot for one analysis version (FR-52, FR-55)."""

    model_config = ConfigDict(extra="ignore")

    case_id: str
    version: CaseAnalysisVersionRecord
    premises: list[ArgumentMapPremiseNode] = Field(default_factory=list)
    arguments: list[ArgumentMapArgumentNode] = Field(default_factory=list)
    edges: list[ArgumentPremiseLinkRecord] = Field(default_factory=list)
    excluded_premise_ids: list[str] = Field(default_factory=list)
    disputed_premise_ids: list[str] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)


class ArgumentImpactItem(BaseModel):
    """Per-argument impact classification produced by deterministic traversal (FR-53)."""

    model_config = ConfigDict(extra="ignore")

    argument_id: str
    side: ArgumentSide
    title: str
    previous_impact_status: ImpactStatus
    impact_status: ImpactStatus
    dependency_kind: Literal["none", "direct", "transitive_premise", "transitive_counter"] = "none"
    affected_by_premise_ids: list[str] = Field(default_factory=list)
    remaining_independent_premises: list[dict[str, Any]] = Field(default_factory=list)


class PremiseImpactResult(BaseModel):
    """Outcome of excluding, disputing, or restoring a premise (FR-53, NFR-09)."""

    model_config = ConfigDict(extra="ignore")

    case_id: str
    version_id: str
    premise_type: Literal["document", "claim", "evidence", "passage"]
    premise_id: str
    action: Literal["exclude", "dispute", "restore"]
    correction_id: str | None = None
    expanded_affected_premise_ids: list[str] = Field(default_factory=list)
    impacts: list[ArgumentImpactItem] = Field(default_factory=list)
    compromised_argument_ids: list[str] = Field(default_factory=list)
    weakened_argument_ids: list[str] = Field(default_factory=list)
    unaffected_argument_ids: list[str] = Field(default_factory=list)
    elapsed_ms: float = 0.0


class AnalysisDiffPayload(BaseModel):
    """Structured diff comparing two immutable analysis versions (FR-55)."""

    model_config = ConfigDict(extra="ignore")

    from_version_id: str | None = None
    from_version_number: int | None = None
    to_version_id: str
    to_version_number: int
    trigger_premise_type: str | None = None
    trigger_premise_id: str | None = None
    excluded_premise_ids: list[str] = Field(default_factory=list)
    arguments_added: list[dict[str, Any]] = Field(default_factory=list)
    arguments_removed: list[dict[str, Any]] = Field(default_factory=list)
    arguments_changed: list[dict[str, Any]] = Field(default_factory=list)
    arguments_unchanged: list[dict[str, Any]] = Field(default_factory=list)
    support_label_shifts: list[dict[str, Any]] = Field(default_factory=list)
    newly_opened_gaps: list[dict[str, Any]] = Field(default_factory=list)
    summary: dict[str, int] = Field(default_factory=dict)


class IncrementalRecheckResult(BaseModel):
    """Outcome of incremental re-check producing a new immutable version and diff (FR-54, 55)."""

    model_config = ConfigDict(extra="ignore")

    case_id: str
    from_version: CaseAnalysisVersionRecord
    to_version: CaseAnalysisVersionRecord
    rechecked_argument_ids: list[str] = Field(default_factory=list)
    untouched_argument_ids: list[str] = Field(default_factory=list)
    excluded_premise_ids: list[str] = Field(default_factory=list)
    diff: CaseAnalysisDiffRecord
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: Decimal = Decimal("0")
    latency_ms: int = 0


class ArgumentMapTelemetryRecord(BaseModel):
    """Zero-case-text structured telemetry log record for argument map ops (FR-73, NFR-05)."""

    model_config = ConfigDict(extra="ignore")

    event: str
    case_id: str
    version_id: str | None = None
    premise_type: str | None = None
    premise_id: str | None = None
    compromised_count: int = 0
    weakened_count: int = 0
    unaffected_count: int = 0
    rechecked_count: int = 0
    untouched_count: int = 0
    elapsed_ms: float = 0.0




