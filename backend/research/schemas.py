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
