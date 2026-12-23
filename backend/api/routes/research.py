"""Phase 4 FastAPI routes: Research tasks, Arguments, Argument Map, Premise Exclusion & Diffs.

Requirements: FR-42–FR-58, FR-60, FR-64, FR-71, FR-73, NFR-02, NFR-05, NFR-08, NFR-09, NFR-11, NFR-12.

Access model:
  - Only active Senior and Junior advocates (`role in ('senior', 'junior')`) who are members
    of the case (`access in ('owner', 'edit')`) can call these routes.
  - Non-member advocates and Admins receive HTTP 404 (`not_found`), matching `cases.py` so
    membership cannot be probed.
  - Case-member Clerks (`access == 'upload_only'`) are rejected with HTTP 403 (`forbidden`).
  - Senior-only FR-50 argument accept/reject returns HTTP 403 for Junior advocates.
  - Closed cases reject mutating calls with HTTP 409 (`case_closed`).
"""

from __future__ import annotations

import logging
from typing import Any, Literal

from fastapi import APIRouter, BackgroundTasks, Body, Depends, Request
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field

from backend.api.audit import audit
from backend.api.errors import ApiError, not_found
from backend.api.session import CurrentUser, current_user, polling_user
from backend.cases.errors import CaseClosedError, CaseNotFoundError
from backend.db.connection import db_session
from backend.research.argument_map import ArgumentMapService, CaseAnalysisDiffRepository
from backend.research.arguments import ArgumentSynthesizer, CaseArgumentRepository
from backend.research.reviewer import ArgumentCriticalReviewer, CriticalReviewRepository
from backend.research.schemas import (
    ArgumentDecisionRequest,
    ArgumentSide,
    PremiseRelType,
    PremiseTargetType,
    UserWrittenArgumentCreate,
)
from backend.research.state_machine import ResearchStateMachine, ResearchTaskRepository

router = APIRouter(prefix="/cases")

logger = logging.getLogger("justitia.api.research")


# =============================================================================
# Request Schemas
# =============================================================================


class StartResearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(default="", max_length=4000)
    charged_sections: list[str] = Field(default_factory=list, max_length=50)
    filters: dict[str, Any] | None = None
    run_synthesis: bool = True
    run_review: bool = True


class ResumeResearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filters: dict[str, Any] | None = None
    run_synthesis: bool = True
    run_review: bool = True


class PremiseActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    premise_type: Literal["document", "claim", "evidence", "passage"] | None = None
    reason: str | None = Field(default=None, max_length=1000)
    version_id: str | None = None


class ArgumentLinkCorrectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rel_type: PremiseRelType
    target_type: PremiseTargetType
    target_id: str = Field(min_length=1, max_length=200)
    action: Literal["add", "remove"] = "add"
    is_essential: bool = True
    note: str | None = Field(default=None, max_length=1000)


class IncrementalRecheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    from_version_id: str | None = None
    trigger_premise_type: Literal["document", "claim", "evidence", "passage"] | None = None
    trigger_premise_id: str | None = None
    task_id: str | None = None


# =============================================================================
# Background Pipeline Runner (injectable for tests & live execution)
# =============================================================================


class ResearchPipelineRunner:
    """Coordinates background research -> dual-side synthesis -> critical review."""

    def __init__(
        self,
        *,
        state_machine: ResearchStateMachine | None = None,
        synthesizer: ArgumentSynthesizer | None = None,
        reviewer: ArgumentCriticalReviewer | None = None,
        map_service: ArgumentMapService | None = None,
        task_repo: ResearchTaskRepository | None = None,
        arg_repo: CaseArgumentRepository | None = None,
        review_repo: CriticalReviewRepository | None = None,
        diff_repo: CaseAnalysisDiffRepository | None = None,
    ) -> None:
        self.task_repo = task_repo or ResearchTaskRepository()
        self.arg_repo = arg_repo or CaseArgumentRepository()
        self.review_repo = review_repo or CriticalReviewRepository()
        self.diff_repo = diff_repo or CaseAnalysisDiffRepository()
        self.state_machine = state_machine or ResearchStateMachine(task_repo=self.task_repo)
        self.synthesizer = synthesizer or ArgumentSynthesizer(
            task_repo=self.task_repo, arg_repo=self.arg_repo
        )
        self.reviewer = reviewer or ArgumentCriticalReviewer(
            arg_repo=self.arg_repo, task_repo=self.task_repo, review_repo=self.review_repo
        )
        self.map_service = map_service or ArgumentMapService(
            arg_repo=self.arg_repo,
            review_repo=self.review_repo,
            diff_repo=self.diff_repo,
            task_repo=self.task_repo,
            synthesizer=self.synthesizer,
            reviewer=self.reviewer,
        )

    def execute_task(
        self,
        *,
        case_id: str,
        task_id: str,
        user_id: str,
        charged_sections: list[str] | None = None,
        filters: dict[str, Any] | None = None,
        run_synthesis: bool = True,
        run_review: bool = True,
    ) -> None:
        """Background entry point for a newly queued research task."""
        try:
            res = self.state_machine.run_task(
                case_id,
                task_id,
                user_id=user_id,
                charged_sections=charged_sections,
                filters=filters,
            )
            self._post_research(
                case_id=case_id,
                task_id=task_id,
                user_id=user_id,
                result=res,
                run_synthesis=run_synthesis,
                run_review=run_review,
            )
        except Exception as exc:  # pragma: no cover - defensive background guard
            logger.warning(
                "research_background_failed case_id=%s task_id=%s err=%s",
                case_id,
                task_id,
                type(exc).__name__,
            )

    def resume_task(
        self,
        *,
        case_id: str,
        task_id: str,
        user_id: str,
        filters: dict[str, Any] | None = None,
        run_synthesis: bool = True,
        run_review: bool = True,
    ) -> None:
        """Background entry point for resuming a stopped or failed task (NFR-11)."""
        try:
            res = self.state_machine.resume_task(
                case_id,
                task_id,
                user_id=user_id,
                filters=filters,
            )
            self._post_research(
                case_id=case_id,
                task_id=task_id,
                user_id=user_id,
                result=res,
                run_synthesis=run_synthesis,
                run_review=run_review,
            )
        except Exception as exc:  # pragma: no cover - defensive background guard
            logger.warning(
                "research_resume_failed case_id=%s task_id=%s err=%s",
                case_id,
                task_id,
                type(exc).__name__,
            )

    def _post_research(
        self,
        *,
        case_id: str,
        task_id: str,
        user_id: str,
        result: Any,
        run_synthesis: bool,
        run_review: bool,
    ) -> None:
        if not run_synthesis:
            return
        if result.status not in ("finished", "stopped"):
            return
        evidence = result.evidence
        has_passages = bool(
            evidence.primary_passages or evidence.graph_passages or evidence.contrary_passages
        )
        if not has_passages:
            return
        synth_res = self.synthesizer.synthesize_for_case(
            case_id,
            user_id=user_id,
            evidence=evidence,
            task_id=task_id,
            trigger_kind="full_research",
            is_partial=bool(result.is_partial),
        )
        if run_review:
            self.reviewer.review_version(
                case_id,
                user_id=user_id,
                version_id=synth_res.version.version_id,
                evidence=evidence,
                task_id=task_id,
            )


_runner: ResearchPipelineRunner | None = None


def get_research_runner() -> ResearchPipelineRunner:
    global _runner
    if _runner is None:
        _runner = ResearchPipelineRunner()
    return _runner


def set_research_runner(runner: ResearchPipelineRunner | None) -> None:
    """Override the singleton pipeline runner (used in tests and custom deployments)."""
    global _runner
    _runner = runner


# =============================================================================
# RBAC & Case Access Dependencies
# =============================================================================

def _case_advocate(*, require_open: bool = False, polling: bool = False):
    """Verify session user is an owner/edit member of `case_id` before body validation.

    Non-members (including Admins) receive 404 so membership cannot be probed;
    case-member Clerks (`upload_only`) receive 403.
    """
    session_dep = polling_user if polling else current_user

    def _dependency(
        case_id: str,
        user: CurrentUser = Depends(session_dep),
    ) -> CurrentUser:
        with db_session(case_id=case_id, user_id=user.id) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    """
                    SELECT c.case_id, c.status, app_case_access(c.case_id) AS access
                    FROM cases c
                    WHERE c.case_id = %s
                    """,
                    (case_id,),
                )
                row = cur.fetchone()
        if row is None or row["access"] is None:
            raise not_found("Case")
        if row["access"] not in ("owner", "edit"):
            raise ApiError(403, "forbidden", "Your role does not allow this.")
        if require_open and row["status"] == "closed":
            raise ApiError(409, "case_closed", "This case is closed. Reopen it to make changes.")
        return user

    return _dependency


_read_case_advocate = _case_advocate(require_open=False)
_write_case_advocate = _case_advocate(require_open=True)
_poll_case_advocate = _case_advocate(require_open=False, polling=True)


def _record_audit(
    request: Request,
    action: str,
    *,
    user: CurrentUser,
    case_id: str,
    target_type: str,
    target_id: str,
) -> None:
    with db_session(case_id=case_id, user_id=user.id) as conn, conn.cursor() as cur:
        audit(
            cur,
            request,
            action,
            actor_id=user.id,
            target_type=target_type,
            target_id=target_id,
            case_id=case_id,
        )


# =============================================================================
# Research Task Routes (FR-42–FR-46, FR-71, FR-73, NFR-11)
# =============================================================================


@router.post("/{case_id}/research", status_code=202)
def start_research(
    request: Request,
    case_id: str,
    background_tasks: BackgroundTasks,
    body: StartResearchRequest = Body(default_factory=StartResearchRequest),
    user: CurrentUser = Depends(_write_case_advocate),
    runner: ResearchPipelineRunner = Depends(get_research_runner),
) -> dict[str, Any]:
    """Start a checkpointed research task in the background (FR-42, FR-46)."""
    try:
        task = runner.state_machine.start_task(
            case_id,
            user_id=user.id,
            query=body.query,
            charged_sections=body.charged_sections or None,
            filters=body.filters,
        )
    except ValueError as exc:
        raise ApiError(422, "invalid", str(exc)) from None
    except CaseNotFoundError:
        raise not_found("Case") from None

    _record_audit(
        request,
        "research.start",
        user=user,
        case_id=case_id,
        target_type="research_task",
        target_id=task.task_id,
    )
    background_tasks.add_task(
        runner.execute_task,
        case_id=case_id,
        task_id=task.task_id,
        user_id=user.id,
        charged_sections=body.charged_sections or None,
        filters=body.filters,
        run_synthesis=body.run_synthesis,
        run_review=body.run_review,
    )
    return {"task": task.model_dump(mode="json")}


@router.get("/{case_id}/research")
def list_research_tasks(
    case_id: str,
    limit: int = 20,
    user: CurrentUser = Depends(_read_case_advocate),
    runner: ResearchPipelineRunner = Depends(get_research_runner),
) -> dict[str, Any]:
    tasks = runner.task_repo.list_tasks(case_id, user_id=user.id, limit=min(100, max(1, limit)))
    return {"case_id": case_id, "tasks": [t.model_dump(mode="json") for t in tasks]}


@router.get("/{case_id}/research/{task_id}")
def get_research_task(
    case_id: str,
    task_id: str,
    user: CurrentUser = Depends(_poll_case_advocate),
    runner: ResearchPipelineRunner = Depends(get_research_runner),
) -> dict[str, Any]:
    """Return task progress (step, steps_used, tokens, cost, stop_reason, unresolved_gaps) (FR-46)."""
    task = runner.task_repo.get_task(case_id, task_id, user_id=user.id)
    if task is None:
        raise not_found("Research task")
    checkpoints = runner.task_repo.list_checkpoints(case_id, task_id, user_id=user.id)
    return {
        "task": task.model_dump(mode="json"),
        "checkpoints": [
            {
                "checkpoint_id": c.checkpoint_id,
                "step_index": c.step_index,
                "state_name": c.state_name,
                "next_state": c.next_state,
                "tokens_in": c.tokens_in,
                "tokens_out": c.tokens_out,
                "cost_usd": str(c.cost_usd),
                "latency_ms": c.latency_ms,
                "created_at": c.created_at.isoformat() if c.created_at else None,
            }
            for c in checkpoints
        ],
    }


@router.post("/{case_id}/research/{task_id}/cancel")
def cancel_research_task(
    request: Request,
    case_id: str,
    task_id: str,
    user: CurrentUser = Depends(_write_case_advocate),
    runner: ResearchPipelineRunner = Depends(get_research_runner),
) -> dict[str, Any]:
    """Request cancellation of a running research task between steps (FR-46)."""
    task = runner.state_machine.cancel_task(case_id, task_id, user_id=user.id)
    if task is None:
        raise not_found("Research task")
    _record_audit(
        request,
        "research.cancel",
        user=user,
        case_id=case_id,
        target_type="research_task",
        target_id=task_id,
    )
    return {"task": task.model_dump(mode="json")}


@router.post("/{case_id}/research/{task_id}/resume", status_code=202)
def resume_research_task(
    request: Request,
    case_id: str,
    task_id: str,
    background_tasks: BackgroundTasks,
    body: ResumeResearchRequest = Body(default_factory=ResumeResearchRequest),
    user: CurrentUser = Depends(_write_case_advocate),
    runner: ResearchPipelineRunner = Depends(get_research_runner),
) -> dict[str, Any]:
    """Resume a stopped or failed research task from its last checkpoint (NFR-11)."""
    task = runner.task_repo.get_task(case_id, task_id, user_id=user.id)
    if task is None:
        raise not_found("Research task")
    if task.status == "finished":
        return {"task": task.model_dump(mode="json"), "resuming": False}

    _record_audit(
        request,
        "research.resume",
        user=user,
        case_id=case_id,
        target_type="research_task",
        target_id=task_id,
    )
    background_tasks.add_task(
        runner.resume_task,
        case_id=case_id,
        task_id=task_id,
        user_id=user.id,
        filters=body.filters,
        run_synthesis=body.run_synthesis,
        run_review=body.run_review,
    )
    return {"task": task.model_dump(mode="json"), "resuming": True}


@router.get("/{case_id}/research/{task_id}/context")
def view_what_ai_saw(
    request: Request,
    case_id: str,
    task_id: str,
    user: CurrentUser = Depends(_read_case_advocate),
    runner: ResearchPipelineRunner = Depends(get_research_runner),
) -> dict[str, Any]:
    """Return exact FR-71 'View What the AI Saw' context snapshots for a research task."""
    task = runner.task_repo.get_task(case_id, task_id, user_id=user.id)
    if task is None:
        raise not_found("Research task")

    step_snapshots = runner.task_repo.get_task_context_snapshots(
        case_id, task_id, user_id=user.id
    )
    # Also include argument & critical review context snapshots generated for this task.
    arg_snapshots: list[dict[str, Any]] = []
    review_snapshots: list[dict[str, Any]] = []
    with db_session(case_id=case_id, user_id=user.id) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT argument_id, version_id, side, title, support_label, context_snapshot, created_at
                FROM case_arguments
                WHERE case_id = %s AND task_id = %s
                ORDER BY created_at ASC
                """,
                (case_id, task_id),
            )
            arg_rows = list(cur.fetchall())
            arg_ids = [r["argument_id"] for r in arg_rows]
            arg_snapshots = [
                {
                    "argument_id": r["argument_id"],
                    "version_id": r["version_id"],
                    "side": r["side"],
                    "title": r["title"],
                    "support_label": r["support_label"],
                    "context_snapshot": r["context_snapshot"],
                    "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                }
                for r in arg_rows
            ]
            if arg_ids:
                cur.execute(
                    """
                    SELECT review_id, argument_id, version_id, support_label, reviewer_model,
                           escalated, escalation_provider, context_snapshot, created_at
                    FROM argument_critical_reviews
                    WHERE case_id = %s AND argument_id = ANY(%s)
                    ORDER BY created_at ASC
                    """,
                    (case_id, arg_ids),
                )
                review_snapshots = [
                    {
                        "review_id": r["review_id"],
                        "argument_id": r["argument_id"],
                        "version_id": r["version_id"],
                        "support_label": r["support_label"],
                        "reviewer_model": r["reviewer_model"],
                        "escalated": r["escalated"],
                        "escalation_provider": r["escalation_provider"],
                        "context_snapshot": r["context_snapshot"],
                        "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                    }
                    for r in cur.fetchall()
                ]

    _record_audit(
        request,
        "research.context_view",
        user=user,
        case_id=case_id,
        target_type="research_task",
        target_id=task_id,
    )
    return {
        "case_id": case_id,
        "task_id": task_id,
        "research_steps": [
            {
                "step_index": s["step_index"],
                "state_name": s["state_name"],
                "next_state": s["next_state"],
                "tokens_in": s["tokens_in"],
                "tokens_out": s["tokens_out"],
                "cost_usd": str(s["cost_usd"]),
                "latency_ms": s["latency_ms"],
                "context_snapshot": s["context_snapshot"],
                "created_at": s["created_at"].isoformat() if s.get("created_at") else None,
            }
            for s in step_snapshots
        ],
        "arguments": arg_snapshots,
        "reviews": review_snapshots,
    }


# =============================================================================
# Arguments & Argument Map Routes (FR-47–FR-55, NFR-09)
# =============================================================================


@router.get("/{case_id}/arguments")
def list_arguments(
    case_id: str,
    version_id: str | None = None,
    side: ArgumentSide | None = None,
    include_rejected: bool = True,
    user: CurrentUser = Depends(_read_case_advocate),
    runner: ResearchPipelineRunner = Depends(get_research_runner),
) -> dict[str, Any]:
    version = None
    if version_id:
        versions = runner.arg_repo.list_versions(case_id, user_id=user.id)
        version = next((v for v in versions if v.version_id == version_id), None)
        if version is None:
            raise not_found("Analysis version")
    else:
        version = runner.arg_repo.get_latest_version(case_id, user_id=user.id)

    if version is None:
        return {"case_id": case_id, "version": None, "arguments": []}

    views = runner.arg_repo.list_arguments(
        case_id,
        user_id=user.id,
        version_id=version.version_id,
        side=side,
        include_rejected=include_rejected,
    )
    reviews = runner.review_repo.list_reviews(
        case_id, user_id=user.id, version_id=version.version_id
    )
    rev_by_arg: dict[str, dict[str, Any]] = {}
    for r in reviews:
        rev_by_arg.setdefault(r.argument_id, r.model_dump(mode="json"))

    items = []
    for v in views:
        d = v.model_dump(mode="json")
        d["latest_review"] = rev_by_arg.get(v.argument.argument_id)
        items.append(d)

    return {
        "case_id": case_id,
        "version": version.model_dump(mode="json"),
        "arguments": items,
    }


@router.post("/{case_id}/arguments", status_code=201)
def create_user_written_argument(
    request: Request,
    case_id: str,
    body: UserWrittenArgumentCreate,
    user: CurrentUser = Depends(_write_case_advocate),
    runner: ResearchPipelineRunner = Depends(get_research_runner),
) -> dict[str, Any]:
    """Create a user-written argument or counterargument linked to premises (FR-51)."""
    try:
        view = runner.arg_repo.add_user_written_argument(case_id, body, user_id=user.id)
    except PermissionError as exc:
        raise ApiError(403, "forbidden", str(exc)) from None
    except ValueError as exc:
        raise ApiError(422, "invalid", str(exc)) from None

    _record_audit(
        request,
        "argument.create",
        user=user,
        case_id=case_id,
        target_type="argument",
        target_id=view.argument.argument_id,
    )
    return view.model_dump(mode="json")


@router.post("/{case_id}/arguments/{argument_id}/decision")
def decide_argument(
    request: Request,
    case_id: str,
    argument_id: str,
    body: ArgumentDecisionRequest,
    user: CurrentUser = Depends(_write_case_advocate),
    runner: ResearchPipelineRunner = Depends(get_research_runner),
) -> dict[str, Any]:
    """Senior-only accept or reject decision with optional reason (FR-50)."""
    try:
        view = runner.arg_repo.decide_argument(case_id, argument_id, body, user_id=user.id)
    except PermissionError as exc:
        raise ApiError(403, "forbidden", str(exc)) from None
    except ValueError:
        raise not_found("Argument") from None
    except CaseClosedError:
        raise ApiError(409, "case_closed", "This case is closed.") from None

    _record_audit(
        request,
        "argument.decide",
        user=user,
        case_id=case_id,
        target_type="argument",
        target_id=argument_id,
    )
    return view.model_dump(mode="json")


@router.post("/{case_id}/arguments/{argument_id}/links")
def correct_argument_link(
    request: Request,
    case_id: str,
    argument_id: str,
    body: ArgumentLinkCorrectionRequest,
    user: CurrentUser = Depends(_write_case_advocate),
    runner: ResearchPipelineRunner = Depends(get_research_runner),
) -> dict[str, Any]:
    """Add or remove a RELIES_ON or COUNTERS edge for an argument (FR-53)."""
    try:
        view = runner.map_service.correct_argument_link(
            case_id,
            argument_id,
            rel_type=body.rel_type,
            target_type=body.target_type,
            target_id=body.target_id,
            action=body.action,
            is_essential=body.is_essential,
            note=body.note,
            user_id=user.id,
        )
    except PermissionError as exc:
        raise ApiError(403, "forbidden", str(exc)) from None
    except ValueError as exc:
        raise ApiError(404, "not_found", str(exc)) from None
    except CaseClosedError:
        raise ApiError(409, "case_closed", "This case is closed.") from None

    _record_audit(
        request,
        "argument.link_edit",
        user=user,
        case_id=case_id,
        target_type="argument",
        target_id=argument_id,
    )
    return view.model_dump(mode="json")


@router.get("/{case_id}/argument-map")
def get_argument_map(
    case_id: str,
    version_id: str | None = None,
    user: CurrentUser = Depends(_read_case_advocate),
    runner: ResearchPipelineRunner = Depends(get_research_runner),
) -> dict[str, Any]:
    """Return full Argument Map graph with RELIES_ON/COUNTERS and premise overlay (FR-52)."""
    try:
        amap = runner.map_service.get_argument_map(
            case_id, user_id=user.id, version_id=version_id
        )
    except ValueError as exc:
        raise ApiError(404, "not_found", str(exc)) from None
    return amap.model_dump(mode="json")


@router.post("/{case_id}/premises/{premise_id}/exclude")
def exclude_premise(
    request: Request,
    case_id: str,
    premise_id: str,
    body: PremiseActionRequest = Body(default_factory=PremiseActionRequest),
    user: CurrentUser = Depends(_write_case_advocate),
    runner: ResearchPipelineRunner = Depends(get_research_runner),
) -> dict[str, Any]:
    """Exclude a premise and highlight dependent arguments in < 1s (FR-53, NFR-09)."""
    try:
        impact = runner.map_service.exclude_premise(
            case_id,
            premise_id,
            user_id=user.id,
            premise_type=body.premise_type,
            reason=body.reason,
            version_id=body.version_id,
        )
    except PermissionError as exc:
        raise ApiError(403, "forbidden", str(exc)) from None
    except CaseClosedError:
        raise ApiError(409, "case_closed", "This case is closed.") from None
    except ValueError as exc:
        msg = str(exc)
        status = 422 if "Arguments cannot be disputed" in msg else 404
        code = "invalid" if status == 422 else "not_found"
        raise ApiError(status, code, msg) from None

    _record_audit(
        request,
        "premise.exclude",
        user=user,
        case_id=case_id,
        target_type=impact.premise_type,
        target_id=premise_id,
    )
    return impact.model_dump(mode="json")


@router.post("/{case_id}/premises/{premise_id}/dispute")
def dispute_premise(
    request: Request,
    case_id: str,
    premise_id: str,
    body: PremiseActionRequest = Body(default_factory=PremiseActionRequest),
    user: CurrentUser = Depends(_write_case_advocate),
    runner: ResearchPipelineRunner = Depends(get_research_runner),
) -> dict[str, Any]:
    """Dispute a premise and highlight dependent arguments in < 1s (FR-53, NFR-09)."""
    try:
        impact = runner.map_service.dispute_premise(
            case_id,
            premise_id,
            user_id=user.id,
            premise_type=body.premise_type,
            reason=body.reason,
            version_id=body.version_id,
        )
    except PermissionError as exc:
        raise ApiError(403, "forbidden", str(exc)) from None
    except CaseClosedError:
        raise ApiError(409, "case_closed", "This case is closed.") from None
    except ValueError as exc:
        msg = str(exc)
        status = 422 if "Arguments cannot be disputed" in msg else 404
        code = "invalid" if status == 422 else "not_found"
        raise ApiError(status, code, msg) from None

    _record_audit(
        request,
        "premise.dispute",
        user=user,
        case_id=case_id,
        target_type=impact.premise_type,
        target_id=premise_id,
    )
    return impact.model_dump(mode="json")


@router.post("/{case_id}/premises/{premise_id}/restore")
def restore_premise(
    request: Request,
    case_id: str,
    premise_id: str,
    body: PremiseActionRequest = Body(default_factory=PremiseActionRequest),
    user: CurrentUser = Depends(_write_case_advocate),
    runner: ResearchPipelineRunner = Depends(get_research_runner),
) -> dict[str, Any]:
    """Restore a previously excluded or disputed premise in < 1s (FR-53, NFR-09)."""
    try:
        impact = runner.map_service.restore_premise(
            case_id,
            premise_id,
            user_id=user.id,
            premise_type=body.premise_type,
            version_id=body.version_id,
        )
    except PermissionError as exc:
        raise ApiError(403, "forbidden", str(exc)) from None
    except CaseClosedError:
        raise ApiError(409, "case_closed", "This case is closed.") from None
    except ValueError as exc:
        raise ApiError(404, "not_found", str(exc)) from None

    _record_audit(
        request,
        "premise.restore",
        user=user,
        case_id=case_id,
        target_type=impact.premise_type,
        target_id=premise_id,
    )
    return impact.model_dump(mode="json")


@router.post("/{case_id}/arguments/recheck")
def incremental_recheck(
    request: Request,
    case_id: str,
    body: IncrementalRecheckRequest = Body(default_factory=IncrementalRecheckRequest),
    user: CurrentUser = Depends(_write_case_advocate),
    runner: ResearchPipelineRunner = Depends(get_research_runner),
) -> dict[str, Any]:
    """Re-check only affected arguments against remaining premises and emit a version diff (FR-54, 55)."""
    try:
        res = runner.map_service.incremental_recheck(
            case_id,
            user_id=user.id,
            from_version_id=body.from_version_id,
            trigger_premise_type=body.trigger_premise_type,
            trigger_premise_id=body.trigger_premise_id,
            task_id=body.task_id,
        )
    except ValueError as exc:
        raise ApiError(404, "not_found", str(exc)) from None
    except PermissionError as exc:
        raise ApiError(403, "forbidden", str(exc)) from None

    _record_audit(
        request,
        "analysis.recheck",
        user=user,
        case_id=case_id,
        target_type="analysis_version",
        target_id=res.to_version.version_id,
    )
    return res.model_dump(mode="json")


@router.get("/{case_id}/analysis-versions")
def list_analysis_versions(
    case_id: str,
    user: CurrentUser = Depends(_read_case_advocate),
    runner: ResearchPipelineRunner = Depends(get_research_runner),
) -> dict[str, Any]:
    """List immutable analysis versions and recorded diffs for a case (FR-55)."""
    versions = runner.arg_repo.list_versions(case_id, user_id=user.id)
    diffs = runner.diff_repo.list_diffs(case_id, user_id=user.id)
    return {
        "case_id": case_id,
        "versions": [v.model_dump(mode="json") for v in versions],
        "diffs": [d.model_dump(mode="json") for d in diffs],
    }


@router.get("/{case_id}/analysis-versions/diff/{v_from}/{v_to}")
def diff_analysis_versions(
    case_id: str,
    v_from: str,
    v_to: str,
    user: CurrentUser = Depends(_read_case_advocate),
    runner: ResearchPipelineRunner = Depends(get_research_runner),
) -> dict[str, Any]:
    """Compare any two analysis versions by version number (1, 2) or version_id (FR-55)."""
    try:
        diff = runner.map_service.compare_versions(
            case_id, v_from, v_to, user_id=user.id, persist=False
        )
    except ValueError as exc:
        raise ApiError(404, "not_found", str(exc)) from None
    return diff.model_dump(mode="json")
