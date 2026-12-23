"""Unified Case Summary assembler & CaseAnalyzer orchestrator (FR-38, NFR-02, NFR-08, NFR-17)."""

from __future__ import annotations

from typing import Any

from psycopg.rows import dict_row

from backend.cases.corrections import AdvocateCorrectionRepository, apply_corrections_overlay
from backend.cases.errors import CaseNotFoundError
from backend.cases.gap_detector import GapDetector
from backend.cases.graph_builder import CaseGraphBuilder, get_case_graph
from backend.cases.procedural_flags import ProceduralFlagDetector
from backend.db.connection import db_session

_PARTY_ROLES = frozenset({"accused", "victim", "informant", "counsel"})


def build_case_summary(
    case_id: str,
    *,
    user_id: str | None = None,
) -> dict[str, Any]:
    """Assemble FR-38 Case Summary with separate advocate corrections & side-by-side contradictions."""
    with db_session(case_id=case_id, user_id=user_id) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM cases WHERE case_id = %s", (case_id,))
            case_row = cur.fetchone()
            if case_row is None:
                raise CaseNotFoundError(f"Case not found: {case_id}")

            cur.execute(
                """
                SELECT COUNT(*)::int AS total_docs,
                       COUNT(*) FILTER (WHERE local_only = TRUE)::int AS local_only_docs
                FROM case_documents
                WHERE case_id = %s
                """,
                (case_id,),
            )
            doc_counts = cur.fetchone()

            cur.execute(
                """
                SELECT COUNT(*)::int AS cnt
                FROM passages
                WHERE case_id = %s AND library_scope = 'case' AND is_local_only = FALSE
                """,
                (case_id,),
            )
            passage_count = int(cur.fetchone()["cnt"])

            cur.execute(
                "SELECT * FROM case_gaps WHERE case_id = %s ORDER BY gap_type ASC, severity ASC, title ASC",
                (case_id,),
            )
            raw_gaps = list(cur.fetchall())

            cur.execute(
                "SELECT * FROM case_procedural_flags WHERE case_id = %s ORDER BY severity ASC, flag_type ASC",
                (case_id,),
            )
            raw_flags = list(cur.fetchall())

    graph = get_case_graph(case_id, user_id=user_id)
    corrections = AdvocateCorrectionRepository(user_id=user_id).list_corrections(
        case_id, include_reverted=False
    )

    persons = apply_corrections_overlay(
        graph["persons"], corrections, id_field="person_id", target_type="person"
    )
    events_raw = apply_corrections_overlay(
        graph["events"], corrections, id_field="event_id", target_type="event"
    )
    claims = apply_corrections_overlay(
        graph["claims"], corrections, id_field="claim_id", target_type="claim"
    )
    gaps_overlaid = apply_corrections_overlay(
        raw_gaps, corrections, id_field="gap_id", target_type="gap"
    )
    flags_overlaid = apply_corrections_overlay(
        raw_flags, corrections, id_field="flag_id", target_type="procedural_flag"
    )

    parties = [p for p in persons if (p.get("role") or "").lower() in _PARTY_ROLES]
    witnesses = [p for p in persons if (p.get("role") or "").lower() not in _PARTY_ROLES]

    timeline: list[dict[str, Any]] = []
    for ev in events_raw:
        ev_copy = dict(ev)
        ev_copy["is_date_uncertain"] = (
            ev_copy.get("date_normalized") is None
            or ev_copy.get("date_precision") != "exact"
        )
        timeline.append(ev_copy)
    timeline.sort(
        key=lambda e: (
            e["is_date_uncertain"],
            str(e.get("date_normalized") or "9999-99-99"),
            str(e.get("label") or "").lower(),
        )
    )

    claim_by_id = {c["claim_id"]: c for c in claims}
    event_by_id = {e["event_id"]: e for e in timeline}

    contradictions: list[dict[str, Any]] = []
    for cmp in graph["comparisons"]:
        if cmp.get("relation") != "contradictory":
            continue
        ca = claim_by_id.get(cmp["claim_a_id"])
        cb = claim_by_id.get(cmp["claim_b_id"])
        if not ca or not cb:
            continue
        ev = event_by_id.get(cmp.get("event_id") or "")
        contradictions.append(
            {
                "comparison_id": cmp["comparison_id"],
                "event_id": cmp.get("event_id"),
                "event_label": ev["label"] if ev else None,
                "reason": cmp["reason"],
                "claim_a": {
                    "claim_id": ca["claim_id"],
                    "doc_id": ca["doc_id"],
                    "passage_id": ca["passage_id"],
                    "speaker_name": ca.get("speaker_name"),
                    "claim_text": ca["claim_text"],
                    "polarity": ca["polarity"],
                    "basis": ca["basis"],
                    "claim_status": ca["claim_status"],
                    "quote": ca["quote"],
                    "citation_display": ca["citation_display"],
                },
                "claim_b": {
                    "claim_id": cb["claim_id"],
                    "doc_id": cb["doc_id"],
                    "passage_id": cb["passage_id"],
                    "speaker_name": cb.get("speaker_name"),
                    "claim_text": cb["claim_text"],
                    "polarity": cb["polarity"],
                    "basis": cb["basis"],
                    "claim_status": cb["claim_status"],
                    "quote": cb["quote"],
                    "citation_display": cb["citation_display"],
                },
            }
        )

    missing_docs = [g for g in gaps_overlaid if g["gap_type"] == "missing_document"]
    element_gaps = [g for g in gaps_overlaid if g["gap_type"] == "legal_element_gap"]

    return {
        "case": dict(case_row),
        "parties": parties,
        "witnesses": witnesses,
        "timeline": timeline,
        "claims": claims,
        "contradictions": contradictions,
        "gaps": {
            "missing_documents": missing_docs,
            "legal_element_gaps": element_gaps,
        },
        "procedural_flags": flags_overlaid,
        "advocate_corrections": [c.model_dump(mode="json") for c in corrections],
        "stats": {
            "total_docs": int(doc_counts["total_docs"]),
            "local_only_docs_excluded": int(doc_counts["local_only_docs"]),
            "non_local_passages": passage_count,
            "persons": len(persons),
            "events": len(timeline),
            "claims": len(claims),
            "contradictions": len(contradictions),
            "missing_documents": len(missing_docs),
            "legal_element_gaps": len(element_gaps),
            "procedural_flags": len(flags_overlaid),
            "advocate_corrections": len(corrections),
        },
    }


class CaseAnalyzer:
    """Runs the full deterministic Phase 3 analysis pipeline over extracted passages."""

    def __init__(
        self,
        *,
        graph_builder: CaseGraphBuilder | None = None,
        gap_detector: GapDetector | None = None,
        procedural_detector: ProceduralFlagDetector | None = None,
        user_id: str | None = None,
    ) -> None:
        self._user_id = user_id
        self.graph_builder = graph_builder or CaseGraphBuilder(user_id=user_id)
        self.gap_detector = gap_detector or GapDetector(user_id=user_id)
        self.procedural_detector = procedural_detector or ProceduralFlagDetector(user_id=user_id)

    def run_analysis(
        self,
        case_id: str,
        *,
        prompt_version: str | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        scoped_uid = user_id if user_id is not None else self._user_id
        self.graph_builder.build_case_graph(
            case_id, prompt_version=prompt_version, user_id=scoped_uid
        )
        self.gap_detector.detect_gaps(case_id, user_id=scoped_uid)
        self.procedural_detector.detect_flags(case_id, user_id=scoped_uid)
        return build_case_summary(case_id, user_id=scoped_uid)
