"""Deterministic Case Knowledge Graph builder (FR-35-FR-37, FR-30, NFR-02, NFR-05, NFR-17).

Reads completed, non-local-only `case_passage_extractions` and builds all
resolved nodes, typed edges (`MAKES`, `DESCRIBES`, `ASSERTS`,
`ALLEGED_TO_HAVE_PERFORMED`, `MENTIONS_EVIDENCE`, `CITES_LAW`), and claim
comparisons using pure code (zero LLM calls). Never modifies `advocate_corrections`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import Counter
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from backend.cases.claim_comparator import GraphClaimInput, compare_claims
from backend.cases.extraction_schemas import (
    VerifiedClaimMention,
    VerifiedEventMention,
    VerifiedEvidenceMention,
    VerifiedLegalRefMention,
    VerifiedPersonMention,
)
from backend.cases.resolver import (
    ResolvedEvent,
    ResolvedPerson,
    lookup_person_id,
    normalize_person_label,
    resolve_events,
    resolve_persons,
)
from backend.db.connection import db_session

logger = logging.getLogger("justitia.cases.graph_builder")


def _log_event(event: str, **fields: Any) -> None:
    """Emit metadata-only structured logs (zero case text, NFR-05)."""
    logger.info(json.dumps({"event": event, **fields}, sort_keys=True, default=str))


def _det_id(prefix: str, *parts: str) -> str:
    raw = ":".join(str(p) for p in parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


class CaseGraphSummary(BaseModel):
    case_id: str
    persons: int = 0
    events: int = 0
    claims: int = 0
    evidence_items: int = 0
    legal_refs: int = 0
    edges: int = 0
    edges_by_type: dict[str, int] = Field(default_factory=dict)
    comparisons: int = 0
    comparisons_by_relation: dict[str, int] = Field(default_factory=dict)
    claims_by_status: dict[str, int] = Field(default_factory=dict)
    elapsed_ms: float = 0.0


def _match_claim_to_event(
    claim: VerifiedClaimMention,
    resolved_events: list[ResolvedEvent],
    events_by_passage: dict[str, list[str]],
) -> str | None:
    # 1. Exact/substring label match on about_event_label
    if claim.about_event_label:
        target = claim.about_event_label.strip().lower()
        target_toks = {t for t in target.split() if len(t) >= 3}
        best_id: str | None = None
        best_score = 0.0
        for ev in resolved_events:
            ev_low = ev.label.lower()
            if target == ev_low or target in ev_low or ev_low in target:
                return ev.event_id
            ev_toks = {t for t in ev_low.split() if len(t) >= 3}
            if target_toks and ev_toks:
                score = len(target_toks & ev_toks) / float(len(target_toks | ev_toks))
                if score > best_score:
                    best_score = score
                    best_id = ev.event_id
        if best_id and best_score >= 0.35:
            return best_id

    # 2. Same-passage fallback when exactly one event was extracted from that passage.
    p_events = events_by_passage.get(claim.passage_id) or []
    if len(p_events) == 1:
        return p_events[0]
    return None


class CaseGraphBuilder:
    """Deterministically builds and persists the Case Knowledge Graph (NFR-17)."""

    def __init__(self, *, user_id: str | None = None) -> None:
        self._user_id = user_id

    def build_case_graph(
        self,
        case_id: str,
        *,
        prompt_version: str | None = None,
        user_id: str | None = None,
    ) -> CaseGraphSummary:
        t0 = time.perf_counter()
        scoped_uid = user_id if user_id is not None else self._user_id

        # 1. Load completed non-local-only extractions under RLS.
        with db_session(case_id=case_id, user_id=scoped_uid) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                clauses = [
                    "e.case_id = %s",
                    "e.status = 'completed'",
                    "d.local_only = FALSE",
                ]
                params: list[Any] = [case_id]
                if prompt_version:
                    clauses.append("e.prompt_version = %s")
                    params.append(prompt_version)
                cur.execute(
                    f"""
                    SELECT e.doc_id, e.passage_id, e.extracted_payload, d.doc_type
                    FROM case_passage_extractions e
                    JOIN case_documents d
                      ON d.doc_id = e.doc_id AND d.case_id = e.case_id
                    WHERE {' AND '.join(clauses)}
                    ORDER BY e.doc_id ASC, e.passage_id ASC
                    """,
                    tuple(params),
                )
                extraction_rows = cur.fetchall()

        person_mentions: list[VerifiedPersonMention] = []
        event_mentions: list[VerifiedEventMention] = []
        claim_mentions: list[VerifiedClaimMention] = []
        evidence_mentions: list[VerifiedEvidenceMention] = []
        legal_ref_mentions: list[VerifiedLegalRefMention] = []
        doc_types: dict[str, str] = {}

        for row in extraction_rows:
            doc_types[row["doc_id"]] = row.get("doc_type") or "other"
            payload = row.get("extracted_payload") or {}
            for p in payload.get("persons") or ():
                person_mentions.append(VerifiedPersonMention.model_validate(p))
            for ev in payload.get("events") or ():
                event_mentions.append(VerifiedEventMention.model_validate(ev))
            for cl in payload.get("claims") or ():
                claim_mentions.append(VerifiedClaimMention.model_validate(cl))
            for item in payload.get("evidence_items") or ():
                evidence_mentions.append(VerifiedEvidenceMention.model_validate(item))
            for ref in payload.get("legal_refs") or ():
                legal_ref_mentions.append(VerifiedLegalRefMention.model_validate(ref))

        # Ensure every claim speaker and event actor participates in person resolution.
        existing_person_norms = {
            normalize_person_label(m.name) for m in person_mentions if m.name
        }
        for cl in claim_mentions:
            if cl.speaker_name and normalize_person_label(cl.speaker_name) not in existing_person_norms:
                inferred_side = (
                    "defence" if doc_types.get(cl.doc_id) == "defence_submission" else "prosecution"
                    if doc_types.get(cl.doc_id) in ("fir", "charge_sheet", "s161_statement")
                    else "unknown"
                )
                person_mentions.append(
                    VerifiedPersonMention(
                        name=cl.speaker_name,
                        role="unknown",
                        party_side=inferred_side,
                        passage_id=cl.passage_id,
                        doc_id=cl.doc_id,
                        page_number=cl.page_number,
                        quote=cl.quote,
                        match_mode=cl.match_mode,
                        quote_char_start=cl.quote_char_start,
                        quote_char_end=cl.quote_char_end,
                        citation_display=cl.citation_display,
                    )
                )
                existing_person_norms.add(normalize_person_label(cl.speaker_name))

        for ev in event_mentions:
            for actor in ev.actors:
                norm_a = normalize_person_label(actor)
                if norm_a and norm_a not in existing_person_norms:
                    person_mentions.append(
                        VerifiedPersonMention(
                            name=actor,
                            role="unknown",
                            party_side="unknown",
                            passage_id=ev.passage_id,
                            doc_id=ev.doc_id,
                            page_number=ev.page_number,
                            quote=ev.quote,
                            match_mode=ev.match_mode,
                            quote_char_start=ev.quote_char_start,
                            quote_char_end=ev.quote_char_end,
                            citation_display=ev.citation_display,
                        )
                    )
                    existing_person_norms.add(norm_a)

        # 2. Deterministic resolution (FR-36).
        resolved_persons, person_lookup = resolve_persons(case_id, person_mentions)
        person_by_id: dict[str, ResolvedPerson] = {p.person_id: p for p in resolved_persons}

        resolved_events, event_idx_to_id = resolve_events(case_id, event_mentions, person_lookup)
        events_by_passage: dict[str, list[str]] = {}
        for ev_m, ev_id in zip(event_mentions, event_idx_to_id):
            lst = events_by_passage.setdefault(ev_m.passage_id, [])
            if ev_id not in lst:
                lst.append(ev_id)

        # 3. Assign deterministic IDs for evidence items & legal refs.
        evidence_rows: list[dict[str, Any]] = []
        evidence_by_passage: dict[str, list[dict[str, Any]]] = {}
        for idx, item in enumerate(evidence_mentions):
            eid = _det_id("evi", case_id, item.passage_id, item.name.lower(), str(idx))
            rec = {
                "evidence_id": eid,
                "case_id": case_id,
                "doc_id": item.doc_id,
                "passage_id": item.passage_id,
                "name": item.name,
                "evidence_type": item.evidence_type,
                "is_referenced_only": item.is_referenced_only,
                "reference_identifier": item.reference_identifier,
                "description": item.description,
                "quote": item.quote,
                "quote_char_start": item.quote_char_start,
                "quote_char_end": item.quote_char_end,
                "citation_display": item.citation_display,
                "metadata": {"page_number": item.page_number, "match_mode": item.match_mode},
            }
            evidence_rows.append(rec)
            evidence_by_passage.setdefault(item.passage_id, []).append(rec)

        legal_ref_rows: list[dict[str, Any]] = []
        legal_refs_by_passage: dict[str, list[dict[str, Any]]] = {}
        for idx, ref in enumerate(legal_ref_mentions):
            lid = _det_id("lrf", case_id, ref.passage_id, ref.canonical_section_key or ref.raw_ref.lower(), str(idx))
            rec = {
                "legal_ref_id": lid,
                "case_id": case_id,
                "doc_id": ref.doc_id,
                "passage_id": ref.passage_id,
                "raw_ref": ref.raw_ref,
                "canonical_section_key": ref.canonical_section_key,
                "act_name": ref.act_name,
                "section": ref.section,
                "quote": ref.quote,
                "quote_char_start": ref.quote_char_start,
                "quote_char_end": ref.quote_char_end,
                "citation_display": ref.citation_display,
            }
            legal_ref_rows.append(rec)
            legal_refs_by_passage.setdefault(ref.passage_id, []).append(rec)

        # 4. Link claims & run deterministic claim comparator (FR-37).
        claim_rows: list[dict[str, Any]] = []
        claim_inputs: list[GraphClaimInput] = []
        for idx, cl in enumerate(claim_mentions):
            cid = _det_id("clm", case_id, cl.passage_id, cl.claim_text.lower()[:80], str(idx))
            speaker_id = lookup_person_id(cl.speaker_name, person_lookup)
            party_side = (
                person_by_id[speaker_id].party_side
                if speaker_id and speaker_id in person_by_id
                else "unknown"
            )
            if party_side == "unknown":
                dt = doc_types.get(cl.doc_id, "")
                if dt == "defence_submission":
                    party_side = "defence"
                elif dt in ("fir", "charge_sheet", "s161_statement"):
                    party_side = "prosecution"
            about_event_id = _match_claim_to_event(cl, resolved_events, events_by_passage)

            claim_rows.append(
                {
                    "claim_id": cid,
                    "case_id": case_id,
                    "doc_id": cl.doc_id,
                    "passage_id": cl.passage_id,
                    "speaker_person_id": speaker_id,
                    "speaker_name": cl.speaker_name,
                    "about_event_id": about_event_id,
                    "claim_text": cl.claim_text,
                    "polarity": cl.polarity,
                    "basis": cl.basis,
                    "claim_status": "alleged",
                    "quote": cl.quote,
                    "quote_char_start": cl.quote_char_start,
                    "quote_char_end": cl.quote_char_end,
                    "citation_display": cl.citation_display,
                    "metadata": {
                        "page_number": cl.page_number,
                        "match_mode": cl.match_mode,
                        "about_event_label": cl.about_event_label,
                        "nfr08_flags": cl.nfr08_flags,
                    },
                }
            )
            claim_inputs.append(
                GraphClaimInput(
                    claim_id=cid,
                    doc_id=cl.doc_id,
                    passage_id=cl.passage_id,
                    speaker_person_id=speaker_id,
                    speaker_name=cl.speaker_name,
                    party_side=party_side,
                    about_event_id=about_event_id,
                    claim_text=cl.claim_text,
                    polarity=cl.polarity,
                    basis=cl.basis,
                )
            )

        comparisons, status_map = compare_claims(case_id, claim_inputs)
        for crow in claim_rows:
            crow["claim_status"] = status_map.get(crow["claim_id"], "alleged")

        # 5. Build typed graph edges (FR-35) with full verbatim quote provenance.
        edges: list[dict[str, Any]] = []
        edge_seen: set[tuple[str, str, str, str, str, str]] = set()

        def _add_edge(
            src_type: str,
            src_id: str,
            rel_type: str,
            dst_type: str,
            dst_id: str,
            *,
            doc_id: str,
            passage_id: str,
            quote: str,
            citation_display: str,
            metadata: dict[str, Any] | None = None,
        ) -> None:
            sig = (src_type, src_id, rel_type, dst_type, dst_id, passage_id)
            if sig in edge_seen:
                return
            edge_seen.add(sig)
            edges.append(
                {
                    "edge_id": _det_id("edg", case_id, *sig),
                    "case_id": case_id,
                    "src_type": src_type,
                    "src_id": src_id,
                    "rel_type": rel_type,
                    "dst_type": dst_type,
                    "dst_id": dst_id,
                    "doc_id": doc_id,
                    "passage_id": passage_id,
                    "quote": quote,
                    "citation_display": citation_display,
                    "metadata": metadata or {},
                }
            )

        # MAKES, DESCRIBES, ASSERTS, MENTIONS_EVIDENCE, CITES_LAW from claims
        for crow in claim_rows:
            cid = crow["claim_id"]
            if crow["speaker_person_id"]:
                _add_edge(
                    "person",
                    crow["speaker_person_id"],
                    "MAKES",
                    "claim",
                    cid,
                    doc_id=crow["doc_id"],
                    passage_id=crow["passage_id"],
                    quote=crow["quote"],
                    citation_display=crow["citation_display"],
                )
            if crow["about_event_id"]:
                _add_edge(
                    "claim",
                    cid,
                    "DESCRIBES",
                    "event",
                    crow["about_event_id"],
                    doc_id=crow["doc_id"],
                    passage_id=crow["passage_id"],
                    quote=crow["quote"],
                    citation_display=crow["citation_display"],
                )
            cl_low = crow["claim_text"].lower()
            # ASSERTS: claim -> mentioned person (other than speaker)
            for p in resolved_persons:
                if p.person_id == crow["speaker_person_id"]:
                    continue
                names = [p.canonical_name, *p.aliases]
                if any(nm and len(nm) >= 4 and nm.lower() in cl_low for nm in names):
                    _add_edge(
                        "claim",
                        cid,
                        "ASSERTS",
                        "person",
                        p.person_id,
                        doc_id=crow["doc_id"],
                        passage_id=crow["passage_id"],
                        quote=crow["quote"],
                        citation_display=crow["citation_display"],
                    )
            # ASSERTS & MENTIONS_EVIDENCE for evidence items in the same passage
            for evi in evidence_by_passage.get(crow["passage_id"], ()):
                _add_edge(
                    "claim",
                    cid,
                    "MENTIONS_EVIDENCE",
                    "evidence",
                    evi["evidence_id"],
                    doc_id=crow["doc_id"],
                    passage_id=crow["passage_id"],
                    quote=evi["quote"],
                    citation_display=evi["citation_display"],
                )
                if evi["name"].lower() in cl_low or (
                    evi["reference_identifier"] and evi["reference_identifier"].lower() in cl_low
                ):
                    _add_edge(
                        "claim",
                        cid,
                        "ASSERTS",
                        "evidence",
                        evi["evidence_id"],
                        doc_id=crow["doc_id"],
                        passage_id=crow["passage_id"],
                        quote=crow["quote"],
                        citation_display=crow["citation_display"],
                    )
            for lrf in legal_refs_by_passage.get(crow["passage_id"], ()):
                _add_edge(
                    "claim",
                    cid,
                    "CITES_LAW",
                    "legal_ref",
                    lrf["legal_ref_id"],
                    doc_id=crow["doc_id"],
                    passage_id=crow["passage_id"],
                    quote=lrf["quote"],
                    citation_display=lrf["citation_display"],
                )

        # ALLEGED_TO_HAVE_PERFORMED & event -> evidence edges
        for ev_m, ev_id in zip(event_mentions, event_idx_to_id):
            for actor in ev_m.actors:
                pid = lookup_person_id(actor, person_lookup)
                if pid:
                    _add_edge(
                        "person",
                        pid,
                        "ALLEGED_TO_HAVE_PERFORMED",
                        "event",
                        ev_id,
                        doc_id=ev_m.doc_id,
                        passage_id=ev_m.passage_id,
                        quote=ev_m.quote,
                        citation_display=ev_m.citation_display,
                    )
            for evi in evidence_by_passage.get(ev_m.passage_id, ()):
                _add_edge(
                    "event",
                    ev_id,
                    "MENTIONS_EVIDENCE",
                    "evidence",
                    evi["evidence_id"],
                    doc_id=ev_m.doc_id,
                    passage_id=ev_m.passage_id,
                    quote=evi["quote"],
                    citation_display=evi["citation_display"],
                )

        # Ensure every legal_ref has a document-level CITES_LAW edge even if passage has no claim.
        claim_cited_lrf = {e["dst_id"] for e in edges if e["rel_type"] == "CITES_LAW"}
        for lrf in legal_ref_rows:
            if lrf["legal_ref_id"] not in claim_cited_lrf:
                _add_edge(
                    "document",
                    lrf["doc_id"],
                    "CITES_LAW",
                    "legal_ref",
                    lrf["legal_ref_id"],
                    doc_id=lrf["doc_id"],
                    passage_id=lrf["passage_id"],
                    quote=lrf["quote"],
                    citation_display=lrf["citation_display"],
                )

        # 6. Persist atomically under forced RLS; NEVER touch advocate_corrections (FR-41).
        with db_session(case_id=case_id, user_id=scoped_uid) as conn:
            with conn.cursor() as cur:
                for tbl in (
                    "case_claim_comparisons",
                    "case_graph_edges",
                    "case_claims",
                    "case_evidence_items",
                    "case_legal_refs",
                    "case_events",
                    "case_persons",
                ):
                    cur.execute(f"DELETE FROM {tbl} WHERE case_id = %s", (case_id,))

                for p in resolved_persons:
                    cur.execute(
                        """
                        INSERT INTO case_persons (
                            person_id, case_id, canonical_name, aliases, role,
                            party_side, designation, source_mentions
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            p.person_id,
                            case_id,
                            p.canonical_name,
                            p.aliases,
                            p.role,
                            p.party_side,
                            p.designation,
                            Jsonb(p.source_mentions),
                        ),
                    )

                for ev in resolved_events:
                    cur.execute(
                        """
                        INSERT INTO case_events (
                            event_id, case_id, label, event_type, date_raw,
                            date_normalized, date_precision, time_raw,
                            time_uncertain, location, source_mentions
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            ev.event_id,
                            case_id,
                            ev.label,
                            ev.event_type,
                            ev.date_raw,
                            ev.date_normalized,
                            ev.date_precision,
                            ev.time_raw,
                            ev.time_uncertain,
                            ev.location,
                            Jsonb(ev.source_mentions),
                        ),
                    )

                for crow in claim_rows:
                    cur.execute(
                        """
                        INSERT INTO case_claims (
                            claim_id, case_id, doc_id, passage_id, speaker_person_id,
                            speaker_name, about_event_id, claim_text, polarity, basis,
                            claim_status, quote, quote_char_start, quote_char_end,
                            citation_display, metadata
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            crow["claim_id"],
                            case_id,
                            crow["doc_id"],
                            crow["passage_id"],
                            crow["speaker_person_id"],
                            crow["speaker_name"],
                            crow["about_event_id"],
                            crow["claim_text"],
                            crow["polarity"],
                            crow["basis"],
                            crow["claim_status"],
                            crow["quote"],
                            crow["quote_char_start"],
                            crow["quote_char_end"],
                            crow["citation_display"],
                            Jsonb(crow["metadata"]),
                        ),
                    )

                for evi in evidence_rows:
                    cur.execute(
                        """
                        INSERT INTO case_evidence_items (
                            evidence_id, case_id, doc_id, passage_id, name,
                            evidence_type, is_referenced_only, reference_identifier,
                            description, quote, quote_char_start, quote_char_end,
                            citation_display, metadata
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            evi["evidence_id"],
                            case_id,
                            evi["doc_id"],
                            evi["passage_id"],
                            evi["name"],
                            evi["evidence_type"],
                            evi["is_referenced_only"],
                            evi["reference_identifier"],
                            evi["description"],
                            evi["quote"],
                            evi["quote_char_start"],
                            evi["quote_char_end"],
                            evi["citation_display"],
                            Jsonb(evi["metadata"]),
                        ),
                    )

                for lrf in legal_ref_rows:
                    cur.execute(
                        """
                        INSERT INTO case_legal_refs (
                            legal_ref_id, case_id, doc_id, passage_id, raw_ref,
                            canonical_section_key, act_name, section, quote,
                            quote_char_start, quote_char_end, citation_display
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            lrf["legal_ref_id"],
                            case_id,
                            lrf["doc_id"],
                            lrf["passage_id"],
                            lrf["raw_ref"],
                            lrf["canonical_section_key"],
                            lrf["act_name"],
                            lrf["section"],
                            lrf["quote"],
                            lrf["quote_char_start"],
                            lrf["quote_char_end"],
                            lrf["citation_display"],
                        ),
                    )

                for edg in edges:
                    cur.execute(
                        """
                        INSERT INTO case_graph_edges (
                            edge_id, case_id, src_type, src_id, rel_type,
                            dst_type, dst_id, doc_id, passage_id, quote,
                            citation_display, metadata
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            edg["edge_id"],
                            case_id,
                            edg["src_type"],
                            edg["src_id"],
                            edg["rel_type"],
                            edg["dst_type"],
                            edg["dst_id"],
                            edg["doc_id"],
                            edg["passage_id"],
                            edg["quote"],
                            edg["citation_display"],
                            Jsonb(edg["metadata"]),
                        ),
                    )

                for cmp in comparisons:
                    cur.execute(
                        """
                        INSERT INTO case_claim_comparisons (
                            comparison_id, case_id, claim_a_id, claim_b_id,
                            event_id, relation, reason
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            cmp.comparison_id,
                            case_id,
                            cmp.claim_a_id,
                            cmp.claim_b_id,
                            cmp.event_id,
                            cmp.relation,
                            cmp.reason,
                        ),
                    )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        summary = CaseGraphSummary(
            case_id=case_id,
            persons=len(resolved_persons),
            events=len(resolved_events),
            claims=len(claim_rows),
            evidence_items=len(evidence_rows),
            legal_refs=len(legal_ref_rows),
            edges=len(edges),
            edges_by_type=dict(Counter(e["rel_type"] for e in edges)),
            comparisons=len(comparisons),
            comparisons_by_relation=dict(Counter(c.relation for c in comparisons)),
            claims_by_status=dict(Counter(c["claim_status"] for c in claim_rows)),
            elapsed_ms=elapsed_ms,
        )
        _log_event("case_graph_built", **summary.model_dump())
        return summary


def get_case_graph(case_id: str, *, user_id: str | None = None) -> dict[str, Any]:
    """Return full RLS-isolated Case Knowledge Graph for `case_id`."""
    with db_session(case_id=case_id, user_id=user_id) as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM case_persons WHERE case_id = %s ORDER BY canonical_name ASC", (case_id,))
            persons = list(cur.fetchall())
            cur.execute("SELECT * FROM case_events WHERE case_id = %s ORDER BY date_normalized NULLS LAST, label ASC", (case_id,))
            events = list(cur.fetchall())
            cur.execute("SELECT * FROM case_claims WHERE case_id = %s ORDER BY doc_id ASC, passage_id ASC, claim_id ASC", (case_id,))
            claims = list(cur.fetchall())
            cur.execute("SELECT * FROM case_evidence_items WHERE case_id = %s ORDER BY doc_id ASC, name ASC", (case_id,))
            evidence_items = list(cur.fetchall())
            cur.execute("SELECT * FROM case_legal_refs WHERE case_id = %s ORDER BY canonical_section_key NULLS LAST, raw_ref ASC", (case_id,))
            legal_refs = list(cur.fetchall())
            cur.execute("SELECT * FROM case_graph_edges WHERE case_id = %s ORDER BY rel_type ASC, edge_id ASC", (case_id,))
            edges = list(cur.fetchall())
            cur.execute("SELECT * FROM case_claim_comparisons WHERE case_id = %s ORDER BY relation ASC, comparison_id ASC", (case_id,))
            comparisons = list(cur.fetchall())
    return {
        "case_id": case_id,
        "persons": persons,
        "events": events,
        "claims": claims,
        "evidence_items": evidence_items,
        "legal_refs": legal_refs,
        "edges": edges,
        "comparisons": comparisons,
    }
