"""Deterministic Gap Detector: missing referenced documents & legal-element gaps (FR-39, NFR-08, NFR-17).

Pure Python + SQL under forced RLS (zero LLM calls). Always excludes `local_only`
case documents and passages so privileged counsel memos never leak into gaps.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from backend.db.connection import db_session
from backend.rag.chunking.normalize import normalize_statute_refs
from backend.rag.grounding.citation_verifier import detect_verdict_or_probability_language

logger = logging.getLogger("justitia.cases.gap_detector")


def _det_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _log_event(event: str, **fields: Any) -> None:
    logger.info(json.dumps({"event": event, **fields}, sort_keys=True, default=str))


def _assert_neutral(text: str) -> str:
    flags = detect_verdict_or_probability_language(text)
    if flags:
        return "Point identified for counsel review against the evidentiary record."
    return text


# High-signal regexes for referenced-but-unuploaded forensic/evidentiary documents.
_MISSING_DOC_PATTERNS: tuple[tuple[str, re.Pattern[str], tuple[str, ...]], ...] = (
    (
        "CID Ballistic & Firearms Report",
        re.compile(
            r"(?:CID(?:\s+Forensic)?\s+Ballistic(?:\s*(?:&|and)\s*Firearms)?\s+Report"
            r"|CID/Ballistics/[A-Za-z0-9\-/]+)",
            re.IGNORECASE,
        ),
        ("ballistic", "firearms"),
    ),
    (
        "Video-Recorded Interrogation",
        re.compile(
            r"(?:video[- ]recorded\s+interrogation|outpost\s+interrogation\s+video|withheld\s+video\s+evidence)",
            re.IGNORECASE,
        ),
        ("interrogation", "video"),
    ),
    (
        "Forensic Science Laboratory (FSL) Report",
        re.compile(r"\b(?:FSL|Forensic\s+Science\s+Laboratory)\s+Report\b", re.IGNORECASE),
        ("fsl", "forensic"),
    ),
    (
        "Chemical Examiner's Report",
        re.compile(r"\bChemical\s+Examiner(?:'s)?\s+Report\b", re.IGNORECASE),
        ("chemical",),
    ),
)

# Element catalog for key Bangladesh Penal Code sections charged in criminal trials.
_ELEMENT_CATALOG: dict[str, tuple[tuple[str, str, tuple[str, ...]], ...]] = {
    "penal_code:302": (
        (
            "homicidal_death_cause",
            "Medical/forensic cause of death linked to unlawful act",
            ("death", "post-mortem", "autopsy", "firearm", "wound", "hemorrhage", "shot", "shooting", "killed"),
        ),
        (
            "intention_or_knowledge",
            "Evidence bearing on intention or knowledge under Penal Code s.300/s.302",
            ("intend", "intention", "confirm death", "additional round", "threat", "premeditat", "targeted", "aimed"),
        ),
    ),
    "penal_code:120B": (
        (
            "prior_agreement_conspiracy",
            "Evidence of prior agreement or meeting of minds for criminal conspiracy (s.120B)",
            ("conspirac", "agreement", "meeting of minds", "plan", "planned", "cdr", "call", "prior", "coordina", "order"),
        ),
    ),
    "penal_code:34": (
        (
            "common_intention_participation",
            "Evidence of shared common intention and active participation at occurrence (s.34)",
            ("common intention", "jointly", "participat", "opened fire", "fired", "blocked", "surrounded", "facilitat", "planted"),
        ),
    ),
    "penal_code:201": (
        (
            "concealment_or_disappearance_of_evidence",
            "Evidence of causing disappearance of evidence or false information (s.201)",
            ("planted", "fabricat", "blank gd", "conceal", "disappear", "false", "tamper", "yaba", "narcotic", "removed"),
        ),
    ),
    "penal_code:109": (
        (
            "abetment_instigation",
            "Evidence of instigation, intentional aiding, or engagement in abetment (s.109)",
            ("instigat", "abet", "ordered", "directed", "aided", "instructed", "threat"),
        ),
    ),
    "penal_code:114": (
        (
            "abettor_present_at_offence",
            "Evidence that an alleged abettor was present when the offence was committed (s.114)",
            ("present", "arrived", "at the scene", "checkpoint", "outpost", "ordered"),
        ),
    ),
}

_PASSIVE_PERIPHERAL_RE = re.compile(
    r"\b(?:saluted|post[- ]shooting|arrived\s+after|duty\s+presence|duty\s+officer|"
    r"initially\s+saluted|peripheral|junior|plain\s+clothes\s+after)\b",
    re.IGNORECASE,
)

_ACTIVE_LINK_RE = re.compile(
    r"\b(?:fired|shot|stomped|planted|conspir|ordered|instigat|planned|threatening|"
    r"threatened|killed|assaulted|participated|surveillance|cdr|microbus)\b",
    re.IGNORECASE,
)


class GapDetectionResult(BaseModel):
    case_id: str
    missing_documents: int = 0
    legal_element_gaps: int = 0
    total_gaps: int = 0
    elapsed_ms: float = 0.0


def _normalize_charged_section(raw: str) -> str:
    txt = (raw or "").strip()
    if ":" in txt:
        act, sec = txt.split(":", 1)
        sec_norm = sec.strip()
        if sec_norm.lower().endswith("b"):
            sec_norm = sec_norm[:-1] + "B"
        return f"{act.strip().lower()}:{sec_norm}"
    keys = normalize_statute_refs([txt])
    if keys:
        return keys[0]
    return txt


def _snippet(text: str, start: int, end: int, pad: int = 50) -> str:
    s = max(0, start - pad)
    e = min(len(text), end + pad)
    return re.sub(r"\s+", " ", text[s:e]).strip()


def _is_doc_uploaded(filename_tokens: list[set[str]], doc_types: set[str], keywords: tuple[str, ...]) -> bool:
    for kw in keywords:
        kw_low = kw.lower()
        if any(kw_low in dt for dt in doc_types):
            return True
        if any(kw_low in tok for toks in filename_tokens for tok in toks):
            return True
    return False


class GapDetector:
    """Deterministically detects unuploaded referenced documents and legal-element gaps (FR-39)."""

    def __init__(self, *, user_id: str | None = None) -> None:
        self._user_id = user_id

    def detect_gaps(self, case_id: str, *, user_id: str | None = None) -> GapDetectionResult:
        t0 = time.perf_counter()
        scoped_uid = user_id if user_id is not None else self._user_id

        with db_session(case_id=case_id, user_id=scoped_uid) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute("SELECT * FROM cases WHERE case_id = %s", (case_id,))
                case_row = cur.fetchone()
                if case_row is None:
                    return GapDetectionResult(case_id=case_id)

                cur.execute(
                    "SELECT doc_id, filename, doc_type FROM case_documents WHERE case_id = %s AND local_only = FALSE",
                    (case_id,),
                )
                docs = list(cur.fetchall())

                cur.execute(
                    """
                    SELECT p.passage_id, p.doc_id, p.text, p.citation_display
                    FROM passages p
                    JOIN case_documents d
                      ON d.doc_id = p.doc_id AND d.case_id = p.case_id
                    WHERE p.case_id = %s
                      AND p.library_scope = 'case'
                      AND p.is_local_only = FALSE
                      AND d.local_only = FALSE
                    ORDER BY p.doc_id ASC, p.passage_id ASC
                    """,
                    (case_id,),
                )
                passages = list(cur.fetchall())

                cur.execute("SELECT * FROM case_persons WHERE case_id = %s", (case_id,))
                persons = list(cur.fetchall())

                cur.execute("SELECT * FROM case_claims WHERE case_id = %s", (case_id,))
                claims = list(cur.fetchall())

                cur.execute("SELECT * FROM case_evidence_items WHERE case_id = %s", (case_id,))
                evidence_items = list(cur.fetchall())

                cur.execute("SELECT * FROM case_events WHERE case_id = %s", (case_id,))
                events = list(cur.fetchall())

        filename_tokens = [
            {t for t in re.split(r"[^a-z0-9]+", (d["filename"] or "").lower()) if len(t) >= 3}
            for d in docs
        ]
        doc_types = {(d["doc_type"] or "").lower() for d in docs}

        gaps: list[dict[str, Any]] = []
        seen_missing_keys: set[str] = set()

        def _add_missing(
            key: str,
            title: str,
            description: str,
            citation: dict[str, Any],
            severity: str = "high",
        ) -> None:
            if key in seen_missing_keys:
                # Append citation if distinct passage
                for g in gaps:
                    if g.get("_dedupe_key") == key:
                        existing_pids = {c["passage_id"] for c in g["source_citations"]}
                        if citation["passage_id"] not in existing_pids and len(g["source_citations"]) < 4:
                            g["source_citations"].append(citation)
                        return
                return
            seen_missing_keys.add(key)
            gaps.append(
                {
                    "_dedupe_key": key,
                    "gap_id": _det_id("gap", case_id, "missing_document", key),
                    "gap_type": "missing_document",
                    "title": _assert_neutral(title),
                    "description": _assert_neutral(description),
                    "charged_section": None,
                    "target_person_id": None,
                    "source_citations": [citation],
                    "severity": severity,
                }
            )

        # 1a. Missing docs from graph evidence_items marked is_referenced_only=True
        for evi in evidence_items:
            if not evi.get("is_referenced_only"):
                continue
            name = (evi.get("name") or "").strip()
            ref_id = (evi.get("reference_identifier") or "").strip()
            kws = tuple(
                t
                for t in re.split(r"[^a-z0-9]+", name.lower())
                if len(t) >= 5 and t not in {"report", "record", "document", "statement", "exhibit"}
            )
            if kws and _is_doc_uploaded(filename_tokens, doc_types, kws):
                continue
            norm_key = (ref_id or name).lower()
            if "ballistic" in norm_key or "cid/ballistics" in norm_key:
                norm_key = "cid_ballistic_report"
            elif "video" in norm_key and "interrogation" in norm_key:
                norm_key = "video_interrogation"
            label = f"{name} ({ref_id})" if ref_id and ref_id.lower() not in name.lower() else name
            _add_missing(
                norm_key,
                f"Referenced document not uploaded: {label}",
                f"This document is referenced in the case record ({label}) but no matching file is uploaded in the workspace for review.",
                {
                    "doc_id": evi["doc_id"],
                    "passage_id": evi["passage_id"],
                    "quote": evi["quote"],
                    "citation_display": evi["citation_display"],
                },
                severity="high",
            )

        # 1b. Deterministic regex scan on non-local passages for key unuploaded docs
        for p in passages:
            text = p["text"] or ""
            for label, pat, match_kws in _MISSING_DOC_PATTERNS:
                if _is_doc_uploaded(filename_tokens, doc_types, match_kws):
                    continue
                m = pat.search(text)
                if m:
                    norm_key = (
                        "cid_ballistic_report"
                        if "ballistic" in label.lower()
                        else "video_interrogation"
                        if "interrogation" in label.lower()
                        else label.lower().replace(" ", "_")
                    )
                    _add_missing(
                        norm_key,
                        f"Referenced document not uploaded: {label}",
                        f"Non-local case material references '{label}', but no matching uploaded file was found in this case workspace.",
                        {
                            "doc_id": p["doc_id"],
                            "passage_id": p["passage_id"],
                            "quote": _snippet(text, m.start(), m.end()),
                            "citation_display": p["citation_display"],
                        },
                        severity="high",
                    )

        # 2. Legal-element gaps against charged sections (case-wide + per-accused)
        charged = [
            _normalize_charged_section(s)
            for s in (case_row.get("charged_sections") or ())
            if s and str(s).strip()
        ]
        # Build unified non-local corpus text from claims, events, evidence, and passages.
        support_corpus = " \n ".join(
            [
                *(c.get("claim_text") or "" for c in claims),
                *(e.get("label") or "" for e in events),
                *(ev.get("name") or "" for ev in evidence_items),
                *(p.get("text") or "" for p in passages),
            ]
        ).lower()

        for sec in charged:
            elements = _ELEMENT_CATALOG.get(sec)
            if not elements:
                continue
            for elem_key, elem_desc, keywords in elements:
                if any(kw.lower() in support_corpus for kw in keywords):
                    continue
                gaps.append(
                    {
                        "gap_id": _det_id("gap", case_id, "element", sec, elem_key),
                        "gap_type": "legal_element_gap",
                        "title": _assert_neutral(f"Limited supporting material for {sec}: {elem_key.replace('_', ' ')}"),
                        "description": _assert_neutral(
                            f"No clear supporting mention was identified in the current uploaded record for element '{elem_desc}' under {sec}. Counsel may wish to verify whether additional records exist."
                        ),
                        "charged_section": sec,
                        "target_person_id": None,
                        "source_citations": [],
                        "severity": "medium",
                    }
                )

        # Per-accused thin/passive evidence check for joint-liability / conspiracy / murder charges
        joint_sections = [s for s in charged if s in ("penal_code:120B", "penal_code:34", "penal_code:302")]
        if joint_sections:
            accused_list = [p for p in persons if (p.get("role") or "").lower() == "accused"]
            target_sec = "penal_code:120B" if "penal_code:120B" in joint_sections else joint_sections[0]
            for acc in accused_list:
                names = [acc["canonical_name"], *(acc.get("aliases") or ())]
                tokens = [
                    nm.lower()
                    for nm in names
                    if nm and len(nm.strip()) >= 4
                ]
                if not tokens:
                    continue

                passive_cites: list[dict[str, Any]] = []
                active_hits = 0

                # Check claims linked directly or mentioning the accused
                for cl in claims:
                    cl_text = (cl.get("claim_text") or "").lower()
                    if cl.get("speaker_person_id") != acc["person_id"] and not any(t in cl_text for t in tokens):
                        continue
                    if _PASSIVE_PERIPHERAL_RE.search(cl_text):
                        passive_cites.append(
                            {
                                "doc_id": cl["doc_id"],
                                "passage_id": cl["passage_id"],
                                "quote": cl["quote"],
                                "citation_display": cl["citation_display"],
                            }
                        )
                    elif _ACTIVE_LINK_RE.search(cl_text):
                        active_hits += 1

                # Also check non-local passages mentioning this accused when no claim matched yet
                if not passive_cites and active_hits == 0:
                    for p in passages:
                        ptxt = p["text"] or ""
                        plow = ptxt.lower()
                        for t in tokens:
                            idx = plow.find(t)
                            if idx == -1:
                                continue
                            win = _snippet(ptxt, idx, idx + len(t), pad=120)
                            if _PASSIVE_PERIPHERAL_RE.search(win):
                                passive_cites.append(
                                    {
                                        "doc_id": p["doc_id"],
                                        "passage_id": p["passage_id"],
                                        "quote": win,
                                        "citation_display": p["citation_display"],
                                    }
                                )
                            elif _ACTIVE_LINK_RE.search(win):
                                active_hits += 1
                            break

                if passive_cites and active_hits == 0:
                    gaps.append(
                        {
                            "gap_id": _det_id("gap", case_id, "person_element", acc["person_id"], target_sec),
                            "gap_type": "legal_element_gap",
                            "title": _assert_neutral(
                                f"Thin evidentiary link under {', '.join(joint_sections)} for {acc['canonical_name']}"
                            ),
                            "description": _assert_neutral(
                                f"Current non-local passages referencing {acc['canonical_name']} highlight duty presence, initial salute, or post-shooting arrival without clear active-participation or prior-agreement evidence for {', '.join(joint_sections)}. Listed for counsel review."
                            ),
                            "charged_section": target_sec,
                            "target_person_id": acc["person_id"],
                            "source_citations": passive_cites[:3],
                            "severity": "medium",
                        }
                    )

        # 3. Persist atomically under forced RLS.
        with db_session(case_id=case_id, user_id=scoped_uid) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM case_gaps WHERE case_id = %s", (case_id,))
                for g in gaps:
                    cur.execute(
                        """
                        INSERT INTO case_gaps (
                            gap_id, case_id, gap_type, title, description,
                            charged_section, target_person_id, source_citations, severity
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            g["gap_id"],
                            case_id,
                            g["gap_type"],
                            g["title"],
                            g["description"],
                            g["charged_section"],
                            g["target_person_id"],
                            Jsonb(g["source_citations"]),
                            g["severity"],
                        ),
                    )

        missing_count = sum(1 for g in gaps if g["gap_type"] == "missing_document")
        elem_count = sum(1 for g in gaps if g["gap_type"] == "legal_element_gap")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        res = GapDetectionResult(
            case_id=case_id,
            missing_documents=missing_count,
            legal_element_gaps=elem_count,
            total_gaps=len(gaps),
            elapsed_ms=elapsed_ms,
        )
        _log_event("case_gaps_detected", **res.model_dump())
        return res
