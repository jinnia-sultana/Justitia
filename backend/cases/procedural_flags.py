"""Deterministic Procedural Flag Detector (FR-40, NFR-08, NFR-17).

Identifies neutral procedural points for counsel review (FIR delay, CrPC §103
seizure-list witness defects, retracted §164 confessions, blank/missing GD
register entries, and prolonged investigation periods). Zero LLM calls; excludes
`local_only` documents and passages unconditionally.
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
from pydantic import BaseModel

from backend.db.connection import db_session
from backend.rag.grounding.citation_verifier import detect_verdict_or_probability_language

logger = logging.getLogger("justitia.cases.procedural_flags")


def _det_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _log_event(event: str, **fields: Any) -> None:
    logger.info(json.dumps({"event": event, **fields}, sort_keys=True, default=str))


def _assert_neutral(text: str) -> str:
    if detect_verdict_or_probability_language(text):
        return "Procedural point flagged for counsel review."
    return text


def _snippet(text: str, start: int, end: int, pad: int = 55) -> str:
    s = max(0, start - pad)
    e = min(len(text), end + pad)
    return re.sub(r"\s+", " ", text[s:e]).strip()


_CRPC_103_RE = re.compile(
    r"(?:Section\s+103|CrPC\s*§?\s*103|§\s*103\s*CrPC|without\s+independent\s+(?:local\s+)?witness|"
    r"lacking\s+CrPC\s*§?\s*103\s+independent|no\s+independent\s+respectable\s+local)",
    re.IGNORECASE,
)

_RETRACTED_S164_RE = re.compile(
    r"(?:retracted\s+under\s*§?\s*342|retraction\s+of\s+.*164|retracted\s+.*164|"
    r"164\s+.*retracted|custodial\s+coercion|evidence\s+act\s*§§?\s*24)",
    re.IGNORECASE,
)

_GD_ANOMALY_RE = re.compile(
    r"(?:ANOMALY:\s*Serial\s+GD|blank\s+GD|GD\s+Nos?\.\s*\d+[,\s\d\-–and]+contain\s+NO\s+entries|"
    r"GD\s+anomal(?:y|ies)|missing\s+GD\s+entr)",
    re.IGNORECASE,
)


class ProceduralFlagResult(BaseModel):
    case_id: str
    flags: int = 0
    flag_types: list[str] = []
    elapsed_ms: float = 0.0


class ProceduralFlagDetector:
    """Deterministically surfaces procedural issues for counsel review (FR-40)."""

    def __init__(
        self,
        *,
        fir_delay_threshold_days: int = 2,
        charge_sheet_delay_days: int = 120,
        user_id: str | None = None,
    ) -> None:
        self.fir_delay_threshold_days = int(fir_delay_threshold_days)
        self.charge_sheet_delay_days = int(charge_sheet_delay_days)
        self._user_id = user_id

    def detect_flags(self, case_id: str, *, user_id: str | None = None) -> ProceduralFlagResult:
        t0 = time.perf_counter()
        scoped_uid = user_id if user_id is not None else self._user_id

        with db_session(case_id=case_id, user_id=scoped_uid) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute("SELECT * FROM cases WHERE case_id = %s", (case_id,))
                case_row = cur.fetchone()
                if case_row is None:
                    return ProceduralFlagResult(case_id=case_id)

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

        flags: list[dict[str, Any]] = []

        # 1. Incident -> FIR delay (FR-40)
        inc_date = case_row.get("incident_date")
        fir_date = case_row.get("fir_date")
        if inc_date is not None and fir_date is not None:
            delay_days = (fir_date - inc_date).days
            if delay_days >= self.fir_delay_threshold_days:
                sev = "high" if delay_days >= 5 else "medium"
                flags.append(
                    {
                        "flag_id": _det_id("flg", case_id, "fir_delay", str(delay_days)),
                        "flag_type": "fir_delay",
                        "title": _assert_neutral(f"FIR registered {delay_days} days after incident date"),
                        "description": _assert_neutral(
                            f"Incident date is {inc_date.isoformat()} and FIR date is {fir_date.isoformat()} "
                            f"({delay_days}-day gap). Counsel may review whether the record contains an "
                            "explanation for the delay (e.g., complaint petition date or intervening proceedings)."
                        ),
                        "severity": sev,
                        "metric_data": {
                            "incident_date": inc_date.isoformat(),
                            "fir_date": fir_date.isoformat(),
                            "delay_days": delay_days,
                        },
                        "source_citations": [],
                    }
                )

        # 2. Investigation / Charge Sheet duration
        cs_date = case_row.get("charge_sheet_date")
        if fir_date is not None and cs_date is not None:
            cs_days = (cs_date - fir_date).days
            if cs_days > self.charge_sheet_delay_days:
                flags.append(
                    {
                        "flag_id": _det_id("flg", case_id, "charge_sheet_delay", str(cs_days)),
                        "flag_type": "charge_sheet_delay",
                        "title": _assert_neutral(f"Charge sheet filed {cs_days} days after FIR"),
                        "description": _assert_neutral(
                            f"FIR date is {fir_date.isoformat()} and charge sheet date is {cs_date.isoformat()} "
                            f"({cs_days} days). Noted for procedural timeline review."
                        ),
                        "severity": "low",
                        "metric_data": {
                            "fir_date": fir_date.isoformat(),
                            "charge_sheet_date": cs_date.isoformat(),
                            "delay_days": cs_days,
                        },
                        "source_citations": [],
                    }
                )

        # 3. Document/passage-based procedural scrutiny cues (non-local only)
        def _collect_pattern_flag(
            flag_type: str,
            pattern: re.Pattern[str],
            title: str,
            description: str,
            severity: str,
        ) -> None:
            cites: list[dict[str, Any]] = []
            seen_pids: set[str] = set()
            for p in passages:
                if p["passage_id"] in seen_pids:
                    continue
                txt = p["text"] or ""
                m = pattern.search(txt)
                if m:
                    seen_pids.add(p["passage_id"])
                    cites.append(
                        {
                            "doc_id": p["doc_id"],
                            "passage_id": p["passage_id"],
                            "quote": _snippet(txt, m.start(), m.end()),
                            "citation_display": p["citation_display"],
                        }
                    )
                    if len(cites) >= 4:
                        break
            if cites:
                flags.append(
                    {
                        "flag_id": _det_id("flg", case_id, flag_type),
                        "flag_type": flag_type,
                        "title": _assert_neutral(title),
                        "description": _assert_neutral(description),
                        "severity": severity,
                        "metric_data": {"matched_passages": len(cites)},
                        "source_citations": cites,
                    }
                )

        _collect_pattern_flag(
            "crpc_103_seizure_defect",
            _CRPC_103_RE,
            "Seizure-list witness procedure raised (CrPC s.103)",
            "Non-local case passages reference CrPC s.103 or absence of independent local witnesses on seizure lists. Noted for admissibility and weight review by counsel.",
            "medium",
        )
        _collect_pattern_flag(
            "retracted_s164_confession",
            _RETRACTED_S164_RE,
            "Retracted or challenged s.164 confession referenced (Evidence Act ss.24, 30)",
            "Non-local case passages refer to retracted s.164 confessional statements or coercion allegations. Counsel may review independent corroboration requirements under Evidence Act ss.24 and 30.",
            "high",
        )
        _collect_pattern_flag(
            "gd_register_anomaly",
            _GD_ANOMALY_RE,
            "General Diary (GD) register anomaly noted",
            "Non-local case passages flag blank, missing, or irregular General Diary entries. Noted for evidentiary and procedural review.",
            "high",
        )

        # Persist atomically under forced RLS
        with db_session(case_id=case_id, user_id=scoped_uid) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM case_procedural_flags WHERE case_id = %s", (case_id,))
                for f in flags:
                    cur.execute(
                        """
                        INSERT INTO case_procedural_flags (
                            flag_id, case_id, flag_type, title, description,
                            severity, metric_data, source_citations
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            f["flag_id"],
                            case_id,
                            f["flag_type"],
                            f["title"],
                            f["description"],
                            f["severity"],
                            Jsonb(f["metric_data"]),
                            Jsonb(f["source_citations"]),
                        ),
                    )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        res = ProceduralFlagResult(
            case_id=case_id,
            flags=len(flags),
            flag_types=[f["flag_type"] for f in flags],
            elapsed_ms=elapsed_ms,
        )
        _log_event("case_procedural_flags_detected", **res.model_dump())
        return res
