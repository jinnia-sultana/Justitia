"""End-to-end Phase 4 smoke runner against `demo_m32_major_sinha` (Use Case 1.3).

Executes the full Milestone 4.2–4.5 pipeline:
  1. Checkpointed Research State Machine (`ResearchStateMachine`)
  2. Dual-Side Argument Synthesis + Hard Citation Verification (`ArgumentSynthesizer`)
  3. Single-Pass Critical Review (`ArgumentCriticalReviewer`)
  4. Exclude `04_Confessional_Statements_s164_CrPC.pdf` -> < 1s highlight (`ArgumentMapService`)
  5. Incremental Re-Check of affected arguments only (`incremental_recheck`)
  6. Versioned Diff `v1 -> v2` (`compare_versions`)

Emits a strictly metadata-only JSON report (IDs, counts, labels, timings; zero case text, NFR-05).

Usage:
    # Live LLM + GPU BGE-M3 against an already ingested demo_m32_major_sinha case:
    python -m backend.research.run_demo_research --case-id demo_m32_major_sinha

    # Self-contained smoke test against local Postgres (seeds demo_m32_major_sinha if needed):
    python -m backend.research.run_demo_research --smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from typing import Any

import numpy as np
from pgvector import HalfVector
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from backend.db.connection import admin_connection, close_pool, db_session
from backend.db.migrate import run_migrations
from backend.rag.grounding.rag_qa import LLMConfig, LLMResponse
from backend.rag.retrieval.hybrid import HybridRetriever
from backend.research import (
    ArgumentCriticalReviewer,
    ArgumentMapService,
    ArgumentSynthesizer,
    DisabledEscalationDecider,
    ResearchStateMachine,
    ResearchTaskRepository,
)

DEFAULT_CASE_ID = "demo_m32_major_sinha"
DEFAULT_S164_FILENAME = "04_Confessional_Statements_s164_CrPC.pdf"
DEFAULT_QUERY = (
    "Analyse prosecution elements under Penal Code ss. 302, 120B, 34 and defence challenges "
    "to the retracted CrPC s. 164 confessions and missing CID ballistic report."
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _DeterministicEmbedder:
    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        digest = hashlib.sha256((text or "").encode("utf-8")).digest()
        arr = np.array(
            [float(digest[i % len(digest)]) - 127.5 for i in range(self.dim)],
            dtype=np.float32,
        )
        norm = float(np.linalg.norm(arr)) or 1.0
        return (arr / norm).astype(np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class _SmokeLLM:
    """Deterministic scripted LLM exercising every real Phase 4 verification gate."""

    def __init__(self, *, s164_doc_id: str, pmr_doc_id: str, eyewit_doc_id: str) -> None:
        self.s164_doc_id = s164_doc_id
        self.pmr_doc_id = pmr_doc_id
        self.eyewit_doc_id = eyewit_doc_id

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        del system_prompt
        if "<case_context" in user_prompt:
            payload: dict[str, Any] = {
                "sub_queries": [
                    {
                        "query": "section 302 34 Penal Code murder common intention",
                        "language": "en",
                        "focus": "statutory",
                        "target_sections": ["penal_code:302", "penal_code:34"],
                        "rationale": "Statute and governing BD precedent for s.302/s.34",
                    },
                    {
                        "query": "section 164 CrPC retracted confession corroboration",
                        "language": "en",
                        "focus": "procedural",
                        "target_sections": ["crpc:164"],
                        "rationale": "Defence scrutiny of retracted s.164 confessions",
                    },
                ],
                "initial_gaps": [],
            }
        elif "<evidence_summary" in user_prompt:
            payload = {
                "sufficient": True,
                "rationale": "Primary statute, precedents, and contrary acquittal authority gathered.",
                "covered_sections": ["penal_code:302", "penal_code:34", "crpc:164"],
                "unresolved_gaps": [],
                "next_focus_queries": [],
            }
        elif "<original_argument" in user_prompt:
            if "Eyewitness" in user_prompt or "mixed" in user_prompt.lower():
                payload = {
                    "title": "Prosecution mixed eyewitness and confession submission",
                    "summary": "Re-evaluated strictly against remaining eyewitness account without s.164 confessions.",
                    "charged_section": "penal_code:302",
                    "claims": [
                        {
                            "claim_text": "Eyewitness directly observed the shooting at Shamlapur checkpoint.",
                            "claim_type": "factual",
                            "support_label": "supports",
                            "citations": [
                                {
                                    "passage_id": "demo_p_eyewit",
                                    "quote": "Eyewitness observed Inspector Liaqat firing directly at Major Sinha",
                                }
                            ],
                        }
                    ],
                    "relies_on": [
                        {"target_type": "document", "target_id": self.eyewit_doc_id, "is_essential": True}
                    ],
                }
            else:
                payload = {
                    "title": "Prosecution confession-dependent submission",
                    "summary": "Available remaining non-excluded material does not support this argument.",
                    "charged_section": "crpc:164",
                    "claims": [],
                    "relies_on": [],
                }
        elif "<prosecution_drafts>" in user_prompt:
            payload = {
                "arguments": [
                    {
                        "temp_id": "def_1",
                        "title": "Defence challenge to retracted s.164 confessions",
                        "summary": "Defence contends retracted s.164 confessions require independent corroboration under BD precedent.",
                        "charged_section": "crpc:164",
                        "counters_temp_ids": ["pros_s164"],
                        "claims": [
                            {
                                "claim_text": "Uncorroborated retracted s.164 confessions cannot sustain conviction under s.302.",
                                "claim_type": "legal_holding",
                                "support_label": "supports",
                                "citations": [
                                    {
                                        "passage_id": "demo_p_contrary",
                                        "quote": "A retracted confession under section 164 CrPC without independent corroboration is unsafe",
                                    }
                                ],
                            }
                        ],
                        "relies_on": [
                            {"target_type": "document", "target_id": self.s164_doc_id, "is_essential": True}
                        ],
                    }
                ]
            }
        elif "<case_graph" in user_prompt:
            payload = {
                "arguments": [
                    {
                        "temp_id": "pros_s164",
                        "title": "Prosecution s.164 confessional chain",
                        "summary": "Prosecution relies on recorded s.164 confessions linking co-accused.",
                        "charged_section": "crpc:164",
                        "claims": [
                            {
                                "claim_text": "Recorded s.164 confession implicates co-accused in checkpoint shooting.",
                                "claim_type": "factual",
                                "support_label": "supports",
                                "citations": [
                                    {
                                        "passage_id": "demo_p_s164",
                                        "quote": "Confession recorded under section 164 CrPC implicating co-accused",
                                    }
                                ],
                            }
                        ],
                        "relies_on": [
                            {"target_type": "document", "target_id": self.s164_doc_id, "is_essential": True},
                            {"target_type": "claim", "target_id": "demo_cl_s164", "is_essential": True},
                        ],
                    },
                    {
                        "temp_id": "pros_mixed",
                        "title": "Prosecution mixed eyewitness and confession submission",
                        "summary": "Prosecution submits eyewitness testimony and confession jointly establish intentional firing.",
                        "charged_section": "penal_code:302",
                        "claims": [
                            {
                                "claim_text": "Eyewitness account and s.164 statement align on intentional firing.",
                                "claim_type": "factual",
                                "support_label": "supports",
                                "citations": [
                                    {
                                        "passage_id": "demo_p_eyewit",
                                        "quote": "Eyewitness observed Inspector Liaqat firing directly at Major Sinha",
                                    },
                                    {
                                        "passage_id": "demo_p_s164",
                                        "quote": "Confession recorded under section 164 CrPC implicating co-accused",
                                    },
                                ],
                            }
                        ],
                        "relies_on": [
                            {"target_type": "document", "target_id": self.s164_doc_id, "is_essential": False},
                            {"target_type": "document", "target_id": self.eyewit_doc_id, "is_essential": True},
                        ],
                    },
                    {
                        "temp_id": "pros_pmr",
                        "title": "Prosecution independent post-mortem medical cause of death",
                        "summary": "Prosecution submits post-mortem findings independently establish homicidal firearm death under s.302.",
                        "charged_section": "penal_code:302",
                        "claims": [
                            {
                                "claim_text": "Penal Code s.302 governs homicidal death established by post-mortem firearm findings.",
                                "claim_type": "statutory_rule",
                                "support_label": "supports",
                                "citations": [
                                    {
                                        "passage_id": "demo_stat_pc302_2020",
                                        "quote": "Whoever commits murder shall be punished with death, or imprisonment for life",
                                    },
                                    {
                                        "passage_id": "demo_p_pmr",
                                        "quote": "Post-mortem report confirms fatal firearm entry wounds to chest",
                                    },
                                ],
                            }
                        ],
                        "relies_on": [
                            {"target_type": "document", "target_id": self.pmr_doc_id, "is_essential": True},
                            {"target_type": "claim", "target_id": "demo_cl_pmr", "is_essential": True},
                        ],
                    },
                ]
            }
        else:
            # Critical review pass
            payload = {
                "overall_support_label": "supports",
                "overall_confidence": 0.88,
                "review_notes": "Critical review verified record grounding and flagged any evidentiary caveats.",
                "unsupported_assumptions": [],
                "weak_citations": [],
                "unaddressed_contrary": [],
                "claim_assessments": [
                    {"claim_index": 0, "support_label": "supports", "confidence": 0.88}
                ],
            }
        return LLMResponse(
            content=json.dumps(payload),
            prompt_tokens=150,
            completion_tokens=90,
            total_tokens=240,
            stop_reason="stop",
            model="smoke/deterministic-llm",
        )


def _ensure_smoke_seed(case_id: str) -> dict[str, str]:
    """Ensure migrations and a self-contained Major Sinha dataset exist for `--smoke`."""
    run_migrations()
    embedder = _DeterministicEmbedder()
    with admin_connection(autocommit=False) as conn:
        register_vector(conn)
        with conn.transaction(), conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT id FROM users WHERE email = 'smoke.senior@justitia.local'")
            u_row = cur.fetchone()
            if u_row is None:
                cur.execute(
                    """
                    INSERT INTO users (email, name, role, password_hash, totp_secret_enc)
                    VALUES ('smoke.senior@justitia.local', 'Demo Senior Advocate', 'senior', '', '')
                    RETURNING id
                    """
                )
                owner_id = cur.fetchone()["id"]
            else:
                owner_id = u_row["id"]

            cur.execute("DELETE FROM cases WHERE case_id = %s", (case_id,))
            cur.execute(
                """
                INSERT INTO cases (
                    case_id, name, thana, district, court, case_numbers,
                    incident_date, fir_date, charge_sheet_date, charged_sections,
                    jurisdiction, owner_user_id
                ) VALUES (
                    %s, 'State v. Md. Liaqat Ali & Others (Major Sinha Smoke)',
                    'Teknaf Model Police Station', 'Coxs Bazar',
                    'District & Sessions Judge Court, Coxs Bazar',
                    ARRAY['PS Case No. 09/2020', 'S.T. 493/2021'],
                    '2020-07-31', '2020-08-06', '2020-12-13',
                    ARRAY['penal_code:302', 'penal_code:120B', 'penal_code:34'],
                    'BD', %s
                )
                """,
                (case_id, owner_id),
            )

            cur.execute(
                """
                INSERT INTO legal_provisions (
                    provision_id, act_key, act_title, canonical_act, canonical_section_key,
                    jurisdiction, authority_tier, unit, section, title
                ) VALUES
                    ('penal_code_1860:s302', 'penal_code_1860', 'Penal Code, 1860', 'penal_code', 'penal_code:302', 'BD', 'bd_statute', 'section', '302', 'Punishment for murder'),
                    ('crpc_1898:s164', 'crpc_1898', 'CrPC, 1898', 'crpc', 'crpc:164', 'BD', 'bd_statute', 'section', '164', 'Recording confessions')
                ON CONFLICT (provision_id) DO NOTHING
                """
            )
            cur.execute(
                """
                INSERT INTO provision_versions (version_id, provision_id, status, effective_from, effective_to)
                VALUES
                    ('demo_pc302_v2020', 'penal_code_1860:s302', 'in_force', '1860-10-06', '2022-12-31'),
                    ('demo_crpc164_v1898', 'crpc_1898:s164', 'in_force', '1898-07-01', NULL)
                ON CONFLICT (version_id) DO NOTHING
                """
            )
            cur.execute(
                """
                INSERT INTO legal_documents (
                    doc_id, source_type, library_scope, jurisdiction, authority_tier,
                    court, case_title, citation, citation_display, outcome_tags,
                    statute_refs_canonical, language, year, is_local_only
                ) VALUES
                    ('demo_jdg_support', 'judgment', 'shared_base', 'BD', 'bd_ad', 'Appellate Division', 'State v. Rahman', '70 DLR (AD) 12', 'State v. Rahman, 70 DLR (AD) 12', ARRAY['conviction upheld'], ARRAY['penal_code:302', 'penal_code:34'], 'en', 2018, FALSE),
                    ('demo_jdg_contrary', 'judgment', 'shared_base', 'BD', 'bd_hcd', 'High Court Division', 'Alam v. State', '68 DLR (HCD) 45', 'Alam v. State, 68 DLR (HCD) 45', ARRAY['acquitted'], ARRAY['penal_code:302', 'crpc:164'], 'en', 2016, FALSE)
                ON CONFLICT (doc_id) DO NOTHING
                """
            )

            s164_doc_id = f"{case_id}_doc_s164"
            pmr_doc_id = f"{case_id}_doc_pmr"
            eyewit_doc_id = f"{case_id}_doc_eyewit"
            local_doc_id = f"{case_id}_doc_local"

            for did, fname, dtype, loc in (
                (s164_doc_id, DEFAULT_S164_FILENAME, "s164_statement", False),
                (pmr_doc_id, "05_Post_Mortem_and_Inquest_Report.pdf", "post_mortem_report", False),
                (eyewit_doc_id, "03_Witness_Statements_s161_CrPC.pdf", "s161_statement", False),
                (local_doc_id, "08_Counsel_Strategy_Memo_LOCAL_ONLY.pdf", "memo", True),
            ):
                cur.execute(
                    """
                    INSERT INTO case_documents (
                        doc_id, case_id, filename, mime_type, file_size_bytes, sha256,
                        storage_key, doc_type, local_only, status, page_count, uploaded_by
                    ) VALUES (%s, %s, %s, 'application/pdf', 1024, %s, %s, %s, %s, 'done', 1, %s)
                    """,
                    (did, case_id, fname, _sha(fname), f"smoke/{did}", dtype, loc, owner_id),
                )

            passages_data = [
                ("demo_stat_pc302_2020", "penal_code_1860:s302", "statute", "shared_base", None, "BD", "bd_statute",
                 "Section 302 Penal Code: Whoever commits murder shall be punished with death, or imprisonment for life, and fine.",
                 "Penal Code, 1860, s. 302", "penal_code_1860:s302", "demo_pc302_v2020", ["penal_code:302"], [], False),
                ("demo_p_support", "demo_jdg_support", "judgment", "shared_base", None, "BD", "bd_ad",
                 "Under sections 302 and 34 Penal Code, common intention and murder conviction upheld where eyewitnesses establish concerted firearm assault.",
                 "State v. Rahman, 70 DLR (AD) 12", None, None, ["penal_code:302", "penal_code:34"], ["conviction upheld"], False),
                ("demo_p_contrary", "demo_jdg_contrary", "judgment", "shared_base", None, "BD", "bd_hcd",
                 "A retracted confession under section 164 CrPC without independent corroboration is unsafe for conviction; accused acquitted.",
                 "Alam v. State, 68 DLR (HCD) 45", None, None, ["penal_code:302", "crpc:164"], ["acquitted"], False),
                ("demo_p_s164", s164_doc_id, "case_doc", "case", case_id, "BD", "bd_statute",
                 "Confession recorded under section 164 CrPC implicating co-accused; later retracted under s.342.",
                 f"{DEFAULT_S164_FILENAME} p.1", None, None, ["crpc:164"], [], False),
                ("demo_p_pmr", pmr_doc_id, "case_doc", "case", case_id, "BD", "bd_statute",
                 "Post-mortem report confirms fatal firearm entry wounds to chest causing hemorrhagic shock.",
                 "05_Post_Mortem_and_Inquest_Report.pdf p.1", None, None, ["penal_code:302"], [], False),
                ("demo_p_eyewit", eyewit_doc_id, "case_doc", "case", case_id, "BD", "bd_statute",
                 "Eyewitness observed Inspector Liaqat firing directly at Major Sinha at Shamlapur checkpoint.",
                 "03_Witness_Statements_s161_CrPC.pdf p.1", None, None, ["penal_code:302", "penal_code:34"], [], False),
                ("demo_p_local", local_doc_id, "case_doc", "case", case_id, "BD", "bd_statute",
                 "Privileged counsel strategy memo JUSTITIA-LOCAL-ONLY-CANARY-9481.",
                 "08_Counsel_Strategy_Memo_LOCAL_ONLY.pdf p.1", None, None, [], [], True),
            ]
            for pid, did, stype, scope, cid, jur, tier, txt, disp, prov_id, ver_id, secs, tags, loc in passages_data:
                cur.execute(
                    """
                    INSERT INTO passages (
                        passage_id, doc_id, source_type, library_scope, case_id,
                        jurisdiction, authority_tier, language, text, embed_text,
                        source_record_id, source_field, char_start, char_end, text_sha256,
                        chunk_index, token_count_est, chunk_role, is_authoritative_court_text,
                        citation_display, citation_meta, provision_id, version_id,
                        canonical_section_keys, doc_statute_keys, outcome_tags, year,
                        is_local_only, embedding
                    ) VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, 'en', %s, %s,
                        %s, 'body', 0, %s, %s,
                        0, 35, 'judgment_body', TRUE,
                        %s, '{}'::jsonb, %s, %s,
                        %s, %s, %s, 2020,
                        %s, %s
                    )
                    ON CONFLICT (passage_id) DO UPDATE SET
                        case_id = EXCLUDED.case_id,
                        doc_id = EXCLUDED.doc_id,
                        text = EXCLUDED.text,
                        embedding = EXCLUDED.embedding
                    """,
                    (
                        pid, did, stype, scope, cid,
                        jur, tier, txt, txt,
                        pid, len(txt), _sha(txt),
                        disp, prov_id, ver_id,
                        secs, secs, tags, loc, HalfVector(embedder.encode_query(txt)),
                    ),
                )
            cur.execute(
                """
                INSERT INTO passage_statute_refs (passage_id, canonical_section_key, is_chunk_level)
                VALUES ('demo_p_support', 'penal_code:302', TRUE),
                       ('demo_p_support', 'penal_code:34', TRUE),
                       ('demo_p_contrary', 'penal_code:302', TRUE),
                       ('demo_p_contrary', 'crpc:164', TRUE)
                ON CONFLICT DO NOTHING
                """
            )
            cur.execute(
                """
                INSERT INTO case_claims (
                    claim_id, case_id, doc_id, passage_id, speaker_name, claim_text,
                    polarity, basis, claim_status, quote, quote_char_start, quote_char_end, citation_display
                ) VALUES
                    ('demo_cl_s164', %s, %s, 'demo_p_s164', 'Co-accused', 'Confession recorded under s.164 CrPC.', 'affirms', 'direct', 'disputed', 'Confession recorded under section 164 CrPC', 0, 42, '04_Confessional_Statements_s164_CrPC.pdf p.1'),
                    ('demo_cl_pmr', %s, %s, 'demo_p_pmr', 'Doctor', 'Fatal firearm wound caused death.', 'affirms', 'direct', 'admitted', 'Post-mortem report confirms fatal firearm entry wounds to chest', 0, 63, '05_Post_Mortem_and_Inquest_Report.pdf p.1')
                """,
                (case_id, s164_doc_id, case_id, pmr_doc_id),
            )
            cur.execute(
                """
                INSERT INTO case_procedural_flags (flag_id, case_id, flag_type, title, description, severity)
                VALUES ('demo_flg_s164', %s, 'retracted_s164_confession', 'Retracted s.164 Confession', 'Confession retracted under s.342 CrPC.', 'high')
                """,
                (case_id,),
            )
            cur.execute(
                """
                INSERT INTO case_gaps (gap_id, case_id, gap_type, title, description, severity)
                VALUES ('demo_gap_bal', %s, 'missing_document', 'CID Ballistic & Firearms Report', 'Referenced ballistic report is not uploaded.', 'high')
                """,
                (case_id,),
            )
    return {
        "owner_id": owner_id,
        "s164_doc_id": s164_doc_id,
        "pmr_doc_id": pmr_doc_id,
        "eyewit_doc_id": eyewit_doc_id,
    }


def _resolve_live_user_and_s164_doc(case_id: str, user_id: str | None) -> tuple[str, str]:
    with admin_connection(autocommit=True) as conn, conn.cursor(row_factory=dict_row) as cur:
        uid = user_id
        if not uid:
            cur.execute("SELECT owner_user_id FROM cases WHERE case_id = %s", (case_id,))
            crow = cur.fetchone()
            if crow is None:
                raise RuntimeError(f"Case not found in Postgres: {case_id}")
            uid = crow.get("owner_user_id")
            if not uid:
                cur.execute(
                    "SELECT user_id FROM case_members WHERE case_id = %s AND access IN ('owner', 'edit') LIMIT 1",
                    (case_id,),
                )
                mrow = cur.fetchone()
                uid = mrow["user_id"] if mrow else None
        if not uid:
            raise RuntimeError(f"No advocate user_id found for case {case_id}; pass --user-id.")

    with db_session(case_id=case_id, user_id=uid) as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT doc_id FROM case_documents
            WHERE case_id = %s AND local_only = FALSE
              AND (filename = %s OR doc_type = 's164_statement')
            ORDER BY (filename = %s) DESC
            LIMIT 1
            """,
            (case_id, DEFAULT_S164_FILENAME, DEFAULT_S164_FILENAME),
        )
        drow = cur.fetchone()
        if drow is None:
            raise RuntimeError(f"No s.164 confession document found in case {case_id}.")
        return uid, str(drow["doc_id"])


def run_demo_research(
    *,
    case_id: str = DEFAULT_CASE_ID,
    user_id: str | None = None,
    query: str = DEFAULT_QUERY,
    smoke: bool = False,
) -> dict[str, Any]:
    """Execute full Phase 4 workflow and return metadata-only summary report (NFR-05)."""
    t_total = time.perf_counter()
    if smoke:
        seeded = _ensure_smoke_seed(case_id)
        uid = seeded["owner_id"]
        s164_doc_id = seeded["s164_doc_id"]
        llm = _SmokeLLM(
            s164_doc_id=s164_doc_id,
            pmr_doc_id=seeded["pmr_doc_id"],
            eyewit_doc_id=seeded["eyewit_doc_id"],
        )
        cfg = LLMConfig(model="smoke/deterministic-llm", base_url="https://openrouter.ai/api/v1", api_key="smoke")
        retriever = HybridRetriever(embedder=_DeterministicEmbedder())
        backoff = 0.0
    else:
        uid, s164_doc_id = _resolve_live_user_and_s164_doc(case_id, user_id)
        llm = None
        cfg = LLMConfig.from_env()
        retriever = HybridRetriever()
        backoff = 0.5

    task_repo = ResearchTaskRepository()
    sm = ResearchStateMachine(
        retriever=retriever, llm_client=llm, config=cfg, task_repo=task_repo, backoff_base_seconds=backoff
    )
    synthesizer = ArgumentSynthesizer(
        llm_client=llm, config=cfg, task_repo=task_repo, backoff_base_seconds=backoff
    )
    reviewer = ArgumentCriticalReviewer(
        llm_client=llm,
        config=cfg,
        escalation_decider=DisabledEscalationDecider(),
        task_repo=task_repo,
        backoff_base_seconds=backoff,
    )
    map_service = ArgumentMapService(
        llm_client=llm,
        config=cfg,
        task_repo=task_repo,
        synthesizer=synthesizer,
        reviewer=reviewer,
        backoff_base_seconds=backoff,
    )

    # 1. Research state machine
    research_res = sm.run_research(case_id, user_id=uid, query=query)
    # 2. Dual-side argument synthesis (v1)
    synth_res = synthesizer.synthesize_for_case(
        case_id,
        user_id=uid,
        evidence=research_res.evidence,
        task_id=research_res.task.task_id,
        is_partial=research_res.is_partial,
    )
    # 3. Single-pass critical review (v1)
    review_res = reviewer.review_version(
        case_id,
        user_id=uid,
        version_id=synth_res.version.version_id,
        evidence=research_res.evidence,
        task_id=research_res.task.task_id,
    )
    # 4. Exclude s.164 confessions -> < 1s impact highlight
    exclude_res = map_service.exclude_premise(
        case_id,
        s164_doc_id,
        user_id=uid,
        premise_type="document",
        reason="Retracted under s.342 CrPC (Use Case 1.3 demo)",
    )
    # 5. Incremental re-check -> v2
    recheck_res = map_service.incremental_recheck(
        case_id,
        user_id=uid,
        from_version_id=synth_res.version.version_id,
        trigger_premise_type="document",
        trigger_premise_id=s164_doc_id,
        evidence=research_res.evidence,
        task_id=research_res.task.task_id,
    )
    # 6. Structured diff v1 -> v2
    diff_rec = map_service.compare_versions(
        case_id,
        synth_res.version.version_number,
        recheck_res.to_version.version_number,
        user_id=uid,
    )

    return {
        "case_id": case_id,
        "mode": "smoke" if smoke else "live",
        "research": {
            "task_id": research_res.task.task_id,
            "status": research_res.status,
            "stop_reason": research_res.stop_reason,
            "steps_used": research_res.steps_used,
            "primary_passages": len(research_res.evidence.primary_passages),
            "graph_passages": len(research_res.evidence.graph_passages),
            "contrary_passages": len(research_res.evidence.contrary_passages),
            "unresolved_gaps": len(research_res.unresolved_gaps),
        },
        "synthesis_v1": {
            "version_id": synth_res.version.version_id,
            "version_number": synth_res.version.version_number,
            "prosecution_count": len(synth_res.prosecution_arguments),
            "defence_count": len(synth_res.defence_arguments),
            "verified_citations": synth_res.verification_summary.get("verified_citations", 0),
        },
        "critical_review_v1": {
            "arguments_reviewed": review_res.arguments_reviewed,
            "downgraded_count": review_res.downgraded_count,
            "escalated_count": review_res.escalated_count,
        },
        "exclude_s164": {
            "premise_id": exclude_res.premise_id,
            "elapsed_ms": exclude_res.elapsed_ms,
            "under_1s_nfr09": exclude_res.elapsed_ms < 1000.0,
            "compromised_count": len(exclude_res.compromised_argument_ids),
            "weakened_count": len(exclude_res.weakened_argument_ids),
            "unaffected_count": len(exclude_res.unaffected_argument_ids),
        },
        "incremental_recheck_v2": {
            "version_id": recheck_res.to_version.version_id,
            "version_number": recheck_res.to_version.version_number,
            "rechecked_count": len(recheck_res.rechecked_argument_ids),
            "untouched_count": len(recheck_res.untouched_argument_ids),
        },
        "diff_v1_to_v2": {
            "diff_id": diff_rec.diff_id,
            "summary": diff_rec.diff_payload.get("summary", {}),
        },
        "total_elapsed_ms": round((time.perf_counter() - t_total) * 1000.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Phase 4 Major Sinha E2E smoke script.")
    parser.add_argument("--case-id", default=DEFAULT_CASE_ID, help="Target case_id.")
    parser.add_argument("--user-id", default=None, help="Advocate user_id (live mode).")
    parser.add_argument("--query", default=DEFAULT_QUERY, help="Research question.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Seed self-contained Major Sinha fixture and run deterministic smoke pipeline.",
    )
    args = parser.parse_args()
    try:
        report = run_demo_research(
            case_id=args.case_id,
            user_id=args.user_id,
            query=args.query,
            smoke=args.smoke,
        )
        print(json.dumps(report, indent=2))
    finally:
        close_pool()


if __name__ == "__main__":
    main()
