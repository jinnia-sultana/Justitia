"""Milestone 4.3 verification: Dual-Side Argument Synthesis & Hard Citation Verification."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import date
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import psycopg
import pytest
from pgvector import HalfVector
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from backend.db import connection
from backend.db.migrate import run_migrations
from backend.rag.grounding.rag_qa import LLMConfig, LLMResponse
from backend.rag.retrieval.hybrid import HybridRetriever
from backend.research import (
    ARGUMENT_DEFENCE_PROMPT_VERSION,
    ARGUMENT_PROSECUTION_PROMPT_VERSION,
    ArgumentDecisionRequest,
    ArgumentSynthesizer,
    CaseArgumentRepository,
    PremiseRefInput,
    ResearchStateMachine,
    ResearchTaskRepository,
    UserWrittenArgumentCreate,
    detect_argument_nfr08_violations,
    verify_argument_draft,
)

TEST_DB = f"justitia_m43_test_{os.getpid()}"
PRIVILEGED_CANARY = "CANARY_M43_PRIVILEGED_MEMO_7744"
CASE_FACT_CANARY = "CASE_M43_FACT_MARKER_3322"


def _with_db(url: str, name: str) -> str:
    return urlunsplit(urlsplit(url)._replace(path=f"/{name}"))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _FakeEmbedder:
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

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]).astype(np.float16)


class _ResearchLLM:
    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        del system_prompt
        if "<case_context" in user_prompt:
            payload = {
                "sub_queries": [
                    {
                        "query": "section 302 34 Penal Code murder common intention",
                        "language": "en",
                        "focus": "statutory",
                        "target_sections": ["penal_code:302", "penal_code:34"],
                        "rationale": "Statute and precedent for murder charge",
                    },
                    {
                        "query": "section 164 CrPC retracted confession corroboration",
                        "language": "en",
                        "focus": "procedural",
                        "target_sections": ["crpc:164"],
                        "rationale": "Defence scrutiny of retracted confession",
                    },
                ],
                "initial_gaps": [],
            }
        else:
            payload = {
                "sufficient": True,
                "rationale": "Balanced authority gathered for both sides.",
                "covered_sections": ["penal_code:302", "crpc:164"],
                "unresolved_gaps": [],
                "next_focus_queries": [],
            }
        return LLMResponse(
            content=json.dumps(payload),
            prompt_tokens=100,
            completion_tokens=60,
            total_tokens=160,
            stop_reason="stop",
            model="google/gemini-2.5-flash",
        )


class _ArgumentLLM:
    def __init__(self, *, pros_handler=None, def_handler=None) -> None:
        self.pros_handler = pros_handler
        self.def_handler = def_handler
        self.calls: list[dict[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt})
        if "<prosecution_drafts>" in user_prompt:
            payload = self.def_handler(user_prompt) if self.def_handler else _default_defence_payload()
        else:
            payload = self.pros_handler(user_prompt) if self.pros_handler else _default_pros_payload()
        return LLMResponse(
            content=json.dumps(payload),
            prompt_tokens=200,
            completion_tokens=150,
            total_tokens=350,
            stop_reason="stop",
            model="google/gemini-2.5-flash",
        )


def _default_pros_payload() -> dict[str, Any]:
    return {
        "arguments": [
            {
                "temp_id": "pros_1",
                "title": "Prosecution submits elements under Penal Code s.302 and s.34",
                "summary": "Prosecution submits that concerted firing at the checkpoint attracts s.302 read with s.34 Penal Code.",
                "charged_section": "penal_code:302",
                "claims": [
                    {
                        "claim_text": "Section 302 Penal Code prescribes punishment for murder applicable on the incident date.",
                        "claim_type": "statutory_rule",
                        "support_label": "supports",
                        "citations": [
                            {
                                "passage_id": "stat_pc302_2020",
                                "quote": "Whoever commits murder shall be punished with death, or imprisonment for life",
                                "support_label": "supports",
                                "citation_display": "MODEL FAKE STATUTE CITATION 9999",
                            }
                        ],
                    },
                    {
                        "claim_text": "Eyewitness evidence of concerted firearm assault establishes common intention under s.34.",
                        "claim_type": "legal_holding",
                        "support_label": "supports",
                        "citations": [
                            {
                                "passage_id": "p_jdg_support_302",
                                "quote": "common intention and murder conviction upheld where eyewitnesses establish concerted firearm assault",
                                "support_label": "supports",
                                "citation_display": "FABRICATED 999 DLR 888",
                            }
                        ],
                    },
                    {
                        "claim_text": "Recorded s.164 confession is relied upon by prosecution as supporting evidence.",
                        "claim_type": "factual",
                        "support_label": "partially_supports",
                        "citations": [
                            {
                                "passage_id": "p_case_s164",
                                "quote": "Confession under section 164 CrPC later retracted under section 342",
                                "support_label": "partially_supports",
                            }
                        ],
                    },
                ],
                "relies_on": [
                    {"target_type": "claim", "target_id": "cl_pros", "is_essential": True},
                    {"target_type": "evidence", "target_id": "ev_s164", "is_essential": True},
                ],
            }
        ]
    }


def _default_defence_payload() -> dict[str, Any]:
    return {
        "arguments": [
            {
                "temp_id": "def_1",
                "title": "Defence contends retracted s.164 confession requires corroboration",
                "summary": "Defence contends that the retracted confession and missing ballistic report raise substantial doubt for counsel scrutiny.",
                "charged_section": "penal_code:302",
                "counters_temp_ids": ["pros_1"],
                "claims": [
                    {
                        "claim_text": "An uncorroborated retracted s.164 confession is unsafe to sustain a conviction under s.302.",
                        "claim_type": "legal_holding",
                        "support_label": "supports",
                        "citations": [
                            {
                                "passage_id": "p_jdg_contrary_acq",
                                "quote": "A retracted confession under section 164 CrPC without independent corroboration is unsafe for conviction",
                                "support_label": "supports",
                            }
                        ],
                    }
                ],
                "relies_on": [
                    {"target_type": "claim", "target_id": "cl_def", "is_essential": True},
                ],
            }
        ]
    }


@pytest.fixture(scope="module")
def _database():
    admin_url = connection.get_admin_database_url()
    app_url = connection.get_database_url()
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(TEST_DB)))
    patch = pytest.MonkeyPatch()
    patch.setenv("DATABASE_ADMIN_URL", _with_db(admin_url, TEST_DB))
    patch.setenv("DATABASE_URL", _with_db(app_url, TEST_DB))
    connection.close_pool()
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(hashtext('justitia_m43_test'))")
        run_migrations()
    yield
    connection.close_pool()
    patch.undo()
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(TEST_DB)))


@pytest.fixture(autouse=True)
def _clean(_database):
    with connection.admin_connection() as conn, conn.transaction():
        conn.execute(
            """
            TRUNCATE users, cases, notifications, research_tasks, research_budget_settings,
                     legal_documents, passages, passage_statute_refs, passage_cited_cases,
                     legal_provisions, provision_versions, concordance_edges, provision_relations
            CASCADE
            """
        )
        conn.execute(
            """
            INSERT INTO research_budget_settings (setting_id, case_id, max_steps, max_tokens, max_cost_usd)
            VALUES ('default', NULL, 12, 120000, 1.500000)
            ON CONFLICT (setting_id) DO NOTHING
            """
        )


@pytest.fixture
def db():
    with connection.admin_connection(autocommit=True) as conn:
        register_vector(conn)
        conn.row_factory = dict_row
        yield conn


def _make_user(db, role: str, name: str) -> str:
    return db.execute(
        """
        INSERT INTO users (email, name, role, password_hash, totp_secret_enc)
        VALUES (%s, %s, %s, '', '')
        RETURNING id
        """,
        (f"{name.lower().replace(' ', '.')}.{role}@test.invalid", name, role),
    ).fetchone()["id"]


def _seed_major_sinha_fixture(db) -> dict[str, Any]:
    embedder = _FakeEmbedder()
    owner = _make_user(db, "senior", "Senior Owner")
    co_senior = _make_user(db, "senior", "Co Senior")
    junior = _make_user(db, "junior", "Junior Counsel")
    clerk = _make_user(db, "clerk", "Filing Clerk")
    outsider = _make_user(db, "senior", "Outside Senior")
    admin = _make_user(db, "admin", "System Admin")
    case_id = "case_m43_sinha"

    db.execute(
        """
        INSERT INTO cases (
            case_id, name, thana, district, court, incident_date, fir_date,
            charge_sheet_date, charged_sections, jurisdiction, owner_user_id
        ) VALUES (
            %s, 'State v. Md. Liaqat Ali & Others', 'Teknaf Model PS', 'Coxs Bazar',
            'Sessions Judge Court', '2020-07-31', '2020-08-06', '2020-12-13',
            ARRAY['penal_code:302', 'penal_code:120B', 'penal_code:34'], 'BD', %s
        )
        """,
        (case_id, owner),
    )
    for uid in (co_senior, junior, clerk):
        db.execute("INSERT INTO case_members (case_id, user_id) VALUES (%s, %s)", (case_id, uid))

    db.execute(
        """
        INSERT INTO legal_provisions (
            provision_id, act_key, act_title, canonical_act, canonical_section_key,
            jurisdiction, authority_tier, unit, section, title
        ) VALUES
            ('penal_code_1860:s302', 'penal_code_1860', 'Penal Code, 1860', 'penal_code', 'penal_code:302', 'BD', 'bd_statute', 'section', '302', 'Punishment for murder'),
            ('crpc_1898:s164', 'crpc_1898', 'CrPC, 1898', 'crpc', 'crpc:164', 'BD', 'bd_statute', 'section', '164', 'Recording confessions'),
            ('in_bns_2023:s103', 'in_bns_2023', 'BNS, 2023', 'bns', 'bns:103', 'IN', 'in_statute_2023', 'section', '103', 'Punishment for murder')
        """
    )
    db.execute(
        """
        INSERT INTO provision_versions (
            version_id, provision_id, status, effective_from, effective_to
        ) VALUES
            ('pc302_v2020', 'penal_code_1860:s302', 'in_force', '1860-10-06', '2022-12-31'),
            ('pc302_v2023', 'penal_code_1860:s302', 'amended', '2023-01-01', NULL),
            ('crpc164_v1898', 'crpc_1898:s164', 'in_force', '1898-07-01', NULL),
            ('in_bns103_v2024', 'in_bns_2023:s103', 'in_force', '2024-07-01', NULL)
        """
    )

    passages_out: dict[str, dict[str, Any]] = {}

    def _add_p(
        *,
        pid: str,
        doc_id: str,
        source_type: str,
        library_scope: str,
        row_case_id: str | None,
        jur: str,
        tier: str,
        text: str,
        citation_display: str,
        source_field: str = "body",
        chunk_role: str = "judgment_body",
        is_auth: bool = True,
        prov_id: str | None = None,
        ver_id: str | None = None,
        sec_keys: list[str] | None = None,
        outcome_tags: list[str] | None = None,
        year: int = 2020,
        is_local_only: bool = False,
    ) -> None:
        vec = HalfVector(embedder.encode_query(text))
        db.execute(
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
                %s, %s, 0, %s, %s,
                0, 40, %s, %s,
                %s, '{}'::jsonb, %s, %s,
                %s, %s, %s, %s,
                %s, %s
            )
            """,
            (
                pid,
                doc_id,
                source_type,
                library_scope,
                row_case_id,
                jur,
                tier,
                text,
                text,
                pid,
                source_field,
                len(text),
                _sha(text),
                chunk_role,
                is_auth,
                citation_display,
                prov_id,
                ver_id,
                sec_keys or [],
                sec_keys or [],
                outcome_tags or [],
                year,
                is_local_only,
                vec,
            ),
        )
        passages_out[pid] = {
            "passage_id": pid,
            "doc_id": doc_id,
            "source_type": source_type,
            "jurisdiction": jur,
            "authority_tier": tier,
            "text": text,
            "source_field": source_field,
            "chunk_role": chunk_role,
            "is_authoritative_court_text": is_auth,
            "citation_display": citation_display,
            "provision_id": prov_id,
            "version_id": ver_id,
            "char_start": 0,
            "char_end": len(text),
        }

    # Statutes
    _add_p(
        pid="stat_pc302_2020",
        doc_id="penal_code_1860:s302",
        source_type="statute",
        library_scope="shared_base",
        row_case_id=None,
        jur="BD",
        tier="bd_statute",
        text="Section 302 Penal Code 1860: Whoever commits murder shall be punished with death, or imprisonment for life, and fine.",
        citation_display="Penal Code, 1860, s. 302 (2020 version)",
        source_field="text",
        chunk_role="statute_main",
        prov_id="penal_code_1860:s302",
        ver_id="pc302_v2020",
        sec_keys=["penal_code:302"],
        year=1860,
    )
    _add_p(
        pid="stat_pc302_2023",
        doc_id="penal_code_1860:s302",
        source_type="statute",
        library_scope="shared_base",
        row_case_id=None,
        jur="BD",
        tier="bd_statute",
        text="Amended 2023 text of Section 302 Penal Code not effective in 2020.",
        citation_display="Penal Code, 1860, s. 302 (2023 version)",
        source_field="text",
        chunk_role="statute_main",
        prov_id="penal_code_1860:s302",
        ver_id="pc302_v2023",
        sec_keys=["penal_code:302"],
        year=2023,
    )
    _add_p(
        pid="stat_in_bns103",
        doc_id="in_bns_2023:s103",
        source_type="statute",
        library_scope="shared_base",
        row_case_id=None,
        jur="IN",
        tier="in_statute_2023",
        text="Section 103 BNS 2023: Whoever commits murder shall be punished with death or imprisonment for life.",
        citation_display="BNS, 2023, s. 103",
        source_field="text",
        chunk_role="statute_main",
        prov_id="in_bns_2023:s103",
        ver_id="in_bns103_v2024",
        sec_keys=["bns:103"],
        year=2024,
    )

    # Judgments (BD supporting, BD headnote, BD contrary, IN persuasive)
    db.execute(
        """
        INSERT INTO legal_documents (
            doc_id, source_type, library_scope, jurisdiction, authority_tier,
            court, case_title, citation, citation_display, outcome_tags,
            statute_refs_canonical, language, year, is_local_only
        ) VALUES
            ('jdg_support_302', 'judgment', 'shared_base', 'BD', 'bd_ad', 'Appellate Division', 'State v. Rahman', '70 DLR (AD) 12', 'State v. Rahman, 70 DLR (AD) 12', ARRAY['conviction upheld'], ARRAY['penal_code:302','penal_code:34'], 'en', 2018, FALSE),
            ('jdg_contrary_acq', 'judgment', 'shared_base', 'BD', 'bd_hcd', 'High Court Division', 'Alam v. State', '68 DLR (HCD) 45', 'Alam v. State, 68 DLR (HCD) 45', ARRAY['acquitted', 'set aside'], ARRAY['penal_code:302','crpc:164'], 'en', 2016, FALSE),
            ('jdg_in_sc', 'judgment', 'shared_base', 'IN', 'in_sc_persuasive', 'Supreme Court of India', 'State of UP v. X', '2015 SCC 100', 'State of UP v. X, 2015 SCC 100', ARRAY['conviction upheld'], ARRAY['penal_code:302'], 'en', 2015, FALSE)
        """
    )
    _add_p(
        pid="p_jdg_support_302",
        doc_id="jdg_support_302",
        source_type="judgment",
        library_scope="shared_base",
        row_case_id=None,
        jur="BD",
        tier="bd_ad",
        text="Under sections 302 and 34 Penal Code, common intention and murder conviction upheld where eyewitnesses establish concerted firearm assault.",
        citation_display="State v. Rahman, 70 DLR (AD) 12",
        sec_keys=["penal_code:302", "penal_code:34"],
        outcome_tags=["conviction upheld"],
        year=2018,
    )
    _add_p(
        pid="p_jdg_headnote",
        doc_id="jdg_support_302",
        source_type="judgment",
        library_scope="shared_base",
        row_case_id=None,
        jur="BD",
        tier="bd_ad",
        text="Headnote summary: Murder conviction upheld under s.302 read with s.34 Penal Code.",
        citation_display="State v. Rahman, 70 DLR (AD) 12",
        source_field="headnote",
        chunk_role="headnote",
        is_auth=False,
        sec_keys=["penal_code:302"],
        year=2018,
    )
    _add_p(
        pid="p_jdg_contrary_acq",
        doc_id="jdg_contrary_acq",
        source_type="judgment",
        library_scope="shared_base",
        row_case_id=None,
        jur="BD",
        tier="bd_hcd",
        text="A retracted confession under section 164 CrPC without independent corroboration is unsafe for conviction under section 302 Penal Code; accused acquitted.",
        citation_display="Alam v. State, 68 DLR (HCD) 45",
        sec_keys=["penal_code:302", "crpc:164"],
        outcome_tags=["acquitted", "set aside"],
        year=2016,
    )
    _add_p(
        pid="p_jdg_in_sc",
        doc_id="jdg_in_sc",
        source_type="judgment",
        library_scope="shared_base",
        row_case_id=None,
        jur="IN",
        tier="in_sc_persuasive",
        text="Persuasive Indian Supreme Court principle: circumstantial chain must exclude every hypothesis consistent with innocence.",
        citation_display="State of UP v. X, 2015 SCC 100",
        sec_keys=["penal_code:302"],
        outcome_tags=["conviction upheld"],
        year=2015,
    )
    db.execute(
        """
        INSERT INTO passage_statute_refs (passage_id, canonical_section_key, is_chunk_level) VALUES
            ('p_jdg_support_302', 'penal_code:302', TRUE),
            ('p_jdg_support_302', 'penal_code:34', TRUE),
            ('p_jdg_contrary_acq', 'penal_code:302', TRUE),
            ('p_jdg_contrary_acq', 'crpc:164', TRUE),
            ('p_jdg_in_sc', 'penal_code:302', TRUE)
        """
    )

    # Case docs: s164 statement, post-mortem report (independent evidence), local_only memo
    db.execute(
        """
        INSERT INTO case_documents (
            doc_id, case_id, filename, mime_type, file_size_bytes, sha256,
            storage_key, doc_type, local_only, status, page_count, uploaded_by
        ) VALUES
            ('doc_s164', %s, '04_Confessional_Statements_s164_CrPC.pdf', 'application/pdf', 1024, 'a1', 'k1', 's164_statement', FALSE, 'done', 1, %s),
            ('doc_pmr', %s, '05_Post_Mortem_and_Inquest_Report.pdf', 'application/pdf', 1024, 'a2', 'k2', 'post_mortem_report', FALSE, 'done', 1, %s),
            ('doc_local', %s, '08_Counsel_Strategy_Memo_LOCAL_ONLY.pdf', 'application/pdf', 1024, 'a3', 'k3', 'memo', TRUE, 'done', 1, %s)
        """,
        (case_id, owner, case_id, owner, case_id, owner),
    )
    db.execute(
        """
        INSERT INTO legal_documents (
            doc_id, source_type, library_scope, case_id, jurisdiction, authority_tier,
            case_title, citation_display, language, is_local_only
        ) VALUES
            ('doc_s164', 'case_doc', 'case', %s, 'BD', 'bd_statute', 'Confessional Statements', '04_Confessional_Statements_s164_CrPC.pdf p.1', 'en', FALSE),
            ('doc_pmr', 'case_doc', 'case', %s, 'BD', 'bd_statute', 'Post Mortem Report', '05_Post_Mortem_and_Inquest_Report.pdf p.1', 'en', FALSE),
            ('doc_local', 'case_doc', 'case', %s, 'BD', 'bd_statute', 'Privileged Memo', '08_Counsel_Strategy_Memo_LOCAL_ONLY.pdf p.1', 'en', TRUE)
        """,
        (case_id, case_id, case_id),
    )
    _add_p(
        pid="p_case_s164",
        doc_id="doc_s164",
        source_type="case_doc",
        library_scope="case",
        row_case_id=case_id,
        jur="BD",
        tier="bd_statute",
        text=f"Confession under section 164 CrPC later retracted under section 342. Ref: {CASE_FACT_CANARY}.",
        citation_display="04_Confessional_Statements_s164_CrPC.pdf p.1",
        sec_keys=["crpc:164"],
    )
    _add_p(
        pid="p_case_pmr",
        doc_id="doc_pmr",
        source_type="case_doc",
        library_scope="case",
        row_case_id=case_id,
        jur="BD",
        tier="bd_statute",
        text="Post-mortem examination recorded fatal firearm entry wound to chest causing hemorrhagic shock.",
        citation_display="05_Post_Mortem_and_Inquest_Report.pdf p.1",
        sec_keys=["penal_code:302"],
    )
    _add_p(
        pid="p_case_local",
        doc_id="doc_local",
        source_type="case_doc",
        library_scope="case",
        row_case_id=case_id,
        jur="BD",
        tier="bd_statute",
        text=f"CONFIDENTIAL {PRIVILEGED_CANARY} counsel strategy note.",
        citation_display="08_Counsel_Strategy_Memo_LOCAL_ONLY.pdf p.1",
        is_local_only=True,
    )

    # Phase 3 claims, evidence, contradiction, gap, procedural flag
    db.execute(
        """
        INSERT INTO case_claims (
            claim_id, case_id, doc_id, passage_id, speaker_name, claim_text,
            polarity, basis, claim_status, quote, quote_char_start, quote_char_end, citation_display
        ) VALUES
            ('cl_pros', %s, 'doc_s164', 'p_case_s164', 'Prosecution', 'Accused gave s.164 confession.', 'affirms', 'direct', 'disputed', 'Confession under section 164 CrPC', 0, 33, '04_Confessional_Statements_s164_CrPC.pdf p.1'),
            ('cl_def', %s, 'doc_s164', 'p_case_s164', 'Defence', 'Confession was retracted under s.342.', 'denies', 'direct', 'disputed', 'retracted under section 342', 40, 67, '04_Confessional_Statements_s164_CrPC.pdf p.1'),
            ('cl_pmr', %s, 'doc_pmr', 'p_case_pmr', 'Medical Officer', 'Cause of death was chest firearm wound.', 'affirms', 'direct', 'admitted', 'fatal firearm entry wound to chest', 32, 66, '05_Post_Mortem_and_Inquest_Report.pdf p.1')
        """,
        (case_id, case_id, case_id),
    )
    db.execute(
        """
        INSERT INTO case_evidence_items (
            evidence_id, case_id, doc_id, passage_id, name, evidence_type,
            quote, quote_char_start, quote_char_end, citation_display
        ) VALUES
            ('ev_s164', %s, 'doc_s164', 'p_case_s164', 's.164 Confession Record', 'confession', 'Confession under section 164 CrPC', 0, 33, '04_Confessional_Statements_s164_CrPC.pdf p.1'),
            ('ev_pmr', %s, 'doc_pmr', 'p_case_pmr', 'Post-Mortem Report', 'post_mortem_report', 'fatal firearm entry wound to chest', 32, 66, '05_Post_Mortem_and_Inquest_Report.pdf p.1')
        """,
        (case_id, case_id),
    )
    db.execute(
        """
        INSERT INTO case_claim_comparisons (comparison_id, case_id, claim_a_id, claim_b_id, relation, reason)
        VALUES ('cmp_s164', %s, 'cl_pros', 'cl_def', 'contradictory', 'Voluntariness of confession disputed')
        """,
        (case_id,),
    )
    db.execute(
        """
        INSERT INTO case_gaps (gap_id, case_id, gap_type, title, description, severity)
        VALUES ('gap_bal', %s, 'missing_document', 'CID Ballistic Report', 'Ballistic report referenced but absent.', 'high')
        """,
        (case_id,),
    )
    db.execute(
        """
        INSERT INTO case_procedural_flags (flag_id, case_id, flag_type, title, description, severity)
        VALUES ('flg_s164', %s, 'retracted_s164_confession', 'Retracted s.164 Confession', 'Requires independent corroboration.', 'high')
        """,
        (case_id,),
    )

    return {
        "case_id": case_id,
        "owner": owner,
        "co_senior": co_senior,
        "junior": junior,
        "clerk": clerk,
        "outsider": outsider,
        "admin": admin,
        "passages": passages_out,
    }


def _cfg() -> LLMConfig:
    return LLMConfig(model="google/gemini-2.5-flash", base_url="https://openrouter.ai/api/v1", api_key="test")


def test_dual_side_synthesis_major_sinha_e2e(db, caplog) -> None:
    fx = _seed_major_sinha_fixture(db)
    sm = ResearchStateMachine(
        retriever=HybridRetriever(embedder=_FakeEmbedder()),
        llm_client=_ResearchLLM(),
        config=_cfg(),
        backoff_base_seconds=0.0,
    )
    research = sm.run_research(
        fx["case_id"],
        user_id=fx["owner"],
        query="Analyse murder s.302 Penal Code and retracted s.164 CrPC confession.",
    )
    assert research.status == "finished"

    arg_llm = _ArgumentLLM()
    synth = ArgumentSynthesizer(llm_client=arg_llm, config=_cfg(), backoff_base_seconds=0.0)
    with caplog.at_level(logging.INFO, logger="justitia.research.arguments.telemetry"):
        res = synth.synthesize_for_case(
            fx["case_id"],
            user_id=fx["owner"],
            task_id=research.task.task_id,
        )

    assert res.version.version_number == 1
    assert len(res.prosecution_arguments) == 1
    assert len(res.defence_arguments) == 1

    # research_tasks.analysis_version updated to 1
    updated_task = ResearchTaskRepository().get_task(
        fx["case_id"], research.task.task_id, user_id=fx["owner"]
    )
    assert updated_task is not None
    assert updated_task.analysis_version == 1

    # Model-written fake citation_display strings dropped; DB metadata used (FR-56).
    pros = res.prosecution_arguments[0]
    def_arg = res.defence_arguments[0]
    pros_json = pros.model_dump_json()
    assert "MODEL FAKE STATUTE CITATION 9999" not in pros_json
    assert "FABRICATED 999 DLR 888" not in pros_json
    assert "State v. Rahman, 70 DLR (AD) 12" in pros_json
    assert "Penal Code, 1860, s. 302 (2020 version)" in pros_json
    assert pros.argument.insufficient_material is False
    assert def_arg.argument.insufficient_material is False
    assert pros.argument.context_snapshot["prompt_version"] == ARGUMENT_PROSECUTION_PROMPT_VERSION
    assert def_arg.argument.context_snapshot["prompt_version"] == ARGUMENT_DEFENCE_PROMPT_VERSION

    # RELIES_ON edges (including auto-backed document & passage links) + bidirectional COUNTERS.
    pros_relies = {(l.target_type, l.target_id) for l in pros.links if l.rel_type == "RELIES_ON"}
    assert ("claim", "cl_pros") in pros_relies
    assert ("evidence", "ev_s164") in pros_relies
    assert ("document", "doc_s164") in pros_relies
    assert ("passage", "p_case_s164") in pros_relies
    pros_counters = {l.target_id for l in pros.links if l.rel_type == "COUNTERS"}
    def_counters = {l.target_id for l in def_arg.links if l.rel_type == "COUNTERS"}
    assert def_arg.argument.argument_id in pros_counters
    assert pros.argument.argument_id in def_counters

    # Zero local_only canary leakage in LLM prompts or persisted outputs.
    for call in arg_llm.calls:
        assert PRIVILEGED_CANARY not in call["system_prompt"]
        assert PRIVILEGED_CANARY not in call["user_prompt"]
    assert PRIVILEGED_CANARY not in res.model_dump_json()

    # NFR-05: telemetry logs metadata only (no case text).
    tlogs = [r.getMessage() for r in caplog.records if r.name == "justitia.research.arguments.telemetry"]
    assert len(tlogs) == 1
    parsed_log = json.loads(tlogs[0])
    assert parsed_log["event"] == "arguments_synthesized"
    assert parsed_log["verified_citations"] >= 4
    assert PRIVILEGED_CANARY not in tlogs[0]
    assert CASE_FACT_CANARY not in tlogs[0]


def test_fabricated_paraphrased_and_headnote_citations_rejected(db) -> None:
    fx = _seed_major_sinha_fixture(db)
    p = fx["passages"]
    ctx = {
        "p_jdg_support_302": p["p_jdg_support_302"],
        "p_jdg_headnote": p["p_jdg_headnote"],
    }

    bad_arg = {
        "title": "Unsupported claim with bad citations",
        "summary": "Testing citation verifier rejection gate.",
        "charged_section": "penal_code:302",
        "claims": [
            {
                "claim_text": "Fabricated passage id claim.",
                "claim_type": "legal_holding",
                "citations": [{"passage_id": "nonexistent_pid", "quote": "some quote"}],
            },
            {
                "claim_text": "Paraphrased quote claim.",
                "claim_type": "legal_holding",
                "citations": [
                    {
                        "passage_id": "p_jdg_support_302",
                        "quote": "murder was definitely upheld by eyewitness accounts",
                    }
                ],
            },
            {
                "claim_text": "Headnote sole authority holding.",
                "claim_type": "legal_holding",
                "citations": [
                    {
                        "passage_id": "p_jdg_headnote",
                        "quote": "Murder conviction upheld under s.302",
                        "citation_display": "FAKE HEADNOTE CITATION",
                    }
                ],
            },
        ],
    }
    res = verify_argument_draft(bad_arg, ctx, case_jurisdiction="BD", incident_date="2020-07-31")
    assert res["insufficient_material"] is True
    assert res["support_label"] == "does_not_support"
    assert res["verified_citation_count"] == 0
    assert res["rejected_citation_count"] == 3
    assert "does not" in res["summary"].lower()
    assert res["rejection_reasons"]["passage_not_in_context"] == 1
    assert res["rejection_reasons"]["quote_not_found_in_passage"] == 1
    assert res["rejection_reasons"]["editorial_headnote_sole_authority"] == 1
    assert "FAKE HEADNOTE CITATION" not in json.dumps(res["claims"])

    # Valid citation retains DB-rendered display string and drops fake model string.
    good_arg = {
        "title": "Grounded argument",
        "summary": "Grounded summary.",
        "charged_section": "penal_code:302",
        "claims": [
            {
                "claim_text": "Concerted firearm assault supports s.302/s.34 analysis.",
                "claim_type": "legal_holding",
                "support_label": "supports",
                "citations": [
                    {
                        "passage_id": "p_jdg_support_302",
                        "quote": "common intention and murder conviction upheld",
                        "citation_display": "FAKE CITATION 123",
                    }
                ],
            }
        ],
    }
    good = verify_argument_draft(good_arg, ctx, case_jurisdiction="BD", incident_date="2020-07-31")
    assert good["insufficient_material"] is False
    assert good["support_label"] == "supports"
    cit_disp = good["claims"][0]["verified_citations"][0]["citation_display"]
    assert cit_disp == "State v. Rahman, 70 DLR (AD) 12"


def test_nfr08_verdict_and_probability_language_blocked(db) -> None:
    fx = _seed_major_sinha_fixture(db)
    p = fx["passages"]
    ctx = {"p_jdg_support_302": p["p_jdg_support_302"]}

    # Neutral counsel framing should NOT trigger false positives.
    assert detect_argument_nfr08_violations("The prosecution submits that evidence warrants scrutiny.") == []
    assert detect_argument_nfr08_violations("Defence contends this raises reasonable doubt.") == []

    bad = {
        "title": "Verdict: guilty — must be convicted",
        "summary": "There is an 85% chance of conviction and guaranteed conviction.",
        "charged_section": "penal_code:302",
        "claims": [
            {
                "claim_text": "The accused is guilty of murder and will be convicted.",
                "claim_type": "legal_holding",
                "support_label": "supports",
                "citations": [
                    {
                        "passage_id": "p_jdg_support_302",
                        "quote": "common intention and murder conviction upheld",
                    }
                ],
            }
        ],
    }
    res = verify_argument_draft(bad, ctx, case_jurisdiction="BD", incident_date="2020-07-31")
    assert res["nfr08_flags"]
    assert "must be convicted" not in res["title"].lower()
    assert "85% chance" not in res["summary"].lower()
    assert "is guilty of" not in res["claims"][0]["claim_text"].lower()
    assert "nfr08_verdict_language_blocked" in res["claims"][0]["flags"]
    assert res["claims"][0]["support_label"] == "does_not_support"
    assert res["insufficient_material"] is True


def test_fr64_statute_version_and_foreign_persuasive_rules(db) -> None:
    fx = _seed_major_sinha_fixture(db)
    p = fx["passages"]
    ver_meta = {
        "pc302_v2020": {"effective_from": "1860-10-06", "effective_to": "2022-12-31"},
        "pc302_v2023": {"effective_from": "2023-01-01", "effective_to": None},
        "in_bns103_v2024": {"effective_from": "2024-07-01", "effective_to": None},
    }

    # 1. Active 2020 BD version passes.
    ok_res = verify_argument_draft(
        {
            "title": "Applicable 2020 statute",
            "summary": "Applicable statute version.",
            "claims": [
                {
                    "claim_text": "Penal Code s.302 governs murder punishment.",
                    "claim_type": "statutory_rule",
                    "citations": [
                        {
                            "passage_id": "stat_pc302_2020",
                            "quote": "Whoever commits murder shall be punished with death",
                        }
                    ],
                }
            ],
        },
        {"stat_pc302_2020": p["stat_pc302_2020"]},
        case_jurisdiction="BD",
        incident_date="2020-07-31",
        version_metadata_by_id=ver_meta,
    )
    assert ok_res["insufficient_material"] is False
    assert ok_res["support_label"] == "supports"
    assert ok_res["statute_version_check"].has_inapplicable_statute is False

    # 2. Post-incident 2023 BD statute version is rejected/downgraded.
    post_res = verify_argument_draft(
        {
            "title": "Post-incident 2023 amendment",
            "summary": "Testing post-incident statute rejection.",
            "claims": [
                {
                    "claim_text": "2023 amendment applied retroactively.",
                    "claim_type": "statutory_rule",
                    "citations": [
                        {
                            "passage_id": "stat_pc302_2023",
                            "quote": "Amended 2023 text of Section 302 Penal Code",
                        }
                    ],
                }
            ],
        },
        {"stat_pc302_2023": p["stat_pc302_2023"]},
        case_jurisdiction="BD",
        incident_date="2020-07-31",
        version_metadata_by_id=ver_meta,
    )
    assert post_res["statute_version_check"].has_inapplicable_statute is True
    assert post_res["claims"][0]["support_label"] == "does_not_support"
    assert "inapplicable_statute_version" in post_res["claims"][0]["flags"]
    assert post_res["insufficient_material"] is True

    # 3. Foreign Indian SC judgment is labeled persuasive & capped at partially_supports.
    in_sc_res = verify_argument_draft(
        {
            "title": "Foreign persuasive authority",
            "summary": "Persuasive reference to Indian SC judgment.",
            "claims": [
                {
                    "claim_text": "Circumstantial chain must exclude innocence.",
                    "claim_type": "legal_holding",
                    "support_label": "supports",
                    "citations": [
                        {
                            "passage_id": "p_jdg_in_sc",
                            "quote": "circumstantial chain must exclude every hypothesis consistent with innocence",
                        }
                    ],
                }
            ],
        },
        {"p_jdg_in_sc": p["p_jdg_in_sc"]},
        case_jurisdiction="BD",
        incident_date="2020-07-31",
        version_metadata_by_id=ver_meta,
    )
    assert in_sc_res["statute_version_check"].has_foreign_persuasive is True
    assert "foreign_persuasive_only" in in_sc_res["claims"][0]["flags"]
    assert in_sc_res["claims"][0]["support_label"] == "partially_supports"
    assert in_sc_res["support_label"] == "partially_supports"
    assert "non-binding" in (in_sc_res["statute_version_note"] or "").lower()

    # 4. Foreign post-incident BNS 2023 statute is rejected as governing law.
    bns_res = verify_argument_draft(
        {
            "title": "Foreign post-incident BNS 2023",
            "summary": "Attempt to cite BNS 2023 for 2020 BD case.",
            "claims": [
                {
                    "claim_text": "BNS s.103 governs this 2020 BD case.",
                    "claim_type": "statutory_rule",
                    "citations": [
                        {
                            "passage_id": "stat_in_bns103",
                            "quote": "Whoever commits murder shall be punished with death",
                        }
                    ],
                }
            ],
        },
        {"stat_in_bns103": p["stat_in_bns103"]},
        case_jurisdiction="BD",
        incident_date="2020-07-31",
        version_metadata_by_id=ver_meta,
    )
    assert bns_res["statute_version_check"].has_inapplicable_statute is True
    assert bns_res["statute_version_check"].has_foreign_persuasive is True
    assert bns_res["insufficient_material"] is True


def test_fr50_senior_accept_reject_and_version_history(db) -> None:
    fx = _seed_major_sinha_fixture(db)
    synth = ArgumentSynthesizer(llm_client=_ArgumentLLM(), config=_cfg(), backoff_base_seconds=0.0)
    res = synth.synthesize_for_case(fx["case_id"], user_id=fx["owner"])
    repo = CaseArgumentRepository()

    pros_id = res.prosecution_arguments[0].argument.argument_id
    def_id = res.defence_arguments[0].argument.argument_id

    # Owner Senior accepts prosecution argument; Co-Senior rejects defence argument with reason.
    acc = repo.decide_argument(
        fx["case_id"],
        pros_id,
        ArgumentDecisionRequest(decision="accepted", reason="Grounded in record"),
        user_id=fx["owner"],
    )
    assert acc.advocate_decision == "accepted"
    assert acc.decision_reason == "Grounded in record"

    rej = repo.decide_argument(
        fx["case_id"],
        def_id,
        ArgumentDecisionRequest(decision="rejected", reason="Superseded by revised theory"),
        user_id=fx["co_senior"],
    )
    assert rej.advocate_decision == "rejected"
    assert rej.decision_reason == "Superseded by revised theory"
    assert rej.decided_by == fx["co_senior"]

    # Rejected argument stays in version history; include_rejected=False filters it on demand.
    all_args = repo.list_arguments(fx["case_id"], user_id=fx["junior"], include_rejected=True)
    assert len(all_args) == 2
    active_only = repo.list_arguments(fx["case_id"], user_id=fx["junior"], include_rejected=False)
    assert [a.argument.argument_id for a in active_only] == [pros_id]

    # Junior, Clerk, Admin, and Outsider cannot decide arguments.
    for blocked in (fx["junior"], fx["clerk"], fx["admin"], fx["outsider"]):
        with pytest.raises(PermissionError):
            repo.decide_argument(
                fx["case_id"],
                pros_id,
                ArgumentDecisionRequest(decision="rejected", reason="Unauthorized"),
                user_id=blocked,
            )


def test_fr51_user_written_argument_and_rls_isolation(db) -> None:
    fx = _seed_major_sinha_fixture(db)
    synth = ArgumentSynthesizer(llm_client=_ArgumentLLM(), config=_cfg(), backoff_base_seconds=0.0)
    res = synth.synthesize_for_case(fx["case_id"], user_id=fx["owner"])
    pros_id = res.prosecution_arguments[0].argument.argument_id
    repo = CaseArgumentRepository()

    # Junior advocate adds user-written counter-argument referencing non-local_only premises.
    uw = repo.add_user_written_argument(
        fx["case_id"],
        UserWrittenArgumentCreate(
            side="defence",
            title="Independent forensic timeline point",
            summary="Counsel submits post-mortem findings require ballistic corroboration.",
            charged_section="penal_code:302",
            relies_on=[
                PremiseRefInput(target_type="document", target_id="doc_pmr"),
                PremiseRefInput(target_type="evidence", target_id="ev_pmr"),
            ],
            counters_argument_ids=[pros_id],
        ),
        user_id=fx["junior"],
    )
    assert uw.is_user_written is True
    assert uw.argument.context_snapshot["origin"] == "advocate_authored"
    relies = {(l.target_type, l.target_id) for l in uw.links if l.rel_type == "RELIES_ON"}
    assert ("document", "doc_pmr") in relies
    assert ("evidence", "ev_pmr") in relies
    assert any(l.rel_type == "COUNTERS" and l.target_id == pros_id for l in uw.links)

    # Linking local_only document or passage is blocked.
    with pytest.raises(PermissionError):
        repo.add_user_written_argument(
            fx["case_id"],
            UserWrittenArgumentCreate(
                side="defence",
                title="Bad memo link",
                summary="Should fail.",
                relies_on=[PremiseRefInput(target_type="document", target_id="doc_local")],
            ),
            user_id=fx["owner"],
        )

    # Clerk, Admin, and Outsider cannot see arguments or add user-written ones.
    for blocked in (fx["clerk"], fx["admin"], fx["outsider"]):
        assert repo.list_arguments(fx["case_id"], user_id=blocked) == []
        with pytest.raises(PermissionError):
            repo.add_user_written_argument(
                fx["case_id"],
                UserWrittenArgumentCreate(
                    side="defence",
                    title="Blocked",
                    summary="Blocked attempt.",
                ),
                user_id=blocked,
            )


def test_excluded_premises_filter_for_incremental_recheck(db) -> None:
    fx = _seed_major_sinha_fixture(db)
    llm = _ArgumentLLM()
    synth = ArgumentSynthesizer(llm_client=llm, config=_cfg(), backoff_base_seconds=0.0)

    res = synth.synthesize_for_case(
        fx["case_id"],
        user_id=fx["owner"],
        excluded_premise_ids=["doc_s164"],
        trigger_kind="incremental_recheck",
    )

    # Excluded doc_s164 and its passages/claims must not appear in LLM prompt or surviving citations.
    for call in llm.calls:
        assert "p_case_s164" not in call["user_prompt"]
        assert "cl_pros" not in call["user_prompt"]
        assert "ev_s164" not in call["user_prompt"]
        assert "p_case_pmr" in call["user_prompt"]

    pros = res.prosecution_arguments[0]
    pros_relies = {(l.target_type, l.target_id) for l in pros.links if l.rel_type == "RELIES_ON"}
    assert ("document", "doc_s164") not in pros_relies
    assert ("passage", "p_case_s164") not in pros_relies
    assert ("claim", "cl_pros") not in pros_relies
    assert ("evidence", "ev_s164") not in pros_relies
    # Independent post-mortem report remains available.
    assert res.version.trigger_kind == "incremental_recheck"
