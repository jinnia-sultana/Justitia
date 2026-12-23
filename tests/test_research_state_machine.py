"""Milestone 4.2 verification: Checkpointed Research State Machine (FR-42–46, FR-64, FR-71, FR-73)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import date
from decimal import Decimal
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
    RESEARCH_ASSESS_PROMPT_VERSION,
    RESEARCH_PLAN_PROMPT_VERSION,
    ResearchBudgetRepository,
    ResearchBudgetUpdate,
    ResearchStateMachine,
    ResearchTaskRepository,
)

TEST_DB = f"justitia_m42_test_{os.getpid()}"
PRIVILEGED_CANARY = "CANARY_PRIVILEGED_MEMO_998877"
CASE_FACT_CANARY = "CASE_FACT_CANARY_554433"
POST_INCIDENT_TEXT = "POST_INCIDENT_2023_AMENDMENT_SENTINEL"


def _with_db(url: str, name: str) -> str:
    return urlunsplit(urlsplit(url)._replace(path=f"/{name}"))


class _FakeEmbedder:
    """Deterministic 1024-dim unit-vector embedder (no GPU or HF download)."""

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


class _ScriptedLLM:
    """Records all prompts sent and responds to PLAN / ASSESS steps deterministically."""

    def __init__(
        self,
        *,
        plan_handler=None,
        assess_handler=None,
        tokens_in: int = 120,
        tokens_out: int = 80,
        model: str = "google/gemini-2.5-flash",
    ) -> None:
        self.plan_handler = plan_handler
        self.assess_handler = assess_handler
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.model = model
        self.calls: list[dict[str, str]] = []
        self.plan_calls = 0
        self.assess_calls = 0

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt})
        is_plan = "<case_context" in user_prompt
        if is_plan:
            self.plan_calls += 1
            if self.plan_handler is not None:
                res = self.plan_handler(self.plan_calls, user_prompt)
                if isinstance(res, LLMResponse):
                    return res
                content = json.dumps(res)
            else:
                content = json.dumps(
                    {
                        "sub_queries": [
                            {
                                "query": "murder common intention section 302 34 Penal Code",
                                "language": "en",
                                "focus": "statutory",
                                "target_sections": ["penal_code:302", "penal_code:34"],
                                "rationale": "Establish elements of s.302 and s.34",
                            },
                            {
                                "query": "দণ্ডবিধি ৩০২ ধারা ও ফৌজদারি কার্যবিধি ১৬৪ ধারা স্বীকারোক্তি",
                                "language": "bn",
                                "focus": "procedural",
                                "target_sections": ["penal_code:302", "crpc:164"],
                                "rationale": "Cover Bangla FIR and retracted s.164 confession",
                            },
                        ],
                        "initial_gaps": [
                            {
                                "category": "procedural_authority",
                                "description": "Verify corroboration requirement for retracted s.164 confession.",
                                "target_section": "crpc:164",
                                "severity": "high",
                            }
                        ],
                    }
                )
        else:
            self.assess_calls += 1
            if self.assess_handler is not None:
                res = self.assess_handler(self.assess_calls, user_prompt)
                if isinstance(res, LLMResponse):
                    return res
                content = json.dumps(res)
            else:
                content = json.dumps(
                    {
                        "sufficient": True,
                        "rationale": "Primary statute, citing precedents, and contrary acquittal authority gathered for both sides.",
                        "covered_sections": ["penal_code:302", "crpc:164"],
                        "unresolved_gaps": [
                            {
                                "category": "element_coverage",
                                "description": "Limited direct authority on s.120B conspiracy CDR admissibility.",
                                "target_section": "penal_code:120B",
                                "severity": "medium",
                            }
                        ],
                        "next_focus_queries": [],
                    }
                )
        return LLMResponse(
            content=content,
            prompt_tokens=self.tokens_in,
            completion_tokens=self.tokens_out,
            total_tokens=self.tokens_in + self.tokens_out,
            stop_reason="stop",
            latency_ms=5.0,
            model=self.model,
        )


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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
        conn.execute("SELECT pg_advisory_lock(hashtext('justitia_m42_test'))")
        applied = run_migrations()
        assert "013_research_and_arguments_schema.sql" in applied["applied"] or applied["applied"] == []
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


def _seed_legal_library_and_case(db) -> dict[str, str]:
    embedder = _FakeEmbedder()
    owner = _make_user(db, "senior", "Senior Owner")
    junior = _make_user(db, "junior", "Junior Counsel")
    clerk = _make_user(db, "clerk", "Filing Clerk")
    outsider = _make_user(db, "senior", "Outside Advocate")
    admin = _make_user(db, "admin", "System Admin")
    case_id = "case_m42_sinha"

    # Case metadata (incident_date = 2020-07-31 for FR-64 statute version pinning)
    db.execute(
        """
        INSERT INTO cases (
            case_id, name, thana, district, court, case_numbers,
            incident_date, fir_date, charge_sheet_date, charged_sections,
            jurisdiction, owner_user_id
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'BD', %s)
        """,
        (
            case_id,
            "State v. Md. Liaqat Ali & Others",
            "Teknaf Model PS",
            "Cox's Bazar",
            "District & Sessions Judge Court, Cox's Bazar",
            ["PS Case No. 09/2020"],
            date(2020, 7, 31),
            date(2020, 8, 6),
            date(2020, 12, 13),
            ["penal_code:302", "penal_code:120B", "penal_code:34"],
            owner,
        ),
    )
    for uid in (junior, clerk):
        db.execute(
            "INSERT INTO case_members (case_id, user_id) VALUES (%s, %s)",
            (case_id, uid),
        )

    # Legal provisions & two versions of Penal Code s.302 (2020 active vs 2023 post-incident)
    db.execute(
        """
        INSERT INTO legal_provisions (
            provision_id, act_key, act_title, canonical_act, canonical_section_key,
            jurisdiction, authority_tier, unit, section, title
        ) VALUES
            ('penal_code_1860:s302', 'penal_code_1860', 'Penal Code, 1860', 'penal_code', 'penal_code:302', 'BD', 'bd_statute', 'section', '302', 'Punishment for murder'),
            ('crpc_1898:s164', 'crpc_1898', 'Code of Criminal Procedure, 1898', 'crpc', 'crpc:164', 'BD', 'bd_statute', 'section', '164', 'Power to record statements and confessions'),
            ('in_bns_2023:s103', 'in_bns_2023', 'Bharatiya Nyaya Sanhita, 2023', 'bns', 'bns:103', 'IN', 'in_statute_2023', 'section', '103', 'Punishment for murder')
        """
    )
    db.execute(
        """
        INSERT INTO provision_versions (
            version_id, provision_id, status, effective_from, effective_to, version_note
        ) VALUES
            ('pc302_v2020', 'penal_code_1860:s302', 'in_force', '1860-10-06', '2022-12-31', 'Active on incident date 2020-07-31'),
            ('pc302_v2023', 'penal_code_1860:s302', 'amended', '2023-01-01', NULL, 'Post-incident amendment'),
            ('crpc164_v1898', 'crpc_1898:s164', 'in_force', '1898-07-01', NULL, 'CrPC s.164 version'),
            ('in_bns103_v2024', 'in_bns_2023:s103', 'in_force', '2024-07-01', NULL, 'BNS 2023 post-incident counterpart')
        """
    )
    db.execute(
        """
        INSERT INTO concordance_edges (
            id, table_name, jurisdiction, status, old_act, old_section, old_statute_id,
            new_act, new_section, new_statute_id, canonical_section_key, bd_equivalent_provision_id
        ) VALUES
            ('conc_ipc302_bns103', 'IPC_to_BNS', 'IN', 'equivalent', 'IPC', '302', 'in_ipc_1860:s302', 'BNS', '103', 'in_bns_2023:s103', 'penal_code:302', 'penal_code_1860:s302'),
            ('conc_crpc164_bnss183', 'CrPC_to_BNSS', 'IN', 'equivalent', 'CrPC', '164', 'in_crpc_1973:s164', 'BNSS', '183', 'in_bnss_2023:s183', 'crpc:164', 'crpc_1898:s164')
        """
    )

    def _ins_passage(
        *,
        pid: str,
        doc_id: str,
        source_type: str,
        library_scope: str,
        row_case_id: str | None,
        jur: str,
        tier: str,
        lang: str,
        text: str,
        source_field: str = "body",
        chunk_role: str = "judgment_body",
        citation_display: str,
        prov_id: str | None = None,
        ver_id: str | None = None,
        sec_keys: list[str] | None = None,
        outcome_tags: list[str] | None = None,
        year: int | None = 2020,
        is_local_only: bool = False,
        is_auth: bool = True,
        citation_meta: dict[str, Any] | None = None,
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
                %s, %s, %s, %s, %s,
                %s, %s, 0, %s, %s,
                0, 40, %s, %s,
                %s, %s, %s, %s,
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
                lang,
                text,
                text,
                pid,
                source_field,
                len(text),
                _sha(text),
                chunk_role,
                is_auth,
                citation_display,
                Jsonb(citation_meta or {}),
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

    # Statute passages (2020 active, 2023 post-incident, s.164 CrPC, IN BNS 103)
    _ins_passage(
        pid="stat_pc302_2020",
        doc_id="penal_code_1860:s302",
        source_type="statute",
        library_scope="shared_base",
        row_case_id=None,
        jur="BD",
        tier="bd_statute",
        lang="en",
        text="Section 302 Penal Code 1860: Whoever commits murder shall be punished with death, or imprisonment for life, and shall also be liable to fine.",
        source_field="text",
        chunk_role="statute_main",
        citation_display="Penal Code, 1860, s. 302 (2020 version)",
        prov_id="penal_code_1860:s302",
        ver_id="pc302_v2020",
        sec_keys=["penal_code:302"],
        year=1860,
    )
    _ins_passage(
        pid="stat_pc302_2023",
        doc_id="penal_code_1860:s302",
        source_type="statute",
        library_scope="shared_base",
        row_case_id=None,
        jur="BD",
        tier="bd_statute",
        lang="en",
        text=f"Section 302 Penal Code {POST_INCIDENT_TEXT} effective 2023 onwards.",
        source_field="text",
        chunk_role="statute_main",
        citation_display="Penal Code, 1860, s. 302 (2023 version)",
        prov_id="penal_code_1860:s302",
        ver_id="pc302_v2023",
        sec_keys=["penal_code:302"],
        year=2023,
    )
    _ins_passage(
        pid="stat_crpc164",
        doc_id="crpc_1898:s164",
        source_type="statute",
        library_scope="shared_base",
        row_case_id=None,
        jur="BD",
        tier="bd_statute",
        lang="en",
        text="Section 164 CrPC 1898: Any Metropolitan Magistrate or Magistrate of the first class may record any statement or confession made in the course of an investigation.",
        source_field="text",
        chunk_role="statute_main",
        citation_display="CrPC, 1898, s. 164",
        prov_id="crpc_1898:s164",
        ver_id="crpc164_v1898",
        sec_keys=["crpc:164"],
        year=1898,
    )
    _ins_passage(
        pid="stat_in_bns103",
        doc_id="in_bns_2023:s103",
        source_type="statute",
        library_scope="shared_base",
        row_case_id=None,
        jur="IN",
        tier="in_statute_2023",
        lang="en",
        text="Section 103 BNS 2023: Whoever commits murder shall be punished with death or imprisonment for life.",
        source_field="text",
        chunk_role="statute_main",
        citation_display="BNS, 2023, s. 103",
        prov_id="in_bns_2023:s103",
        ver_id="in_bns103_v2024",
        sec_keys=["bns:103"],
        year=2024,
    )

    # Legal library judgments: supporting, cited target, and contrary acquittal authority
    db.execute(
        """
        INSERT INTO legal_documents (
            doc_id, source_type, library_scope, jurisdiction, authority_tier,
            court, case_title, citation, citation_display, outcome_tags,
            statute_refs_canonical, language, year, is_local_only
        ) VALUES
            ('jdg_support_302', 'judgment', 'shared_base', 'BD', 'bd_ad', 'Appellate Division', 'State v. Rahman', '70 DLR (AD) 12', 'State v. Rahman, 70 DLR (AD) 12', ARRAY['conviction upheld'], ARRAY['penal_code:302','penal_code:34'], 'en', 2018, FALSE),
            ('jdg_cited_55dlr', 'judgment', 'shared_base', 'BD', 'bd_ad', 'Appellate Division', 'State v. Karim', '55 DLR (AD) 99', 'State v. Karim, 55 DLR (AD) 99', ARRAY['conviction upheld'], ARRAY['penal_code:302'], 'en', 2003, FALSE),
            ('jdg_contrary_acq', 'judgment', 'shared_base', 'BD', 'bd_hcd', 'High Court Division', 'Alam v. State', '68 DLR (HCD) 45', 'Alam v. State, 68 DLR (HCD) 45', ARRAY['acquitted', 'set aside'], ARRAY['penal_code:302','crpc:164'], 'en', 2016, FALSE)
        """
    )
    _ins_passage(
        pid="p_jdg_support_302",
        doc_id="jdg_support_302",
        source_type="judgment",
        library_scope="shared_base",
        row_case_id=None,
        jur="BD",
        tier="bd_ad",
        lang="en",
        text="Under sections 302 and 34 Penal Code, common intention and murder conviction upheld where eyewitnesses establish concerted firearm assault.",
        citation_display="State v. Rahman, 70 DLR (AD) 12",
        sec_keys=["penal_code:302", "penal_code:34"],
        outcome_tags=["conviction upheld"],
        year=2018,
    )
    _ins_passage(
        pid="p_jdg_cited_55dlr",
        doc_id="jdg_cited_55dlr",
        source_type="judgment",
        library_scope="shared_base",
        row_case_id=None,
        jur="BD",
        tier="bd_ad",
        lang="en",
        text="In State v. Karim, the Appellate Division held that premeditated firing at vital organs attracts section 302 Penal Code liability.",
        citation_display="State v. Karim, 55 DLR (AD) 99",
        sec_keys=["penal_code:302"],
        outcome_tags=["conviction upheld"],
        year=2003,
    )
    _ins_passage(
        pid="p_jdg_contrary_acq",
        doc_id="jdg_contrary_acq",
        source_type="judgment",
        library_scope="shared_base",
        row_case_id=None,
        jur="BD",
        tier="bd_hcd",
        lang="en",
        text="A retracted confession under section 164 CrPC without independent corroboration is unsafe for conviction under section 302 Penal Code; accused acquitted.",
        citation_display="Alam v. State, 68 DLR (HCD) 45",
        sec_keys=["penal_code:302", "crpc:164"],
        outcome_tags=["acquitted", "set aside"],
        year=2016,
    )
    db.execute(
        """
        INSERT INTO passage_statute_refs (passage_id, canonical_section_key, is_chunk_level) VALUES
            ('p_jdg_support_302', 'penal_code:302', TRUE),
            ('p_jdg_support_302', 'penal_code:34', TRUE),
            ('p_jdg_cited_55dlr', 'penal_code:302', TRUE),
            ('p_jdg_contrary_acq', 'penal_code:302', TRUE),
            ('p_jdg_contrary_acq', 'crpc:164', TRUE)
        """
    )
    db.execute(
        """
        INSERT INTO passage_cited_cases (passage_id, doc_id, cited_citation, cited_case_name, reporter, is_chunk_level)
        VALUES ('p_jdg_support_302', 'jdg_support_302', '55 DLR (AD) 99', 'State v. Karim', 'DLR', TRUE)
        """
    )

    # Case documents: 1 normal + 1 local_only memo with canary text
    db.execute(
        """
        INSERT INTO case_documents (
            doc_id, case_id, filename, mime_type, file_size_bytes, sha256,
            storage_key, doc_type, local_only, status, page_count, uploaded_by
        ) VALUES
            ('doc_case_normal', %s, '04_Confessional_Statements_s164_CrPC.pdf', 'application/pdf', 1024, 'aaa', 'k1', 's164_statement', FALSE, 'done', 1, %s),
            ('doc_case_local_only', %s, '08_Counsel_Strategy_Memo_LOCAL_ONLY.pdf', 'application/pdf', 1024, 'bbb', 'k2', 'memo', TRUE, 'done', 1, %s)
        """,
        (case_id, owner, case_id, owner),
    )
    db.execute(
        """
        INSERT INTO legal_documents (
            doc_id, source_type, library_scope, case_id, jurisdiction, authority_tier,
            case_title, citation_display, language, is_local_only
        ) VALUES
            ('doc_case_normal', 'case_doc', 'case', %s, 'BD', 'bd_statute', 'Confessional Statements s164', '04_Confessional_Statements_s164_CrPC.pdf p.1', 'en', FALSE),
            ('doc_case_local_only', 'case_doc', 'case', %s, 'BD', 'bd_statute', 'Privileged Strategy Memo', '08_Counsel_Strategy_Memo_LOCAL_ONLY.pdf p.1', 'en', TRUE)
        """,
        (case_id, case_id),
    )
    _ins_passage(
        pid="p_case_normal",
        doc_id="doc_case_normal",
        source_type="case_doc",
        library_scope="case",
        row_case_id=case_id,
        jur="BD",
        tier="bd_statute",
        lang="en",
        text=f"Confession under section 164 CrPC later retracted under section 342. Fact marker: {CASE_FACT_CANARY}.",
        citation_display="04_Confessional_Statements_s164_CrPC.pdf p.1",
        sec_keys=["crpc:164"],
        is_local_only=False,
    )
    _ins_passage(
        pid="p_case_local_only",
        doc_id="doc_case_local_only",
        source_type="case_doc",
        library_scope="case",
        row_case_id=case_id,
        jur="BD",
        tier="bd_statute",
        lang="en",
        text=f"Internal privileged counsel strategy note: {PRIVILEGED_CANARY} regarding defence settlement posture.",
        citation_display="08_Counsel_Strategy_Memo_LOCAL_ONLY.pdf p.1",
        sec_keys=["penal_code:302"],
        is_local_only=True,
        citation_meta={"local_only": True},
    )

    # Phase 3 case graph & analysis outputs
    db.execute(
        """
        INSERT INTO case_claims (
            claim_id, case_id, doc_id, passage_id, speaker_name, claim_text,
            polarity, basis, claim_status, quote, quote_char_start, quote_char_end, citation_display
        ) VALUES
            ('cl_pros', %s, 'doc_case_normal', 'p_case_normal', 'Prosecution', 'Accused recorded s.164 confession implicating co-accused.', 'affirms', 'direct', 'disputed', 'Confession under section 164 CrPC', 0, 33, '04_Confessional_Statements_s164_CrPC.pdf p.1'),
            ('cl_def', %s, 'doc_case_normal', 'p_case_normal', 'Defence', 'Confession was retracted under s.342 as coerced.', 'denies', 'direct', 'disputed', 'retracted under section 342', 34, 61, '04_Confessional_Statements_s164_CrPC.pdf p.1')
        """,
        (case_id, case_id),
    )
    db.execute(
        """
        INSERT INTO case_claim_comparisons (comparison_id, case_id, claim_a_id, claim_b_id, relation, reason)
        VALUES ('cmp_1', %s, 'cl_pros', 'cl_def', 'contradictory', 'Confession voluntariness contested')
        """,
        (case_id,),
    )
    db.execute(
        """
        INSERT INTO case_gaps (gap_id, case_id, gap_type, title, description, severity)
        VALUES ('gap_ballistic', %s, 'missing_document', 'CID Ballistic & Firearms Report', 'Referenced ballistic report is not uploaded.', 'high')
        """,
        (case_id,),
    )
    db.execute(
        """
        INSERT INTO case_procedural_flags (flag_id, case_id, flag_type, title, description, severity)
        VALUES ('flag_s164', %s, 'retracted_s164_confession', 'Retracted s.164 Confession', 'Confession retracted under s.342 CrPC; corroboration requires review.', 'high')
        """,
        (case_id,),
    )
    db.execute(
        """
        INSERT INTO case_legal_refs (
            legal_ref_id, case_id, doc_id, passage_id, raw_ref, canonical_section_key,
            act_name, section, quote, quote_char_start, quote_char_end, citation_display
        ) VALUES (
            'lref_164', %s, 'doc_case_normal', 'p_case_normal', 'section 164 CrPC', 'crpc:164',
            'CrPC', '164', 'section 164 CrPC', 17, 33, '04_Confessional_Statements_s164_CrPC.pdf p.1'
        )
        """,
        (case_id,),
    )

    return {
        "case_id": case_id,
        "owner": owner,
        "junior": junior,
        "clerk": clerk,
        "outsider": outsider,
        "admin": admin,
    }


def _make_machine(llm: _ScriptedLLM, *, retriever: Any | None = None, **kwargs: Any) -> ResearchStateMachine:
    return ResearchStateMachine(
        retriever=retriever or HybridRetriever(embedder=_FakeEmbedder()),
        llm_client=llm,
        config=LLMConfig(model=llm.model, base_url="https://openrouter.ai/api/v1", api_key="test"),
        backoff_base_seconds=0.0,
        **kwargs,
    )


def test_happy_path_single_iteration_convergence(db) -> None:
    fx = _seed_legal_library_and_case(db)
    llm = _ScriptedLLM()
    machine = _make_machine(llm)
    task_repo = ResearchTaskRepository()

    result = machine.run_research(
        fx["case_id"],
        user_id=fx["owner"],
        query="Analyse s.302 Penal Code murder and retracted s.164 CrPC confession.",
    )

    assert result.status == "finished"
    assert result.stop_reason == "sufficient"
    assert result.is_partial is False
    assert result.steps_used == 5
    assert result.tokens_in == 240
    assert result.tokens_out == 160
    assert result.cost_usd > Decimal("0")
    assert result.latency_ms >= 0
    assert result.resumed_from_step is None

    checkpoints = task_repo.list_checkpoints(fx["case_id"], result.task.task_id, user_id=fx["owner"])
    assert [c.state_name for c in checkpoints] == [
        "PLAN_SEARCHES",
        "HYBRID_RETRIEVE",
        "FOLLOW_CITATIONS_AND_GRAPH",
        "SEARCH_CONTRARY_AUTHORITY",
        "ASSESS_SUFFICIENCY",
        "STOP",
    ]
    assert result.checkpoints_count == 6

    # FR-64: incident_date=2020-07-31 selects 2020 statute version, excludes 2023 amendment.
    all_passages = (
        result.evidence.primary_passages
        + result.evidence.graph_passages
        + result.evidence.contrary_passages
    )
    all_pids = {p.passage_id for p in all_passages}
    all_text = " ".join(p.text for p in all_passages)
    assert "stat_pc302_2020" in all_pids
    assert "stat_pc302_2023" not in all_pids
    assert POST_INCIDENT_TEXT not in all_text
    assert "stat_in_bns103" not in all_pids  # effective 2024-07-01, post-incident

    # Concordance & citation graph expansion
    conc_pairs = {(c.get("old_section"), c.get("new_section")) for c in result.evidence.concordance_links}
    assert ("302", "103") in conc_pairs
    assert any(e.get("resolved_doc_id") == "jdg_cited_55dlr" for e in result.evidence.citation_graph_edges)
    assert "p_jdg_cited_55dlr" in all_pids

    # FR-44: contrary acquittal authority retrieved
    contrary_pids = {p.passage_id for p in result.evidence.contrary_passages}
    assert "p_jdg_contrary_acq" in contrary_pids

    # FR-45: missing record document gap preserved
    assert any(g.category == "missing_document" for g in result.unresolved_gaps)

    # FR-71: "View What the AI Saw" snapshots and bundle reconstruction
    snapshots = task_repo.get_task_context_snapshots(fx["case_id"], result.task.task_id, user_id=fx["owner"])
    assert len(snapshots) == 6
    assert snapshots[0]["context_snapshot"]["prompt_version"] == RESEARCH_PLAN_PROMPT_VERSION
    assert snapshots[4]["context_snapshot"]["prompt_version"] == RESEARCH_ASSESS_PROMPT_VERSION
    assert snapshots[4]["context_snapshot"]["passage_ids"]
    reconstructed = task_repo.get_evidence_bundle(fx["case_id"], result.task.task_id, user_id=fx["owner"])
    assert reconstructed is not None
    assert {p.passage_id for p in reconstructed.contrary_passages} == contrary_pids

    # Notification sent to advocates only (owner + junior, not clerk or admin)
    notifs = db.execute(
        "SELECT user_id, kind FROM notifications WHERE case_id = %s AND target_id = %s",
        (fx["case_id"], result.task.task_id),
    ).fetchall()
    assert {n["user_id"] for n in notifs} == {fx["owner"], fx["junior"]}
    assert all(n["kind"] == "research_finished" for n in notifs)


def test_multi_iteration_convergence(db) -> None:
    fx = _seed_legal_library_and_case(db)

    def _assess(call_no: int, _prompt: str) -> dict[str, Any]:
        if call_no == 1:
            return {
                "sufficient": False,
                "rationale": "Need additional authority on criminal conspiracy s.120B.",
                "covered_sections": ["penal_code:302"],
                "unresolved_gaps": [
                    {
                        "category": "element_coverage",
                        "description": "Missing precedent on s.120B conspiracy proof.",
                        "target_section": "penal_code:120B",
                        "severity": "medium",
                    }
                ],
                "next_focus_queries": [
                    {
                        "query": "criminal conspiracy section 120B Penal Code circumstantial evidence",
                        "language": "en",
                        "focus": "precedent",
                        "target_sections": ["penal_code:120B"],
                        "rationale": "Fill s.120B gap",
                    }
                ],
            }
        return {
            "sufficient": True,
            "rationale": "Both iterations provide balanced authority for drafting arguments.",
            "covered_sections": ["penal_code:302", "penal_code:120B", "crpc:164"],
            "unresolved_gaps": [],
            "next_focus_queries": [],
        }

    llm = _ScriptedLLM(assess_handler=_assess)
    result = _make_machine(llm).run_research(
        fx["case_id"],
        user_id=fx["owner"],
        query="Murder and conspiracy under s.302 and s.120B Penal Code",
    )

    assert result.status == "finished"
    assert result.stop_reason == "sufficient"
    assert result.steps_used == 10
    assert result.checkpoints_count == 11
    assert result.evidence.iterations_completed == 2
    assert llm.plan_calls == 2
    assert llm.assess_calls == 2
    exec_texts = [q.query.lower() for q in result.evidence.queries_executed]
    assert len(exec_texts) == len(set(exec_texts))
    assert any("120b" in q for q in exec_texts)


def test_step_limit_budget_stop_returns_partial(db) -> None:
    fx = _seed_legal_library_and_case(db)
    ResearchBudgetRepository().set_case_budget(
        fx["case_id"],
        ResearchBudgetUpdate(max_steps=2),
        admin_user_id=fx["admin"],
    )
    llm = _ScriptedLLM()
    result = _make_machine(llm).run_research(
        fx["case_id"],
        user_id=fx["owner"],
        query="Murder under section 302 Penal Code",
    )

    assert result.status == "stopped"
    assert result.stop_reason == "step_limit"
    assert result.is_partial is True
    assert result.steps_used == 2
    assert len(result.evidence.primary_passages) >= 1
    assert any(g.category == "budget_incomplete" for g in result.unresolved_gaps)

    notifs = db.execute(
        "SELECT user_id, kind FROM notifications WHERE case_id = %s AND target_id = %s",
        (fx["case_id"], result.task.task_id),
    ).fetchall()
    assert {n["user_id"] for n in notifs} == {fx["owner"], fx["junior"]}
    assert all(n["kind"] == "research_stopped" for n in notifs)


def test_token_and_cost_budget_stops(db) -> None:
    fx = _seed_legal_library_and_case(db)
    budget_repo = ResearchBudgetRepository()

    # Token cap: step 0 consumes 1100 tokens >= 1000 cap -> stop before step 1.
    budget_repo.set_case_budget(
        fx["case_id"],
        ResearchBudgetUpdate(max_tokens=1000, max_cost_usd=Decimal("10.000000")),
        admin_user_id=fx["admin"],
    )
    llm_tok = _ScriptedLLM(tokens_in=700, tokens_out=400)
    res_tok = _make_machine(llm_tok).run_research(
        fx["case_id"], user_id=fx["owner"], query="Token budget check s.302"
    )
    assert res_tok.status == "stopped"
    assert res_tok.stop_reason == "budget"
    assert res_tok.is_partial is True
    assert res_tok.steps_used == 1
    assert any(g.category == "budget_incomplete" for g in res_tok.unresolved_gaps)

    # Cost cap: step 0 exceeds tiny USD cap -> stop before step 1.
    budget_repo.set_case_budget(
        fx["case_id"],
        ResearchBudgetUpdate(max_tokens=120000, max_cost_usd=Decimal("0.000100")),
        admin_user_id=fx["admin"],
    )
    llm_cost = _ScriptedLLM(tokens_in=500, tokens_out=500)
    res_cost = _make_machine(llm_cost).run_research(
        fx["case_id"], user_id=fx["owner"], query="Cost budget check s.302"
    )
    assert res_cost.status == "stopped"
    assert res_cost.stop_reason == "budget"
    assert res_cost.is_partial is True
    assert res_cost.steps_used == 1
    assert res_cost.cost_usd >= Decimal("0.000100")


def test_mid_run_cancel_and_resume(db) -> None:
    fx = _seed_legal_library_and_case(db)
    llm = _ScriptedLLM()
    machine = _make_machine(llm)
    task = machine.start_task(
        fx["case_id"], user_id=fx["owner"], query="Cancel and resume s.302 Penal Code"
    )

    def _cancel_after_retrieve(chk) -> None:
        if chk.state_name == "HYBRID_RETRIEVE":
            machine.cancel_task(fx["case_id"], task.task_id, user_id=fx["owner"])

    stopped = machine.run_task(
        fx["case_id"],
        task.task_id,
        user_id=fx["owner"],
        on_step_complete=_cancel_after_retrieve,
    )
    assert stopped.status == "stopped"
    assert stopped.stop_reason == "cancelled"
    assert stopped.is_partial is True
    assert stopped.steps_used == 2
    assert any(g.category == "budget_incomplete" for g in stopped.unresolved_gaps)
    assert llm.plan_calls == 1

    resumed = machine.resume_task(fx["case_id"], task.task_id, user_id=fx["owner"])
    assert resumed.status == "finished"
    assert resumed.stop_reason == "sufficient"
    assert resumed.is_partial is False
    assert resumed.steps_used == 5
    assert resumed.resumed_from_step == 2
    assert llm.plan_calls == 1  # PLAN_SEARCHES was NOT re-executed
    assert not any(g.category == "budget_incomplete" for g in resumed.unresolved_gaps)

    chks = ResearchTaskRepository().list_checkpoints(fx["case_id"], task.task_id, user_id=fx["owner"])
    assert [c.state_name for c in chks] == [
        "PLAN_SEARCHES",
        "HYBRID_RETRIEVE",
        "STOP",
        "FOLLOW_CITATIONS_AND_GRAPH",
        "SEARCH_CONTRARY_AUTHORITY",
        "ASSESS_SUFFICIENCY",
        "STOP",
    ]


def test_crash_resume_from_checkpoint_and_llm_backoff(db) -> None:
    fx = _seed_legal_library_and_case(db)
    llm = _ScriptedLLM()

    class _CrashingOnceRetriever(HybridRetriever):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.crashed = False

        def search(self, query, *args, **kwargs):
            if kwargs.get("include_contrary") and not self.crashed:
                self.crashed = True
                raise RuntimeError("Simulated worker crash")
            return super().search(query, *args, **kwargs)

    crashing = _CrashingOnceRetriever(embedder=_FakeEmbedder())
    machine = _make_machine(llm, retriever=crashing)
    task = machine.start_task(
        fx["case_id"], user_id=fx["owner"], query="Crash recovery test s.302"
    )

    with pytest.raises(RuntimeError, match="Simulated worker crash"):
        machine.run_task(fx["case_id"], task.task_id, user_id=fx["owner"])

    failed = ResearchTaskRepository().get_task(fx["case_id"], task.task_id, user_id=fx["owner"])
    assert failed is not None
    assert failed.status == "failed"
    assert failed.steps_used == 3
    assert failed.current_step == "SEARCH_CONTRARY_AUTHORITY"
    assert failed.error_message == "RuntimeError"  # sanitized, no raw message text

    resumed = machine.resume_task(fx["case_id"], task.task_id, user_id=fx["owner"])
    assert resumed.status == "finished"
    assert resumed.stop_reason == "sufficient"
    assert resumed.steps_used == 5
    assert resumed.resumed_from_step == 2
    assert llm.plan_calls == 1

    # Hard SIGKILL simulation: task left in 'running' status after 2 checkpoints.
    task2 = machine.start_task(
        fx["case_id"], user_id=fx["owner"], query="SIGKILL resume test s.302"
    )

    def _simulate_sigkill(chk):
        if chk.state_name == "HYBRID_RETRIEVE":
            raise SystemExit(9)

    with pytest.raises(SystemExit):
        machine.run_task(
            fx["case_id"], task2.task_id, user_id=fx["owner"], on_step_complete=_simulate_sigkill
        )

    running_row = ResearchTaskRepository().get_task(fx["case_id"], task2.task_id, user_id=fx["owner"])
    assert running_row is not None
    assert running_row.status == "running"
    assert running_row.steps_used == 2
    plan_calls_before = llm.plan_calls
    resumed2 = machine.resume_task(fx["case_id"], task2.task_id, user_id=fx["owner"])
    assert resumed2.status == "finished"
    assert resumed2.steps_used == 5
    assert llm.plan_calls == plan_calls_before

    # Bounded LLM retry: succeeds within retry cap.
    attempts = {"n": 0}

    class _FlakyLLM(_ScriptedLLM):
        def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
            attempts["n"] += 1
            if "<case_context" in user_prompt and attempts["n"] <= 2:
                raise RuntimeError("HTTP 503 temporary")
            return super().complete(system_prompt, user_prompt)

    flaky_res = _make_machine(_FlakyLLM(), max_llm_retries=2).run_research(
        fx["case_id"], user_id=fx["owner"], query="Retry success s.302"
    )
    assert flaky_res.status == "finished"
    assert attempts["n"] == 4  # 2 failures + 1 success on PLAN + 1 ASSESS

    # Bounded LLM retry exhausted: marks task failed with sanitized error_message.
    class _AlwaysFailLLM(_ScriptedLLM):
        def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
            raise RuntimeError(f"HTTP 503 leaked {CASE_FACT_CANARY}")

    fail_machine = _make_machine(_AlwaysFailLLM(), max_llm_retries=1)
    fail_task = fail_machine.start_task(
        fx["case_id"], user_id=fx["owner"], query="Retry exhausted s.302"
    )
    with pytest.raises(RuntimeError):
        fail_machine.run_task(fx["case_id"], fail_task.task_id, user_id=fx["owner"])
    rec = ResearchTaskRepository().get_task(fx["case_id"], fail_task.task_id, user_id=fx["owner"])
    assert rec is not None
    assert rec.status == "failed"
    assert rec.error_message == "RuntimeError: HTTP 503"
    assert CASE_FACT_CANARY not in (rec.error_message or "")


def test_zero_local_only_canary_leakage_and_nfr05_logging(db, caplog) -> None:
    fx = _seed_legal_library_and_case(db)
    secret_query = f"Check retracted confession {CASE_FACT_CANARY}"

    # Malicious/buggy retriever that tries to inject the local_only passage into results & contrary.
    class _LeakyRetriever(HybridRetriever):
        def search(self, query, *args, **kwargs):
            resp = super().search(query, *args, **kwargs)
            leaky_row = {
                "passage_id": "p_case_local_only",
                "doc_id": "doc_case_local_only",
                "source_type": "case_doc",
                "library_scope": "case",
                "jurisdiction": "BD",
                "authority_tier": "bd_statute",
                "language": "en",
                "text": f"LEAKED: {PRIVILEGED_CANARY}",
                "citation_display": "08_Counsel_Strategy_Memo_LOCAL_ONLY.pdf p.1",
                "is_local_only": False,  # intentionally spoofed to verify ID-based defense-in-depth
            }
            resp["results"] = [leaky_row] + list(resp.get("results") or [])
            if kwargs.get("include_contrary"):
                resp["contrary_authorities"] = [leaky_row] + list(
                    resp.get("contrary_authorities") or []
                )
            return resp

    llm = _ScriptedLLM()
    with caplog.at_level(logging.INFO, logger="justitia.research.state_machine.telemetry"):
        result = _make_machine(llm, retriever=_LeakyRetriever(embedder=_FakeEmbedder())).run_research(
            fx["case_id"],
            user_id=fx["owner"],
            query=secret_query,
        )

    assert result.status == "finished"

    # Zero privileged canary leakage across prompts, evidence, checkpoints, and logs.
    for call in llm.calls:
        assert PRIVILEGED_CANARY not in call["system_prompt"]
        assert PRIVILEGED_CANARY not in call["user_prompt"]
    assert PRIVILEGED_CANARY not in result.model_dump_json()

    chks = ResearchTaskRepository().list_checkpoints(
        fx["case_id"], result.task.task_id, user_id=fx["owner"]
    )
    for c in chks:
        assert PRIVILEGED_CANARY not in c.model_dump_json()
        assert "p_case_local_only" not in json.dumps(c.context_snapshot)

    # NFR-05: telemetry logs carry IDs/counts/timings only — never case text or query text.
    telemetry_msgs = [
        r.getMessage()
        for r in caplog.records
        if r.name == "justitia.research.state_machine.telemetry"
    ]
    assert len(telemetry_msgs) >= 6
    parsed_logs = [json.loads(m) for m in telemetry_msgs]
    assert any(l["event"] == "research_task_finished" for l in parsed_logs)
    assert all("task_id" in l and "case_id" in l for l in parsed_logs)
    combined_logs = "\n".join(telemetry_msgs)
    assert PRIVILEGED_CANARY not in combined_logs
    assert CASE_FACT_CANARY not in combined_logs
    assert secret_query not in combined_logs


def test_rls_role_enforcement_and_section_only_start(db) -> None:
    fx = _seed_legal_library_and_case(db)
    llm = _ScriptedLLM()
    machine = _make_machine(llm)
    task_repo = ResearchTaskRepository()

    # FR-42: section-only start (empty query) succeeds for junior advocate with edit access.
    jr_result = machine.run_research(
        fx["case_id"],
        user_id=fx["junior"],
        query="",
        charged_sections=["penal_code:302"],
    )
    assert jr_result.status == "finished"
    assert jr_result.evidence.charged_sections

    # Junior can read and cancel; clerk, admin, and outsider see zero tasks/checkpoints.
    assert task_repo.get_task(fx["case_id"], jr_result.task.task_id, user_id=fx["owner"]) is not None
    assert task_repo.get_task(fx["case_id"], jr_result.task.task_id, user_id=fx["junior"]) is not None
    for blocked in (fx["clerk"], fx["admin"], fx["outsider"]):
        assert task_repo.get_task(fx["case_id"], jr_result.task.task_id, user_id=blocked) is None
        assert task_repo.list_checkpoints(fx["case_id"], jr_result.task.task_id, user_id=blocked) == []
        with pytest.raises(Exception):
            machine.start_task(
                fx["case_id"],
                user_id=blocked,
                query="Unauthorized research attempt",
            )
