"""Milestone 4.4 verification: Single-Pass Critical Review & Escalation Hook (FR-49, 58, 60)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from decimal import Decimal
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
from psycopg import sql
from psycopg.rows import dict_row

from backend.db import connection
from backend.db.migrate import run_migrations
from backend.rag.grounding.rag_qa import LLMConfig, LLMResponse
from backend.research import (
    CRITICAL_REVIEW_PROMPT_VERSION,
    ArgumentCriticalReviewer,
    CaseArgumentRepository,
    CriticalReviewRepository,
    DisabledEscalationDecider,
    EscalationCandidate,
    EscalationDecision,
    LLMEscalationDecider,
    PremiseRefInput,
    ResearchEvidenceBundle,
    RetrievedPassageItem,
    build_default_escalation_decider,
    verify_argument_draft,
)

TEST_DB = f"justitia_m44_test_{os.getpid()}"
PRIVILEGED_CANARY = "CANARY_M44_PRIVILEGED_9182"
CASE_FACT_CANARY = "CASE_M44_FACT_7364"


def _with_db(url: str, name: str) -> str:
    return urlunsplit(urlsplit(url)._replace(path=f"/{name}"))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cfg(model: str = "google/gemini-2.5-flash") -> LLMConfig:
    return LLMConfig(model=model, base_url="https://openrouter.ai/api/v1", api_key="test")


class _ScriptedReviewLLM:
    def __init__(self, handler=None) -> None:
        self.handler = handler
        self.calls: list[dict[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt})
        if self.handler:
            payload = self.handler(user_prompt)
        else:
            payload = {
                "overall_support_label": "supports",
                "overall_confidence": 0.92,
                "review_notes": "Corroborated argument backed by applicable statute and direct record evidence.",
                "unsupported_assumptions": [],
                "weak_citations": [],
                "unaddressed_contrary": [],
                "claim_assessments": [
                    {
                        "claim_index": 0,
                        "support_label": "supports",
                        "confidence": 0.92,
                        "notes": "Directly grounded.",
                    }
                ],
            }
        return LLMResponse(
            content=json.dumps(payload),
            prompt_tokens=150,
            completion_tokens=90,
            total_tokens=240,
            stop_reason="stop",
            model="google/gemini-2.5-flash",
        )


class _SpyEscalationDecider:
    provider_name = "pplx-decider-1.3"
    enabled = True

    def __init__(self, return_label: str = "partially_supports") -> None:
        self.return_label = return_label
        self.calls: list[EscalationCandidate] = []

    def decide(self, candidate: EscalationCandidate) -> EscalationDecision:
        self.calls.append(candidate)
        return EscalationDecision(
            claim_index=candidate.claim_index,
            support_label=self.return_label,  # type: ignore[arg-type]
            confidence=0.88,
            rationale="Escalation review confirmed calibrated label.",
            provider=self.provider_name,
            model="pplx-decider-1.3",
            tokens_in=80,
            tokens_out=30,
            cost_usd=Decimal("0.000200"),
            applied=True,
        )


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
        conn.execute("SELECT pg_advisory_lock(hashtext('justitia_m44_test'))")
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
                     legal_documents, passages, legal_provisions, provision_versions
            CASCADE
            """
        )


@pytest.fixture
def db():
    with connection.admin_connection(autocommit=True) as conn:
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


def _seed_case_and_arguments(db) -> dict[str, Any]:
    owner = _make_user(db, "senior", "Senior Owner")
    junior = _make_user(db, "junior", "Junior Counsel")
    clerk = _make_user(db, "clerk", "Filing Clerk")
    outsider = _make_user(db, "senior", "Outside Advocate")
    admin = _make_user(db, "admin", "System Admin")
    case_id = "case_m44_sinha"

    db.execute(
        """
        INSERT INTO cases (
            case_id, name, incident_date, fir_date, charged_sections, jurisdiction, owner_user_id
        ) VALUES (%s, 'State v. Md. Liaqat Ali', '2020-07-31', '2020-08-06',
                  ARRAY['penal_code:302', 'crpc:164'], 'BD', %s)
        """,
        (case_id, owner),
    )
    for uid in (junior, clerk):
        db.execute("INSERT INTO case_members (case_id, user_id) VALUES (%s, %s)", (case_id, uid))

    db.execute(
        """
        INSERT INTO legal_provisions (
            provision_id, act_key, act_title, canonical_act, canonical_section_key,
            jurisdiction, authority_tier, unit, section, title
        ) VALUES
            ('penal_code_1860:s302', 'penal_code_1860', 'Penal Code, 1860', 'penal_code', 'penal_code:302', 'BD', 'bd_statute', 'section', '302', 'Punishment for murder')
        """
    )
    db.execute(
        """
        INSERT INTO provision_versions (version_id, provision_id, status, effective_from, effective_to)
        VALUES
            ('pc302_v2020', 'penal_code_1860:s302', 'in_force', '1860-10-06', '2022-12-31'),
            ('pc302_v2023', 'penal_code_1860:s302', 'amended', '2023-01-01', NULL)
        """
    )
    db.execute(
        """
        INSERT INTO case_documents (
            doc_id, case_id, filename, mime_type, file_size_bytes, sha256,
            storage_key, doc_type, local_only, status, page_count, uploaded_by
        ) VALUES
            ('doc_pmr', %s, '05_Post_Mortem.pdf', 'application/pdf', 1024, 'h1', 'k1', 'post_mortem_report', FALSE, 'done', 1, %s),
            ('doc_s164', %s, '04_Confessional_s164.pdf', 'application/pdf', 1024, 'h2', 'k2', 's164_statement', FALSE, 'done', 1, %s),
            ('doc_local', %s, '08_Strategy_LOCAL_ONLY.pdf', 'application/pdf', 1024, 'h3', 'k3', 'memo', TRUE, 'done', 1, %s)
        """,
        (case_id, owner, case_id, owner, case_id, owner),
    )

    pmr_text = "Post-mortem report confirms fatal firearm entry wound to chest."
    s164_text = f"Confession recorded under section 164 CrPC; later retracted under s.342. {CASE_FACT_CANARY}."
    local_text = f"Privileged counsel memo {PRIVILEGED_CANARY}."
    stat_text = "Section 302 Penal Code: Whoever commits murder shall be punished with death or life imprisonment."
    stat_2023_text = "Amended 2023 section 302 text not effective in 2020."
    contrary_text = "Retracted s.164 confession without independent corroboration cannot sustain conviction; accused acquitted."

    passages = [
        ("p_pmr", "doc_pmr", "case_doc", "case", case_id, "BD", "bd_statute", pmr_text, "05_Post_Mortem.pdf p.1", None, None, ["penal_code:302"], [], False),
        ("p_s164", "doc_s164", "case_doc", "case", case_id, "BD", "bd_statute", s164_text, "04_Confessional_s164.pdf p.1", None, None, ["crpc:164"], [], False),
        ("p_local", "doc_local", "case_doc", "case", case_id, "BD", "bd_statute", local_text, "08_Strategy_LOCAL_ONLY.pdf p.1", None, None, [], [], True),
        ("stat_pc302_2020", "penal_code_1860:s302", "statute", "shared_base", None, "BD", "bd_statute", stat_text, "Penal Code s.302 (2020)", "penal_code_1860:s302", "pc302_v2020", ["penal_code:302"], [], False),
        ("stat_pc302_2023", "penal_code_1860:s302", "statute", "shared_base", None, "BD", "bd_statute", stat_2023_text, "Penal Code s.302 (2023)", "penal_code_1860:s302", "pc302_v2023", ["penal_code:302"], [], False),
        ("p_contrary", "jdg_contrary", "judgment", "shared_base", None, "BD", "bd_hcd", contrary_text, "Alam v. State, 68 DLR (HCD) 45", None, None, ["crpc:164"], ["acquitted"], False),
    ]
    p_map: dict[str, dict[str, Any]] = {}
    for pid, did, stype, scope, cid, jur, tier, txt, disp, prov_id, ver_id, secs, tags, loc in passages:
        db.execute(
            """
            INSERT INTO passages (
                passage_id, doc_id, source_type, library_scope, case_id,
                jurisdiction, authority_tier, language, text, embed_text,
                source_record_id, source_field, char_start, char_end, text_sha256,
                chunk_index, token_count_est, chunk_role, is_authoritative_court_text,
                citation_display, citation_meta, provision_id, version_id,
                canonical_section_keys, doc_statute_keys, outcome_tags, year, is_local_only
            ) VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, 'en', %s, %s,
                %s, 'body', 0, %s, %s,
                0, 30, 'judgment_body', TRUE,
                %s, '{}'::jsonb, %s, %s,
                %s, %s, %s, 2020, %s
            )
            """,
            (pid, did, stype, scope, cid, jur, tier, txt, txt, pid, len(txt), _sha(txt), disp, prov_id, ver_id, secs, secs, tags, loc),
        )
        p_map[pid] = {
            "passage_id": pid,
            "doc_id": did,
            "source_type": stype,
            "jurisdiction": jur,
            "authority_tier": tier,
            "text": txt,
            "source_field": "body",
            "chunk_role": "judgment_body",
            "is_authoritative_court_text": True,
            "citation_display": disp,
            "provision_id": prov_id,
            "version_id": ver_id,
            "char_start": 0,
            "char_end": len(txt),
        }

    # Phase 3 claims & retracted s.164 flag
    db.execute(
        """
        INSERT INTO case_claims (
            claim_id, case_id, doc_id, passage_id, speaker_name, claim_text,
            polarity, basis, claim_status, quote, quote_char_start, quote_char_end, citation_display
        ) VALUES
            ('cl_pmr', %s, 'doc_pmr', 'p_pmr', 'Doctor', 'Fatal firearm chest wound caused death.', 'affirms', 'direct', 'admitted', 'fatal firearm entry wound to chest', 28, 62, '05_Post_Mortem.pdf p.1'),
            ('cl_s164_hearsay', %s, 'doc_s164', 'p_s164', 'Witness B', 'Heard confession was made.', 'affirms', 'hearsay', 'disputed', 'Confession recorded under section 164 CrPC', 0, 42, '04_Confessional_s164.pdf p.1')
        """,
        (case_id, case_id),
    )
    db.execute(
        """
        INSERT INTO case_procedural_flags (flag_id, case_id, flag_type, title, description, severity)
        VALUES ('flg_s164', %s, 'retracted_s164_confession', 'Retracted s.164 Confession', 'Confession retracted under s.342 CrPC.', 'high')
        """,
        (case_id,),
    )

    arg_repo = CaseArgumentRepository()
    ver = arg_repo.create_version(case_id, user_id=owner, trigger_kind="full_research")
    ver_meta = {
        "pc302_v2020": {"effective_from": "1860-10-06", "effective_to": "2022-12-31"},
        "pc302_v2023": {"effective_from": "2023-01-01", "effective_to": None},
    }

    # 1. Strong corroborated argument on penal_code:302 (should stay 'supports').
    strong_draft = verify_argument_draft(
        {
            "title": "Strong s.302 post-mortem foundation",
            "summary": "Prosecution submits direct post-mortem evidence establishes homicidal firearm death.",
            "charged_section": "penal_code:302",
            "claims": [
                {
                    "claim_text": "Direct post-mortem finding links death to chest firearm injury under s.302.",
                    "claim_type": "statutory_rule",
                    "support_label": "supports",
                    "citations": [
                        {"passage_id": "stat_pc302_2020", "quote": "Whoever commits murder shall be punished with death"},
                        {"passage_id": "p_pmr", "quote": "fatal firearm entry wound to chest"},
                    ],
                }
            ],
            "relies_on": [
                {"target_type": "claim", "target_id": "cl_pmr", "is_essential": True},
                {"target_type": "document", "target_id": "doc_pmr", "is_essential": True},
            ],
        },
        p_map,
        case_jurisdiction="BD",
        incident_date="2020-07-31",
        version_metadata_by_id=ver_meta,
    )
    strong_arg, _ = arg_repo.save_argument_and_links(
        case_id,
        user_id=owner,
        version_id=ver.version_id,
        task_id=None,
        side="prosecution",
        title=strong_draft["title"],
        summary=strong_draft["summary"],
        charged_section=strong_draft["charged_section"],
        statute_version_note=strong_draft["statute_version_note"],
        claims=strong_draft["claims"],
        support_label=strong_draft["support_label"],
        insufficient_material=strong_draft["insufficient_material"],
        context_snapshot={"user_written": False},
        relies_on=strong_draft["relies_on"],
        argument_id="arg_strong",
    )

    # 2. Weak argument relying solely on retracted s.164 confession + hearsay, ignoring contrary acquittal.
    weak_draft = verify_argument_draft(
        {
            "title": "Weak confession-only theory",
            "summary": "Prosecution relies on the s.164 confession alone.",
            "charged_section": "crpc:164",
            "claims": [
                {
                    "claim_text": "Recorded s.164 confession alone sustains conviction.",
                    "claim_type": "legal_holding",
                    "support_label": "supports",
                    "citations": [
                        {"passage_id": "p_s164", "quote": "Confession recorded under section 164 CrPC"},
                    ],
                }
            ],
            "relies_on": [
                {"target_type": "claim", "target_id": "cl_s164_hearsay", "is_essential": True},
                {"target_type": "document", "target_id": "doc_s164", "is_essential": True},
            ],
        },
        p_map,
        case_jurisdiction="BD",
        incident_date="2020-07-31",
        version_metadata_by_id=ver_meta,
    )
    weak_arg, _ = arg_repo.save_argument_and_links(
        case_id,
        user_id=owner,
        version_id=ver.version_id,
        task_id=None,
        side="prosecution",
        title=weak_draft["title"],
        summary=weak_draft["summary"],
        charged_section=weak_draft["charged_section"],
        statute_version_note=weak_draft["statute_version_note"],
        claims=weak_draft["claims"],
        support_label=weak_draft["support_label"],
        insufficient_material=weak_draft["insufficient_material"],
        context_snapshot={"user_written": False},
        relies_on=weak_draft["relies_on"],
        argument_id="arg_weak",
    )

    # 3. Zero-citation insufficient_material argument (must NEVER be upgraded or escalated).
    insuff_arg, _ = arg_repo.save_argument_and_links(
        case_id,
        user_id=owner,
        version_id=ver.version_id,
        task_id=None,
        side="prosecution",
        title="Unverified argument",
        summary="Insufficient verified material.",
        charged_section="penal_code:302",
        statute_version_note=None,
        claims=[
            {
                "claim_text": "Unverified assertion.",
                "claim_type": "legal_holding",
                "support_label": "does_not_support",
                "is_supported": False,
                "unsupported": True,
                "flags": ["unsupported_no_verified_citations"],
                "verified_citations": [],
                "rejected_citations": [{"passage_id": "bad_pid", "rejection_reason": "passage_not_in_context"}],
            }
        ],
        support_label="does_not_support",
        insufficient_material=True,
        context_snapshot={"user_written": False},
        relies_on=[],
        argument_id="arg_insuff",
    )

    evidence = ResearchEvidenceBundle(
        task_id="t_dummy",
        case_id=case_id,
        query="Test review",
        charged_sections=["penal_code:302", "crpc:164"],
        contrary_passages=[
            RetrievedPassageItem(
                passage_id="p_contrary",
                doc_id="jdg_contrary",
                source_type="judgment",
                jurisdiction="BD",
                authority_tier="bd_hcd",
                citation_display="Alam v. State, 68 DLR (HCD) 45",
                canonical_section_keys=["crpc:164"],
                outcome_tags=["acquitted"],
                text=contrary_text,
                retrieval_origin="contrary",
                contrary_polarity="relief",
            )
        ],
    )

    return {
        "case_id": case_id,
        "version_id": ver.version_id,
        "owner": owner,
        "junior": junior,
        "clerk": clerk,
        "outsider": outsider,
        "admin": admin,
        "strong_id": strong_arg.argument_id,
        "weak_id": weak_arg.argument_id,
        "insuff_id": insuff_arg.argument_id,
        "evidence": evidence,
        "passages": p_map,
    }


def test_strong_argument_stays_supports_and_weak_argument_downgraded(db) -> None:
    fx = _seed_case_and_arguments(db)
    llm = _ScriptedReviewLLM()
    reviewer = ArgumentCriticalReviewer(
        llm_client=llm,
        config=_cfg(),
        escalation_decider=DisabledEscalationDecider(),
        backoff_base_seconds=0.0,
    )

    res = reviewer.review_version(
        fx["case_id"],
        user_id=fx["owner"],
        version_id=fx["version_id"],
        evidence=fx["evidence"],
    )
    assert res.arguments_reviewed == 3
    by_id = {o.review.argument_id: o for o in res.outcomes}

    # Strong argument stays 'supports' with zero downgrade.
    strong = by_id[fx["strong_id"]]
    assert strong.calibrated_support_label == "supports"
    assert strong.downgraded is False
    assert strong.review.escalated is False
    assert strong.review.context_snapshot["prompt_version"] == CRITICAL_REVIEW_PROMPT_VERSION
    assert "p_pmr" in strong.review.context_snapshot["cited_passage_ids"]

    # Weak retracted-confession + hearsay argument downgraded with explicit flags.
    weak = by_id[fx["weak_id"]]
    assert weak.previous_support_label == "supports"
    assert weak.calibrated_support_label == "partially_supports"
    assert weak.downgraded is True
    assert any("retracted s.164" in a["description"].lower() for a in weak.review.unsupported_assumptions)
    assert any("hearsay" in a["description"].lower() for a in weak.review.unsupported_assumptions)
    assert any(uc["passage_id"] == "p_contrary" for uc in weak.review.unaddressed_contrary)

    # Calibrated support_label synced to case_arguments; impact_status left untouched (no premature notify).
    arg_repo = CaseArgumentRepository()
    weak_db = arg_repo.get_argument(fx["case_id"], fx["weak_id"], user_id=fx["owner"])
    assert weak_db is not None
    assert weak_db.argument.support_label == "partially_supports"
    assert weak_db.argument.impact_status == "unaffected"
    notifs = db.execute("SELECT count(*) AS cnt FROM notifications WHERE case_id = %s", (fx["case_id"],)).fetchone()["cnt"]
    assert notifs == 0


def test_reviewer_cannot_upgrade_failed_citation_or_nfr08_claims(db) -> None:
    fx = _seed_case_and_arguments(db)

    # Malicious/overconfident LLM tries to mark insufficient_material argument 'supports' with verdict phrasing.
    def _bad_review(_prompt: str) -> dict[str, Any]:
        return {
            "overall_support_label": "supports",
            "overall_confidence": 0.99,
            "review_notes": "The accused must be convicted; 90% chance of conviction.",
            "unsupported_assumptions": [],
            "weak_citations": [],
            "unaddressed_contrary": [],
            "claim_assessments": [
                {"claim_index": 0, "support_label": "supports", "confidence": 0.99, "notes": "Upgrade attempt"}
            ],
        }

    spy = _SpyEscalationDecider(return_label="supports")
    reviewer = ArgumentCriticalReviewer(
        llm_client=_ScriptedReviewLLM(handler=_bad_review),
        config=_cfg(),
        escalation_decider=spy,
        backoff_base_seconds=0.0,
    )
    out = reviewer.review_argument(
        fx["case_id"], fx["insuff_id"], user_id=fx["owner"], evidence=fx["evidence"]
    )
    assert out.calibrated_support_label == "does_not_support"
    assert out.review.support_label == "does_not_support"
    assert "must be convicted" not in out.review.review_notes.lower()
    assert "90% chance" not in out.review.review_notes.lower()
    assert out.review.context_snapshot["nfr08_flags"]
    assert len(spy.calls) == 0  # Zero-citation claim never escalated.


def test_escalation_decider_triggers_only_on_qualifying_claims(db) -> None:
    fx = _seed_case_and_arguments(db)
    spy = _SpyEscalationDecider(return_label="partially_supports")
    reviewer = ArgumentCriticalReviewer(
        llm_client=_ScriptedReviewLLM(),
        config=_cfg(),
        escalation_decider=spy,
        escalation_confidence_threshold=0.75,
        backoff_base_seconds=0.0,
    )
    res = reviewer.review_version(
        fx["case_id"],
        user_id=fx["owner"],
        version_id=fx["version_id"],
        evidence=fx["evidence"],
    )

    # Strong uncontested high-confidence claim and zero-citation insufficient claim NOT escalated.
    escalated_arg_ids = {c.argument_id for c in spy.calls}
    assert escalated_arg_ids == {fx["weak_id"]}
    assert res.escalated_count == 1

    weak_review = CriticalReviewRepository().get_latest_review(
        fx["case_id"], fx["weak_id"], user_id=fx["owner"]
    )
    assert weak_review is not None
    assert weak_review.escalated is True
    assert weak_review.escalation_provider == "pplx-decider-1.3"
    assert weak_review.escalation_verdict is not None
    assert weak_review.escalation_verdict["provider"] == "pplx-decider-1.3"

    strong_review = CriticalReviewRepository().get_latest_review(
        fx["case_id"], fx["strong_id"], user_id=fx["owner"]
    )
    assert strong_review is not None
    assert strong_review.escalated is False


def test_llm_escalation_decider_adapter_and_env_factory(db, monkeypatch) -> None:
    monkeypatch.delenv("ESCALATION_DECIDER_ENABLED", raising=False)
    default_dec = build_default_escalation_decider()
    assert isinstance(default_dec, DisabledEscalationDecider)
    assert default_dec.enabled is False

    monkeypatch.setenv("ESCALATION_DECIDER_ENABLED", "true")
    monkeypatch.setenv("ESCALATION_DECIDER_PROVIDER", "pplx-decider-1.3")

    class _EscLLM:
        def complete(self, _sys: str, _usr: str) -> LLMResponse:
            return LLMResponse(
                content=json.dumps(
                    {
                        "support_label": "does_not_support",
                        "confidence": 0.91,
                        "rationale": "The accused is guilty of murder.",
                    }
                ),
                prompt_tokens=60,
                completion_tokens=20,
                total_tokens=80,
                model="pplx-decider-1.3",
            )

    enabled_dec = build_default_escalation_decider(llm_client=_EscLLM(), config=_cfg("pplx-decider-1.3"))
    assert isinstance(enabled_dec, LLMEscalationDecider)
    assert enabled_dec.provider_name == "pplx-decider-1.3"

    cand = EscalationCandidate(
        case_id="c1",
        argument_id="a1",
        side="prosecution",
        claim_index=0,
        claim_text="Claim under scrutiny",
        current_support_label="partially_supports",
        reviewer_confidence=0.6,
        trigger_reasons=["partially_supports", "low_confidence"],
    )
    dec = enabled_dec.decide(cand)
    assert dec.applied is True
    assert dec.support_label == "does_not_support"
    assert dec.cost_usd > Decimal("0")
    assert "is guilty of" not in dec.rationale.lower()  # NFR-08 neutralized


def test_rls_isolation_local_only_and_nfr05_telemetry(db, caplog) -> None:
    fx = _seed_case_and_arguments(db)
    llm = _ScriptedReviewLLM()
    reviewer = ArgumentCriticalReviewer(llm_client=llm, config=_cfg(), backoff_base_seconds=0.0)

    with caplog.at_level(logging.INFO, logger="justitia.research.reviewer.telemetry"):
        reviewer.review_argument(
            fx["case_id"], fx["weak_id"], user_id=fx["owner"], evidence=fx["evidence"]
        )

    # Zero privileged canary leakage in prompts or persisted review.
    for call in llm.calls:
        assert PRIVILEGED_CANARY not in call["system_prompt"]
        assert PRIVILEGED_CANARY not in call["user_prompt"]

    rev_repo = CriticalReviewRepository()
    owner_revs = rev_repo.list_reviews(fx["case_id"], user_id=fx["owner"])
    assert len(owner_revs) == 1
    assert PRIVILEGED_CANARY not in owner_revs[0].model_dump_json()

    # Junior can read; Clerk, Admin, and Outsider blocked by forced RLS.
    assert len(rev_repo.list_reviews(fx["case_id"], user_id=fx["junior"])) == 1
    for blocked in (fx["clerk"], fx["admin"], fx["outsider"]):
        assert rev_repo.list_reviews(fx["case_id"], user_id=blocked) == []

    # NFR-05: telemetry logs metadata only (no case text).
    tlogs = [r.getMessage() for r in caplog.records if r.name == "justitia.research.reviewer.telemetry"]
    assert len(tlogs) == 1
    parsed = json.loads(tlogs[0])
    assert parsed["event"] == "argument_reviewed"
    assert parsed["arguments_reviewed"] == 1
    assert PRIVILEGED_CANARY not in tlogs[0]
    assert CASE_FACT_CANARY not in tlogs[0]


def test_single_argument_review_subset_for_m45(db) -> None:
    fx = _seed_case_and_arguments(db)
    llm = _ScriptedReviewLLM()
    reviewer = ArgumentCriticalReviewer(llm_client=llm, config=_cfg(), backoff_base_seconds=0.0)
    res = reviewer.review_version(
        fx["case_id"],
        user_id=fx["owner"],
        version_id=fx["version_id"],
        argument_ids=[fx["strong_id"]],
        evidence=fx["evidence"],
    )
    assert res.arguments_reviewed == 1
    assert [o.review.argument_id for o in res.outcomes] == [fx["strong_id"]]
    assert len(llm.calls) == 1
