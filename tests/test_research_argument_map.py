"""Milestone 4.5 verification: Argument Map, <1s Premise Exclusion, Incremental Re-Check & Diffs."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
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
    INCREMENTAL_RECHECK_PROMPT_VERSION,
    ArgumentCriticalReviewer,
    ArgumentMapService,
    CaseArgumentRepository,
    CriticalReviewRepository,
    DisabledEscalationDecider,
    verify_argument_draft,
)

TEST_DB = f"justitia_m45_test_{os.getpid()}"
PRIVILEGED_CANARY = "CANARY_M45_PRIVILEGED_8811"
CASE_FACT_CANARY = "CASE_M45_FACT_4499"


def _with_db(url: str, name: str) -> str:
    return urlunsplit(urlsplit(url)._replace(path=f"/{name}"))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cfg() -> LLMConfig:
    return LLMConfig(model="google/gemini-2.5-flash", base_url="https://openrouter.ai/api/v1", api_key="test")


class _SpyLLM:
    def __init__(self, handler) -> None:
        self.handler = handler
        self.calls: list[dict[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt})
        payload = self.handler(user_prompt)
        return LLMResponse(
            content=json.dumps(payload),
            prompt_tokens=120,
            completion_tokens=80,
            total_tokens=200,
            stop_reason="stop",
            model="google/gemini-2.5-flash",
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
        conn.execute("SELECT pg_advisory_lock(hashtext('justitia_m45_test'))")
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


def _seed_major_sinha_map_fixture(db) -> dict[str, Any]:
    owner = _make_user(db, "senior", "Senior Owner")
    junior = _make_user(db, "junior", "Junior Counsel")
    clerk = _make_user(db, "clerk", "Filing Clerk")
    outsider = _make_user(db, "senior", "Outside Advocate")
    admin = _make_user(db, "admin", "System Admin")
    case_id = "case_m45_sinha"

    db.execute(
        """
        INSERT INTO cases (
            case_id, name, incident_date, fir_date, charged_sections, jurisdiction, owner_user_id
        ) VALUES (%s, 'State v. Md. Liaqat Ali (Map E2E)', '2020-07-31', '2020-08-06',
                  ARRAY['penal_code:302', 'crpc:164'], 'BD', %s)
        """,
        (case_id, owner),
    )
    for uid in (junior, clerk):
        db.execute("INSERT INTO case_members (case_id, user_id) VALUES (%s, %s)", (case_id, uid))

    db.execute(
        """
        INSERT INTO case_documents (
            doc_id, case_id, filename, mime_type, file_size_bytes, sha256,
            storage_key, doc_type, local_only, status, page_count, uploaded_by
        ) VALUES
            ('doc_s164', %s, '04_Confessional_Statements_s164_CrPC.pdf', 'application/pdf', 1024, 'a1', 'k1', 's164_statement', FALSE, 'done', 1, %s),
            ('doc_pmr', %s, '05_Post_Mortem_and_Inquest_Report.pdf', 'application/pdf', 1024, 'a2', 'k2', 'post_mortem_report', FALSE, 'done', 1, %s),
            ('doc_eyewit', %s, '03_Witness_Statements_s161_CrPC.pdf', 'application/pdf', 1024, 'a3', 'k3', 's161_statement', FALSE, 'done', 1, %s),
            ('doc_local', %s, '08_Counsel_Strategy_Memo_LOCAL_ONLY.pdf', 'application/pdf', 1024, 'a4', 'k4', 'memo', TRUE, 'done', 1, %s)
        """,
        (case_id, owner, case_id, owner, case_id, owner, case_id, owner),
    )

    t_s164 = f"Confession recorded under section 164 CrPC implicating co-accused. {CASE_FACT_CANARY}."
    t_pmr = "Post-mortem report confirms fatal firearm chest wound causing hemorrhagic shock."
    t_eyewit = "Eyewitness observed inspector firing directly at victim at Shamlapur checkpoint."
    t_local = f"Privileged counsel strategy memo {PRIVILEGED_CANARY}."

    p_map: dict[str, dict[str, Any]] = {}
    for pid, did, txt, disp, loc in (
        ("p_s164", "doc_s164", t_s164, "04_Confessional_Statements_s164_CrPC.pdf p.1", False),
        ("p_pmr", "doc_pmr", t_pmr, "05_Post_Mortem_and_Inquest_Report.pdf p.1", False),
        ("p_eyewit", "doc_eyewit", t_eyewit, "03_Witness_Statements_s161_CrPC.pdf p.1", False),
        ("p_local", "doc_local", t_local, "08_Counsel_Strategy_Memo_LOCAL_ONLY.pdf p.1", True),
    ):
        db.execute(
            """
            INSERT INTO passages (
                passage_id, doc_id, source_type, library_scope, case_id,
                jurisdiction, authority_tier, language, text, embed_text,
                source_record_id, source_field, char_start, char_end, text_sha256,
                chunk_index, token_count_est, chunk_role, is_authoritative_court_text,
                citation_display, citation_meta, year, is_local_only
            ) VALUES (
                %s, %s, 'case_doc', 'case', %s,
                'BD', 'bd_statute', 'en', %s, %s,
                %s, 'body', 0, %s, %s,
                0, 30, 'judgment_body', TRUE,
                %s, '{}'::jsonb, 2020, %s
            )
            """,
            (pid, did, case_id, txt, txt, pid, len(txt), _sha(txt), disp, loc),
        )
        p_map[pid] = {
            "passage_id": pid,
            "doc_id": did,
            "source_type": "case_doc",
            "jurisdiction": "BD",
            "authority_tier": "bd_statute",
            "text": txt,
            "source_field": "body",
            "chunk_role": "judgment_body",
            "is_authoritative_court_text": True,
            "citation_display": disp,
            "char_start": 0,
            "char_end": len(txt),
        }

    db.execute(
        """
        INSERT INTO case_claims (
            claim_id, case_id, doc_id, passage_id, speaker_name, claim_text,
            polarity, basis, claim_status, quote, quote_char_start, quote_char_end, citation_display
        ) VALUES
            ('cl_s164', %s, 'doc_s164', 'p_s164', 'Co-accused', 'Confession recorded under s.164 CrPC.', 'affirms', 'direct', 'disputed', 'Confession recorded under section 164 CrPC', 0, 42, '04_Confessional_Statements_s164_CrPC.pdf p.1'),
            ('cl_pmr', %s, 'doc_pmr', 'p_pmr', 'Doctor', 'Fatal firearm wound caused death.', 'affirms', 'direct', 'admitted', 'fatal firearm chest wound', 28, 53, '05_Post_Mortem_and_Inquest_Report.pdf p.1'),
            ('cl_eyewit', %s, 'doc_eyewit', 'p_eyewit', 'Witness A', 'Observed shooting at checkpoint.', 'affirms', 'direct', 'alleged', 'Eyewitness observed inspector firing directly', 0, 45, '03_Witness_Statements_s161_CrPC.pdf p.1')
        """,
        (case_id, case_id, case_id),
    )
    db.execute(
        """
        INSERT INTO case_evidence_items (
            evidence_id, case_id, doc_id, passage_id, name, evidence_type,
            quote, quote_char_start, quote_char_end, citation_display
        ) VALUES
            ('ev_s164', %s, 'doc_s164', 'p_s164', 's.164 Confession Statement', 'confession', 'Confession recorded under section 164 CrPC', 0, 42, '04_Confessional_Statements_s164_CrPC.pdf p.1'),
            ('ev_pmr', %s, 'doc_pmr', 'p_pmr', 'Post-Mortem Report', 'post_mortem_report', 'fatal firearm chest wound', 28, 53, '05_Post_Mortem_and_Inquest_Report.pdf p.1'),
            ('ev_eyewit', %s, 'doc_eyewit', 'p_eyewit', 'Eyewitness Statement', 'statement', 'Eyewitness observed inspector firing directly', 0, 45, '03_Witness_Statements_s161_CrPC.pdf p.1')
        """,
        (case_id, case_id, case_id),
    )

    arg_repo = CaseArgumentRepository()
    v1 = arg_repo.create_version(case_id, user_id=owner, trigger_kind="full_research")

    def _save_verified(arg_id: str, side: str, title: str, sec: str, claims: list[dict], relies: list[dict]) -> None:
        v = verify_argument_draft(
            {
                "title": title,
                "summary": title,
                "charged_section": sec,
                "claims": claims,
                "relies_on": relies,
            },
            p_map,
            case_jurisdiction="BD",
            incident_date="2020-07-31",
        )
        arg_repo.save_argument_and_links(
            case_id,
            user_id=owner,
            version_id=v1.version_id,
            task_id=None,
            side=side,  # type: ignore[arg-type]
            title=v["title"],
            summary=v["summary"],
            charged_section=v["charged_section"],
            statute_version_note=v["statute_version_note"],
            claims=v["claims"],
            support_label=v["support_label"],
            insufficient_material=v["insufficient_material"],
            context_snapshot={"user_written": False},
            relies_on=v["relies_on"],
            argument_id=arg_id,
        )

    # 1. Confession-only prosecution argument -> compromised when doc_s164 excluded
    _save_verified(
        "arg_pros_s164",
        "prosecution",
        "Prosecution confession-only theory",
        "crpc:164",
        [
            {
                "claim_text": "s.164 confession implicates co-accused.",
                "claim_type": "factual",
                "support_label": "supports",
                "citations": [{"passage_id": "p_s164", "quote": "Confession recorded under section 164 CrPC"}],
            }
        ],
        [
            {"target_type": "document", "target_id": "doc_s164", "is_essential": True},
            {"target_type": "claim", "target_id": "cl_s164", "is_essential": True},
            {"target_type": "evidence", "target_id": "ev_s164", "is_essential": True},
        ],
    )

    # 2. Mixed prosecution argument (s.164 + independent eyewitness) -> weakened
    _save_verified(
        "arg_pros_mixed",
        "prosecution",
        "Prosecution mixed eyewitness and confession theory",
        "penal_code:302",
        [
            {
                "claim_text": "Confession and eyewitness account corroborate shooting.",
                "claim_type": "factual",
                "support_label": "supports",
                "citations": [
                    {"passage_id": "p_s164", "quote": "Confession recorded under section 164 CrPC"},
                    {"passage_id": "p_eyewit", "quote": "Eyewitness observed inspector firing directly"},
                ],
            }
        ],
        [
            {"target_type": "document", "target_id": "doc_s164", "is_essential": False},
            {"target_type": "document", "target_id": "doc_eyewit", "is_essential": True},
            {"target_type": "evidence", "target_id": "ev_eyewit", "is_essential": True},
        ],
    )

    # 3. Independent post-mortem argument -> unaffected
    _save_verified(
        "arg_pros_pmr",
        "prosecution",
        "Post-mortem firearm cause of death",
        "penal_code:302",
        [
            {
                "claim_text": "Fatal chest firearm wound caused death.",
                "claim_type": "factual",
                "support_label": "supports",
                "citations": [{"passage_id": "p_pmr", "quote": "fatal firearm chest wound"}],
            }
        ],
        [
            {"target_type": "document", "target_id": "doc_pmr", "is_essential": True},
            {"target_type": "claim", "target_id": "cl_pmr", "is_essential": True},
            {"target_type": "evidence", "target_id": "ev_pmr", "is_essential": True},
        ],
    )

    # 4. Defence counter to confession-only -> weakened via COUNTERS propagation
    _save_verified(
        "arg_def_s164",
        "defence",
        "Defence challenge to confession voluntariness",
        "crpc:164",
        [
            {
                "claim_text": "Retracted confession requires caution.",
                "claim_type": "factual",
                "support_label": "supports",
                "citations": [{"passage_id": "p_s164", "quote": "Confession recorded under section 164 CrPC"}],
            }
        ],
        [{"target_type": "document", "target_id": "doc_s164", "is_essential": True}],
    )

    # 5. Independent defence counter to post-mortem -> unaffected
    _save_verified(
        "arg_def_pmr",
        "defence",
        "Defence forensic scrutiny of post-mortem",
        "penal_code:302",
        [
            {
                "claim_text": "Post-mortem report does not identify shooter.",
                "claim_type": "factual",
                "support_label": "supports",
                "citations": [{"passage_id": "p_pmr", "quote": "Post-mortem report confirms fatal firearm chest wound"}],
            }
        ],
        [{"target_type": "document", "target_id": "doc_pmr", "is_essential": True}],
    )

    arg_repo.add_counter_links(
        case_id,
        v1.version_id,
        [("arg_def_s164", "arg_pros_s164"), ("arg_def_pmr", "arg_pros_pmr")],
        user_id=owner,
    )

    # Seed an existing review on untouched PMR argument to verify review cloning into v2.
    CriticalReviewRepository().save_review_and_update_argument(
        case_id,
        user_id=owner,
        argument_id="arg_pros_pmr",
        version_id=v1.version_id,
        support_label="supports",
        insufficient_material=False,
        updated_claims=arg_repo.get_argument(case_id, "arg_pros_pmr", user_id=owner).argument.claims,
        unsupported_assumptions=[],
        weak_citations=[],
        unaddressed_contrary=[],
        review_notes="PMR verified in v1.",
        reviewer_model="google/gemini-2.5-flash",
        escalated=False,
        escalation_provider=None,
        escalation_verdict=None,
        context_snapshot={"version": "v1"},
    )

    return {
        "case_id": case_id,
        "v1_id": v1.version_id,
        "owner": owner,
        "junior": junior,
        "clerk": clerk,
        "outsider": outsider,
        "admin": admin,
    }


def test_argument_map_graph_and_premise_overlay(db) -> None:
    fx = _seed_major_sinha_map_fixture(db)
    svc = ArgumentMapService(config=_cfg(), backoff_base_seconds=0.0)

    amap = svc.get_argument_map(fx["case_id"], user_id=fx["owner"])
    assert amap.version.version_number == 1
    assert len(amap.arguments) == 5
    premise_ids = {p.premise_id for p in amap.premises}
    assert {"doc_s164", "doc_pmr", "doc_eyewit", "cl_s164", "ev_pmr"} <= premise_ids
    assert "doc_local" not in premise_ids
    assert "p_local" not in premise_ids

    # FR-53: disputing or excluding an argument directly must fail.
    with pytest.raises(ValueError, match="Arguments cannot be disputed"):
        svc.dispute_premise(fx["case_id"], "arg_pros_s164", user_id=fx["owner"])

    # FR-53: link correction adds and removes premise link cleanly.
    added = svc.correct_argument_link(
        fx["case_id"],
        "arg_pros_pmr",
        rel_type="RELIES_ON",
        target_type="document",
        target_id="doc_eyewit",
        action="add",
        note="Eyewitness corroborates PMR",
        user_id=fx["junior"],
    )
    assert any(l.target_id == "doc_eyewit" for l in added.links)
    removed = svc.correct_argument_link(
        fx["case_id"],
        "arg_pros_pmr",
        rel_type="RELIES_ON",
        target_type="document",
        target_id="doc_eyewit",
        action="remove",
        user_id=fx["junior"],
    )
    assert not any(l.target_id == "doc_eyewit" for l in removed.links)


def test_exclude_s164_confessions_sub_second_impact_and_notifications(db) -> None:
    fx = _seed_major_sinha_map_fixture(db)
    svc = ArgumentMapService(config=_cfg(), backoff_base_seconds=0.0)

    # Zero LLM calls: llm_client is None and would fail if invoked.
    t0 = time.perf_counter()
    impact = svc.exclude_premise(
        fx["case_id"],
        "doc_s164",
        user_id=fx["owner"],
        reason="Retracted under s.342 CrPC",
    )
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 1.0
    assert impact.elapsed_ms < 1000.0
    assert impact.premise_type == "document"
    assert {"doc_s164", "p_s164", "cl_s164", "ev_s164"} <= set(impact.expanded_affected_premise_ids)

    by_id = {im.argument_id: im for im in impact.impacts}
    assert by_id["arg_pros_s164"].impact_status == "compromised"
    assert by_id["arg_pros_mixed"].impact_status == "weakened"
    rem_mixed = {r["target_id"] for r in by_id["arg_pros_mixed"].remaining_independent_premises}
    assert "doc_eyewit" in rem_mixed
    assert by_id["arg_def_s164"].impact_status == "compromised"
    assert by_id["arg_pros_pmr"].impact_status == "unaffected"
    assert by_id["arg_def_pmr"].impact_status == "unaffected"

    # Migration 013 trigger notified advocates ({owner, junior}) only, not clerk/admin.
    notifs = db.execute(
        "SELECT user_id, kind, target_id FROM notifications WHERE case_id = %s",
        (fx["case_id"],),
    ).fetchall()
    assert {n["user_id"] for n in notifs} == {fx["owner"], fx["junior"]}
    assert all(n["kind"] == "arguments_flagged" for n in notifs)
    assert "arg_pros_s164" in {n["target_id"] for n in notifs}
    assert "arg_pros_pmr" not in {n["target_id"] for n in notifs}

    # Restoring doc_s164 resets all arguments back to 'unaffected'.
    restored = svc.restore_premise(fx["case_id"], "doc_s164", user_id=fx["owner"])
    assert restored.compromised_argument_ids == []
    assert restored.weakened_argument_ids == []
    assert len(restored.unaffected_argument_ids) == 5


def test_sub_second_benchmark_large_argument_graph(db) -> None:
    fx = _seed_major_sinha_map_fixture(db)
    arg_repo = CaseArgumentRepository()
    ver_id = fx["v1_id"]

    # Seed 60 additional arguments + 120 links + multi-hop transitive RELIES_ON -> argument chain.
    prev_arg_id: str | None = None
    for i in range(60):
        aid = f"arg_bench_{i:02d}"
        relies = []
        if i == 0:
            relies.append({"target_type": "document", "target_id": "doc_s164", "is_essential": True})
        elif i < 5:
            # Multi-hop chain: arg_bench_4 -> arg_bench_3 -> ... -> arg_bench_0 -> doc_s164
            pass
        else:
            relies.append({"target_type": "document", "target_id": "doc_pmr", "is_essential": True})
            relies.append({"target_type": "claim", "target_id": "cl_pmr", "is_essential": False})
        arg_repo.save_argument_and_links(
            fx["case_id"],
            user_id=fx["owner"],
            version_id=ver_id,
            task_id=None,
            side="prosecution" if i % 2 == 0 else "defence",
            title=f"Bench argument {i}",
            summary=f"Summary {i}",
            charged_section="penal_code:302",
            statute_version_note=None,
            claims=[],
            support_label="supports",
            insufficient_material=False,
            context_snapshot={},
            relies_on=[],
            argument_id=aid,
        )
        with db.cursor() as cur:
            for r in relies:
                cur.execute(
                    """
                    INSERT INTO argument_premise_links (
                        link_id, case_id, version_id, argument_id, rel_type, target_type, target_id, is_essential
                    ) VALUES (%s, %s, %s, %s, 'RELIES_ON', %s, %s, %s)
                    """,
                    (f"blnk_{i}_{r['target_id']}", fx["case_id"], ver_id, aid, r["target_type"], r["target_id"], r["is_essential"]),
                )
            if 1 <= i < 5 and prev_arg_id is not None:
                cur.execute(
                    """
                    INSERT INTO argument_premise_links (
                        link_id, case_id, version_id, argument_id, rel_type, target_type, target_id, is_essential
                    ) VALUES (%s, %s, %s, %s, 'RELIES_ON', 'argument', %s, TRUE)
                    """,
                    (f"tlnk_{i}", fx["case_id"], ver_id, aid, prev_arg_id),
                )
        prev_arg_id = aid

    svc = ArgumentMapService(config=_cfg(), backoff_base_seconds=0.0)
    t0 = time.perf_counter()
    res = svc.exclude_premise(fx["case_id"], "doc_s164", user_id=fx["owner"])
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 1.0, f"Premise exclusion took {elapsed_s:.3f}s (NFR-09 requires < 1s)"

    by_id = {im.argument_id: im for im in res.impacts}
    assert by_id["arg_bench_00"].impact_status == "compromised"
    assert by_id["arg_bench_04"].impact_status == "compromised"
    assert by_id["arg_bench_04"].dependency_kind == "transitive_premise"
    assert by_id["arg_bench_50"].impact_status == "unaffected"


def test_incremental_recheck_and_v1_to_v2_diff_major_sinha(db) -> None:
    fx = _seed_major_sinha_map_fixture(db)

    def _recheck_llm(prompt: str) -> dict[str, Any]:
        # Verify excluded doc_s164, p_s164, and cl_s164 were stripped from remaining_passages
        # and from remaining_case_graph claims/evidence (affected_by_premise_ids metadata is allowed).
        rem_passages = prompt.split("<remaining_passages>", 1)[1]
        assert "p_s164" not in rem_passages
        assert "doc_s164" not in rem_passages
        rem_graph_raw = prompt.split("<remaining_case_graph>", 1)[1].split("</remaining_case_graph>", 1)[0]
        rem_graph = json.loads(rem_graph_raw)
        assert not any(c["doc_id"] == "doc_s164" or c["passage_id"] == "p_s164" for c in rem_graph["claims"])
        assert not any(e["doc_id"] == "doc_s164" or e["passage_id"] == "p_s164" for e in rem_graph["evidence_items"])
        if "arg_pros_mixed" in prompt:
            return {
                "title": "Prosecution mixed eyewitness and confession theory",
                "summary": "Re-grounded strictly on remaining eyewitness evidence after s.164 exclusion.",
                "charged_section": "penal_code:302",
                "claims": [
                    {
                        "claim_text": "Eyewitness directly observed firing at Shamlapur checkpoint.",
                        "claim_type": "factual",
                        "support_label": "supports",
                        "citations": [
                            {
                                "passage_id": "p_eyewit",
                                "quote": "Eyewitness observed inspector firing directly",
                            }
                        ],
                    }
                ],
                "relies_on": [{"target_type": "document", "target_id": "doc_eyewit", "is_essential": True}],
            }
        # Confession-only arguments have no remaining support -> empty claims (FR-48).
        return {
            "title": "Prosecution confession-only theory",
            "summary": "Remaining non-excluded material does not support this argument.",
            "charged_section": "crpc:164",
            "claims": [],
            "relies_on": [],
        }

    def _rev_llm(_prompt: str) -> dict[str, Any]:
        return {
            "overall_support_label": "supports",
            "overall_confidence": 0.90,
            "review_notes": "Re-checked against remaining evidence.",
            "unsupported_assumptions": [],
            "weak_citations": [],
            "unaddressed_contrary": [],
            "claim_assessments": [{"claim_index": 0, "support_label": "supports", "confidence": 0.90}],
        }

    recheck_spy = _SpyLLM(_recheck_llm)
    review_spy = _SpyLLM(_rev_llm)
    reviewer = ArgumentCriticalReviewer(
        llm_client=review_spy,
        config=_cfg(),
        escalation_decider=DisabledEscalationDecider(),
        backoff_base_seconds=0.0,
    )
    svc = ArgumentMapService(
        llm_client=recheck_spy,
        reviewer=reviewer,
        config=_cfg(),
        backoff_base_seconds=0.0,
    )

    svc.exclude_premise(fx["case_id"], "doc_s164", user_id=fx["owner"], reason="Retracted confession")
    recheck = svc.incremental_recheck(
        fx["case_id"],
        user_id=fx["owner"],
        trigger_premise_type="document",
        trigger_premise_id="doc_s164",
    )

    assert recheck.from_version.version_number == 1
    assert recheck.to_version.version_number == 2
    assert len(recheck.rechecked_argument_ids) == 3  # arg_pros_s164, arg_pros_mixed, arg_def_s164
    assert len(recheck.untouched_argument_ids) == 2  # arg_pros_pmr, arg_def_pmr

    # Untouched arguments triggered ZERO synthesis and ZERO review LLM calls!
    assert len(recheck_spy.calls) == 3
    assert len(review_spy.calls) == 3
    for call in recheck_spy.calls + review_spy.calls:
        assert "arg_pros_pmr" not in call["user_prompt"]
        assert "arg_def_pmr" not in call["user_prompt"]

    # v1 remains immutable.
    arg_repo = CaseArgumentRepository()
    v1_args = arg_repo.list_arguments(fx["case_id"], user_id=fx["owner"], version_id=fx["v1_id"])
    assert len(v1_args) == 5
    v1_s164 = next(a for a in v1_args if a.argument.argument_id == "arg_pros_s164")
    assert v1_s164.argument.support_label == "supports"

    # v2 shows confession-only dropped to does_not_support / insufficient_material=True,
    # mixed re-grounded on doc_eyewit, and untouched PMR kept its cloned review!
    v2_args = arg_repo.list_arguments(fx["case_id"], user_id=fx["owner"], version_id=recheck.to_version.version_id)
    v2_s164 = next(a for a in v2_args if a.argument.context_snapshot.get("rechecked_from_argument_id") == "arg_pros_s164")
    assert v2_s164.argument.support_label == "does_not_support"
    assert v2_s164.argument.insufficient_material is True

    v2_mixed = next(a for a in v2_args if a.argument.context_snapshot.get("rechecked_from_argument_id") == "arg_pros_mixed")
    assert any(l.target_id == "doc_eyewit" for l in v2_mixed.links)
    assert not any(l.target_id == "doc_s164" for l in v2_mixed.links)

    v2_pmr = next(a for a in v2_args if a.argument.context_snapshot.get("carried_forward_from_argument_id") == "arg_pros_pmr")
    assert v2_pmr.argument.support_label == "supports"
    assert CriticalReviewRepository().get_latest_review(fx["case_id"], v2_pmr.argument.argument_id, user_id=fx["owner"]) is not None

    # Diff v1 -> v2 accurately captures shifts, unchanged nodes, newly opened gaps, and trigger.
    diff = svc.compare_versions(fx["case_id"], 1, 2, user_id=fx["owner"])
    assert diff.diff_id == recheck.diff.diff_id
    payload = diff.diff_payload
    assert payload["trigger_premise_id"] == "doc_s164"
    assert payload["summary"]["unchanged"] == 2
    assert payload["summary"]["changed"] == 3
    assert payload["summary"]["support_label_shifts"] >= 1
    assert payload["summary"]["newly_opened_gaps"] >= 1


def test_rls_isolation_and_nfr05_telemetry(db, caplog) -> None:
    fx = _seed_major_sinha_map_fixture(db)
    svc = ArgumentMapService(config=_cfg(), backoff_base_seconds=0.0)

    with caplog.at_level(logging.INFO, logger="justitia.research.argument_map.telemetry"):
        res = svc.exclude_premise(fx["case_id"], "doc_s164", user_id=fx["junior"])
    assert res.compromised_argument_ids

    # Clerk, Admin, and Outsider blocked.
    for blocked in (fx["clerk"], fx["admin"], fx["outsider"]):
        with pytest.raises(PermissionError):
            svc.exclude_premise(fx["case_id"], "doc_s164", user_id=blocked)
        with pytest.raises(ValueError):
            svc.get_argument_map(fx["case_id"], user_id=blocked)

    # Zero privileged or case-fact canary text in NFR-05 telemetry logs.
    tlogs = [r.getMessage() for r in caplog.records if r.name == "justitia.research.argument_map.telemetry"]
    assert len(tlogs) == 1
    assert PRIVILEGED_CANARY not in tlogs[0]
    assert CASE_FACT_CANARY not in tlogs[0]
