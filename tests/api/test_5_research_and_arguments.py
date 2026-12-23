"""Milestone 4.6 API & Use Case 1.3 verification: Phase 4 routes, Admin budgets & RBAC/RLS."""

from __future__ import annotations

import hashlib
import time

import pytest
from pgvector import HalfVector
from pgvector.psycopg import register_vector

from backend.api.routes.research import ResearchPipelineRunner, set_research_runner
from backend.rag.grounding.rag_qa import LLMConfig
from backend.rag.retrieval.hybrid import HybridRetriever
from backend.research import (
    ArgumentCriticalReviewer,
    ArgumentMapService,
    ArgumentSynthesizer,
    DisabledEscalationDecider,
    ResearchStateMachine,
    ResearchTaskRepository,
)
from backend.research.run_demo_research import _DeterministicEmbedder, _SmokeLLM

PRIVILEGED_CANARY = "JUSTITIA-LOCAL-ONLY-CANARY-9481"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture(autouse=True)
def _reset_runner_and_budgets(db):
    """Ensure every test starts with default global budgets and cleans up runner override."""
    db.execute(
        """
        DELETE FROM research_budget_settings WHERE case_id IS NOT NULL;
        INSERT INTO research_budget_settings (setting_id, case_id, max_steps, max_tokens, max_cost_usd)
        VALUES ('default', NULL, 12, 120000, 1.500000)
        ON CONFLICT (setting_id) DO UPDATE SET
            max_steps = 12, max_tokens = 120000, max_cost_usd = 1.500000
        """
    )
    yield
    set_research_runner(None)


def _seed_api_major_sinha(db, owner, junior, clerk) -> dict[str, str]:
    register_vector(db)
    embedder = _DeterministicEmbedder()
    case_id = "case_api_sinha"
    db.execute(
        """
        INSERT INTO cases (
            case_id, name, thana, district, court, incident_date, fir_date,
            charge_sheet_date, charged_sections, jurisdiction, owner_user_id
        ) VALUES (
            %s, 'State v. Md. Liaqat Ali (API E2E)', 'Teknaf Model PS', 'Coxs Bazar',
            'Sessions Judge Court', '2020-07-31', '2020-08-06', '2020-12-13',
            ARRAY['penal_code:302', 'penal_code:120B', 'penal_code:34'], 'BD', %s
        )
        """,
        (case_id, owner.id),
    )
    for m in (junior, clerk):
        db.execute("INSERT INTO case_members (case_id, user_id) VALUES (%s, %s)", (case_id, m.id))

    db.execute(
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
    db.execute(
        """
        INSERT INTO provision_versions (version_id, provision_id, status, effective_from, effective_to)
        VALUES
            ('demo_pc302_v2020', 'penal_code_1860:s302', 'in_force', '1860-10-06', '2022-12-31'),
            ('demo_crpc164_v1898', 'crpc_1898:s164', 'in_force', '1898-07-01', NULL)
        ON CONFLICT (version_id) DO NOTHING
        """
    )
    db.execute(
        """
        INSERT INTO legal_documents (
            doc_id, source_type, library_scope, jurisdiction, authority_tier,
            court, case_title, citation, citation_display, outcome_tags,
            statute_refs_canonical, language, year, is_local_only
        ) VALUES
            ('demo_jdg_contrary', 'judgment', 'shared_base', 'BD', 'bd_hcd', 'High Court Division', 'Alam v. State', '68 DLR (HCD) 45', 'Alam v. State, 68 DLR (HCD) 45', ARRAY['acquitted'], ARRAY['penal_code:302', 'crpc:164'], 'en', 2016, FALSE)
        ON CONFLICT (doc_id) DO NOTHING
        """
    )

    s164_doc = "doc_api_s164"
    pmr_doc = "doc_api_pmr"
    eyewit_doc = "doc_api_eyewit"
    local_doc = "doc_api_local"

    for did, fname, dtype, loc in (
        (s164_doc, "04_Confessional_Statements_s164_CrPC.pdf", "s164_statement", False),
        (pmr_doc, "05_Post_Mortem_and_Inquest_Report.pdf", "post_mortem_report", False),
        (eyewit_doc, "03_Witness_Statements_s161_CrPC.pdf", "s161_statement", False),
        (local_doc, "08_Counsel_Strategy_Memo_LOCAL_ONLY.pdf", "memo", True),
    ):
        db.execute(
            """
            INSERT INTO case_documents (
                doc_id, case_id, filename, mime_type, file_size_bytes, sha256,
                storage_key, doc_type, local_only, status, page_count, uploaded_by
            ) VALUES (%s, %s, %s, 'application/pdf', 1024, %s, %s, %s, %s, 'done', 1, %s)
            """,
            (did, case_id, fname, _sha(fname), f"api/{did}", dtype, loc, owner.id),
        )

    passages_data = [
        ("demo_stat_pc302_2020", "penal_code_1860:s302", "statute", "shared_base", None, "BD", "bd_statute",
         "Section 302 Penal Code: Whoever commits murder shall be punished with death, or imprisonment for life, and fine.",
         "Penal Code, 1860, s. 302", "penal_code_1860:s302", "demo_pc302_v2020", ["penal_code:302"], [], False),
        ("demo_p_contrary", "demo_jdg_contrary", "judgment", "shared_base", None, "BD", "bd_hcd",
         "A retracted confession under section 164 CrPC without independent corroboration is unsafe for conviction; accused acquitted.",
         "Alam v. State, 68 DLR (HCD) 45", None, None, ["penal_code:302", "crpc:164"], ["acquitted"], False),
        ("demo_p_s164", s164_doc, "case_doc", "case", case_id, "BD", "bd_statute",
         "Confession recorded under section 164 CrPC implicating co-accused; later retracted under s.342.",
         "04_Confessional_Statements_s164_CrPC.pdf p.1", None, None, ["crpc:164"], [], False),
        ("demo_p_pmr", pmr_doc, "case_doc", "case", case_id, "BD", "bd_statute",
         "Post-mortem report confirms fatal firearm entry wounds to chest causing hemorrhagic shock.",
         "05_Post_Mortem_and_Inquest_Report.pdf p.1", None, None, ["penal_code:302"], [], False),
        ("demo_p_eyewit", eyewit_doc, "case_doc", "case", case_id, "BD", "bd_statute",
         "Eyewitness observed Inspector Liaqat firing directly at Major Sinha at Shamlapur checkpoint.",
         "03_Witness_Statements_s161_CrPC.pdf p.1", None, None, ["penal_code:302", "penal_code:34"], [], False),
        ("demo_p_local", local_doc, "case_doc", "case", case_id, "BD", "bd_statute",
         f"Privileged counsel strategy memo {PRIVILEGED_CANARY}.",
         "08_Counsel_Strategy_Memo_LOCAL_ONLY.pdf p.1", None, None, [], [], True),
    ]
    for pid, did, stype, scope, cid, jur, tier, txt, disp, prov_id, ver_id, secs, tags, loc in passages_data:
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
                %s, 'body', 0, %s, %s,
                0, 35, 'judgment_body', TRUE,
                %s, '{}'::jsonb, %s, %s,
                %s, %s, %s, 2020,
                %s, %s
            )
            """,
            (
                pid, did, stype, scope, cid,
                jur, tier, txt, txt,
                pid, len(txt), _sha(txt),
                disp, prov_id, ver_id,
                secs, secs, tags, loc, HalfVector(embedder.encode_query(txt)),
            ),
        )
    db.execute(
        """
        INSERT INTO passage_statute_refs (passage_id, canonical_section_key, is_chunk_level)
        VALUES ('demo_p_contrary', 'penal_code:302', TRUE),
               ('demo_p_contrary', 'crpc:164', TRUE)
        """
    )
    db.execute(
        """
        INSERT INTO case_claims (
            claim_id, case_id, doc_id, passage_id, speaker_name, claim_text,
            polarity, basis, claim_status, quote, quote_char_start, quote_char_end, citation_display
        ) VALUES
            ('demo_cl_s164', %s, %s, 'demo_p_s164', 'Co-accused', 'Confession recorded under s.164 CrPC.', 'affirms', 'direct', 'disputed', 'Confession recorded under section 164 CrPC', 0, 42, '04_Confessional_Statements_s164_CrPC.pdf p.1'),
            ('demo_cl_pmr', %s, %s, 'demo_p_pmr', 'Doctor', 'Fatal firearm wound caused death.', 'affirms', 'direct', 'admitted', 'Post-mortem report confirms fatal firearm entry wounds to chest', 0, 63, '05_Post_Mortem_and_Inquest_Report.pdf p.1')
        """,
        (case_id, s164_doc, case_id, pmr_doc),
    )
    db.execute(
        """
        INSERT INTO case_procedural_flags (flag_id, case_id, flag_type, title, description, severity)
        VALUES ('demo_flg_s164', %s, 'retracted_s164_confession', 'Retracted s.164 Confession', 'Confession retracted under s.342 CrPC.', 'high')
        """,
        (case_id,),
    )

    llm = _SmokeLLM(s164_doc_id=s164_doc, pmr_doc_id=pmr_doc, eyewit_doc_id=eyewit_doc)
    cfg = LLMConfig(model="smoke/api-test", base_url="https://openrouter.ai/api/v1", api_key="test")
    task_repo = ResearchTaskRepository()
    sm = ResearchStateMachine(
        retriever=HybridRetriever(embedder=embedder),
        llm_client=llm,
        config=cfg,
        task_repo=task_repo,
        backoff_base_seconds=0.0,
    )
    synth = ArgumentSynthesizer(llm_client=llm, config=cfg, task_repo=task_repo, backoff_base_seconds=0.0)
    rev = ArgumentCriticalReviewer(
        llm_client=llm,
        config=cfg,
        escalation_decider=DisabledEscalationDecider(),
        task_repo=task_repo,
        backoff_base_seconds=0.0,
    )
    map_svc = ArgumentMapService(
        llm_client=llm,
        config=cfg,
        task_repo=task_repo,
        synthesizer=synth,
        reviewer=rev,
        backoff_base_seconds=0.0,
    )
    set_research_runner(
        ResearchPipelineRunner(
            state_machine=sm,
            synthesizer=synth,
            reviewer=rev,
            map_service=map_svc,
            task_repo=task_repo,
        )
    )
    return {
        "case_id": case_id,
        "s164_doc": s164_doc,
        "pmr_doc": pmr_doc,
        "eyewit_doc": eyewit_doc,
        "local_doc": local_doc,
    }


def test_use_case_1_3_full_api_e2e_and_rbac_rls(signed_in, db) -> None:
    senior = signed_in("senior", "Senior One")
    junior = signed_in("junior", "Junior One")
    clerk = signed_in("clerk", "Clerk One")
    admin = signed_in("admin", "Admin One")
    outsider = signed_in("senior", "Outsider One")

    fx = _seed_api_major_sinha(db, senior, junior, clerk)
    cid = fx["case_id"]

    # 1. Start research (202 Accepted; TestClient runs BackgroundTasks synchronously before returning).
    r_start = senior.browser.post(
        f"/api/cases/{cid}/research",
        json={"query": "Analyse Penal Code s.302 and retracted s.164 CrPC confessions."},
    )
    assert r_start.status_code == 202, r_start.text
    task_id = r_start.json()["task"]["task_id"]

    # 2. Poll task status & checkpoints (FR-46)
    r_task = junior.browser.get(f"/api/cases/{cid}/research/{task_id}")
    assert r_task.status_code == 200, r_task.text
    task_data = r_task.json()
    assert task_data["task"]["status"] == "finished"
    assert task_data["task"]["stop_reason"] == "sufficient"
    assert task_data["task"]["steps_used"] == 5
    assert task_data["task"]["analysis_version"] == 1
    assert len(task_data["checkpoints"]) == 6

    # 3. FR-71 "View What the AI Saw" — zero local_only canary leakage.
    r_ctx = senior.browser.get(f"/api/cases/{cid}/research/{task_id}/context")
    assert r_ctx.status_code == 200, r_ctx.text
    ctx_body = r_ctx.json()
    assert len(ctx_body["research_steps"]) == 6
    assert len(ctx_body["arguments"]) == 4
    assert len(ctx_body["reviews"]) == 4
    assert PRIVILEGED_CANARY not in r_ctx.text

    # 4. Arguments & Argument Map (FR-47, FR-52)
    r_args = senior.browser.get(f"/api/cases/{cid}/arguments")
    assert r_args.status_code == 200
    args_payload = r_args.json()
    assert args_payload["version"]["version_number"] == 1
    assert len(args_payload["arguments"]) == 4
    assert all(a["latest_review"] is not None for a in args_payload["arguments"])

    r_map = junior.browser.get(f"/api/cases/{cid}/argument-map")
    assert r_map.status_code == 200
    map_payload = r_map.json()
    assert len(map_payload["arguments"]) == 4
    assert fx["local_doc"] not in r_map.text

    # Dashboard arguments panel shows live arguments for advocates.
    dash = senior.browser.get("/api/dashboard").json()["panels"]
    assert dash["arguments"]["available"] is True
    assert len(dash["arguments"]["items"]) == 4

    # 5. FR-50 Senior-only accept/reject & FR-51 Junior user-written argument
    pros_arg_id = next(
        a["argument"]["argument_id"]
        for a in args_payload["arguments"]
        if a["argument"]["side"] == "prosecution"
    )
    assert (
        junior.browser.post(
            f"/api/cases/{cid}/arguments/{pros_arg_id}/decision",
            json={"decision": "accepted", "reason": "Junior attempt"},
        ).status_code
        == 403
    )
    r_dec = senior.browser.post(
        f"/api/cases/{cid}/arguments/{pros_arg_id}/decision",
        json={"decision": "accepted", "reason": "Verified by Senior"},
    )
    assert r_dec.status_code == 200
    assert r_dec.json()["advocate_decision"] == "accepted"

    r_uw = junior.browser.post(
        f"/api/cases/{cid}/arguments",
        json={
            "side": "defence",
            "title": "Junior additional forensic challenge",
            "summary": "Counsel submits ballistic report is absent from record.",
            "charged_section": "penal_code:302",
            "relies_on": [{"target_type": "document", "target_id": fx["pmr_doc"]}],
            "counters_argument_ids": [pros_arg_id],
        },
    )
    assert r_uw.status_code == 201, r_uw.text
    assert r_uw.json()["is_user_written"] is True

    # 6. Exclude s.164 confessions -> < 1s highlight + restore + re-exclude (FR-53, NFR-09)
    t0 = time.perf_counter()
    r_excl = senior.browser.post(
        f"/api/cases/{cid}/premises/{fx['s164_doc']}/exclude",
        json={"reason": "Retracted under s.342 CrPC"},
    )
    elapsed_s = time.perf_counter() - t0
    assert r_excl.status_code == 200, r_excl.text
    assert elapsed_s < 1.0
    excl_data = r_excl.json()
    assert excl_data["elapsed_ms"] < 1000.0
    assert len(excl_data["compromised_argument_ids"]) >= 1
    assert len(excl_data["weakened_argument_ids"]) >= 1
    assert len(excl_data["unaffected_argument_ids"]) >= 1

    r_rest = junior.browser.post(f"/api/cases/{cid}/premises/{fx['s164_doc']}/restore")
    assert r_rest.status_code == 200
    assert r_rest.json()["compromised_argument_ids"] == []

    # Re-exclude for incremental re-check
    assert (
        senior.browser.post(
            f"/api/cases/{cid}/premises/{fx['s164_doc']}/exclude",
            json={"reason": "Excluded for v2 recheck"},
        ).status_code
        == 200
    )

    # 7. Incremental re-check & Versioned Diff v1 -> v2 (FR-54, FR-55)
    r_rec = senior.browser.post(
        f"/api/cases/{cid}/arguments/recheck",
        json={"trigger_premise_type": "document", "trigger_premise_id": fx["s164_doc"]},
    )
    assert r_rec.status_code == 200, r_rec.text
    rec_data = r_rec.json()
    assert rec_data["from_version"]["version_number"] == 1
    assert rec_data["to_version"]["version_number"] == 2
    assert len(rec_data["rechecked_argument_ids"]) >= 2
    assert len(rec_data["untouched_argument_ids"]) >= 1

    r_vers = junior.browser.get(f"/api/cases/{cid}/analysis-versions")
    assert r_vers.status_code == 200
    assert len(r_vers.json()["versions"]) == 2
    assert len(r_vers.json()["diffs"]) == 1

    r_diff = junior.browser.get(f"/api/cases/{cid}/analysis-versions/diff/1/2")
    assert r_diff.status_code == 200
    diff_payload = r_diff.json()["diff_payload"]
    assert diff_payload["trigger_premise_id"] == fx["s164_doc"]
    assert diff_payload["summary"]["unchanged"] >= 1
    assert diff_payload["summary"]["changed"] >= 2

    # 8. RBAC & RLS isolation checks across Clerk, Admin, and Outsider Senior.
    get_paths = [
        f"/api/cases/{cid}/research",
        f"/api/cases/{cid}/research/{task_id}",
        f"/api/cases/{cid}/research/{task_id}/context",
        f"/api/cases/{cid}/arguments",
        f"/api/cases/{cid}/argument-map",
        f"/api/cases/{cid}/analysis-versions",
        f"/api/cases/{cid}/analysis-versions/diff/1/2",
    ]
    post_paths = [
        (f"/api/cases/{cid}/research", {"query": "blocked"}),
        (f"/api/cases/{cid}/research/{task_id}/cancel", {}),
        (f"/api/cases/{cid}/research/{task_id}/resume", {}),
        (f"/api/cases/{cid}/premises/{fx['s164_doc']}/exclude", {}),
        (f"/api/cases/{cid}/premises/{fx['s164_doc']}/restore", {}),
        (f"/api/cases/{cid}/arguments/recheck", {}),
    ]
    for p in get_paths:
        assert clerk.browser.get(p).status_code == 403, f"clerk GET {p}"
    for p, body in post_paths:
        assert clerk.browser.post(p, json=body).status_code == 403, f"clerk POST {p}"

    for non_member in (admin, outsider):
        for p in get_paths:
            assert non_member.browser.get(p).status_code == 404, f"{non_member.role} GET {p}"
        for p, body in post_paths:
            assert non_member.browser.post(p, json=body).status_code == 404, f"{non_member.role} POST {p}"


def test_admin_research_budget_routes_and_cancel_resume_endpoints(signed_in, db) -> None:
    admin = signed_in("admin", "Budget Admin")
    senior = signed_in("senior", "Budget Senior")
    junior = signed_in("junior", "Budget Junior")
    clerk = signed_in("clerk", "Budget Clerk")

    fx = _seed_api_major_sinha(db, senior, junior, clerk)
    cid = fx["case_id"]

    # Non-admins cannot read or modify admin budget routes.
    for non_admin in (senior, junior, clerk):
        assert non_admin.browser.get("/api/admin/research-budgets").status_code == 403
        assert non_admin.browser.put("/api/admin/research-budgets", json={"max_steps": 3}).status_code == 403
        assert non_admin.browser.put(f"/api/admin/research-budgets/{cid}", json={"max_steps": 2}).status_code == 403

    # Admin reads & updates default and per-case budgets.
    r_def = admin.browser.get("/api/admin/research-budgets")
    assert r_def.status_code == 200
    assert r_def.json()["default"]["max_steps"] == 12

    r_upd = admin.browser.put(
        "/api/admin/research-budgets",
        json={"max_steps": 15, "max_tokens": 150000, "max_cost_usd": "2.000000"},
    )
    assert r_upd.status_code == 200
    assert r_upd.json()["max_steps"] == 15

    # Set tight per-case step cap = 2 so research stops partial!
    r_case = admin.browser.put(f"/api/admin/research-budgets/{cid}", json={"max_steps": 2})
    assert r_case.status_code == 200
    assert r_case.json()["max_steps"] == 2
    assert admin.browser.get(f"/api/admin/research-budgets/{cid}").json()["has_override"] is True

    # Unknown case returns 404.
    assert admin.browser.get("/api/admin/research-budgets/no-such-case").status_code == 404

    # Start research under max_steps=2 -> stops as partial with stop_reason='step_limit'.
    r_start = senior.browser.post(
        f"/api/cases/{cid}/research",
        json={"query": "Budget-limited research test", "run_synthesis": False},
    )
    assert r_start.status_code == 202
    task_id = r_start.json()["task"]["task_id"]

    r_status = senior.browser.get(f"/api/cases/{cid}/research/{task_id}")
    assert r_status.status_code == 200
    assert r_status.json()["task"]["status"] == "stopped"
    assert r_status.json()["task"]["stop_reason"] == "step_limit"
    assert r_status.json()["task"]["is_partial"] is True
    assert r_status.json()["task"]["steps_used"] == 2

    # Cancel endpoint marks cancel_requested cleanly.
    r_cancel = senior.browser.post(f"/api/cases/{cid}/research/{task_id}/cancel")
    assert r_cancel.status_code == 200
    assert r_cancel.json()["task"]["cancel_requested"] is True

    # Admin clears per-case override (back to 15 steps) -> resume finishes the task!
    assert admin.browser.delete(f"/api/admin/research-budgets/{cid}").status_code == 204
    assert admin.browser.get(f"/api/admin/research-budgets/{cid}").json()["has_override"] is False

    r_resume = senior.browser.post(
        f"/api/cases/{cid}/research/{task_id}/resume",
        json={"run_synthesis": False},
    )
    assert r_resume.status_code == 202
    r_done = senior.browser.get(f"/api/cases/{cid}/research/{task_id}")
    assert r_done.json()["task"]["status"] == "finished"
    assert r_done.json()["task"]["stop_reason"] == "sufficient"
    assert r_done.json()["task"]["steps_used"] == 5

    # Verify Admin budget updates were recorded in audit_log.
    audit_entries = admin.browser.get(
        "/api/admin/audit", params={"action": "admin"}
    ).json()["entries"]
    actions = {e["action"] for e in audit_entries}
    assert "admin.research_budget.update" in actions
    assert "admin.research_budget.delete" in actions
