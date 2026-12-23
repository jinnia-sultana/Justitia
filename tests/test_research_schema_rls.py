"""Milestone 4.1 verification: Phase 4 schema, RLS, budgets, notifications & user_id threading."""

from __future__ import annotations

import os
import tempfile
from decimal import Decimal
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
from psycopg import sql
from psycopg.rows import dict_row

from backend.cases import (
    AdvocateCorrectionCreate,
    AdvocateCorrectionRepository,
    CaseCreate,
    CaseRepository,
    build_case_summary,
)
from backend.db import connection
from backend.db.migrate import run_migrations
from backend.research import ResearchBudgetRepository, ResearchBudgetUpdate
from backend.storage import LocalFileStorage

TEST_DB = f"justitia_m41_test_{os.getpid()}"

PHASE4_CASE_TABLES = (
    "research_checkpoints",
    "case_analysis_versions",
    "case_arguments",
    "argument_premise_links",
    "argument_critical_reviews",
    "case_analysis_diffs",
)


def _with_db(url: str, name: str) -> str:
    return urlunsplit(urlsplit(url)._replace(path=f"/{name}"))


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
        conn.execute("SELECT pg_advisory_lock(hashtext('justitia_m41_test'))")
        first = run_migrations()
        assert "013_research_and_arguments_schema.sql" in first["applied"]
    yield
    connection.close_pool()
    patch.undo()
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(TEST_DB)))


@pytest.fixture(autouse=True)
def _clean(_database):
    with connection.admin_connection() as conn, conn.transaction():
        conn.execute(
            "TRUNCATE users, cases, notifications, research_tasks, research_budget_settings CASCADE"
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
        conn.row_factory = dict_row
        yield conn


def _make_user(db, role: str, name: str) -> str:
    row = db.execute(
        """
        INSERT INTO users (email, name, role, password_hash, totp_secret_enc)
        VALUES (%s, %s, %s, '', '')
        RETURNING id
        """,
        (f"{name.lower().replace(' ', '.')}@test.invalid", name, role),
    ).fetchone()
    return row["id"]


def _make_case_with_members(db, owner_id: str, *member_ids: str, case_id: str = "case_m41_a") -> str:
    db.execute(
        "INSERT INTO cases (case_id, name, owner_user_id) VALUES (%s, %s, %s)",
        (case_id, f"State v. {case_id}", owner_id),
    )
    for mid in member_ids:
        db.execute(
            "INSERT INTO case_members (case_id, user_id) VALUES (%s, %s)",
            (case_id, mid),
        )
    return case_id


def _seed_phase4_rows(db, case_id: str, owner_id: str) -> dict[str, str]:
    task_id = db.execute(
        """
        INSERT INTO research_tasks (case_id, started_by, query, status, max_steps_budget)
        VALUES (%s, %s, 'test research query', 'running', 10)
        RETURNING task_id
        """,
        (case_id, owner_id),
    ).fetchone()["task_id"]
    chk_id = db.execute(
        """
        INSERT INTO research_checkpoints (task_id, case_id, step_index, state_name, next_state)
        VALUES (%s, %s, 0, 'PLAN_SEARCHES', 'HYBRID_RETRIEVE')
        RETURNING checkpoint_id
        """,
        (task_id, case_id),
    ).fetchone()["checkpoint_id"]
    ver_id = db.execute(
        """
        INSERT INTO case_analysis_versions (case_id, version_number, task_id, trigger_kind, created_by)
        VALUES (%s, 1, %s, 'full_research', %s)
        RETURNING version_id
        """,
        (case_id, task_id, owner_id),
    ).fetchone()["version_id"]
    arg_id = db.execute(
        """
        INSERT INTO case_arguments (case_id, version_id, task_id, side, title, summary, support_label)
        VALUES (%s, %s, %s, 'prosecution', 'Primary Charge', 'Summary text', 'supports')
        RETURNING argument_id
        """,
        (case_id, ver_id, task_id),
    ).fetchone()["argument_id"]
    link_id = db.execute(
        """
        INSERT INTO argument_premise_links (case_id, version_id, argument_id, rel_type, target_type, target_id)
        VALUES (%s, %s, %s, 'RELIES_ON', 'document', 'doc_1')
        RETURNING link_id
        """,
        (case_id, ver_id, arg_id),
    ).fetchone()["link_id"]
    rev_id = db.execute(
        """
        INSERT INTO argument_critical_reviews (case_id, argument_id, version_id, support_label, reviewer_model)
        VALUES (%s, %s, %s, 'partially_supports', 'test-model')
        RETURNING review_id
        """,
        (case_id, arg_id, ver_id),
    ).fetchone()["review_id"]
    diff_id = db.execute(
        """
        INSERT INTO case_analysis_diffs (case_id, to_version_id, diff_payload)
        VALUES (%s, %s, '{}'::jsonb)
        RETURNING diff_id
        """,
        (case_id, ver_id),
    ).fetchone()["diff_id"]
    return {
        "task_id": task_id,
        "checkpoint_id": chk_id,
        "version_id": ver_id,
        "argument_id": arg_id,
        "link_id": link_id,
        "review_id": rev_id,
        "diff_id": diff_id,
    }


def test_migrations_are_idempotent(_database) -> None:
    rerun = run_migrations()
    assert "013_research_and_arguments_schema.sql" in rerun["skipped"]
    assert rerun["applied"] == []


def test_all_case_tables_have_forced_rls(db) -> None:
    rows = db.execute(
        """
        SELECT c.relname, c.relrowsecurity AND c.relforcerowsecurity AS forced
        FROM information_schema.columns i
        JOIN pg_class c ON c.relname = i.table_name
        JOIN pg_namespace n ON n.oid = c.relnamespace AND n.nspname = i.table_schema
        WHERE i.table_schema = 'public' AND i.column_name = 'case_id' AND c.relkind = 'r'
        """
    ).fetchall()
    table_names = {r["relname"] for r in rows}
    assert set(PHASE4_CASE_TABLES) <= table_names
    assert "research_budget_settings" in table_names
    unforced = [r["relname"] for r in rows if not r["forced"]]
    assert unforced == []


def test_phase4_tables_rls_isolation(db) -> None:
    owner = _make_user(db, "senior", "Owner One")
    junior = _make_user(db, "junior", "Junior One")
    clerk = _make_user(db, "clerk", "Clerk One")
    outsider = _make_user(db, "senior", "Outsider One")
    admin = _make_user(db, "admin", "Admin One")

    case_id = _make_case_with_members(db, owner, junior, clerk, case_id="case_m41_iso")
    ids = _seed_phase4_rows(db, case_id, owner)

    def visible(user_id: str | None) -> dict[str, int]:
        with connection.db_session(case_id=case_id, user_id=user_id) as conn:
            return {
                t: conn.execute(f"SELECT count(*) FROM {t} WHERE case_id = %s", (case_id,)).fetchone()[0]
                for t in PHASE4_CASE_TABLES
            }

    all_one = dict.fromkeys(PHASE4_CASE_TABLES, 1)
    all_zero = dict.fromkeys(PHASE4_CASE_TABLES, 0)

    assert visible(owner) == all_one
    assert visible(junior) == all_one
    assert visible(clerk) == all_zero
    assert visible(outsider) == all_zero
    assert visible(admin) == all_zero
    assert visible(None) == all_zero

    # Non-advocates cannot insert or update Phase 4 tables.
    for blocked in (clerk, outsider, admin, None):
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            with connection.db_session(case_id=case_id, user_id=blocked) as conn:
                conn.execute(
                    """
                    INSERT INTO case_analysis_versions (case_id, version_number, trigger_kind)
                    VALUES (%s, 99, 'full_research')
                    """,
                    (case_id,),
                )
        with connection.db_session(case_id=case_id, user_id=blocked) as conn:
            assert (
                conn.execute(
                    "UPDATE case_arguments SET title = 'tampered' WHERE argument_id = %s",
                    (ids["argument_id"],),
                ).rowcount
                == 0
            )

    # Member junior can update arguments under edit access.
    with connection.db_session(case_id=case_id, user_id=junior) as conn:
        assert (
            conn.execute(
                "UPDATE case_arguments SET title = 'Updated by Junior' WHERE argument_id = %s",
                (ids["argument_id"],),
            ).rowcount
            == 1
        )


def test_research_budget_settings_and_repo_rls(db) -> None:
    admin = _make_user(db, "admin", "Budget Admin")
    owner = _make_user(db, "senior", "Budget Owner")
    junior = _make_user(db, "junior", "Budget Junior")
    clerk = _make_user(db, "clerk", "Budget Clerk")
    case_id = _make_case_with_members(db, owner, junior, clerk, case_id="case_m41_budget")

    repo = ResearchBudgetRepository()

    default = repo.get_default_budget(user_id=owner)
    assert default.setting_id == "default"
    assert default.max_steps == 12
    assert default.max_tokens == 120000
    assert default.max_cost_usd == Decimal("1.500000")

    updated_default = repo.update_default_budget(
        ResearchBudgetUpdate(max_steps=20, max_tokens=200000),
        admin_user_id=admin,
    )
    assert updated_default.max_steps == 20
    assert updated_default.max_tokens == 200000
    assert updated_default.max_cost_usd == Decimal("1.500000")
    assert repo.get_effective_budget(case_id, user_id=owner).max_steps == 20

    # Per-case override takes precedence over global default.
    override = repo.set_case_budget(
        case_id,
        ResearchBudgetUpdate(max_steps=5, max_cost_usd=Decimal("0.750000")),
        admin_user_id=admin,
    )
    assert override.case_id == case_id
    eff = repo.get_effective_budget(case_id, user_id=junior)
    assert eff.max_steps == 5
    assert eff.max_tokens == 200000
    assert eff.max_cost_usd == Decimal("0.750000")

    # Non-admins cannot mutate global or per-case budget settings.
    for role_uid in (owner, junior, clerk):
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            repo.update_default_budget(
                ResearchBudgetUpdate(max_steps=99),
                admin_user_id=role_uid,
            )
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            repo.set_case_budget(
                case_id,
                ResearchBudgetUpdate(max_steps=99),
                admin_user_id=role_uid,
            )

    assert repo.clear_case_budget(case_id, admin_user_id=admin) is True
    assert repo.clear_case_budget(case_id, admin_user_id=admin) is False
    assert repo.get_effective_budget(case_id, user_id=owner).max_steps == 20


def test_arguments_flagged_notification_trigger(db) -> None:
    owner = _make_user(db, "senior", "Notify Owner")
    junior = _make_user(db, "junior", "Notify Junior")
    clerk = _make_user(db, "clerk", "Notify Clerk")
    admin = _make_user(db, "admin", "Notify Admin")
    case_id = _make_case_with_members(db, owner, junior, clerk, case_id="case_m41_notify")
    ids = _seed_phase4_rows(db, case_id, owner)

    with connection.db_session(case_id=case_id, user_id=owner) as conn:
        conn.execute(
            "UPDATE case_arguments SET impact_status = 'compromised' WHERE argument_id = %s",
            (ids["argument_id"],),
        )
    notifs = db.execute(
        "SELECT user_id, kind, target_id FROM notifications WHERE case_id = %s ORDER BY user_id",
        (case_id,),
    ).fetchall()
    assert {n["user_id"] for n in notifs} == {owner, junior}
    assert all(n["kind"] == "arguments_flagged" for n in notifs)
    assert all(n["target_id"] == ids["argument_id"] for n in notifs)
    assert clerk not in {n["user_id"] for n in notifs}
    assert admin not in {n["user_id"] for n in notifs}

    # Updating to 'weakened' notifies again; updating to 'rechecked' does not.
    with connection.db_session(case_id=case_id, user_id=owner) as conn:
        conn.execute(
            "UPDATE case_arguments SET impact_status = 'weakened' WHERE argument_id = %s",
            (ids["argument_id"],),
        )
        conn.execute(
            "UPDATE case_arguments SET impact_status = 'rechecked' WHERE argument_id = %s",
            (ids["argument_id"],),
        )
    assert (
        db.execute(
            "SELECT count(*) AS cnt FROM notifications WHERE case_id = %s",
            (case_id,),
        ).fetchone()["cnt"]
        == 4
    )


def test_cases_user_id_rls_threading(db) -> None:
    owner = _make_user(db, "senior", "Thread Owner")
    outsider = _make_user(db, "senior", "Thread Outsider")
    case_id = "case_m41_thread"

    with tempfile.TemporaryDirectory() as tmp:
        owner_repo = CaseRepository(storage=LocalFileStorage(tmp), user_id=owner)
        outsider_repo = CaseRepository(storage=LocalFileStorage(tmp), user_id=outsider)

        created = owner_repo.create_case(
            CaseCreate(name="State v. Threading Test", owner_user_id=owner),
            case_id=case_id,
        )
        assert created.case_id == case_id
        assert owner_repo.get_case(case_id) is not None
        assert outsider_repo.get_case(case_id) is None

        corr_repo = AdvocateCorrectionRepository(user_id=owner)
        corr = corr_repo.add_correction(
            case_id,
            AdvocateCorrectionCreate(
                target_type="claim",
                target_id="c1",
                action="edit",
                payload={"note": "checked"},
                created_by=owner,
            ),
        )
        assert corr.case_id == case_id
        assert len(AdvocateCorrectionRepository(user_id=outsider).list_corrections(case_id)) == 0

        summary = build_case_summary(case_id, user_id=owner)
        assert summary["case"]["case_id"] == case_id
        assert summary["stats"]["advocate_corrections"] == 1
