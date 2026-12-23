"""RLS-safe repository for Admin-configurable research budgets (FR-45, NFR-12)."""

from __future__ import annotations

from decimal import Decimal

from psycopg.rows import dict_row

from backend.db.connection import db_session
from backend.research.schemas import ResearchBudgetSettings, ResearchBudgetUpdate

DEFAULT_SETTING_ID = "default"
_FALLBACK_MAX_STEPS = 12
_FALLBACK_MAX_TOKENS = 120000
_FALLBACK_MAX_COST_USD = Decimal("1.500000")


def _case_setting_id(case_id: str) -> str:
    return f"case:{case_id}"


def _fallback_default() -> ResearchBudgetSettings:
    return ResearchBudgetSettings(
        setting_id=DEFAULT_SETTING_ID,
        case_id=None,
        max_steps=_FALLBACK_MAX_STEPS,
        max_tokens=_FALLBACK_MAX_TOKENS,
        max_cost_usd=_FALLBACK_MAX_COST_USD,
    )


class ResearchBudgetRepository:
    """Reads and manages global default and per-case research budget caps."""

    def get_default_budget(self, *, user_id: str) -> ResearchBudgetSettings:
        with db_session(user_id=user_id) as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT * FROM research_budget_settings WHERE setting_id = %s",
                (DEFAULT_SETTING_ID,),
            )
            row = cur.fetchone()
        return ResearchBudgetSettings.model_validate(row) if row else _fallback_default()

    def get_effective_budget(
        self,
        case_id: str | None = None,
        *,
        user_id: str,
    ) -> ResearchBudgetSettings:
        """Return per-case override if present, otherwise the global default row."""
        with db_session(case_id=case_id, user_id=user_id) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                if case_id:
                    cur.execute(
                        "SELECT * FROM research_budget_settings WHERE case_id = %s",
                        (case_id,),
                    )
                    case_row = cur.fetchone()
                    if case_row is not None:
                        return ResearchBudgetSettings.model_validate(case_row)
                cur.execute(
                    "SELECT * FROM research_budget_settings WHERE setting_id = %s",
                    (DEFAULT_SETTING_ID,),
                )
                default_row = cur.fetchone()
        return (
            ResearchBudgetSettings.model_validate(default_row)
            if default_row is not None
            else _fallback_default()
        )

    def update_default_budget(
        self,
        patch: ResearchBudgetUpdate,
        *,
        admin_user_id: str,
    ) -> ResearchBudgetSettings:
        with db_session(user_id=admin_user_id) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    "SELECT * FROM research_budget_settings WHERE setting_id = %s FOR UPDATE",
                    (DEFAULT_SETTING_ID,),
                )
                current = cur.fetchone()
                max_steps = (
                    patch.max_steps
                    if patch.max_steps is not None
                    else (current["max_steps"] if current else _FALLBACK_MAX_STEPS)
                )
                max_tokens = (
                    patch.max_tokens
                    if patch.max_tokens is not None
                    else (current["max_tokens"] if current else _FALLBACK_MAX_TOKENS)
                )
                max_cost_usd = (
                    patch.max_cost_usd
                    if patch.max_cost_usd is not None
                    else (current["max_cost_usd"] if current else _FALLBACK_MAX_COST_USD)
                )
                cur.execute(
                    """
                    INSERT INTO research_budget_settings (
                        setting_id, case_id, max_steps, max_tokens, max_cost_usd,
                        updated_by, updated_at
                    )
                    VALUES (%s, NULL, %s, %s, %s, %s, now())
                    ON CONFLICT (setting_id) DO UPDATE SET
                        max_steps = EXCLUDED.max_steps,
                        max_tokens = EXCLUDED.max_tokens,
                        max_cost_usd = EXCLUDED.max_cost_usd,
                        updated_by = EXCLUDED.updated_by,
                        updated_at = now()
                    RETURNING *
                    """,
                    (DEFAULT_SETTING_ID, max_steps, max_tokens, max_cost_usd, admin_user_id),
                )
                row = cur.fetchone()
        return ResearchBudgetSettings.model_validate(row)

    def set_case_budget(
        self,
        case_id: str,
        patch: ResearchBudgetUpdate,
        *,
        admin_user_id: str,
    ) -> ResearchBudgetSettings:
        setting_id = _case_setting_id(case_id)
        with db_session(case_id=case_id, user_id=admin_user_id) as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    "SELECT * FROM research_budget_settings WHERE case_id = %s FOR UPDATE",
                    (case_id,),
                )
                current = cur.fetchone()
                if current is None:
                    cur.execute(
                        "SELECT * FROM research_budget_settings WHERE setting_id = %s",
                        (DEFAULT_SETTING_ID,),
                    )
                    base = cur.fetchone()
                else:
                    base = current
                max_steps = (
                    patch.max_steps
                    if patch.max_steps is not None
                    else (base["max_steps"] if base else _FALLBACK_MAX_STEPS)
                )
                max_tokens = (
                    patch.max_tokens
                    if patch.max_tokens is not None
                    else (base["max_tokens"] if base else _FALLBACK_MAX_TOKENS)
                )
                max_cost_usd = (
                    patch.max_cost_usd
                    if patch.max_cost_usd is not None
                    else (base["max_cost_usd"] if base else _FALLBACK_MAX_COST_USD)
                )
                cur.execute(
                    """
                    INSERT INTO research_budget_settings (
                        setting_id, case_id, max_steps, max_tokens, max_cost_usd,
                        updated_by, updated_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, now())
                    ON CONFLICT (case_id) DO UPDATE SET
                        max_steps = EXCLUDED.max_steps,
                        max_tokens = EXCLUDED.max_tokens,
                        max_cost_usd = EXCLUDED.max_cost_usd,
                        updated_by = EXCLUDED.updated_by,
                        updated_at = now()
                    RETURNING *
                    """,
                    (setting_id, case_id, max_steps, max_tokens, max_cost_usd, admin_user_id),
                )
                row = cur.fetchone()
        return ResearchBudgetSettings.model_validate(row)

    def clear_case_budget(self, case_id: str, *, admin_user_id: str) -> bool:
        with db_session(case_id=case_id, user_id=admin_user_id) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM research_budget_settings WHERE case_id = %s",
                    (case_id,),
                )
                return cur.rowcount > 0
