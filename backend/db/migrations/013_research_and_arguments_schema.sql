-- 013_research_and_arguments_schema.sql
-- Justitia Phase 4 (Milestone 4.1): Research State Machine, Dual-Side Arguments,
-- Critical Review, Argument Map, Versioned Analysis Diffs & Admin Budgets.
-- Requirements: FR-42–FR-60, FR-64, FR-71, FR-73, NFR-02, NFR-05, NFR-09, NFR-11, NFR-12, NFR-20
-- Fully idempotent: safe to re-run without dropping existing data.

-- =============================================================================
-- Extend existing research_tasks (created in 012_notifications_and_usage.sql)
-- =============================================================================
ALTER TABLE research_tasks ADD COLUMN IF NOT EXISTS query TEXT;
ALTER TABLE research_tasks ADD COLUMN IF NOT EXISTS analysis_version INT;
ALTER TABLE research_tasks ADD COLUMN IF NOT EXISTS max_steps_budget INT;
ALTER TABLE research_tasks ADD COLUMN IF NOT EXISTS max_tokens_budget BIGINT;
ALTER TABLE research_tasks ADD COLUMN IF NOT EXISTS max_cost_usd_budget NUMERIC(12, 6);
ALTER TABLE research_tasks ADD COLUMN IF NOT EXISTS cancel_requested BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE research_tasks ADD COLUMN IF NOT EXISTS is_partial BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE research_tasks ADD COLUMN IF NOT EXISTS unresolved_gaps JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE research_tasks ADD COLUMN IF NOT EXISTS error_message TEXT;
ALTER TABLE research_tasks ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT now();

-- =============================================================================
-- Admin-Configurable Research Budgets (FR-45, NFR-12)
-- =============================================================================
CREATE TABLE IF NOT EXISTS research_budget_settings (
    setting_id   TEXT PRIMARY KEY,
    case_id      TEXT UNIQUE REFERENCES cases(case_id) ON DELETE CASCADE,
    max_steps    INT NOT NULL DEFAULT 12 CHECK (max_steps >= 1 AND max_steps <= 100),
    max_tokens   BIGINT NOT NULL DEFAULT 120000 CHECK (max_tokens >= 1000),
    max_cost_usd NUMERIC(12, 6) NOT NULL DEFAULT 1.500000 CHECK (max_cost_usd >= 0),
    updated_by   TEXT REFERENCES users(id) ON DELETE SET NULL,
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

INSERT INTO research_budget_settings (setting_id, case_id, max_steps, max_tokens, max_cost_usd)
VALUES ('default', NULL, 12, 120000, 1.500000)
ON CONFLICT (setting_id) DO NOTHING;

-- =============================================================================
-- Checkpointed Research State Machine Steps (FR-42–FR-46, FR-71, NFR-11, NFR-20)
-- =============================================================================
CREATE TABLE IF NOT EXISTS research_checkpoints (
    checkpoint_id    TEXT PRIMARY KEY DEFAULT gen_random_uuid()::text,
    task_id          TEXT NOT NULL REFERENCES research_tasks(task_id) ON DELETE CASCADE,
    case_id          TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
    step_index       INT NOT NULL CHECK (step_index >= 0),
    state_name       TEXT NOT NULL CHECK (state_name IN (
                         'PLAN_SEARCHES',
                         'HYBRID_RETRIEVE',
                         'FOLLOW_CITATIONS_AND_GRAPH',
                         'SEARCH_CONTRARY_AUTHORITY',
                         'ASSESS_SUFFICIENCY',
                         'STOP'
                     )),
    next_state       TEXT CHECK (next_state IN (
                         'PLAN_SEARCHES',
                         'HYBRID_RETRIEVE',
                         'FOLLOW_CITATIONS_AND_GRAPH',
                         'SEARCH_CONTRARY_AUTHORITY',
                         'ASSESS_SUFFICIENCY',
                         'STOP'
                     )),
    state_payload    JSONB NOT NULL DEFAULT '{}'::jsonb,
    context_snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
    tokens_in        INT NOT NULL DEFAULT 0,
    tokens_out       INT NOT NULL DEFAULT 0,
    cost_usd         NUMERIC(12, 6) NOT NULL DEFAULT 0,
    latency_ms       BIGINT NOT NULL DEFAULT 0,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (task_id, step_index)
);

CREATE INDEX IF NOT EXISTS idx_research_checkpoints_case_task_step
    ON research_checkpoints (case_id, task_id, step_index DESC);

-- =============================================================================
-- Versioned Case Analysis Snapshots (FR-55)
-- =============================================================================
CREATE TABLE IF NOT EXISTS case_analysis_versions (
    version_id     TEXT PRIMARY KEY DEFAULT gen_random_uuid()::text,
    case_id        TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
    version_number INT NOT NULL CHECK (version_number >= 1),
    task_id        TEXT REFERENCES research_tasks(task_id) ON DELETE SET NULL,
    trigger_kind   TEXT NOT NULL CHECK (trigger_kind IN (
                       'full_research',
                       'incremental_recheck',
                       'premise_change',
                       'document_update'
                   )),
    trigger_detail JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_partial     BOOLEAN NOT NULL DEFAULT FALSE,
    summary_stats  JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_by     TEXT REFERENCES users(id) ON DELETE SET NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (case_id, version_number)
);

-- =============================================================================
-- Dual-Side Arguments (FR-47–FR-51, FR-56–FR-58, FR-64)
-- =============================================================================
CREATE TABLE IF NOT EXISTS case_arguments (
    argument_id             TEXT PRIMARY KEY DEFAULT gen_random_uuid()::text,
    case_id                 TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
    version_id              TEXT NOT NULL REFERENCES case_analysis_versions(version_id) ON DELETE CASCADE,
    task_id                 TEXT REFERENCES research_tasks(task_id) ON DELETE SET NULL,
    side                    TEXT NOT NULL CHECK (side IN ('prosecution', 'defence')),
    title                   TEXT NOT NULL,
    summary                 TEXT NOT NULL,
    charged_section         TEXT,
    statute_version_note    TEXT,
    claims                  JSONB NOT NULL DEFAULT '[]'::jsonb,
    support_label           TEXT NOT NULL DEFAULT 'partially_supports' CHECK (support_label IN (
                                'supports',
                                'partially_supports',
                                'does_not_support'
                            )),
    insufficient_material   BOOLEAN NOT NULL DEFAULT FALSE,
    impact_status           TEXT NOT NULL DEFAULT 'unaffected' CHECK (impact_status IN (
                                'unaffected',
                                'weakened',
                                'compromised',
                                'rechecked'
                            )),
    affected_by_premise_ids TEXT[] NOT NULL DEFAULT '{}',
    context_snapshot        JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_case_arguments_case_version_side
    ON case_arguments (case_id, version_id, side);
CREATE INDEX IF NOT EXISTS idx_case_arguments_case_impact
    ON case_arguments (case_id, impact_status);

-- =============================================================================
-- Argument Map Links: RELIES_ON & COUNTERS (FR-52, FR-53, NFR-09)
-- =============================================================================
CREATE TABLE IF NOT EXISTS argument_premise_links (
    link_id      TEXT PRIMARY KEY DEFAULT gen_random_uuid()::text,
    case_id      TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
    version_id   TEXT NOT NULL REFERENCES case_analysis_versions(version_id) ON DELETE CASCADE,
    argument_id  TEXT NOT NULL REFERENCES case_arguments(argument_id) ON DELETE CASCADE,
    rel_type     TEXT NOT NULL CHECK (rel_type IN ('RELIES_ON', 'COUNTERS')),
    target_type  TEXT NOT NULL CHECK (target_type IN (
                     'claim',
                     'evidence',
                     'document',
                     'passage',
                     'argument'
                 )),
    target_id    TEXT NOT NULL,
    is_essential BOOLEAN NOT NULL DEFAULT TRUE,
    metadata     JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (argument_id, rel_type, target_type, target_id)
);

CREATE INDEX IF NOT EXISTS idx_argument_premise_links_case_target
    ON argument_premise_links (case_id, version_id, target_type, target_id);
CREATE INDEX IF NOT EXISTS idx_argument_premise_links_case_argument
    ON argument_premise_links (case_id, argument_id);

-- =============================================================================
-- Critical Review Pass & High-Stakes Escalation Records (FR-49, FR-58, FR-60)
-- =============================================================================
CREATE TABLE IF NOT EXISTS argument_critical_reviews (
    review_id               TEXT PRIMARY KEY DEFAULT gen_random_uuid()::text,
    case_id                 TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
    argument_id             TEXT NOT NULL REFERENCES case_arguments(argument_id) ON DELETE CASCADE,
    version_id              TEXT NOT NULL REFERENCES case_analysis_versions(version_id) ON DELETE CASCADE,
    support_label           TEXT NOT NULL CHECK (support_label IN (
                                'supports',
                                'partially_supports',
                                'does_not_support'
                            )),
    unsupported_assumptions JSONB NOT NULL DEFAULT '[]'::jsonb,
    weak_citations          JSONB NOT NULL DEFAULT '[]'::jsonb,
    unaddressed_contrary    JSONB NOT NULL DEFAULT '[]'::jsonb,
    review_notes            TEXT NOT NULL DEFAULT '',
    reviewer_model          TEXT NOT NULL,
    escalated               BOOLEAN NOT NULL DEFAULT FALSE,
    escalation_provider     TEXT,
    escalation_verdict      JSONB,
    context_snapshot        JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_argument_critical_reviews_case_argument
    ON argument_critical_reviews (case_id, argument_id);

-- =============================================================================
-- Versioned Analysis Diffs (FR-55)
-- =============================================================================
CREATE TABLE IF NOT EXISTS case_analysis_diffs (
    diff_id              TEXT PRIMARY KEY DEFAULT gen_random_uuid()::text,
    case_id              TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
    from_version_id      TEXT REFERENCES case_analysis_versions(version_id) ON DELETE SET NULL,
    to_version_id        TEXT NOT NULL REFERENCES case_analysis_versions(version_id) ON DELETE CASCADE,
    trigger_premise_type TEXT,
    trigger_premise_id   TEXT,
    diff_payload         JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_case_analysis_diffs_case_created
    ON case_analysis_diffs (case_id, created_at DESC);

-- =============================================================================
-- Forced Row-Level Security: research_budget_settings (FR-45, NFR-02)
-- =============================================================================
ALTER TABLE research_budget_settings ENABLE ROW LEVEL SECURITY;
ALTER TABLE research_budget_settings FORCE ROW LEVEL SECURITY;

DO $$
DECLARE
    kind TEXT;
    sel_expr CONSTANT TEXT :=
        '(SELECT app_is_admin()) '
        'OR (case_id IS NULL AND app_user_id() IS NOT NULL) '
        'OR (case_id IS NOT NULL AND case_id IN (SELECT app_my_case_ids(''{owner,edit}'')))';
    adm_expr CONSTANT TEXT := '(SELECT app_is_admin())';
BEGIN
    FOREACH kind IN ARRAY ARRAY['PERMISSIVE', 'RESTRICTIVE'] LOOP
        EXECUTE format('DROP POLICY IF EXISTS %I ON research_budget_settings',
                       lower(format('budget_select_%s', kind)));
        EXECUTE format('CREATE POLICY %I ON research_budget_settings AS %s FOR SELECT USING (%s)',
                       lower(format('budget_select_%s', kind)), kind, sel_expr);

        EXECUTE format('DROP POLICY IF EXISTS %I ON research_budget_settings',
                       lower(format('budget_insert_%s', kind)));
        EXECUTE format('CREATE POLICY %I ON research_budget_settings AS %s FOR INSERT WITH CHECK (%s)',
                       lower(format('budget_insert_%s', kind)), kind, adm_expr);

        EXECUTE format('DROP POLICY IF EXISTS %I ON research_budget_settings',
                       lower(format('budget_update_%s', kind)));
        EXECUTE format('CREATE POLICY %I ON research_budget_settings AS %s FOR UPDATE USING (%s) WITH CHECK (%s)',
                       lower(format('budget_update_%s', kind)), kind, adm_expr, adm_expr);

        EXECUTE format('DROP POLICY IF EXISTS %I ON research_budget_settings',
                       lower(format('budget_delete_%s', kind)));
        EXECUTE format('CREATE POLICY %I ON research_budget_settings AS %s FOR DELETE USING (%s)',
                       lower(format('budget_delete_%s', kind)), kind, adm_expr);
    END LOOP;
END $$;

-- =============================================================================
-- Forced Row-Level Security on All 6 Phase 4 Case Tables (NFR-02)
-- Advocates only ({owner,edit}); Clerks and Admins excluded, matching research_tasks.
-- =============================================================================
DO $$
DECLARE
    t    TEXT;
    kind TEXT;
    tables TEXT[] := ARRAY[
        'research_checkpoints',
        'case_analysis_versions',
        'case_arguments',
        'argument_premise_links',
        'argument_critical_reviews',
        'case_analysis_diffs'
    ];
    advocates CONSTANT TEXT := 'case_id IN (SELECT app_my_case_ids(''{owner,edit}''))';
BEGIN
    FOREACH t IN ARRAY tables LOOP
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', t);
        EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY', t);
        FOREACH kind IN ARRAY ARRAY['PERMISSIVE', 'RESTRICTIVE'] LOOP
            EXECUTE format('DROP POLICY IF EXISTS %I ON %I',
                           lower(format('advocates_all_%s', kind)), t);
            EXECUTE format(
                'CREATE POLICY %I ON %I AS %s FOR ALL USING (%s) WITH CHECK (%s)',
                lower(format('advocates_all_%s', kind)),
                t,
                kind,
                advocates,
                advocates
            );
        END LOOP;
    END LOOP;
END $$;

-- =============================================================================
-- Close PR #2 / PR #3 RLS gap on the 12 Phase 3 tables from 006 (NFR-02)
-- Adds RESTRICTIVE advocate membership policy alongside 006's case_id policies,
-- matching 011_case_access.sql's pattern on passages and legal_documents.
-- =============================================================================
DO $$
DECLARE
    t TEXT;
    phase3_tables TEXT[] := ARRAY[
        'case_extraction_runs',
        'case_passage_extractions',
        'case_persons',
        'case_events',
        'case_claims',
        'case_evidence_items',
        'case_legal_refs',
        'case_graph_edges',
        'case_claim_comparisons',
        'case_gaps',
        'case_procedural_flags',
        'advocate_corrections'
    ];
    advocates CONSTANT TEXT := 'case_id IN (SELECT app_my_case_ids(''{owner,edit}''))';
BEGIN
    FOREACH t IN ARRAY phase3_tables LOOP
        IF to_regclass(format('public.%I', t)) IS NOT NULL THEN
            EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', t);
            EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY', t);
            EXECUTE format('DROP POLICY IF EXISTS advocates_member_restrictive ON %I', t);
            EXECUTE format(
                'CREATE POLICY advocates_member_restrictive ON %I AS RESTRICTIVE FOR ALL '
                'USING (%s) WITH CHECK (%s)',
                t,
                advocates,
                advocates
            );
        END IF;
    END LOOP;
END $$;

-- =============================================================================
-- Notification Trigger: Flagged Arguments (FR-53, FR-68)
-- =============================================================================
CREATE OR REPLACE FUNCTION case_arguments_flagged_notify() RETURNS trigger
LANGUAGE plpgsql SECURITY DEFINER SET search_path = public, pg_temp AS $$
BEGIN
    PERFORM notify_case_members(NEW.case_id, 'arguments_flagged', NEW.argument_id, '{owner,edit}');
    RETURN NULL;
END $$;

DROP TRIGGER IF EXISTS case_arguments_flagged_notify ON case_arguments;
CREATE TRIGGER case_arguments_flagged_notify
    AFTER UPDATE OF impact_status ON case_arguments
    FOR EACH ROW
    WHEN (OLD.impact_status IS DISTINCT FROM NEW.impact_status
          AND NEW.impact_status IN ('weakened', 'compromised'))
    EXECUTE FUNCTION case_arguments_flagged_notify();

REVOKE ALL ON FUNCTION case_arguments_flagged_notify() FROM PUBLIC;
