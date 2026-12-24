-- 015_backups.sql
-- Justitia backups: what the Admin asked for and how it went.
-- Requirements: FR-68, FR-75, NFR-13

-- The backup service (backend.backup.run_service) does the work with the owner's login.
CREATE TABLE IF NOT EXISTS backup_runs (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    status       TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'finished', 'failed')),
    requested_by TEXT REFERENCES users(id) ON DELETE SET NULL,
    file_name    TEXT,
    size_bytes   BIGINT,
    error        TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at  TIMESTAMPTZ
);

-- One at a time.
CREATE UNIQUE INDEX IF NOT EXISTS idx_backup_runs_active
    ON backup_runs ((TRUE)) WHERE status IN ('queued', 'running');

ALTER TABLE backup_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE backup_runs FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS backup_runs_admin_read ON backup_runs;
CREATE POLICY backup_runs_admin_read ON backup_runs FOR SELECT USING ((SELECT app_is_admin()));
DROP POLICY IF EXISTS backup_runs_admin_request ON backup_runs;
CREATE POLICY backup_runs_admin_request ON backup_runs FOR INSERT
    WITH CHECK ((SELECT app_is_admin()) AND requested_by = app_user_id() AND status = 'queued');

CREATE OR REPLACE FUNCTION backup_runs_notify() RETURNS trigger
LANGUAGE plpgsql SECURITY DEFINER SET search_path = public, pg_temp AS $$
BEGIN
    INSERT INTO notifications (user_id, kind, target_id)
    SELECT id, 'backup_' || NEW.status, NEW.id::text FROM users WHERE role = 'admin' AND status = 'active';
    RETURN NULL;
END $$;

DROP TRIGGER IF EXISTS backup_runs_notify ON backup_runs;
CREATE TRIGGER backup_runs_notify AFTER UPDATE OF status ON backup_runs
    FOR EACH ROW WHEN (NEW.status IN ('finished', 'failed'))
    EXECUTE FUNCTION backup_runs_notify();

REVOKE ALL ON FUNCTION backup_runs_notify() FROM PUBLIC;
