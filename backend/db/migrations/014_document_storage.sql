-- 014_document_storage.sql
-- Justitia case files: case keys, the processing queue and deletion that finishes later.
-- Requirements: FR-23, FR-25, FR-27, FR-28, FR-29, FR-30, FR-72, NFR-02, NFR-03, NFR-10

-- =============================================================================
-- The processing queue is case_documents itself, so a restart loses nothing
-- =============================================================================
-- queued_by:     who uploaded or retried; the worker acts as this person
-- claim_id:      the current worker's receipt; a new upload, retry or correction clears it,
--                so a worker that lost the document cannot overwrite newer work
-- work:          read the file, or only index its text again after a correction
-- heartbeat_at:  set while a worker holds the document; NULL when none does
-- browser_pages: text layer read by pdf.js in the browser, kept until it is used (FR-25)
ALTER TABLE case_documents ADD COLUMN IF NOT EXISTS queued_by TEXT;
ALTER TABLE case_documents ADD COLUMN IF NOT EXISTS work TEXT NOT NULL DEFAULT 'read'
    CHECK (work IN ('read', 'index'));
ALTER TABLE case_documents ADD COLUMN IF NOT EXISTS attempts INT NOT NULL DEFAULT 0;
ALTER TABLE case_documents ADD COLUMN IF NOT EXISTS claim_id UUID;
ALTER TABLE case_documents ADD COLUMN IF NOT EXISTS heartbeat_at TIMESTAMPTZ;
ALTER TABLE case_documents ADD COLUMN IF NOT EXISTS browser_pages JSONB;

CREATE INDEX IF NOT EXISTS idx_case_documents_queue
    ON case_documents (created_at) WHERE status IN ('queued', 'processing');

-- Hands one document to a worker, with the person to act as: whoever queued it, or the
-- case owner if that person has since lost access. A document whose worker stopped
-- answering is handed out again, and fails after p_max_attempts. Ids only, no case text.
CREATE OR REPLACE FUNCTION claim_next_document(p_stale_seconds INT DEFAULT 120, p_max_attempts INT DEFAULT 3)
RETURNS TABLE (case_id TEXT, doc_id TEXT, user_id TEXT, work TEXT, claim_id UUID)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = public, pg_temp AS $$
#variable_conflict use_column
DECLARE
    v_stale CONSTANT TIMESTAMPTZ := now() - make_interval(secs => p_stale_seconds);
BEGIN
    UPDATE case_documents d
    SET status = 'failed', error_message = 'WorkerStopped', heartbeat_at = NULL, claim_id = NULL,
        updated_at = now(), processed_at = now()
    WHERE d.status = 'processing' AND d.heartbeat_at < v_stale AND d.attempts >= p_max_attempts;

    RETURN QUERY
    WITH next AS (
        SELECT d.doc_id, actor.user_id
        FROM case_documents d
        JOIN cases c ON c.case_id = d.case_id AND c.status = 'open'
        CROSS JOIN LATERAL (
            SELECT m.user_id FROM case_members m JOIN users u ON u.id = m.user_id
            WHERE m.case_id = d.case_id AND u.status = 'active'
              AND (m.user_id = d.queued_by OR m.access = 'owner')
            ORDER BY m.user_id IS NOT DISTINCT FROM d.queued_by DESC LIMIT 1
        ) actor
        WHERE d.status = 'queued' OR (d.status = 'processing' AND d.heartbeat_at < v_stale)
        ORDER BY d.created_at
        LIMIT 1
        FOR UPDATE OF d SKIP LOCKED
    )
    UPDATE case_documents d
    SET status = 'processing', attempts = d.attempts + 1, heartbeat_at = now(),
        claim_id = gen_random_uuid(), error_message = NULL, updated_at = now()
    FROM next WHERE d.doc_id = next.doc_id
    RETURNING d.case_id, d.doc_id, next.user_id, d.work, d.claim_id;
END $$;

-- Indexing again after a correction ends in "done" each time; that is not news to the case.
DROP TRIGGER IF EXISTS case_documents_notify ON case_documents;
CREATE TRIGGER case_documents_notify AFTER UPDATE OF status ON case_documents
    FOR EACH ROW WHEN (OLD.status IS DISTINCT FROM NEW.status
        AND (NEW.status = 'failed' OR (NEW.work = 'read' AND NEW.status IN ('done', 'needs_review'))))
    EXECUTE FUNCTION case_documents_notify();

-- =============================================================================
-- Case keys
-- =============================================================================
-- For a case made before keys existed. Never replaces a key: that would lose its files.
CREATE OR REPLACE FUNCTION set_missing_case_key(p_case_id TEXT, p_wrapped BYTEA) RETURNS VOID
LANGUAGE sql SECURITY DEFINER SET search_path = public, pg_temp AS $$
    UPDATE cases SET dek_wrapped = p_wrapped
    WHERE case_id = p_case_id AND dek_wrapped IS NULL AND app_case_access(p_case_id) IS NOT NULL
$$;

-- =============================================================================
-- Local only (FR-29). A Clerk may mark a document but may not see what was extracted
-- from it, so the policies would silently keep those rows.
-- =============================================================================
CREATE OR REPLACE FUNCTION forget_document_extractions(p_case_id TEXT, p_doc_id TEXT) RETURNS VOID
LANGUAGE sql SECURITY DEFINER SET search_path = public, pg_temp AS $$
    DELETE FROM case_passage_extractions
    WHERE case_id = p_case_id AND doc_id = p_doc_id AND app_case_access(p_case_id) IS NOT NULL
$$;

-- =============================================================================
-- Files waiting to be deleted. The row is written with the deletion itself, so a store
-- that is down, or a worker still writing page scans, cannot leave files behind.
-- =============================================================================
CREATE TABLE IF NOT EXISTS storage_deletions (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    prefix       TEXT NOT NULL,
    delete_after TIMESTAMPTZ NOT NULL DEFAULT now() + interval '1 hour'
);

REVOKE ALL ON FUNCTION claim_next_document(INT, INT), set_missing_case_key(TEXT, BYTEA),
    forget_document_extractions(TEXT, TEXT) FROM PUBLIC;
