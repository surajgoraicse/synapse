SET
    search_path TO snapse,
    public;

-- =====================================================
-- TABLES (Reverse Dependency Order)
-- =====================================================
DROP TABLE IF EXISTS indexing_runs;

DROP TRIGGER IF EXISTS trg_indexing_jobs_updated_at ON indexing_jobs;
DROP INDEX IF EXISTS indexing_jobs_pending_idx;
DROP TABLE IF EXISTS indexing_jobs;

DROP INDEX IF EXISTS document_links_target_idx;
DROP INDEX IF EXISTS document_links_source_idx;
DROP TABLE IF EXISTS document_links;

DROP INDEX IF EXISTS document_chunks_document_idx;
DROP TABLE IF EXISTS document_chunks;

DROP TABLE IF EXISTS chunk_embeddings;
DROP TABLE IF EXISTS embedding_models;
DROP TABLE IF EXISTS chunk_contents;

DROP INDEX IF EXISTS document_versions_commit_idx;
DROP TABLE IF EXISTS document_versions;

DROP TRIGGER IF EXISTS trg_documents_updated_at ON documents;
DROP INDEX IF EXISTS documents_repository_idx;
DROP INDEX IF EXISTS documents_active_path_uq;
DROP TABLE IF EXISTS documents;

DROP TRIGGER IF EXISTS trg_repository_index_state_updated_at ON repository_index_state;
DROP TABLE IF EXISTS repository_index_state;

DROP TRIGGER IF EXISTS trg_git_repositories_updated_at ON git_repositories;
DROP TABLE IF EXISTS git_repositories;

DROP TRIGGER IF EXISTS trg_vaults_updated_at ON vaults;
DROP TABLE IF EXISTS vaults;

-- =====================================================
-- Enums
-- =====================================================
DROP TYPE IF EXISTS indexing_run_status;
DROP TYPE IF EXISTS indexing_job_status;
DROP TYPE IF EXISTS document_link_type;
DROP TYPE IF EXISTS document_change_type;
DROP TYPE IF EXISTS document_status;
DROP TYPE IF EXISTS user_role;

-- =====================================================
-- Helper Functions
-- =====================================================
DROP FUNCTION IF EXISTS update_updated_at_column ();
