SET
    search_path TO snapse,
    public;

-- =====================================================
-- Helper Functions
-- =====================================================
CREATE OR REPLACE FUNCTION update_updated_at_column () RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- =====================================================
-- Enums
-- =====================================================
-- User roles enum
CREATE TYPE user_role AS ENUM('admin', 'editor', 'viewer');

-- Document status enum
CREATE TYPE document_status AS ENUM('active', 'deleted');

-- Document version change type enum
CREATE TYPE document_change_type AS ENUM('added', 'modified', 'deleted', 'renamed');

-- Document link type enum
CREATE TYPE document_link_type AS ENUM('wiki', 'markdown');

-- Indexing job status enum
CREATE TYPE indexing_job_status AS ENUM(
    'pending',
    'running',
    'completed',
    'failed',
    'superseded'
);

-- Indexing run status enum
CREATE TYPE indexing_run_status AS ENUM('running', 'completed', 'failed');

-- =====================================================
-- TABLES
-- =====================================================
CREATE TABLE vaults (
    id UUID PRIMARY KEY DEFAULT uuidv7(),
    name TEXT NOT NULL,
    root_path TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TRIGGER trg_vaults_updated_at
BEFORE UPDATE ON vaults FOR EACH ROW
EXECUTE FUNCTION update_updated_at_column ();

CREATE TABLE git_repositories (
    id UUID PRIMARY KEY DEFAULT uuidv7(),
    vault_id UUID NOT NULL UNIQUE REFERENCES vaults (id),
    repository_path TEXT NOT NULL,
    default_ref TEXT NOT NULL DEFAULT 'refs/heads/main',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TRIGGER trg_git_repositories_updated_at
BEFORE UPDATE ON git_repositories FOR EACH ROW
EXECUTE FUNCTION update_updated_at_column ();

CREATE TABLE repository_index_state (
    repository_id UUID PRIMARY KEY REFERENCES git_repositories (id),
    latest_observed_commit TEXT,
    last_indexed_commit TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TRIGGER trg_repository_index_state_updated_at
BEFORE UPDATE ON repository_index_state FOR EACH ROW
EXECUTE FUNCTION update_updated_at_column ();

CREATE TABLE documents (
    id UUID PRIMARY KEY DEFAULT uuidv7(),
    repository_id UUID NOT NULL REFERENCES git_repositories (id),
    path TEXT NOT NULL,
    title TEXT,
    content_hash BYTEA,
    last_changed_commit TEXT,
    status document_status NOT NULL DEFAULT 'active',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at TIMESTAMPTZ
);

CREATE TRIGGER trg_documents_updated_at
BEFORE UPDATE ON documents FOR EACH ROW
EXECUTE FUNCTION update_updated_at_column ();

CREATE UNIQUE INDEX documents_active_path_uq ON documents (repository_id, path)
WHERE
    status = 'active';

CREATE INDEX documents_repository_idx ON documents (repository_id);

CREATE TABLE document_versions (
    id UUID PRIMARY KEY DEFAULT uuidv7(),
    document_id UUID NOT NULL REFERENCES documents (id),
    commit_sha TEXT NOT NULL,
    path TEXT NOT NULL,
    blob_oid TEXT,
    content_hash BYTEA,
    change_type document_change_type NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, commit_sha)
);

CREATE INDEX document_versions_commit_idx ON document_versions (document_id, commit_sha);

CREATE TABLE chunk_contents (
    id UUID PRIMARY KEY DEFAULT uuidv7(),
    content_hash BYTEA NOT NULL UNIQUE,
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE embedding_models (
    id UUID PRIMARY KEY DEFAULT uuidv7(),
    provider TEXT NOT NULL,
    model_name TEXT NOT NULL,
    dimensions INTEGER NOT NULL,
    configuration JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (provider, model_name, configuration)
);

CREATE TABLE chunk_embeddings (
    id UUID PRIMARY KEY DEFAULT uuidv7(),
    embedding_model_id UUID NOT NULL REFERENCES embedding_models (id),
    input_hash BYTEA NOT NULL,
    embedding VECTOR (768) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (embedding_model_id, input_hash)
);

CREATE TABLE document_chunks (
    id UUID PRIMARY KEY DEFAULT uuidv7(),
    document_id UUID NOT NULL REFERENCES documents (id),
    chunk_content_id UUID NOT NULL REFERENCES chunk_contents (id),
    embedding_id UUID REFERENCES chunk_embeddings (id),
    ordinal INTEGER NOT NULL,
    heading_path TEXT[] NOT NULL DEFAULT '{}',
    start_offset INTEGER,
    end_offset INTEGER,
    token_count INTEGER,
    metadata JSONB NOT NULL DEFAULT '{}',
    UNIQUE (document_id, ordinal)
);

CREATE INDEX document_chunks_document_idx ON document_chunks (document_id);

CREATE TABLE document_links (
    id UUID PRIMARY KEY DEFAULT uuidv7(),
    source_document_id UUID NOT NULL REFERENCES documents (id),
    target_document_id UUID REFERENCES documents (id),
    target_reference TEXT NOT NULL,
    link_type document_link_type NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX document_links_source_idx ON document_links (source_document_id);

CREATE INDEX document_links_target_idx ON document_links (target_document_id);

CREATE TABLE indexing_jobs (
    id UUID PRIMARY KEY DEFAULT uuidv7(),
    repository_id UUID NOT NULL REFERENCES git_repositories (id),
    target_commit_sha TEXT NOT NULL,
    status indexing_job_status NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    available_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    locked_at TIMESTAMPTZ,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (repository_id, target_commit_sha)
);

CREATE TRIGGER trg_indexing_jobs_updated_at
BEFORE UPDATE ON indexing_jobs FOR EACH ROW
EXECUTE FUNCTION update_updated_at_column ();

CREATE INDEX indexing_jobs_pending_idx ON indexing_jobs (available_at, created_at)
WHERE
    status = 'pending';

CREATE TABLE indexing_runs (
    id UUID PRIMARY KEY DEFAULT uuidv7(),
    job_id UUID NOT NULL REFERENCES indexing_jobs (id),
    attempt_number INTEGER NOT NULL,
    status indexing_run_status NOT NULL,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ,
    error TEXT,
    stats JSONB NOT NULL DEFAULT '{}',
    UNIQUE (job_id, attempt_number)
);