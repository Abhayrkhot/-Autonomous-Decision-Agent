-- Hybrid retrieval: pgvector embeddings (one HNSW index per embedding model, created by
-- the application for its configured model) and a full-text index on chunk text.
-- Needs the pgvector extension in the server image (pgvector/pgvector).
CREATE EXTENSION IF NOT EXISTS vector;
ALTER TABLE knowledge_chunks ADD COLUMN embedding_model text NOT NULL DEFAULT 'hash-256';
ALTER TABLE knowledge_chunks ALTER COLUMN embedding_model DROP DEFAULT;
ALTER TABLE knowledge_chunks ALTER COLUMN embedding TYPE vector USING embedding::vector;
ALTER TABLE knowledge_chunks ADD COLUMN tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('english', text)) STORED;
CREATE INDEX knowledge_chunks_tsv ON knowledge_chunks USING gin (tsv);
CREATE INDEX knowledge_chunks_owner_model ON knowledge_chunks (owner_id, embedding_model);
