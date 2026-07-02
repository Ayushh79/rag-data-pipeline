-- Runs once on first database init (mounted into /docker-entrypoint-initdb.d).
-- Only enables the extension; the tables are created from config by
-- rag.db.ensure_schema so the embedding dimension stays a single source of truth.
CREATE EXTENSION IF NOT EXISTS vector;
