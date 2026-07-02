"""RAG data-engineering pipeline package.

Modules:
    config    -- load YAML config + environment / secrets
    db        -- Postgres + pgvector connection and schema
    ingest    -- load and clean documents from multiple formats
    chunk     -- split documents into overlapping chunks
    embed     -- generate embeddings with sentence-transformers (batched, retried)
    store     -- idempotent upsert of chunks + embeddings into pgvector
    retrieve  -- top-k semantic search over the vector store
    llm       -- pluggable LLM client (extractive / ollama / openai / anthropic)
    generate  -- prompt construction + grounded answer generation
    evaluate  -- retrieval quality metrics (hit-rate, MRR) over an eval set
    pipeline  -- CLI entry point tying the stages together
"""

__version__ = "0.1.0"
