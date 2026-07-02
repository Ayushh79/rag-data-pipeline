# Productionizing and monitoring this RAG pipeline

This project runs end to end on a laptop. This note explains what changes when
it has to run reliably in production, and how I would monitor it. The framing is
deliberately a data engineer's: a RAG system is a data pipeline with an
inference step bolted on the end, and most of what breaks is data, not the model.

## What "healthy" means for a RAG system

Three things have to stay true for answers to be trustworthy:

1. The corpus in the vector store reflects the source of truth (freshness).
2. The right chunks come back for a query (retrieval quality).
3. The generated answer is grounded in those chunks (faithfulness).

Each of these degrades in a different way and needs its own signal. A model that
"gets worse" in production is almost always one of these three data properties
slipping, not the LLM itself changing.

## Retrieval quality over time

Retrieval quality is the part a data engineer owns, and it is measurable without
touching the LLM. Two layers:

**Offline, in CI.** The `evaluate` command already computes hit@k and MRR against
a labelled eval set (question to expected source document). I would run this on
every change to chunking, the embedding model, or the index, and fail the build
if hit-rate drops below a threshold (the pipeline and the Airflow DAG both enforce
`hit_rate_threshold` already). The eval set is versioned in the repo so the number
means the same thing across commits. Over time this set grows: every real query
that returned the wrong chunk becomes a new labelled example. That is how the
eval set stays representative instead of drifting away from real usage.

**Online, in production.** You rarely have ground-truth labels for live traffic,
so you watch proxy signals:

- Retrieval similarity scores. If the top-1 cosine similarity for live queries
  trends down week over week, either queries are drifting away from the corpus or
  the corpus has gone stale. I would log the score distribution and alert on the
  median dropping.
- "No good match" rate. Queries where even the top result is below a similarity
  floor. A rising floor-miss rate is an early warning that the corpus has a
  coverage gap.
- Human feedback. A thumbs up/down on answers, sampled and reviewed. Cheap to add,
  and the down-votes are your next batch of eval examples.
- LLM-as-judge on a sample. Periodically score a sample of (question, retrieved
  context, answer) triples for faithfulness and relevance with a stronger model.
  Useful as a trend line, not as a gate, because the judge is itself noisy and
  costs tokens.

## Freshness and incremental updates

The corpus is not static in the real world. Documents get added, edited, and
deleted, and the vector store has to track that without re-processing everything.

The pipeline is already built for this. Each document carries a `content_hash`
(sha256 of its cleaned text). On ingestion, unchanged documents are skipped before
the expensive embedding step, changed documents are re-chunked and re-embedded in
a single transaction that replaces their old chunks, and `--prune` removes chunks
for documents that no longer exist in the corpus. That gives idempotent,
incremental updates: running the pipeline twice does nothing the second time, and
the store always matches the source.

In production I would drive this on a schedule (the `@daily` Airflow DAG) and, for
lower latency on important sources, trigger the same tasks from an event: an S3
`ObjectCreated` notification, a webhook from a CMS, or a database CDC stream. The
ingestion logic does not change, only the trigger. I would also track a
per-document `last_seen` / `updated_at` so staleness is queryable ("show me every
chunk whose source has not been re-verified in 30 days") and alertable.

## Embedding drift and model versioning

This is the failure mode people miss. Embeddings are only comparable if they were
produced by the same model. The moment you change the embedding model, or even its
version, every vector already in the store is in a different space and cosine
similarity between old and new vectors is meaningless. Query embeddings from the
new model will not match document embeddings from the old one.

So the embedding model is a versioned artifact, not a config detail:

- Pin the exact model name and version, and store which model produced each vector
  (a `model_version` column on the chunks, or per-index metadata). The current
  schema fixes the vector dimension at 384 to match all-MiniLM-L6-v2; changing the
  model means recreating the chunks table, which is the schema forcing you to be
  honest about the migration.
- Re-embed on a model change as a full backfill, not a partial one. Do it
  blue/green: build a new index (or new table) with the new model, run the eval
  set against it, and only cut over reads once its hit-rate matches or beats the
  current one. Keep the old index until the new one is proven so rollback is one
  pointer change.
- "Drift" in the true sense (the world changing under a fixed model) shows up as
  the online similarity and floor-miss signals above. The fix there is corpus
  updates or, eventually, a better model, evaluated the same blue/green way.

## Scaling the vector store

pgvector on Postgres is the right call at small to medium scale, and this is the
answer I would give in an interview for why:

- It is one system. The vectors live next to the metadata and any relational data,
  so a retrieval query can filter by tenant, date, or permission in the same SQL
  as the similarity search. No second datastore to keep consistent.
- It is operationally boring in the good way: backups, replication, access control,
  and monitoring are all standard Postgres.

What I would tune as it grows:

- Index type and parameters. This project uses HNSW (`vector_cosine_ops`), which
  trades index build time and memory for fast, high-recall queries. `m` and
  `ef_construction` set at build time and `ef_search` at query time trade recall
  for latency. These are the knobs to tune against the eval set, not by feel.
- Pre-filtering. Combine the ANN search with `WHERE` filters (tenant, recency) so
  you are not ranking the whole corpus for every query.
- Partitioning by tenant or time once a single table gets large.

The honest boundary: at hundreds of millions of vectors, or when you need
distributed sharding and very high write throughput, a purpose-built vector DB
(Qdrant, Milvus, Pinecone) starts to earn its operational cost. I would move only
when the eval and latency numbers say Postgres is the bottleneck, not before.

## LLMOps: monitoring the generation step

The LLM is one component, and it needs the same treatment as any other external
dependency in a pipeline, plus a few RAG-specific concerns:

- Latency and cost per request, broken down by stage (embed query, search,
  generate). Generation usually dominates latency and is the only part that costs
  money on a hosted API, so it gets a per-token cost meter and a budget alert.
- Faithfulness / grounding. The system prompt already instructs the model to
  answer only from the provided context, cite sources, and say when the answer is
  not present. In production I would sample outputs and check the answer's claims
  actually appear in the retrieved chunks, because "confidently answering from
  parametric memory instead of the context" is the classic RAG failure and it is
  invisible unless you look for it.
- Caching. Identical or near-identical queries are common; caching query
  embeddings and even full answers (keyed on query plus corpus version) cuts cost
  and latency. The cache must be invalidated on corpus change, which is why the
  corpus version / content hashes matter here too.
- Guardrails. Input validation (length, injection attempts in the retrieved
  documents themselves), output checks, and a fallback path when the LLM provider
  is down. The extractive provider in this repo is effectively a zero-dependency
  fallback: retrieval still works and returns the source text even with no LLM
  available.
- Provider abstraction. Generation sits behind a small client interface with
  extractive / ollama / openai / anthropic implementations, so switching providers
  (for cost, latency, or an outage) is a config change, not a rewrite.

## Observability, end to end

Concretely, the things I would emit and dashboard:

- Pipeline: documents seen / skipped (unchanged) / re-embedded / pruned per run,
  run duration, and chunks-per-document distribution (a sudden change flags a
  chunking or parsing bug).
- Data quality: quarantined / unreadable documents per run, empty-after-clean
  count, and vector-store row counts (documents and chunks) as a trend.
- Retrieval: query volume, top-1 and top-k similarity distributions, floor-miss
  rate, and offline hit@k / MRR from the last CI run.
- Generation: request rate, latency and cost percentiles, error rate by provider,
  and the sampled faithfulness score.
- Gate: alert the moment the CI eval hit-rate crosses the threshold, because that
  is the pipeline telling you retrieval regressed before users feel it.

## Summary

The model is the least of it. In production this system lives or dies on data
freshness, retrieval quality, and disciplined versioning of the embedding model,
all of which are measurable and enforceable in the pipeline. That is the point I
want to land: the interesting, reliable, monitorable parts of an AI system are the
data engineering, and this project is built so those parts are explicit rather
than hidden behind a framework.
