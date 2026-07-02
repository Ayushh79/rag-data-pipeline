# Architecture

## The RAG data flow

Retrieval-Augmented Generation (RAG) answers a question by first *retrieving*
relevant text from your own corpus, then asking a language model to *generate*
an answer grounded in that retrieved text. A raw LLM call answers from frozen,
generic training data and will confidently invent facts it does not know. RAG
grounds the answer in a source you control, so answers stay current, specific to
your data, and auditable (you can show which chunk each claim came from).

```mermaid
flowchart LR
    subgraph OFFLINE["Indexing pipeline (batch, orchestrated by Airflow)"]
        A[Raw documents<br/>md / txt / pdf / html] --> B[Ingest &amp; clean<br/>ingest.py]
        B --> C[Chunk<br/>chunk.py]
        C --> D[Embed<br/>sentence-transformers<br/>embed.py]
        D --> E[(pgvector<br/>documents + chunks)]
    end

    subgraph ONLINE["Query path (per request)"]
        Q[User question] --> QE[Embed query]
        QE --> R[Top-k similarity search<br/>retrieve.py]
        E --> R
        R --> P[Build grounded prompt<br/>generate.py]
        P --> L[LLM<br/>extractive / ollama / openai / anthropic]
        L --> ANS[Grounded answer + sources]
    end

    subgraph QUALITY["Quality loop"]
        EVALSET[Eval set<br/>question -> expected source] --> EV[hit@k / MRR<br/>evaluate.py]
        E --> EV
        EV --> GATE{hit-rate ><br/>threshold?}
    end
```

## Where the data engineering is

The generative step is a single API/model call. Almost everything else is data
engineering, and that is deliberately where this project puts its weight:

- **Ingestion** -- multi-format loading, cleaning, and stable identity
  (`doc_id`) and content hashing so the pipeline is idempotent.
- **Chunking** -- a transformation that materially changes retrieval quality;
  the wrong chunk size silently degrades every downstream answer.
- **Embeddings** -- a batched, retried pipeline step, not a one-off script.
- **Vector store** -- schema design, an ANN index, and similarity search in
  Postgres (pgvector), reusing familiar SQL and transactions.
- **Incremental / idempotent updates** -- re-runs skip unchanged documents and
  can prune deleted ones, so you never re-embed the whole corpus.
- **Evaluation & a quality gate** -- retrieval metrics computed every run and
  enforced as a threshold, exactly like a data-quality test on a dbt model.
- **Orchestration** -- the whole thing runs as an Airflow DAG with retries.

## Concepts demonstrated

### Embeddings
An embedding is a fixed-length vector of floats that represents the *meaning* of
a piece of text. Texts with similar meaning map to nearby vectors. Here each
chunk is embedded with `all-MiniLM-L6-v2` into a 384-dimensional vector. We
normalise vectors to unit length, which makes cosine similarity equal to the dot
product and keeps scores in a comparable range.

### Chunking
Documents are split into overlapping chunks because (a) embedding models have a
limited context window, and (b) retrieval is more precise when each vector
represents a focused passage rather than a whole document. Tradeoffs:

- **Too large**: each vector blurs several topics together; retrieval returns a
  chunk that is only partly relevant and wastes the LLM's context budget.
- **Too small**: passages lose the surrounding context needed to be meaningful.
- **Overlap**: carrying a slice of the previous chunk forward prevents a fact
  that straddles a boundary from being lost.

Common strategies are fixed-size (by tokens/characters), sentence- or
paragraph-aware, and semantic (split on topic shifts). This project implements
**sentence-aware fixed-size chunks with character overlap** -- a robust default
that respects sentence boundaries while capping chunk length.

### Vector search
Retrieval embeds the query with the *same* model and finds the chunks whose
vectors are closest. "Closest" here means smallest cosine distance
(pgvector's `<=>` operator); similarity is `1 - distance`. A brute-force scan
compares the query to every vector, which does not scale. An **approximate
nearest neighbour (ANN)** index -- here HNSW, a navigable-small-world graph --
finds near-neighbours in roughly logarithmic time, trading a little recall for a
large speedup. That is why indexing matters as the corpus grows.

### Retrieval quality
Good generation depends on retrieving the right chunks. We measure this with an
eval set of questions labelled with the source that should answer them:

- **hit@k**: did an expected source appear in the top-k results?
- **MRR** (mean reciprocal rank): how highly was the first relevant source
  ranked, averaged over questions?

These are computed with no LLM in the loop, so retrieval quality can be tracked
on every run and enforced as a gate.

### Grounded generation
The retrieved chunks are assembled into a prompt with numbered source labels and
an instruction to answer only from that context and to cite sources. This prompt
construction -- not the choice of model -- is what makes answers grounded and
checkable.
