# Project Walkthrough: `inew_tech-rag`

This guide gives a plain-English walkthrough of the project, how each stage fits together, what the evaluation results showed, and sample queries you can inspect in `app_explain.py`.

---

## 1. What This Project Does
`inew_tech-rag` is a retrieval, GraphRAG, grounded answering, and evaluation pipeline built on the **MultiHop-RAG** news benchmark (`609` corpus articles and `2,556` questions across `comparison_query`, `inference_query`, `temporal_query`, and `null_query`).

Instead of guessing answers from a single similarity match, the pipeline compares retrieval and reasoning stages, attaches `[chunk_id | article_id]` citations, and abstains with `"Insufficient information"` when the corpus does not support an answer.

---

## 2. Step-by-Step Pipeline Walkthrough

1. **Ingestion & Chunking (`src/ingest.py`):**
   - Inspects and cleans the raw news articles, removes non-English/low-value items, normalizes metadata, and logs dataset quality counts.
   - Splits articles into chunk sets (`chunks_paragraph.json` and `chunks_fixed.json`) with `chunk_id`, `article_id`, metadata, and `start_char` / `end_char` character offsets so every chunk traces back to its exact source passage.

2. **Retrieval, Metadata Filtering & Re-Ranking (`src/retrieve.py`):**
   - Compares retrieval stages:
     - **Dense:** semantic vector search.
     - **BM25:** lexical keyword matching (strong on exact names, terms, and outlets).
     - **Hybrid (RRF):** combines dense and BM25 rankings via Reciprocal Rank Fusion.
     - **Hybrid + Metadata Filters (`hybrid_filtered`):** applies source/category/date hints with graceful fallback if filters are too restrictive.
     - **Hybrid + Filtered + Re-Ranked (`hybrid_filtered_reranked`):** re-scores top candidates using a cross-encoder before selecting top-$k$.

3. **Knowledge Graph & Local GraphRAG (`src/graph.py`):**
   - Extracts entities from chunks, normalizes duplicate entity names (such as corporate suffixes/punctuation), and builds a cached NetworkX graph (`25,326` nodes and `144,168` edges, primarily `MENTIONED_IN` and `CO_OCCURS_WITH`).
   - Runs 1–2 hop local traversal (`graph_local`) from matched query entities and records graph paths for inspection.

4. **Grounded Generation & Abstention (`src/generate.py`):**
   - Produces answers with `[chunk_id | article_id]` citations and a confidence score, or abstains with `"Insufficient information"` when evidence is missing or weak.

5. **Evaluation & Error Analysis (`run_eval.py`, `prepare_error_analysis.py`):**
   - Evaluates the pipelines across a stratified `300`-query sample (`seed=42`, `75` per query type) and exports summary metrics, per-query results, error-analysis rows, and manual audit samples.

6. **Side-by-Side Explainability UI (`app_explain.py`):**
   - Lets you enter a query, compare two pipelines side by side, and inspect filters/fallback, graph paths, chunk scores, confidence, citations, and abstention status.

---

## 3. Key Findings From the Evaluation (`n=300`, `seed=42`)
- **`hybrid_filtered` led retrieval** (`0.7311` Recall@10, `0.8690` MRR, `0.7127` nDCG@10) with fast non-reranked latency, showing that combining lexical/dense signals with metadata filtering works well on MultiHop-RAG.
- **`hybrid_filtered_reranked` excelled at null abstention** (`0.9733` abstention recall, `0.5935` Null-F1), while adding re-ranking latency and some false abstentions on answerable queries.
- **`graph_local` had lower recall** (`0.1322` Recall@10) because broad entity matches and coarse co-occurrence edges (`CO_OCCURS_WITH`) pulled looser/off-topic neighbors compared to direct hybrid search.

---

## 4. Sample Walkthrough Cases in `app_explain.py`
- **Success #1 (Antitrust query — `hybrid_filtered` vs. `graph_local`):** `hybrid_filtered` retrieves relevant antitrust passages with citations (`Abstained: False`), whereas `graph_local` hops through broad outlet/entity co-occurrences into unrelated stories.
- **Success #2 (Meta / Palestinian voices query — `hybrid_filtered_reranked` vs. `bm25`):** Both return `Abstained: False` on `art_0106` with chunk/article citations, with re-ranking concentrating top chunks on the most directly relevant passages.
- **Failure Case (`"who is the richest man on the planet"` — `dense` vs. `graph_local`):** Because the news corpus does not contain a global billionaire ranking, surface overlap on `"richest"` or `"planet"` pulls off-target matches (such as a `"richest boxer"` passage or travel text) without abstaining.
- **Clean Refusal (`is_null == True` Online News Association / local newsrooms query — `hybrid_filtered_reranked`):** Scores retrieved passages weakly and returns `Abstained: True` with `"Insufficient information"` and checked sources.
