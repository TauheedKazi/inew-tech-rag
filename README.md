# `inew_tech-rag` — Retrieval Accuracy at Scale: Filtering, Hybrid Search & GraphRAG

live app link - https://inew-tech-rag.streamlit.app/

An end-to-end retrieval, GraphRAG, grounded generation/abstention, and evaluation harness built on the **MultiHop-RAG** news corpus for the iNew Tech Applied LLM / Search & RAG take-home assignment.

---

## 1. Repository Structure

```text
inew_tech-rag/
├── app_explain.py              # Feature 6: Streamlit side-by-side pipeline & stage inspector
├── run_eval.py                 # Feature 5: One-command stratified evaluation harness (seed=42)
├── prepare_error_analysis.py   # Helper script exporting error_analysis_25.csv & manual_check_30.csv
├── src/
│   ├── ingest.py               # Feature 1: Cleaning, deduplication, metadata normalization & chunking
│   ├── retrieve.py             # Feature 2: Metadata filtering + fallback, BM25, dense & RRF hybrid + reranker
│   ├── graph.py                # Feature 3: Entity/relation extraction, resolution & NetworkX GraphRAG
│   ├── generate.py             # Feature 4: Grounded generation, citations, confidence & abstention
│   └── eval.py                 # Retrieval (Recall@k, Precision@k, MRR, nDCG@10), QA & abstention metrics
├── data/
│   ├── processed/              # chunks_paragraph.json, chunks_fixed.json, quality_report.json, KG cache
│   └── eval/                   # eval_summary.json, eval_per_query.csv, failure_candidates.json, audit CSVs
├── Retrieval Accuracy at Scale Evaluation Report  # 3–5 page results report (architecture, ablations, error analysis, ops)
├── requirements.txt            # Pinned/project Python dependencies
└── README.md
