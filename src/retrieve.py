import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer


MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def tokenize_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization for BM25."""
    return re.findall(r"[a-z0-9]+", text.lower())


def parse_iso_date(date_str: str | None) -> datetime | None:
    if not date_str or not isinstance(date_str, str):
        return None
    try:
        return datetime.strptime(date_str[:10], "%Y-%m-%d")
    except ValueError:
        return None


class HybridRetriever:
    def __init__(
        self,
        chunks_path: str = "data/processed/chunks_paragraph.json",
        cache_dir: str = "data/processed/cache",
        embed_model_name: str = "BAAI/bge-small-en-v1.5",
        reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        rrf_k: int = 60,
    ):
        self.chunks_path = Path(chunks_path)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.embed_model_name = embed_model_name
        self.reranker_model_name = reranker_model_name
        self.rrf_k = rrf_k

        with open(self.chunks_path, "r", encoding="utf-8") as f:
            self.chunks: list[dict[str, Any]] = json.load(f)

        # Collect distinct sources and categories present in the corpus for rule-based parsing
        self.known_sources = sorted(
            {c["source"] for c in self.chunks if c.get("source") and c["source"] != "Unknown"},
            key=len,
            reverse=True,
        )
        self.known_categories = sorted(
            {c["category"] for c in self.chunks if c.get("category") and c["category"] != "Unknown"},
            key=len,
            reverse=True,
        )

        # Pre-parse chunk dates once
        self.chunk_dates = [parse_iso_date(c.get("published_at")) for c in self.chunks]

        # Build BM25 index
        tokenized_corpus = [tokenize_bm25(f"{c['title']} {c['text']}") for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # Load models & cached embeddings
        self.embed_model = SentenceTransformer(self.embed_model_name)
        self.reranker = CrossEncoder(self.reranker_model_name)
        self.embeddings = self._load_or_build_embeddings()

    def _load_or_build_embeddings(self) -> np.ndarray:
        safe_model = self.embed_model_name.replace("/", "_")
        stem = self.chunks_path.stem
        emb_file = self.cache_dir / f"emb_{stem}_{safe_model}.npy"

        if emb_file.exists():
            arr = np.load(emb_file)
            if arr.shape[0] == len(self.chunks):
                return arr

        texts = [f"{c['title']}\n{c['text']}" for c in self.chunks]
        arr = self.embed_model.encode(
            texts,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        arr = np.asarray(arr, dtype=np.float32)
        np.save(emb_file, arr)
        return arr

    def parse_filters(self, query: str) -> dict[str, Any]:
        """Extract source, category, and date range constraints from query text."""
        q_lower = query.lower()
        matched_sources = [
            src for src in self.known_sources
            if re.search(rf"\b{re.escape(src.lower())}\b", q_lower)
        ]
        matched_categories = [
            cat for cat in self.known_categories
            if re.search(rf"\b{re.escape(cat.lower())}\b", q_lower)
        ]

        date_after: datetime | None = None
        date_before: datetime | None = None

        # Match patterns like "after Oct 2023" / "since September 2023" / "before Nov 2023"
        month_pattern = "|".join(MONTH_MAP.keys())
        after_m = re.search(rf"\b(?:after|since|from)\s+({month_pattern})\s+(20\d{{2}})\b", q_lower)
        if after_m:
            m_num = MONTH_MAP[after_m.group(1)]
            y_num = int(after_m.group(2))
            date_after = datetime(y_num, m_num, 1)

        before_m = re.search(rf"\b(?:before|until|prior to)\s+({month_pattern})\s+(20\d{{2}})\b", q_lower)
        if before_m:
            m_num = MONTH_MAP[before_m.group(1)]
            y_num = int(before_m.group(2))
            date_before = datetime(y_num, m_num, 28)

        # Match explicit "in 2023" if no narrower month filter was found
        if not date_after and not date_before:
            in_year = re.search(r"\bin\s+(20\d{2})\b", q_lower)
            if in_year:
                y_num = int(in_year.group(1))
                date_after = datetime(y_num, 1, 1)
                date_before = datetime(y_num, 12, 31)

        return {
            "sources": matched_sources,
            "categories": matched_categories,
            "date_after": date_after.strftime("%Y-%m-%d") if date_after else None,
            "date_before": date_before.strftime("%Y-%m-%d") if date_before else None,
        }

    def _filter_indices(self, filters: dict[str, Any]) -> list[int]:
        sources = set(filters.get("sources") or [])
        categories = set(filters.get("categories") or [])
        date_after = parse_iso_date(filters.get("date_after"))
        date_before = parse_iso_date(filters.get("date_before"))

        valid = []
        for idx, chunk in enumerate(self.chunks):
            if sources and chunk.get("source") not in sources:
                continue
            if categories and chunk.get("category") not in categories:
                continue
            c_date = self.chunk_dates[idx]
            if date_after and (c_date is None or c_date < date_after):
                continue
            if date_before and (c_date is None or c_date > date_before):
                continue
            valid.append(idx)
        return valid

    def apply_filters_with_fallback(
        self, filters: dict[str, Any], min_candidates: int = 5
    ) -> tuple[list[int], dict[str, Any], bool, str]:
        """Apply parsed metadata filters and relax progressively if too few chunks remain."""
        has_any_filter = bool(
            filters["sources"] or filters["categories"] or filters["date_after"] or filters["date_before"]
        )
        if not has_any_filter:
            return list(range(len(self.chunks))), filters, False, "no_filters_detected"

        # Step 1: full filters
        indices = self._filter_indices(filters)
        if len(indices) >= min_candidates:
            return indices, filters, False, "strict_filters_applied"

        # Step 2: drop date filter first
        relaxed_1 = {**filters, "date_after": None, "date_before": None}
        indices = self._filter_indices(relaxed_1)
        if len(indices) >= min_candidates:
            return indices, relaxed_1, True, "relaxed_date_filter_due_to_low_matches"

        # Step 3: keep only source filter
        relaxed_2 = {**relaxed_1, "categories": []}
        indices = self._filter_indices(relaxed_2)
        if len(indices) >= min_candidates:
            return indices, relaxed_2, True, "relaxed_date_and_category_due_to_low_matches"

        # Step 4: full corpus fallback
        empty_filters = {"sources": [], "categories": [], "date_after": None, "date_before": None}
        return list(range(len(self.chunks))), empty_filters, True, "fell_back_to_all_chunks_due_to_low_matches"

    def search(
        self,
        query: str,
        mode: str = "hybrid_filtered_reranked",
        top_k: int = 10,
        rerank_pool: int = 20,
    ) -> dict[str, Any]:
        """
        Modes supported:
          - 'dense'
          - 'bm25'
          - 'hybrid'
          - 'hybrid_filtered'
          - 'hybrid_filtered_reranked'
        """
        valid_modes = {"dense", "bm25", "hybrid", "hybrid_filtered", "hybrid_filtered_reranked"}
        if mode not in valid_modes:
            raise ValueError(f"Unsupported mode '{mode}'. Choose from {sorted(valid_modes)}")

        parsed_filters = self.parse_filters(query)
        applied_filters = {"sources": [], "categories": [], "date_after": None, "date_before": None}
        fallback_used = False
        fallback_reason = "filters_not_used_in_mode"

        if mode in {"hybrid_filtered", "hybrid_filtered_reranked"}:
            candidate_indices, applied_filters, fallback_used, fallback_reason = (
                self.apply_filters_with_fallback(parsed_filters, min_candidates=max(top_k, 5))
            )
        else:
            candidate_indices = list(range(len(self.chunks)))

        # Compute dense cosine scores (embeddings are L2-normalized)
        q_vec = self.embed_model.encode(query, normalize_embeddings=True)
        dense_scores = self.embeddings @ np.asarray(q_vec, dtype=np.float32)

        # Compute BM25 scores
        bm25_scores = np.asarray(self.bm25.get_scores(tokenize_bm25(query)), dtype=np.float32)

        # Rank within candidate_indices
        cand_arr = np.asarray(candidate_indices, dtype=np.int32)
        dense_order = cand_arr[np.argsort(-dense_scores[cand_arr])]
        bm25_order = cand_arr[np.argsort(-bm25_scores[cand_arr])]

        if mode == "dense":
            ranked_indices = dense_order[:top_k].tolist()
            score_map = {int(i): float(dense_scores[i]) for i in ranked_indices}
        elif mode == "bm25":
            ranked_indices = bm25_order[:top_k].tolist()
            score_map = {int(i): float(bm25_scores[i]) for i in ranked_indices}
        else:
            # Reciprocal Rank Fusion (RRF)
            rrf_scores: dict[int, float] = {}
            for rank, idx in enumerate(dense_order, start=1):
                rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (self.rrf_k + rank)
            for rank, idx in enumerate(bm25_order, start=1):
                rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (self.rrf_k + rank)

            fused_order = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)

            if mode == "hybrid_filtered_reranked":
                pool = fused_order[:rerank_pool]
                pairs = [(query, f"{self.chunks[i]['title']}\n{self.chunks[i]['text']}") for i in pool]
                ce_scores = self.reranker.predict(pairs)
                rescored = sorted(zip(pool, ce_scores), key=lambda x: float(x[1]), reverse=True)
                ranked_indices = [int(i) for i, _ in rescored[:top_k]]
                score_map = {int(i): float(s) for i, s in rescored[:top_k]}
            else:
                ranked_indices = fused_order[:top_k]
                score_map = {int(i): float(rrf_scores[i]) for i in ranked_indices}

        results = []
        for rank, idx in enumerate(ranked_indices, start=1):
            chunk = self.chunks[idx]
            results.append({
                "rank": rank,
                "score": round(score_map[idx], 6),
                "chunk_id": chunk["chunk_id"],
                "article_id": chunk["article_id"],
                "url": chunk["url"],
                "title": chunk["title"],
                "source": chunk["source"],
                "category": chunk["category"],
                "published_at": chunk["published_at"],
                "text": chunk["text"],
            })

        return {
            "query": query,
            "mode": mode,
            "parsed_filters": parsed_filters,
            "applied_filters": applied_filters,
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "results": results,
        }


if __name__ == "__main__":
    retriever = HybridRetriever()
    sample_q = "Did The Verge report on the FTC case before TechCrunch did?"
    for m in ["dense", "bm25", "hybrid", "hybrid_filtered", "hybrid_filtered_reranked"]:
        out = retriever.search(sample_q, mode=m, top_k=3)
        top_titles = [f"{r['source']} | {r['title'][:45]}" for r in out["results"]]
        print(f"\n[{m}] filters={out['applied_filters']} fallback={out['fallback_used']}")
        for t in top_titles:
            print("  -", t)