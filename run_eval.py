import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.generate import GroundedGenerator
from src.graph import GraphRAGRetriever
from src.retrieve import HybridRetriever


def extract_evidence_urls(row: dict[str, Any]) -> set[str]:
    urls: set[str] = set()
    ev_list = row.get("evidence_list") or []
    for item in ev_list:
        if isinstance(item, dict):
            u = (item.get("url") or "").strip()
            if u:
                urls.add(u)
        elif isinstance(item, str) and item.startswith("http"):
            urls.add(item.strip())
    return urls


def normalize_qtype(raw_type: str | None) -> str:
    t = (raw_type or "").strip().lower()
    if "infer" in t:
        return "inference"
    if "compar" in t:
        return "comparison"
    if "temp" in t:
        return "temporal"
    if "null" in t or "unanswer" in t:
        return "null"
    return t or "unknown"


def token_f1(pred: str, gold: str) -> float:
    pred_toks = [w for w in "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in pred).split() if w]
    gold_toks = [w for w in "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in gold).split() if w]
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = defaultdict(int)
    for tok in pred_toks:
        common[tok] += 1
    overlap = 0
    for tok in gold_toks:
        if common[tok] > 0:
            overlap += 1
            common[tok] -= 1
    if overlap == 0:
        return 0.0
    prec = overlap / len(pred_toks)
    rec = overlap / len(gold_toks)
    return 2 * prec * rec / (prec + rec)


def exact_match(pred: str, gold: str) -> float:
    p = " ".join("".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in pred).split())
    g = " ".join("".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in gold).split())
    return 1.0 if p and p == g else 0.0


def retrieval_metrics(retrieved_urls: list[str], gold_urls: set[str], ks: tuple[int, ...] = (5, 10)) -> dict[str, float]:
    out: dict[str, float] = {}
    if not gold_urls:
        for k in ks:
            out[f"recall@{k}"] = float("nan")
            out[f"precision@{k}"] = float("nan")
        out["mrr"] = float("nan")
        out["ndcg@10"] = float("nan")
        return out

    # Keep first occurrence of each retrieved URL so duplicate chunks from one article don't inflate rank metrics
    seen_urls: list[str] = []
    for u in retrieved_urls:
        if u and u not in seen_urls:
            seen_urls.append(u)

    for k in ks:
        top_k = seen_urls[:k]
        hits_k = sum(1 for u in top_k if u in gold_urls)
        out[f"recall@{k}"] = hits_k / len(gold_urls)
        out[f"precision@{k}"] = hits_k / max(1, k)

    rr = 0.0
    for rank, u in enumerate(seen_urls, start=1):
        if u in gold_urls:
            rr = 1.0 / rank
            break
    out["mrr"] = rr

    dcg = 0.0
    for rank, u in enumerate(seen_urls[:10], start=1):
        if u in gold_urls:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(gold_urls), 10)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0
    out["ndcg@10"] = min(1.0, max(0.0, ndcg))
    return out


def sample_stratified_queries(df: pd.DataFrame, total_n: int = 300, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    records = df.to_dict(orient="records")
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        qt = normalize_qtype(r.get("question_type"))
        r["_qtype"] = qt
        buckets[qt].append(r)

    qtypes = sorted(buckets.keys())
    per_bucket = max(1, total_n // len(qtypes))
    sampled: list[dict[str, Any]] = []
    used_ids: set[int] = set()

    for qt in qtypes:
        pool = buckets[qt]
        take = min(per_bucket, len(pool))
        chosen = rng.sample(pool, take)
        sampled.extend(chosen)
        for item in chosen:
            used_ids.add(id(item))

    if len(sampled) < total_n:
        remaining = [r for r in records if id(r) not in used_ids]
        extra = rng.sample(remaining, min(total_n - len(sampled), len(remaining)))
        sampled.extend(extra)

    rng.shuffle(sampled)
    return sampled[:total_n]


def run_evaluation(num_queries: int = 300, seed: int = 42, top_k: int = 10, out_dir: str = "data/eval") -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    q_df = pd.read_json("hf://datasets/yixuantt/MultiHopRAG/MultiHopRAG.json")
    sampled_rows = sample_stratified_queries(q_df, total_n=num_queries, seed=seed)

    retriever = HybridRetriever(chunks_path="data/processed/chunks_paragraph.json")
    graph_retriever = GraphRAGRetriever(chunks_path="data/processed/chunks_paragraph.json")
    generator = GroundedGenerator()

    pipelines = [
        "dense",
        "bm25",
        "hybrid",
        "hybrid_filtered",
        "hybrid_filtered_reranked",
        "graph_local",
    ]

    per_query_rows: list[dict[str, Any]] = []
    failure_candidates: list[dict[str, Any]] = []

    for idx, row in enumerate(sampled_rows):
        query = str(row.get("query", ""))
        qtype = row["_qtype"]
        is_null = qtype == "null"
        gold_answer = str(row.get("answer") or "")
        gold_urls = extract_evidence_urls(row)

        for pipe in pipelines:
            t0 = time.perf_counter()
            if pipe == "graph_local":
                g_out = graph_retriever.retrieve_local(query, max_hops=2, top_k=top_k)
                retrieved = g_out["results"]
                fallback_used = False
            else:
                r_out = retriever.search(query, mode=pipe, top_k=top_k, rerank_pool=20)
                retrieved = r_out["results"]
                fallback_used = bool(r_out.get("fallback_used", False))

            gen_out = generator.generate(query, retrieved)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            retrieved_urls = [r.get("url", "") for r in retrieved]
            rm = retrieval_metrics(retrieved_urls, gold_urls, ks=(5, 10))

            abstained = bool(gen_out.get("abstained", False))
            pred_answer = str(gen_out.get("answer", ""))

            # Abstention correctness: should abstain iff is_null
            tp_abstain = 1 if (is_null and abstained) else 0
            fp_abstain = 1 if ((not is_null) and abstained) else 0
            fn_abstain = 1 if (is_null and (not abstained)) else 0

            if is_null:
                ans_f1 = 1.0 if abstained else 0.0
                ans_em = 1.0 if abstained else 0.0
            else:
                ans_f1 = 0.0 if abstained else token_f1(pred_answer, gold_answer)
                ans_em = 0.0 if abstained else exact_match(pred_answer, gold_answer)

            # Local components are $0.00; record placeholder cost per 1k queries for tracking
            est_cost_per_1k = 0.0

            rec = {
                "query_idx": idx,
                "query_type": qtype,
                "is_null": is_null,
                "pipeline": pipe,
                "query": query,
                "gold_answer": gold_answer,
                "pred_answer": pred_answer,
                "abstained": abstained,
                "tp_abstain": tp_abstain,
                "fp_abstain": fp_abstain,
                "fn_abstain": fn_abstain,
                "ans_f1": round(ans_f1, 4),
                "ans_em": round(ans_em, 4),
                "recall@5": rm["recall@5"],
                "recall@10": rm["recall@10"],
                "precision@5": rm["precision@5"],
                "precision@10": rm["precision@10"],
                "mrr": rm["mrr"],
                "ndcg@10": rm["ndcg@10"],
                "fallback_used": fallback_used,
                "latency_ms": round(latency_ms, 2),
                "cost_per_1k_usd": est_cost_per_1k,
            }
            per_query_rows.append(rec)

            # Collect failure candidates on main pipeline for later root-cause inspection
            if pipe == "hybrid_filtered_reranked":
                failed_ret = (not is_null) and (not math.isnan(rm["recall@10"])) and (rm["recall@10"] < 0.5)
                failed_ans = (is_null and not abstained) or ((not is_null) and ans_f1 < 0.25)
                if failed_ret or failed_ans:
                    cause_hint = "generation_or_abstention" if failed_ans else "retrieval_or_filtering"
                    failure_candidates.append({
                        **rec,
                        "cause_hint": cause_hint,
                        "gold_url_count": len(gold_urls),
                    })

    df_res = pd.DataFrame(per_query_rows)

    summary_rows = []
    for pipe in pipelines:
        sub = df_res[df_res["pipeline"] == pipe]
        tp = int(sub["tp_abstain"].sum())
        fp = int(sub["fp_abstain"].sum())
        fn = int(sub["fn_abstain"].sum())
        abs_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        abs_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        null_f1 = (2 * abs_prec * abs_rec / (abs_prec + abs_rec)) if (abs_prec + abs_rec) > 0 else 0.0

        summary_rows.append({
            "pipeline": pipe,
            "recall@5": round(float(sub["recall@5"].mean(skipna=True)), 4),
            "recall@10": round(float(sub["recall@10"].mean(skipna=True)), 4),
            "precision@5": round(float(sub["precision@5"].mean(skipna=True)), 4),
            "precision@10": round(float(sub["precision@10"].mean(skipna=True)), 4),
            "mrr": round(float(sub["mrr"].mean(skipna=True)), 4),
            "ndcg@10": round(float(sub["ndcg@10"].mean(skipna=True)), 4),
            "ans_f1": round(float(sub["ans_f1"].mean()), 4),
            "ans_em": round(float(sub["ans_em"].mean()), 4),
            "abstain_precision": round(float(abs_prec), 4),
            "abstain_recall": round(float(abs_rec), 4),
            "null_f1": round(float(null_f1), 4),
            "latency_p50_ms": round(float(np.percentile(sub["latency_ms"], 50)), 2),
            "latency_p95_ms": round(float(np.percentile(sub["latency_ms"], 95)), 2),
            "cost_per_1k_usd": 0.0,
        })

    summary_df = pd.DataFrame(summary_rows)

    by_qtype_df = (
        df_res.groupby(["pipeline", "query_type"], sort=False)[["recall@10", "mrr", "ans_f1"]]
        .mean()
        .round(4)
        .reset_index()
    )

    report_payload = {
        "sample_size": len(sampled_rows),
        "seed": seed,
        "top_k": top_k,
        "summary": summary_rows,
        "by_query_type": by_qtype_df.to_dict(orient="records"),
        "failure_candidates_count": len(failure_candidates),
    }

    with open(out_path / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    df_res.to_csv(out_path / "eval_per_query.csv", index=False)

    with open(out_path / "failure_candidates.json", "w", encoding="utf-8") as f:
        json.dump(failure_candidates[:60], f, indent=2)

    print(f"\n=== Evaluation Summary (n={len(sampled_rows)}, seed={seed}) ===")
    print(summary_df.to_string(index=False))
    print("\n=== Breakdown by Query Type ===")
    print(by_qtype_df.to_string(index=False))
    print(f"\nSaved eval_summary.json, eval_per_query.csv, and failure_candidates.json to {out_path}")
    return report_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MultiHop-RAG evaluation harness.")
    parser.add_argument("--num-queries", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--out-dir", type=str, default="data/eval")
    args = parser.parse_args()
    run_evaluation(num_queries=args.num_queries, seed=args.seed, top_k=args.top_k, out_dir=args.out_dir)