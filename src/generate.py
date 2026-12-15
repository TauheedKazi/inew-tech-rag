import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class GenerationConfig:
    provider: str = "auto"  # "auto" | "gemini" | "openai" | "extractive"
    gemini_model: str = "gemini-2.5-flash"
    openai_model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_context_chunks: int = 6
    min_top_score_threshold: float = 0.015
    system_prompt: str = (
        "You are a strict evidence-grounded QA assistant. Answer ONLY using the provided "
        "retrieved context chunks. Every factual claim must cite exact [chunk_id] (article_id) tags. "
        "If the context does not contain enough information to answer reliably, respond with: "
        "'Insufficient information' followed by a brief note and the checked source/chunk IDs. "
        "Never guess or use outside facts."
    )


def _compute_confidence(results: list[dict[str, Any]], abstained: bool) -> float:
    if not results:
        return 0.0
    top_scores = [float(r.get("score", 0.0)) for r in results[:3]]
    # Normalize loosely across RRF (~0.01-0.04), cosine (~0-1), or cross-encoder logits
    raw_avg = sum(top_scores) / len(top_scores)
    if raw_avg <= 0.1:
        conf = min(0.95, max(0.05, raw_avg * 25.0))
    elif raw_avg <= 1.0:
        conf = min(0.95, max(0.05, raw_avg))
    else:
        # Sigmoid-like squash for unbounded scores (e.g. BM25 / cross-encoder logits)
        conf = round(1.0 / (1.0 + pow(2.71828, -0.4 * raw_avg)), 4)
    if abstained:
        conf = min(conf, 0.35)
    return round(float(conf), 4)


def _format_checked_sources(results: list[dict[str, Any]], limit: int = 4) -> str:
    if not results:
        return "none"
    parts = [f"{r.get('source', 'Unknown')}#{r.get('chunk_id')}" for r in results[:limit]]
    return ", ".join(parts)


def _extractive_fallback(query: str, results: list[dict[str, Any]], min_score: float) -> tuple[str, bool, list[str]]:
    """Deterministic fallback when no LLM API key is configured."""
    if not results:
        return (
            "Insufficient information. No relevant chunks were retrieved. (Checked: none)",
            True,
            [],
        )

    top_score = float(results[0].get("score", 0.0))
    q_terms = {w for w in re.findall(r"[a-z0-9]{3,}", query.lower())}

    scored_sentences: list[tuple[int, str, str, str]] = []
    for r in results[:4]:
        cid = r.get("chunk_id", "unknown")
        aid = r.get("article_id", "unknown")
        text = r.get("text", "")
        sentences = re.split(r"(?<=[.!?])\s+", text)
        for sent in sentences:
            s_clean = sent.strip()
            if len(s_clean) < 25:
                continue
            s_terms = {w for w in re.findall(r"[a-z0-9]{3,}", s_clean.lower())}
            overlap = len(q_terms & s_terms)
            if overlap > 0:
                scored_sentences.append((overlap, s_clean, cid, aid))

    scored_sentences.sort(key=lambda x: x[0], reverse=True)
    if not scored_sentences or top_score < min_score:
        checked = _format_checked_sources(results)
        return (
            f"Insufficient information. Retrieved context does not clearly support an answer. (Checked: {checked})",
            True,
            [],
        )

    selected = scored_sentences[:2]
    citations = sorted({f"{cid} ({aid})" for _, _, cid, aid in selected})
    bullets = [f"- {sent} [{cid} | {aid}]" for _, sent, cid, aid in selected]
    answer = "Based on retrieved evidence:\n" + "\n".join(bullets)
    return answer, False, citations


class GroundedGenerator:
    def __init__(self, config: GenerationConfig | None = None, config_path: str | None = None):
        self.config = config or GenerationConfig()
        if config_path and Path(config_path).exists():
            with open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for k, v in data.items():
                if hasattr(self.config, k):
                    setattr(self.config, k, v)

    def _call_gemini(self, prompt: str) -> str | None:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            return None
        try:
            from google import genai
            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(
                model=self.config.gemini_model,
                contents=prompt,
            )
            return (resp.text or "").strip()
        except Exception:
            return None

    def _call_openai(self, prompt: str) -> str | None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return None
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            resp = client.chat.completions.create(
                model=self.config.openai_model,
                temperature=self.config.temperature,
                messages=[
                    {"role": "system", "content": self.config.system_prompt},
                    {"role": "user", "content": prompt},
                ],
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception:
            return None

    def generate(self, query: str, results: list[dict[str, Any]]) -> dict[str, Any]:
        top_results = results[: self.config.max_context_chunks]
        context_blocks = []
        for r in top_results:
            context_blocks.append(
                f"[chunk_id={r.get('chunk_id')} | article_id={r.get('article_id')} | "
                f"source={r.get('source')} | title={r.get('title')}]\n{r.get('text', '')}"
            )
        context_str = "\n\n".join(context_blocks) if context_blocks else "(No chunks retrieved)"

        user_prompt = (
            f"{self.config.system_prompt}\n\n"
            f"Question: {query}\n\n"
            f"Retrieved Context:\n{context_str}\n\n"
            "Provide a concise, grounded answer with citations or abstain with 'Insufficient information'."
        )

        llm_text: str | None = None
        used_backend = "extractive_fallback"

        provider = self.config.provider
        if provider in {"auto", "gemini"}:
            llm_text = self._call_gemini(user_prompt)
            if llm_text:
                used_backend = f"gemini:{self.config.gemini_model}"
        if not llm_text and provider in {"auto", "openai"}:
            llm_text = self._call_openai(user_prompt)
            if llm_text:
                used_backend = f"openai:{self.config.openai_model}"

        if llm_text:
            answer = llm_text
            abstained = "insufficient information" in answer.lower()
            cited_chunks = re.findall(r"\b(?:art_\d+_para_\d+|art_\d+_fixed_\d+)\b", answer)
            citations = sorted(set(cited_chunks))
        else:
            answer, abstained, citations = _extractive_fallback(
                query, top_results, self.config.min_top_score_threshold
            )

        confidence = _compute_confidence(top_results, abstained=abstained)

        return {
            "query": query,
            "answer": answer,
            "abstained": abstained,
            "citations": citations,
            "confidence": confidence,
            "backend": used_backend,
            "config": asdict(self.config),
        }


if __name__ == "__main__":
    from src.retrieve import HybridRetriever

    retriever = HybridRetriever()
    gen = GroundedGenerator()

    q1 = "Did The Verge report on the FTC case before TechCrunch did?"
    r1 = retriever.search(q1, mode="hybrid_filtered", top_k=5)
    out1 = gen.generate(q1, r1["results"])
    print("=== Answerable Sample ===")
    print("Backend:", out1["backend"], "| Abstained:", out1["abstained"], "| Conf:", out1["confidence"])
    print("Citations:", out1["citations"])
    print(out1["answer"])

    q2 = "What was the closing price of Acme stock on 3 Nov 2023?"
    out2 = gen.generate(q2, [])
    print("\n=== Abstention Sample ===")
    print("Abstained:", out2["abstained"], "| Conf:", out2["confidence"])
    print(out2["answer"])

def check_faithfulness(gen_output: dict[str, Any], results: list[dict[str, Any]]) -> dict[str, Any]:
    """Check whether cited chunk IDs are in retrieved results and measure sentence support."""
    if gen_output.get("abstained"):
        return {"faithful": True, "reason": "abstained_cleanly", "citation_overlap": 1.0}

    retrieved_by_id = {r.get("chunk_id"): r.get("text", "") for r in results}
    citations = gen_output.get("citations") or []
    cited_ids = [c.split(" ")[0] for c in citations]

    valid_ids = [cid for cid in cited_ids if cid in retrieved_by_id]
    if not valid_ids:
        return {"faithful": False, "reason": "no_valid_retrieved_citation", "citation_overlap": 0.0}

    evidence_text = " ".join(retrieved_by_id[cid] for cid in valid_ids).lower()
    ev_tokens = set(re.findall(r"[a-z0-9]{3,}", evidence_text))

    ans_lines = [
        line.lstrip("- ").strip()
        for line in (gen_output.get("answer") or "").splitlines()
        if len(line.strip()) > 20 and not line.strip().lower().startswith("based on retrieved evidence")
    ]
    if not ans_lines or not ev_tokens:
        return {"faithful": True, "reason": "short_or_empty_claims", "citation_overlap": 1.0}

    overlaps = []
    for line in ans_lines:
        # Strip trailing bracket citations before checking support
        clean_line = re.sub(r"\[[^\]]+\]", "", line)
        toks = [t for t in re.findall(r"[a-z0-9]{3,}", clean_line.lower())]
        if toks:
            overlaps.append(sum(1 for t in toks if t in ev_tokens) / len(toks))

    avg_overlap = sum(overlaps) / len(overlaps) if overlaps else 0.0
    return {
        "faithful": avg_overlap >= 0.5,
        "reason": "token_support_check",
        "citation_overlap": round(avg_overlap, 4),
    }