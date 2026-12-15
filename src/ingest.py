import json
import re
from pathlib import Path
import pandas as pd


def normalize_source(source: str) -> str:
    """Clean common pipe/dash publication suffixes while keeping readable names."""
    if not isinstance(source, str):
        return "Unknown"
    cleaned = re.sub(r"\s+", " ", source).strip()
    return cleaned if cleaned else "Unknown"


def is_likely_english(title: str, body: str) -> bool:
    """Simple heuristic check to catch non-English items like Spanish translations."""
    sample = f"{title} {body[:600]}".lower()
    spanish_markers = [
        " esta es una traducción ",
        " de los estados unidos",
        " estrés por calor",
        " por qué ",
        " los ",
        " las ",
    ]
    # Flag clear Spanish translation / article phrasing when English function words are scarce
    en_hits = sum(
        f" {w} " in f" {sample} "
        for w in ["the", "and", "for", "with", "that", "from", "this", "was"]
    )
    es_hits = sum(m in f" {sample} " for m in spanish_markers)
    if es_hits >= 2 and en_hits < 3:
        return False
    return True


def clean_body_text(text: str) -> str:
    """Normalize whitespace and strip obvious leading listicle Table-of-Contents blocks."""
    if not isinstance(text, str):
        return ""
    # Normalize line endings and collapse excessive blank lines
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    # Remove leading "Table of Contents" listicle headers up to the first UPDATE/timestamp or blank-line break
    text = re.sub(
        r"^Table of Contents\s+Table of Contents\s+.*?(?=\n\s*\n|UPDATE:)",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def chunk_fixed(article_row: dict, chunk_size: int = 1200, overlap: int = 200) -> list[dict]:
    """Character-window chunking with overlap and exact character offsets."""
    body = article_row["clean_body"]
    chunks = []
    start = 0
    idx = 0
    n = len(body)
    while start < n:
        end = min(start + chunk_size, n)
        chunk_text = body[start:end].strip()
        if chunk_text:
            chunks.append({
                "chunk_id": f"{article_row['article_id']}_fixed_{idx}",
                "article_id": article_row["article_id"],
                "url": article_row["url"],
                "title": article_row["title"],
                "source": article_row["source"],
                "category": article_row["category"],
                "published_at": article_row["published_at"],
                "strategy": "fixed",
                "start_char": start,
                "end_char": end,
                "text": chunk_text,
            })
            idx += 1
        if end == n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_paragraph(article_row: dict, max_chars: int = 1400) -> list[dict]:
    """Paragraph-aware chunking that groups paragraphs up to max_chars."""
    body = article_row["clean_body"]
    paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
    chunks = []
    current_parts = []
    current_start = None
    current_end = None
    idx = 0
    search_pos = 0

    for para in paragraphs:
        p_start = body.find(para, search_pos)
        if p_start == -1:
            p_start = search_pos
        p_end = p_start + len(para)
        search_pos = p_end

        if current_start is None:
            current_start = p_start

        prospective_len = len("\n\n".join(current_parts + [para]))
        if current_parts and prospective_len > max_chars:
            chunk_text = "\n\n".join(current_parts)
            chunks.append({
                "chunk_id": f"{article_row['article_id']}_para_{idx}",
                "article_id": article_row["article_id"],
                "url": article_row["url"],
                "title": article_row["title"],
                "source": article_row["source"],
                "category": article_row["category"],
                "published_at": article_row["published_at"],
                "strategy": "paragraph",
                "start_char": current_start,
                "end_char": current_end,
                "text": chunk_text,
            })
            idx += 1
            current_parts = [para]
            current_start = p_start
            current_end = p_end
        else:
            current_parts.append(para)
            current_end = p_end

    if current_parts:
        chunk_text = "\n\n".join(current_parts)
        chunks.append({
            "chunk_id": f"{article_row['article_id']}_para_{idx}",
            "article_id": article_row["article_id"],
            "url": article_row["url"],
            "title": article_row["title"],
            "source": article_row["source"],
            "category": article_row["category"],
            "published_at": article_row["published_at"],
            "strategy": "paragraph",
            "start_char": current_start,
            "end_char": current_end,
            "text": chunk_text,
        })

    return chunks


def run_ingestion(raw_corpus_path: str, out_dir: str = "data/processed", min_chars: int = 500) -> dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df = pd.read_json(raw_corpus_path)
    raw_count = len(df)

    # 1. Exact URL deduplication
    df = df.drop_duplicates(subset=["url"]).reset_index(drop=True)
    after_url_dedup = len(df)

    # 2. Metadata normalization & article_id assignment
    df["article_id"] = [f"art_{i:04d}" for i in range(len(df))]
    df["author"] = df["author"].fillna("Unknown").astype(str).str.strip()
    df.loc[df["author"] == "", "author"] = "Unknown"
    df["source"] = df["source"].apply(normalize_source)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce").dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df["clean_body"] = df["body"].apply(clean_body_text)

    # 3. Filter non-English & too-short articles
    non_english_mask = ~df.apply(lambda r: is_likely_english(r["title"], r["clean_body"]), axis=1)
    removed_non_english = df[non_english_mask][["article_id", "title", "source", "url"]].to_dict(orient="records")
    df = df[~non_english_mask].reset_index(drop=True)

    short_mask = df["clean_body"].str.len() < min_chars
    removed_short = df[short_mask][["article_id", "title", "source", "url"]].to_dict(orient="records")
    df = df[~short_mask].reset_index(drop=True)

    # 4. Near-duplicate check (Jaccard >= 0.7 on first 1,000 lowercased words)
    word_sets = [set(t.lower().split()[:1000]) for t in df["clean_body"]]
    near_dup_indices = set()
    for i in range(len(word_sets)):
        if i in near_dup_indices or not word_sets[i]:
            continue
        for j in range(i + 1, len(word_sets)):
            if j in near_dup_indices or not word_sets[j]:
                continue
            sim = len(word_sets[i] & word_sets[j]) / len(word_sets[i] | word_sets[j])
            if sim >= 0.7:
                near_dup_indices.add(j)

    removed_near_dup = df.iloc[list(near_dup_indices)][["article_id", "title", "source", "url"]].to_dict(orient="records")
    df = df.drop(index=list(near_dup_indices)).reset_index(drop=True)

    # 5. Build both chunking sets for comparison
    fixed_chunks = []
    para_chunks = []
    for row in df.to_dict(orient="records"):
        fixed_chunks.extend(chunk_fixed(row))
        para_chunks.extend(chunk_paragraph(row))

    report = {
        "raw_articles": raw_count,
        "after_url_dedup": after_url_dedup,
        "removed_non_english_count": len(removed_non_english),
        "removed_non_english": removed_non_english,
        "removed_short_count": len(removed_short),
        "removed_short": removed_short,
        "removed_near_dup_count": len(removed_near_dup),
        "removed_near_dup": removed_near_dup,
        "final_articles_kept": len(df),
        "fixed_chunk_count": len(fixed_chunks),
        "fixed_avg_chars": round(sum(len(c["text"]) for c in fixed_chunks) / max(len(fixed_chunks), 1), 1),
        "paragraph_chunk_count": len(para_chunks),
        "paragraph_avg_chars": round(sum(len(c["text"]) for c in para_chunks) / max(len(para_chunks), 1), 1),
    }

    df.to_json(out_path / "cleaned_articles.json", orient="records", indent=2)
    with open(out_path / "chunks_fixed.json", "w", encoding="utf-8") as f:
        json.dump(fixed_chunks, f, ensure_ascii=False, indent=2)
    with open(out_path / "chunks_paragraph.json", "w", encoding="utf-8") as f:
        json.dump(para_chunks, f, ensure_ascii=False, indent=2)
    with open(out_path / "quality_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report


if __name__ == "__main__":
    summary = run_ingestion("hf://datasets/yixuantt/MultiHopRAG/corpus.json")
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, list)}, indent=2))