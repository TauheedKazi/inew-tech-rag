import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import networkx as nx


CORP_SUFFIX_RE = re.compile(
    r"\b(inc|incorporated|corp|corporation|ltd|limited|llc|plc|co|company)\b\.?",
    flags=re.IGNORECASE,
)

PROPER_SPAN_RE = re.compile(
    r"\b(?:[A-Z][a-zA-Z0-9&\-]+(?:\s+(?:of|the|and|for|in|on|at|to|de|la|el)?\s*)?){1,4}[A-Z][a-zA-Z0-9&\-]+\b"
)

STOP_ENTITIES = {
    "the", "this", "that", "these", "those", "monday", "tuesday", "wednesday",
    "thursday", "friday", "saturday", "sunday", "january", "february", "march",
    "april", "may", "june", "july", "august", "september", "october",
    "november", "december", "update", "report", "news", "article",
}


def canonicalize_entity(name: str) -> str:
    """Normalize entity names like 'OpenAI Inc.' -> 'openai' for deduplication."""
    cleaned = name.strip().lower()
    cleaned = CORP_SUFFIX_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def infer_entity_type(name: str) -> str:
    """Lightweight rule-based entity type tagger."""
    low = name.lower()
    if any(k in low for k in ["inc", "corp", "company", "group", "bank", "agency", "ftc", "sec", "nasa", "openai", "google", "meta", "apple", "microsoft", "amazon", "verge", "techcrunch", "wired", "engadget"]):
        return "ORGANIZATION"
    if any(k in low for k in ["summit", "election", "trial", "war", "crisis", "outage", "launch", "deal", "merger", "case"]):
        return "EVENT"
    parts = name.strip().split()
    if 2 <= len(parts) <= 3 and all(p[:1].isupper() for p in parts):
        return "PERSON_OR_ENTITY"
    return "ENTITY"


def extract_mentions_from_text(text: str, max_entities: int = 12) -> list[tuple[str, str, str]]:
    """
    Extract (canonical_id, display_name, entity_type) tuples from chunk text.
    Uses a fast local proper-noun/phrase heuristic so it runs locally with $0 API cost.
    """
    counts: Counter[str] = Counter()
    display_map: dict[str, str] = {}

    for match in PROPER_SPAN_RE.finditer(text):
        raw = re.sub(r"\s+", " ", match.group(0)).strip(" .,:;\"'()[]{}")
        if len(raw) < 3:
            continue
        canon = canonicalize_entity(raw)
        if not canon or len(canon) < 2 or canon in STOP_ENTITIES:
            continue
        counts[canon] += 1
        if canon not in display_map or len(raw) > len(display_map[canon]):
            display_map[canon] = raw

    top_canons = [c for c, _ in counts.most_common(max_entities)]
    return [(c, display_map[c], infer_entity_type(display_map[c])) for c in top_canons]


class GraphRAGRetriever:
    def __init__(
        self,
        chunks_path: str = "data/processed/chunks_paragraph.json",
        cache_dir: str = "data/processed/cache",
        max_entities_per_chunk: int = 10,
    ):
        self.chunks_path = Path(chunks_path)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_entities_per_chunk = max_entities_per_chunk

        with open(self.chunks_path, "r", encoding="utf-8") as f:
            self.chunks: list[dict[str, Any]] = json.load(f)

        self.chunk_by_id: dict[str, dict[str, Any]] = {
            c["chunk_id"]: c for c in self.chunks
        }
        self.graph, self.build_stats = self._load_or_build_graph()

    def _graph_cache_path(self) -> Path:
        stem = self.chunks_path.stem
        return self.cache_dir / f"kg_{stem}_e{self.max_entities_per_chunk}.json"

    def _load_or_build_graph(self) -> tuple[nx.MultiDiGraph, dict[str, Any]]:
        cache_file = self._graph_cache_path()
        if cache_file.exists():
            with open(cache_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            g = nx.MultiDiGraph()
            for node in payload["nodes"]:
                node_id = node.pop("id")
                g.add_node(node_id, **node)
            for edge in payload["edges"]:
                u = edge.pop("source")
                v = edge.pop("target")
                g.add_edge(u, v, **edge)
            stats = payload["stats"]
            stats["loaded_from_cache"] = True
            return g, stats

        t0 = time.perf_counter()
        g = nx.MultiDiGraph()
        entity_alias_counts: dict[str, Counter[str]] = defaultdict(Counter)
        raw_mentions_count = 0

        for chunk in self.chunks:
            cid = chunk["chunk_id"]
            aid = chunk["article_id"]
            combined_text = f"{chunk.get('title', '')}\n{chunk.get('text', '')}"
            mentions = extract_mentions_from_text(
                combined_text, max_entities=self.max_entities_per_chunk
            )
            raw_mentions_count += len(mentions)

            chunk_entities: list[str] = []
            for canon, disp, etype in mentions:
                entity_alias_counts[canon][disp] += 1
                best_label = entity_alias_counts[canon].most_common(1)[0][0]
                if not g.has_node(canon):
                    g.add_node(
                        canon,
                        label=best_label,
                        entity_type=etype,
                        mention_count=0,
                        chunk_ids=[],
                    )
                else:
                    g.nodes[canon]["label"] = best_label

                g.nodes[canon]["mention_count"] = g.nodes[canon].get("mention_count", 0) + 1
                if cid not in g.nodes[canon]["chunk_ids"]:
                    g.nodes[canon]["chunk_ids"].append(cid)

                g.add_edge(
                    canon,
                    cid,
                    relation="MENTIONED_IN",
                    article_id=aid,
                    chunk_id=cid,
                )
                chunk_entities.append(canon)

            # Link co-occurring entities within the same chunk for multi-hop traversal
            unique_ents = list(dict.fromkeys(chunk_entities))
            for i in range(len(unique_ents)):
                for j in range(i + 1, min(len(unique_ents), i + 6)):
                    u, v = unique_ents[i], unique_ents[j]
                    g.add_edge(
                        u,
                        v,
                        relation="CO_OCCURS_WITH",
                        article_id=aid,
                        chunk_id=cid,
                    )

        elapsed_sec = round(time.perf_counter() - t0, 2)
        entity_nodes = [
            n for n, d in g.nodes(data=True) if d.get("entity_type") is not None
        ]
        type_counts = Counter(
            g.nodes[n].get("entity_type", "UNKNOWN") for n in entity_nodes
        )
        edge_rel_counts = Counter(
            d.get("relation", "RELATED") for _, _, d in g.edges(data=True)
        )

        stats = {
            "total_nodes": g.number_of_nodes(),
            "entity_nodes": len(entity_nodes),
            "chunk_nodes": g.number_of_nodes() - len(entity_nodes),
            "total_edges": g.number_of_edges(),
            "raw_mentions_extracted": raw_mentions_count,
            "unique_canonical_entities": len(entity_nodes),
            "entity_types": dict(type_counts),
            "edge_relations": dict(edge_rel_counts),
            "extraction_cost_usd": 0.0,
            "build_time_sec": elapsed_sec,
            "loaded_from_cache": False,
        }

        serializable = {
            "stats": stats,
            "nodes": [{"id": n, **d} for n, d in g.nodes(data=True)],
            "edges": [{"source": u, "target": v, **d} for u, v, d in g.edges(data=True)],
        }
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(serializable, f, ensure_ascii=False)

        return g, stats

    def match_query_entities(self, query: str) -> list[str]:
        """Find canonical entity nodes whose name or alias appears in the query."""
        q_low = query.lower()
        q_canon = canonicalize_entity(query)
        matched: list[str] = []

        for node, data in self.graph.nodes(data=True):
            if data.get("entity_type") is None:
                continue
            label = str(data.get("label", "")).lower()
            node_str = str(node).lower()
            if len(node_str) >= 3 and (
                re.search(rf"\b{re.escape(node_str)}\b", q_low)
                or (label and re.search(rf"\b{re.escape(label)}\b", q_low))
                or node_str in q_canon
            ):
                matched.append(node)

        # Prioritize entities appearing in fewer chunks (more specific)
        matched.sort(key=lambda n: len(self.graph.nodes[n].get("chunk_ids", [])))
        return matched[:6]

    def retrieve_local(
        self, query: str, max_hops: int = 2, top_k: int = 10
    ) -> dict[str, Any]:
        """
        1-to-2 hop local graph traversal starting from entities matched in the query.
        Collects linked chunks and records graph paths.
        """
        seed_entities = self.match_query_entities(query)
        visited_entities: set[str] = set(seed_entities)
        frontier: list[tuple[str, list[str]]] = [
            (ent, [self.graph.nodes[ent].get("label", ent)]) for ent in seed_entities
        ]

        chunk_scores: dict[str, float] = defaultdict(float)
        chunk_paths: dict[str, list[str]] = defaultdict(list)

        for hop in range(1, max_hops + 1):
            next_frontier: list[tuple[str, list[str]]] = []
            hop_weight = 1.0 / hop

            for curr_ent, path_so_far in frontier:
                # Direct MENTIONED_IN edges from this entity to chunks
                for _, nbr, edata in self.graph.out_edges(curr_ent, data=True):
                    rel = edata.get("relation", "RELATED")
                    if rel == "MENTIONED_IN" and nbr in self.chunk_by_id:
                        chunk_scores[nbr] += hop_weight
                        path_str = " -> ".join(path_so_far + [f"[{rel}]", nbr])
                        if len(chunk_paths[nbr]) < 3:
                            chunk_paths[nbr].append(path_str)
                    elif rel == "CO_OCCURS_WITH" and self.graph.has_node(nbr):
                        if self.graph.nodes[nbr].get("entity_type") is not None:
                            nbr_label = self.graph.nodes[nbr].get("label", nbr)
                            new_path = path_so_far + [f"[{rel}]", nbr_label]
                            if nbr not in visited_entities:
                                visited_entities.add(nbr)
                                next_frontier.append((nbr, new_path))
                            # Also collect chunks linked to 2-hop neighbor entity
                            for _, c_nbr, c_edata in self.graph.out_edges(nbr, data=True):
                                if c_edata.get("relation") == "MENTIONED_IN" and c_nbr in self.chunk_by_id:
                                    chunk_scores[c_nbr] += 0.5 * hop_weight
                                    c_path_str = " -> ".join(new_path + ["[MENTIONED_IN]", c_nbr])
                                    if len(chunk_paths[c_nbr]) < 3:
                                        chunk_paths[c_nbr].append(c_path_str)

            frontier = next_frontier

        ranked_cids = sorted(
            chunk_scores.keys(), key=lambda cid: chunk_scores[cid], reverse=True
        )[:top_k]

        results = []
        for rank, cid in enumerate(ranked_cids, start=1):
            chunk = self.chunk_by_id[cid]
            results.append({
                "rank": rank,
                "score": round(chunk_scores[cid], 6),
                "chunk_id": chunk["chunk_id"],
                "article_id": chunk["article_id"],
                "url": chunk["url"],
                "title": chunk["title"],
                "source": chunk["source"],
                "category": chunk["category"],
                "published_at": chunk["published_at"],
                "text": chunk["text"],
                "graph_paths": chunk_paths[cid],
            })

        return {
            "query": query,
            "seed_entities": [self.graph.nodes[e].get("label", e) for e in seed_entities],
            "visited_entity_count": len(visited_entities),
            "results": results,
        }


if __name__ == "__main__":
    gr = GraphRAGRetriever()
    print("=== Graph Statistics ===")
    print(json.dumps(gr.build_stats, indent=2))

    sample_q = "Did The Verge report on the FTC case before TechCrunch did?"
    out = gr.retrieve_local(sample_q, max_hops=2, top_k=3)
    print("\n=== Sample Local Graph Retrieval ===")
    print("Seed entities:", out["seed_entities"])
    for r in out["results"]:
        print(f"- [{r['rank']}] {r['source']} | {r['title'][:45]} | score={r['score']}")
        for p in r["graph_paths"][:1]:
            print("    path:", p)