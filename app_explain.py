import streamlit as st

from src.generate import GroundedGenerator
from src.graph import GraphRAGRetriever
from src.retrieve import HybridRetriever

st.set_page_config(page_title="inew_tech-rag Explainability", layout="wide")
st.title("inew_tech-rag — Query & Pipeline Inspector (Feature 6)")

PIPELINES = [
    "dense",
    "bm25",
    "hybrid",
    "hybrid_filtered",
    "hybrid_filtered_reranked",
    "graph_local",
]


@st.cache_resource
def load_components():
    chunks_path = "data/processed/chunks_paragraph.json"
    return (
        HybridRetriever(chunks_path=chunks_path),
        GraphRAGRetriever(chunks_path=chunks_path),
        GroundedGenerator(),
    )


retriever, graph_retriever, generator = load_components()


def run_one_pipeline(query: str, pipe: str, top_k: int = 5):
    if pipe == "graph_local":
        g_out = graph_retriever.retrieve_local(query, max_hops=2, top_k=top_k)
        results = g_out.get("results", [])
        meta = {
            "filters_applied": "none (graph traversal)",
            "fallback_used": False,
            "seed_entities": g_out.get("seed_entities", []),
            "paths": [r.get("path") for r in results if r.get("path")][:5],
        }
    else:
        r_out = retriever.search(query, mode=pipe, top_k=top_k, rerank_pool=20)
        results = r_out.get("results", [])
        meta = {
            "filters_applied": r_out.get("filters_applied", r_out.get("filters", {})),
            "fallback_used": r_out.get("fallback_used", False),
            "seed_entities": [],
            "paths": [],
        }

    gen_out = generator.generate(query, results)
    return meta, results, gen_out


query = st.text_area(
    "Enter a MultiHop-RAG query",
    value="Which company is at the center of an antitrust lawsuit, as reported by The Verge and TechCrunch?",
    height=80,
)

col_a, col_b, col_k = st.columns([2, 2, 1])
with col_a:
    pipe_left = st.selectbox("Left pipeline", PIPELINES, index=3)  # hybrid_filtered
with col_b:
    pipe_right = st.selectbox("Right pipeline (side-by-side)", PIPELINES, index=4)  # hybrid_filtered_reranked
with col_k:
    top_k = st.slider("Top-K chunks", min_value=3, max_value=10, value=5)

if st.button("Inspect Query", type="primary") and query.strip():
    left_col, right_col = st.columns(2)
    for col, pipe in [(left_col, pipe_left), (right_col, pipe_right)]:
        with col:
            st.subheader(f"Pipeline: `{pipe}`")
            meta, results, gen_out = run_one_pipeline(query.strip(), pipe, top_k=top_k)

            st.markdown("**Filters & Routing**")
            st.json(meta)

            st.markdown("**Answer, Citations & Confidence**")
            st.write(f"**Abstained:** `{gen_out.get('abstained')}` | **Confidence:** `{gen_out.get('confidence', 'n/a')}`")
            st.write(gen_out.get("answer", ""))
            st.write("**Citations:**", gen_out.get("citations", []))

            st.markdown("**Top Retrieved Chunks**")
            for i, item in enumerate(results, start=1):
                score = item.get("score", item.get("rerank_score", ""))
                cid = item.get("chunk_id", f"chunk_{i}")
                title = item.get("title", "")
                with st.expander(f"#{i} | {cid} | {title} | score={score}"):
                    if item.get("path"):
                        st.caption(f"Graph path: {item.get('path')}")
                    st.write(item.get("text", ""))