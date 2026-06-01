#!/usr/bin/env python3
"""
Spare Parts RAG — Streamlit Web UI

A search interface for finding spare parts by natural language description.

Usage:
  streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import load_config
from src.db import VectorDB
from src.embedder import Embedder
from src.query import search_parts
from src.ingest import ingest_directory, get_ingestion_summary, ingest_single_file


# ── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Spare Parts RAG",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session State ──────────────────────────────────────────────────────────
if "initialised" not in st.session_state:
    st.session_state.initialised = False
    st.session_state.total_parts = 0
    st.session_state.last_query = ""
    st.session_state.results = []
    st.session_state.ingest_summary = None


def init_system():
    """Lazy-initialize the RAG components."""
    if st.session_state.initialised:
        return

    cfg = load_config()

    embed_cfg = cfg.get("embedding", {})
    st.session_state.embedder = Embedder(
        model_name=embed_cfg.get("model", "all-MiniLM-L6-v2"),
        device=embed_cfg.get("device", "cpu"),
    )

    store_cfg = cfg.get("vector_store", {})
    st.session_state.db = VectorDB(
        persist_dir=store_cfg.get("persist_dir", "chroma_db"),
        collection_name=store_cfg.get("collection_name", "spare_parts"),
    )

    st.session_state.cfg = cfg
    st.session_state.total_parts = get_ingestion_summary(st.session_state.db)["total_parts"]
    st.session_state.initialised = True


# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔧 Spare Parts RAG")
    st.markdown("Vector search over your spare parts catalogue.")

    st.divider()

    st.markdown("### 📊 Database")
    if st.button("🔄 Refresh stats", use_container_width=True, type="secondary"):
        if st.session_state.initialised:
            st.session_state.total_parts = get_ingestion_summary(st.session_state.db)["total_parts"]
        st.rerun()

    if st.session_state.initialised:
        st.metric("Parts Indexed", st.session_state.total_parts)
    else:
        st.metric("Parts Indexed", "—")

    st.divider()
    st.markdown("### 📥 Ingest Data")
    st.caption("Index Excel files from the configured directory.")

    init_btn = st.button("🚀 Initialise / Ingest", use_container_width=True, type="primary")
    reset_btn = st.button("🗑️ Reset & Re-ingest", use_container_width=True)

    if init_btn:
        with st.spinner("Initialising..."):
            init_system()
            cfg = st.session_state.cfg
            source_dir = cfg.get("ingestion", {}).get("source_dir", "")
            if source_dir:
                summary = ingest_directory(source_dir, st.session_state.embedder, st.session_state.db)
                st.session_state.ingest_summary = summary
                st.session_state.total_parts = summary["total"]
                st.rerun()
            else:
                st.error("No source directory configured in config.yaml")

    if reset_btn:
        with st.spinner("Resetting and re-ingesting..."):
            init_system()
            st.session_state.db.reset(confirm=True)
            cfg = st.session_state.cfg
            source_dir = cfg.get("ingestion", {}).get("source_dir", "")
            if source_dir:
                summary = ingest_directory(source_dir, st.session_state.embedder, st.session_state.db)
                st.session_state.ingest_summary = summary
                st.session_state.total_parts = summary["total"]
                st.rerun()
            else:
                st.error("No source directory configured in config.yaml")

    if st.session_state.ingest_summary:
        summary = st.session_state.ingest_summary
        st.success(f"Ingested {summary['total']} parts from {len(summary['files'])} file(s)")
        for fname, count in summary["files"].items():
            if count:
                st.caption(f"  ✅ {fname}: {count} parts")
            else:
                st.caption(f"  ❌ {fname}: skipped")

    st.divider()
    st.caption("Built with ChromaDB + sentence-transformers + Streamlit")


# ── Main Search UI ─────────────────────────────────────────────────────────
st.title("🔧 Spare Parts Search")
st.markdown("Describe the part you need — the system finds the best match from your catalogue.")

# Init on first interaction
if not st.session_state.initialised:
    init_system()

# Search form
with st.form(key="search_form", clear_on_submit=False):
    col1, col2 = st.columns([4, 1])
    with col1:
        query = st.text_input(
            "What part are you looking for?",
            placeholder='e.g. "heating element for a Samsung oven" or "filter for commercial pizza prep station"',
            label_visibility="collapsed",
        )
    with col2:
        top_k = st.number_input("Results", min_value=1, max_value=50, value=10, label_visibility="collapsed")
    submitted = st.form_submit_button("🔍 Search", type="primary", use_container_width=True)

if submitted and query.strip():
    with st.spinner(f"Searching {st.session_state.total_parts} parts..."):
        cfg = st.session_state.cfg
        query_cfg = cfg.get("query", {})
        results = search_parts(
            query_text=query.strip(),
            embedder=st.session_state.embedder,
            db=st.session_state.db,
            top_k=top_k,
            min_score=query_cfg.get("min_score", 0.3),
        )
        st.session_state.last_query = query.strip()
        st.session_state.results = results

# Display results
if st.session_state.results:
    results = st.session_state.results
    st.divider()
    st.markdown(f"### Results for \"{st.session_state.last_query}\"")
    st.markdown(f"Found **{len(results)}** matching part(s)")
    st.divider()

    for i, r in enumerate(results, 1):
        score_pct = int(r["score"] * 100)
        score_color = "🟢" if score_pct >= 75 else "🟡" if score_pct >= 50 else "🟠"

        with st.container(border=True):
            cols = st.columns([1, 5])
            with cols[0]:
                st.markdown(f"## {i}")
            with cols[1]:
                st.markdown(f"**{r['part_number']}**  {score_color} {score_pct}% match")
                if r["description"]:
                    st.markdown(f"_{r['description']}_")
                if r["model"]:
                    st.markdown(f"📱 Compatible with: `{r['model']}`")

            # Metadata row
            meta_parts = []
            if r.get("quantity"):
                meta_parts.append(f"📦 Qty: {r['quantity']}")
            if r["source_file"]:
                meta_parts.append(f"📁 {r['source_file']}")
            if meta_parts:
                st.caption(" · ".join(meta_parts))

elif submitted and not query.strip():
    st.info("Enter a description of the part you need.")

# Empty state
elif not st.session_state.results and st.session_state.initialised:
    if st.session_state.total_parts == 0:
        st.info("📥 No parts indexed yet. Click **Initialise / Ingest** in the sidebar to load your data.")
        st.markdown("""
        Before you can search:
        1. Make sure your Excel files are in the directory specified in `config.yaml`
        2. Click **Initialise / Ingest** in the sidebar
        3. Start searching!
        """)
