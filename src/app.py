"""AdhikaarAI — Cross-Lingual Indian Citizen & Legal Rights Navigator."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.embedder import Param2Embedder  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
RECORDS_PATH = DATA_DIR / "records.json"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
ANCHORS_PATH = DATA_DIR / "anchors.npy"
ANCHORS_META_PATH = DATA_DIR / "anchors_meta.json"

SAMPLE_QUERIES: List[Tuple[str, str]] = [
    (
        "Hindi (हिंदी)",
        "बिल्डर ने मेरे फ्लैट का पजेशन दो साल लेट कर दिया है, मुझे ब्याज सहित पूरा रिफंड कैसे मिलेगा?",
    ),
    (
        "Tamil (தமிழ்)",
        "நான் வாங்கிய புதிய பிரிட்ஜ் ஒரு வாரத்தில் பழுதாகிவிட்டது, கடைக்காரர் மாற்ற மறுக்கிறார். நுகர்வோர் நீதிமன்றத்தில் எப்படி புகார் செய்வது?",
    ),
    (
        "Marathi (मराठी)",
        "माझ्या बँक खात्यातून ओटीपी शेअर न करता UPI द्वारे पैसे कापले गेले आहेत, मी कुठे तक्रार करू?",
    ),
    (
        "Bengali (বাংলা)",
        "সরকারি দপ্তরে আরটিআই আবেদন করার ৩০ দিন পরেও কোনো উত্তর পাইনি, এখন কোথায় আপিল করব?",
    ),
    (
        "Hinglish",
        "Company ne bina notice diye job se nikal diya aur 2 mahine ki salary bhi rok li hai, kya karun?",
    ),
    (
        "English",
        "My flat has severe wall seepage and ceiling cracks within two years of handover, is the builder required to repair it for free?",
    ),
]


@st.cache_resource(show_spinner="Loading AdhikaarAI legal index...")
def load_assets() -> Tuple[
    List[Dict[str, str]],
    np.ndarray,
    np.ndarray,
    List[Dict[str, Any]],
    Param2Embedder,
]:
    with open(RECORDS_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)
    with open(ANCHORS_META_PATH, "r", encoding="utf-8") as f:
        anchors_meta = json.load(f)
    embeddings = np.load(EMBEDDINGS_PATH)
    anchors = np.load(ANCHORS_PATH)
    embedder = Param2Embedder()
    return records, embeddings, anchors, anchors_meta, embedder


@st.cache_data(show_spinner=False)
def embed_query_cached(_embedder: Param2Embedder, query: str) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    vec = _embedder.embed(query, is_query=True, normalize=True)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return vec, latency_ms


def apply_theme_css(night_mode: bool) -> None:
    """Apply Neumorphism (Soft UI) Light Mode or Night Mode palette across Streamlit widgets."""
    if night_mode:
        p = {
            "bg": "#1D222B",
            "surface": "#1D222B",
            "surface_alt": "#222833",
            "sidebar_bg": "#151921",
            "text": "#E6EDF6",
            "muted": "#9AA8BC",
            "shadow_dark": "#13171E",
            "shadow_light": "#272E3A",
            "rim": "rgba(255, 255, 255, 0.05)",
            "accent": "#3B82F6",
            "accent_2": "#2563EB",
            "alert_bg": "#1F2837",
            "alert_text": "#E8F1FF",
        }
    else:
        p = {
            "bg": "#f8fae8",
            "surface": "#f8fae8",
            "surface_alt": "#eef1da",
            "sidebar_bg": "#e6ead0",
            "text": "#111827",
            "muted": "#4B5563",
            "shadow_dark": "#d4d7c2",
            "shadow_light": "#FFFFFF",
            "rim": "rgba(255, 255, 255, 0.80)",
            "accent": "#2563EB",
            "accent_2": "#1D4ED8",
            "alert_bg": "#eef2d9",
            "alert_text": "#1E3A8A",
        }

    st.markdown(
        f"""
        <style>
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
            background-color: {p["bg"]} !important;
            color: {p["text"]} !important;
        }}
        [data-testid="stSidebar"] {{
            background-color: {p["sidebar_bg"]} !important;
            border-right: none !important;
            box-shadow: 6px 0 18px {p["shadow_dark"]} !important;
        }}
        [data-testid="stSidebar"] > div:first-child {{
            background-color: transparent !important;
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp p, .stApp li, .stApp label, .stApp span,
        [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {{
            color: {p["text"]} !important;
        }}
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{
            color: {p["muted"]} !important;
        }}

        /* Extruded Neumorphic Cards */
        [class*="st-key-header_card"],
        [class*="st-key-authority_card"],
        [class*="st-key-result_card_"] {{
            background-color: {p["surface"]} !important;
            border: 1px solid {p["rim"]} !important;
            border-radius: 20px !important;
            padding: 1.1rem 1.25rem !important;
            box-shadow: 8px 8px 18px {p["shadow_dark"]}, -8px -8px 18px {p["shadow_light"]} !important;
            transition: transform 0.18s ease, box-shadow 0.18s ease !important;
        }}
        [class*="st-key-result_card_"]:hover {{
            box-shadow: 10px 10px 22px {p["shadow_dark"]}, -10px -10px 22px {p["shadow_light"]} !important;
        }}

        /* Inset Neumorphic Search Bar & Form */
        [data-testid="stForm"] {{
            background-color: {p["surface"]} !important;
            border: 1px solid {p["rim"]} !important;
            border-radius: 18px !important;
            padding: 0.75rem 0.9rem !important;
            box-shadow: 6px 6px 14px {p["shadow_dark"]}, -6px -6px 14px {p["shadow_light"]} !important;
        }}
        .stTextInput > div > div {{
            background-color: {p["surface"]} !important;
            border: none !important;
            border-radius: 14px !important;
            box-shadow: inset 4px 4px 8px {p["shadow_dark"]}, inset -4px -4px 8px {p["shadow_light"]} !important;
        }}
        .stTextInput [data-baseweb="input"],
        .stTextInput [data-baseweb="base-input"] {{
            background-color: transparent !important;
            box-shadow: none !important;
            border: none !important;
        }}
        .stTextInput input,
        .stTextInput [data-baseweb="input"] input,
        .stTextInput [data-baseweb="base-input"] input {{
            background-color: transparent !important;
            color: {p["text"]} !important;
            -webkit-text-fill-color: {p["text"]} !important;
            caret-color: {p["text"]} !important;
            border: none !important;
        }}
        .stTextInput input::placeholder,
        .stTextInput [data-baseweb="input"] input::placeholder {{
            color: {p["muted"]} !important;
            -webkit-text-fill-color: {p["muted"]} !important;
            opacity: 1 !important;
        }}

        /* Tactile Raised Pillow Buttons */
        .stButton > button[kind="secondary"],
        [data-testid="stLinkButton"] a,
        [data-testid="stExpander"] details {{
            background-color: {p["surface"]} !important;
            color: {p["text"]} !important;
            border: 1px solid {p["rim"]} !important;
            border-radius: 14px !important;
            box-shadow: 5px 5px 10px {p["shadow_dark"]}, -5px -5px 10px {p["shadow_light"]} !important;
            transition: all 0.15s ease !important;
        }}
        .stButton > button[kind="secondary"]:hover,
        [data-testid="stLinkButton"] a:hover {{
            transform: translateY(-1px);
            box-shadow: 7px 7px 14px {p["shadow_dark"]}, -7px -7px 14px {p["shadow_light"]} !important;
        }}
        .stButton > button[kind="secondary"]:active,
        [data-testid="stLinkButton"] a:active {{
            transform: translateY(0px);
            box-shadow: inset 4px 4px 8px {p["shadow_dark"]}, inset -4px -4px 8px {p["shadow_light"]} !important;
        }}

        /* Primary Accent CTA Pill */
        .stButton > button[kind="primary"],
        [data-testid="stFormSubmitButton"] button {{
            background: linear-gradient(135deg, {p["accent"]}, {p["accent_2"]}) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 14px !important;
            box-shadow: 5px 5px 12px {p["shadow_dark"]}, -3px -3px 10px {p["shadow_light"]} !important;
        }}
        .stButton > button[kind="primary"] *,
        [data-testid="stFormSubmitButton"] button * {{
            color: #FFFFFF !important;
        }}

        /* Neumorphic Key Rights Callout */
        [data-testid="stAlert"] {{
            background-color: {p["alert_bg"]} !important;
            border: 1px solid {p["rim"]} !important;
            border-left: 5px solid {p["accent"]} !important;
            border-radius: 18px !important;
            box-shadow: 7px 7px 16px {p["shadow_dark"]}, -7px -7px 16px {p["shadow_light"]} !important;
            color: {p["alert_text"]} !important;
        }}
        [data-testid="stAlert"] * {{
            color: {p["alert_text"]} !important;
        }}

        /* Soft Progress & Code Pills */
        [data-testid="stProgress"] > div > div {{
            background-color: {p["surface"]} !important;
            border-radius: 999px !important;
            box-shadow: inset 2px 2px 5px {p["shadow_dark"]}, inset -2px -2px 5px {p["shadow_light"]} !important;
        }}
        [data-testid="stProgress"] > div > div > div {{
            background: linear-gradient(90deg, {p["accent"]}, {p["accent_2"]}) !important;
            border-radius: 999px !important;
        }}
        code {{
            background-color: {p["surface_alt"]} !important;
            color: {p["text"]} !important;
            border-radius: 8px !important;
            padding: 0.12rem 0.4rem !important;
            box-shadow: inset 2px 2px 4px {p["shadow_dark"]}, inset -2px -2px 4px {p["shadow_light"]} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_result_card(
    rank: int,
    rec_idx: int,
    rec: Dict[str, str],
    score: float,
    button_prefix: str,
) -> None:
    """Render one retrieved legal provision or court precedent card."""
    badge = "Statutory Rule" if rec.get("record_type") == "statutory_rule" else "Court Precedent"
    confidence = max(0.0, min(1.0, float(score)))
    with st.container(border=True, key=f"result_card_{button_prefix}_{rec_idx}"):
        col_title, col_score = st.columns([4, 1])
        with col_title:
            st.markdown(f"**#{rank} · {rec['title']}**")
            st.caption(
                f"`{badge}` · **Authority:** {rec.get('category', 'Legal')} "
                f"({rec.get('forum', '')}) · **Ref:** {rec.get('statute_ref', '')}"
            )
        with col_score:
            st.metric("Similarity", f"{confidence:.3f}")
            st.progress(confidence)

        st.write(rec["text"])
        foot_col1, foot_col2 = st.columns([3, 1])
        with foot_col1:
            st.caption(f"Source: {rec.get('source', 'Indian Legal Corpus')} · ID: `{rec['id']}`")
        with foot_col2:
            if st.button("Find Similar Cases", key=f"{button_prefix}_{rec_idx}", use_container_width=True):
                st.session_state["similar_source_idx"] = rec_idx
                st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="AdhikaarAI — Cross-Lingual Legal Rights Navigator",
        page_icon="⚖️",
        layout="wide",
    )

    if not (RECORDS_PATH.exists() and EMBEDDINGS_PATH.exists() and ANCHORS_PATH.exists()):
        st.error(
            "Data artifacts missing in `src/data/`. Please run:\n"
            "`python -m src.prepare_data` and `python -m src.build_index` first."
        )
        return

    records, embeddings, anchors, anchors_meta, embedder = load_assets()

    if "query_input" not in st.session_state:
        st.session_state["query_input"] = ""
    if "active_query" not in st.session_state:
        st.session_state["active_query"] = ""
    if "similar_source_idx" not in st.session_state:
        st.session_state["similar_source_idx"] = None
    if "night_mode" not in st.session_state:
        st.session_state["night_mode"] = False

    with st.sidebar:
        st.header("AdhikaarAI")
        st.write("Cross-lingual Indian Citizen & Legal Rights Navigator.")
        st.divider()
        st.metric("Indexed Legal Records", len(records))
        statute_count = sum(1 for r in records if r.get("record_type") == "statutory_rule")
        st.caption(
            f"{statute_count} statutory rules + {len(records) - statute_count} Indian court judgments"
        )
        top_k = st.slider("Results to display", min_value=3, max_value=10, value=5)
        filter_type = st.radio(
            "Filter corpus",
            options=["All", "Statutory Rules Only", "Court Precedents Only"],
            index=0,
        )
        st.divider()
        st.caption(
            "Powered exclusively by **BharatGen Param 2 Embedding** (`param2-embedding`) "
            "via `/v1/embeddings` — pure dense retrieval & anchor routing (no LLMs, no re-rankers)."
        )

    with st.container(border=True, key="header_card"):
        header_left, header_right = st.columns([5, 1.3])
        with header_left:
            st.markdown("## ⚖️ AdhikaarAI — Cross-Lingual Indian Citizen & Legal Rights Navigator")
            st.caption(
                "BharatGen Embeddathon 2026 · Powered by `param2-embedding` · "
                f"{len(records)} Indian Statutory & Court Records · 5 Citizen Authority Forums"
            )
        with header_right:
            st.write("")
            night_mode = st.toggle("🌙 Night Mode", key="night_mode")
            st.caption("Active: Night Mode" if night_mode else "Active: ☀️ Light Mode")

    apply_theme_css(night_mode)

    st.write(
        "Describe your legal problem in **Hindi, Tamil, Marathi, Bengali, Hinglish, English**, or any "
        "scheduled Indian language to find applicable laws, court precedents, and the right redressal forum."
    )

    st.markdown("**Try a one-click multilingual sample query:**")
    sample_cols = st.columns(3)
    for idx, (label, sample_text) in enumerate(SAMPLE_QUERIES):
        with sample_cols[idx % 3]:
            if st.button(f"{label}", key=f"sample_{idx}", use_container_width=True):
                st.session_state["query_input"] = sample_text
                st.session_state["active_query"] = sample_text
                st.session_state["similar_source_idx"] = None
                st.rerun()

    with st.form("search_form", clear_on_submit=False):
        query_col, btn_col = st.columns([5, 1])
        with query_col:
            query_text = st.text_input(
                "Ask your legal or citizen rights question",
                key="query_input",
                placeholder="e.g., बिल्डर ने फ्लैट पजेशन में देरी की है / Company withheld my salary...",
                label_visibility="collapsed",
            )
        with btn_col:
            submitted = st.form_submit_button("Search Rights", type="primary", use_container_width=True)

    if submitted and query_text.strip():
        st.session_state["active_query"] = query_text.strip()
        st.session_state["similar_source_idx"] = None

    similar_idx = st.session_state.get("similar_source_idx")
    if similar_idx is not None:
        source_rec = records[similar_idx]
        st.info(
            f"**Item-to-Item Similarity Mode:** Showing cases & statutes most similar to "
            f"**{source_rec['title']}** (`{source_rec['id']}`)"
        )
        if st.button("← Back to Query Results"):
            st.session_state["similar_source_idx"] = None
            st.rerun()

        sim_scores = np.einsum("ij,j->i", embeddings, embeddings[similar_idx])
        ranked = [int(i) for i in np.argsort(-sim_scores) if int(i) != similar_idx][:top_k]
        for rank, rec_i in enumerate(ranked, start=1):
            render_result_card(
                rank=rank,
                rec_idx=rec_i,
                rec=records[rec_i],
                score=float(sim_scores[rec_i]),
                button_prefix="sim_nested",
            )
        return

    active_query = st.session_state.get("active_query", "").strip()
    if not active_query:
        st.caption("Select a sample query above or enter your own question in any Indian language.")
        return

    with st.spinner("Embedding query with BharatGen Param 2..."):
        q_vec, api_ms = embed_query_cached(embedder, active_query)

    t_search0 = time.perf_counter()
    anchor_scores = np.einsum("ij,j->i", anchors, q_vec)
    best_anchor_idx = int(np.argmax(anchor_scores))
    best_anchor = anchors_meta[best_anchor_idx]

    doc_scores = np.einsum("ij,j->i", embeddings, q_vec)
    if filter_type == "All":
        routed_authority = best_anchor["name"]
        rank_scores = doc_scores.astype(np.float32, copy=True)
        for idx, rec in enumerate(records):
            if rec.get("category") == routed_authority:
                rank_scores[idx] += 0.06
            if rec.get("record_type") == "statutory_rule":
                rank_scores[idx] += 0.04
        ranked_indices = [int(i) for i in np.argsort(-rank_scores)]
    elif filter_type == "Statutory Rules Only":
        ranked_indices = [
            int(i)
            for i in np.argsort(-doc_scores)
            if records[int(i)].get("record_type") == "statutory_rule"
        ]
    else:
        ranked_indices = [
            int(i)
            for i in np.argsort(-doc_scores)
            if records[int(i)].get("record_type") == "court_case"
        ]
    top_indices = ranked_indices[:top_k]
    search_ms = (time.perf_counter() - t_search0) * 1000.0

    with st.container(border=True, key="authority_card"):
        a_col1, a_col2 = st.columns([3, 1])
        with a_col1:
            st.markdown(f"### Recommended Forum / Authority: `{best_anchor['name']}`")
            st.write(f"**Where to file:** {best_anchor['forum']}")
            st.link_button("Visit Official Portal ↗", best_anchor["portal"])
        with a_col2:
            st.metric("Anchor Confidence", f"{float(anchor_scores[best_anchor_idx]):.3f}")
            st.caption(f"Query embed: {api_ms:.0f} ms · Vector search: {search_ms:.1f} ms")

        with st.expander("View all 5 Authority Routing scores"):
            anchor_cols = st.columns(len(anchors_meta))
            for idx, (col, meta) in enumerate(zip(anchor_cols, anchors_meta)):
                with col:
                    st.metric(meta["name"], f"{float(anchor_scores[idx]):.3f}")

    key_rights = best_anchor.get("key_rights", [])
    if key_rights:
        bullets = "\n".join(f"- {right}" for right in key_rights)
        st.info(f"#### 🛡️ Your Key Rights (In Simple Words)\n\n{bullets}")

    st.markdown("### Top Matching Rights & Precedents")
    for rank, rec_i in enumerate(top_indices, start=1):
        render_result_card(
            rank=rank,
            rec_idx=rec_i,
            rec=records[rec_i],
            score=float(doc_scores[rec_i]),
            button_prefix="sim_main",
        )


if __name__ == "__main__":
    main()
