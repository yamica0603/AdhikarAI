"""AdhikaarAI — Cross-Lingual Indian Citizen & Legal Rights Navigator."""

from __future__ import annotations

import json
import re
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
EVAL_RESULTS_PATH = ROOT_DIR / "evaluation" / "results.md"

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

MARATHI_MARKERS = (
    "आहे",
    "आहेत",
    "नाही",
    "माझे",
    "माझ्या",
    "माझी",
    "मला",
    "केले",
    "केली",
    "परत",
    "तक्रार",
    "फ्लॅट",
    "पैसे",
)

REGIONAL_LANG_NAMES: Dict[str, str] = {
    "hi": "हिन्दी / Hindi",
    "mr": "मराठी / Marathi",
    "ta": "தமிழ் / Tamil",
    "bn": "বাংলা / Bengali",
}

REGIONAL_PILL_TO_CODE: Dict[str, str] = {
    "हिन्दी": "hi",
    "मराठी": "mr",
    "தமிழ்": "ta",
    "বাংলা": "bn",
}

RIGHTS_HEADERS: Dict[str, str] = {
    "hi": "🛡️ आपके मुख्य अधिकार (सरल शब्दों में)",
    "mr": "🛡️ तुमचे मुख्य हक्क (सोप्या शब्दांत)",
    "ta": "🛡️ உங்கள் முக்கிய உரிமைகள் (எளிய தமிழில்)",
    "bn": "🛡️ আপনার মূল অধিকার (সহজ ভাষায়)",
    "en": "🛡️ Your Key Rights (In Simple Words)",
}


def detect_query_language(text: str) -> str:
    """Detect Indian query language from Unicode script ranges (zero API calls)."""
    has_devanagari = False
    for ch in text:
        code = ord(ch)
        if 0x0B80 <= code <= 0x0BFF:
            return "ta"
        if 0x0980 <= code <= 0x09FF:
            return "bn"
        if 0x0900 <= code <= 0x097F:
            has_devanagari = True
    if has_devanagari:
        if any(marker in text for marker in MARATHI_MARKERS):
            return "mr"
        return "hi"
    return "en"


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
def load_eval_metrics() -> Dict[str, str]:
    """Read summary metrics from evaluation/results.md so sidebar stays in sync."""
    defaults = {
        "Query Count": "50",
        "Recall@1": "92.0%",
        "Recall@3": "100.0%",
        "Recall@5": "100.0%",
        "MRR": "0.9533",
        "Authority Acc": "78.0%",
        "Mean Latency": "1307.4 ms",
        "Median Latency": "1244.5 ms",
    }
    if not EVAL_RESULTS_PATH.exists():
        return defaults
    text = EVAL_RESULTS_PATH.read_text(encoding="utf-8")
    patterns = {
        "Query Count": r"\*\*Test Queries\*\*:\s*(\d+)",
        "Recall@1": r"\*\*Recall@1\*\*\s*\|\s*\*\*([^*]+)\*\*",
        "Recall@3": r"\*\*Recall@3\*\*\s*\|\s*\*\*([^*]+)\*\*",
        "Recall@5": r"\*\*Recall@5\*\*\s*\|\s*\*\*([^*]+)\*\*",
        "MRR": r"\*\*MRR \(Mean Reciprocal Rank\)\*\*\s*\|\s*\*\*([^*]+)\*\*",
        "Authority Acc": r"\*\*Authority Routing Accuracy\*\*\s*\|\s*\*\*([^*]+)\*\*",
        "Mean Latency": r"\*\*Mean Query Latency\*\*\s*\|\s*\*\*([^*]+)\*\*",
        "Median Latency": r"\*\*Median \(p50\) Latency\*\*\s*\|\s*\*\*([^*]+)\*\*",
    }
    parsed = dict(defaults)
    for key, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            parsed[key] = m.group(1).strip()
    return parsed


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
        [class*="st-key-sidebar_eval"] [data-testid="stMetricValue"] {{
            font-size: 1.15rem !important;
            line-height: 1.25 !important;
            font-weight: 700 !important;
        }}
        [class*="st-key-sidebar_eval"] [data-testid="stMetricLabel"] {{
            font-size: 0.78rem !important;
        }}
        [class*="st-key-sidebar_eval"] [data-testid="stMetric"] {{
            padding: 2px 0 !important;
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
        [data-testid="stLinkButton"] a {{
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

        /* Expander (All States: Closed, Hover, Focus, Active, Open) */
        [data-testid="stExpander"],
        [data-testid="stExpander"] details,
        [data-testid="stExpander"] details[open] {{
            background-color: {p["surface"]} !important;
            color: {p["text"]} !important;
            border: 1px solid {p["rim"]} !important;
            border-radius: 14px !important;
            box-shadow: 5px 5px 10px {p["shadow_dark"]}, -5px -5px 10px {p["shadow_light"]} !important;
            overflow: hidden !important;
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary:hover,
        [data-testid="stExpander"] summary:focus,
        [data-testid="stExpander"] summary:focus-visible,
        [data-testid="stExpander"] summary:active,
        [data-testid="stExpander"] details[open] > summary {{
            background-color: {p["surface_alt"]} !important;
            color: {p["text"]} !important;
            outline: none !important;
        }}
        [data-testid="stExpander"] summary svg,
        [data-testid="stExpander"] summary span {{
            color: {p["text"]} !important;
            fill: {p["text"]} !important;
        }}
        [data-testid="stExpanderDetails"] {{
            background-color: {p["surface"]} !important;
            color: {p["text"]} !important;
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


def render_search_results(
    active_query: str,
    best_anchor: Dict[str, Any],
    best_anchor_idx: int,
    anchor_scores: np.ndarray,
    anchors_meta: List[Dict[str, Any]],
    records: List[Dict[str, str]],
    doc_scores: np.ndarray,
    top_indices: List[int],
    api_ms: float,
    search_ms: float,
) -> None:
    """Render Recommended Forum banner, localized Key Rights card, and matching records."""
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

    raw_rights = best_anchor.get("key_rights", {})
    if isinstance(raw_rights, dict) and raw_rights:
        detected_lang = detect_query_language(active_query)
        regional_option = (
            f"Regional Language ({REGIONAL_LANG_NAMES[detected_lang]})"
            if detected_lang != "en"
            else "Regional Language"
        )
        mode_options = [regional_option, "English"]
        if st.session_state.get("rights_last_query") != active_query:
            st.session_state["rights_last_query"] = active_query
            st.session_state["rights_mode_toggle"] = (
                regional_option if detected_lang != "en" else "English"
            )
        elif st.session_state.get("rights_mode_toggle") not in mode_options:
            st.session_state["rights_mode_toggle"] = (
                regional_option if detected_lang != "en" else "English"
            )

        selected_mode = st.radio(
            "Key Rights Language",
            options=mode_options,
            horizontal=True,
            key="rights_mode_toggle",
            label_visibility="collapsed",
        )
        if selected_mode == "English":
            active_lang = "en"
        elif detected_lang != "en":
            active_lang = detected_lang
        else:
            pill_choice = st.radio(
                "Choose Regional Language",
                options=list(REGIONAL_PILL_TO_CODE.keys()),
                horizontal=True,
                key="rights_manual_lang",
                label_visibility="collapsed",
            )
            active_lang = REGIONAL_PILL_TO_CODE[pill_choice]

        rights_list = raw_rights.get(active_lang) or raw_rights.get("en", [])
        header = RIGHTS_HEADERS.get(active_lang, RIGHTS_HEADERS["en"])
        if rights_list:
            bullets = "\n".join(f"- {right}" for right in rights_list)
            st.info(f"#### {header}\n\n{bullets}")
    elif isinstance(raw_rights, list) and raw_rights:
        bullets = "\n".join(f"- {right}" for right in raw_rights)
        st.info(f"#### {RIGHTS_HEADERS['en']}\n\n{bullets}")

    st.markdown("### Top Matching Rights & Precedents")
    for rank, rec_i in enumerate(top_indices, start=1):
        render_result_card(
            rank=rank,
            rec_idx=rec_i,
            rec=records[rec_i],
            score=float(doc_scores[rec_i]),
            button_prefix="sim_main",
        )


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
        eval_metrics = load_eval_metrics()
        with st.container(key="sidebar_eval"):
            st.markdown(f"**📊 Model Evaluation ({eval_metrics['Query Count']} Queries)**")
            m_col1, m_col2 = st.columns(2)
            with m_col1:
                st.metric("Recall@1", eval_metrics["Recall@1"])
                st.metric("Recall@5", eval_metrics["Recall@5"])
                st.metric("MRR", eval_metrics["MRR"])
            with m_col2:
                st.metric("Recall@3", eval_metrics["Recall@3"])
                st.metric("Authority", eval_metrics["Authority Acc"])
            st.caption(
                f"p50 latency: {eval_metrics['Median Latency']} · Mean: {eval_metrics['Mean Latency']} "
                "(Standard, Noisy/Colloquial & Court Precedents, `evaluation/results.md`)"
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

    max_anchor_score = float(anchor_scores[best_anchor_idx])
    top_record_similarity = float(max(doc_scores[i] for i in top_indices)) if top_indices else 0.0
    if st.session_state.get("guardrail_last_query") != active_query:
        st.session_state["guardrail_last_query"] = active_query
        st.session_state["show_low_conf_matches"] = False

    if max_anchor_score < 0.48 and top_record_similarity < 0.50:
        top_score = max(max_anchor_score, top_record_similarity)
        st.warning(
            "#### ⚠️ No Indian Legal or Citizen Rights Dispute Detected\n\n"
            f"Your query does not appear to describe a legal, consumer, housing, cyber, labor, or RTI "
            f"dispute (Confidence: {top_score:.3f} < 0.50 threshold). Please describe a specific dispute "
            "or rights question in any Indian language or English."
        )
        show_anyway = st.toggle(
            "Show low-confidence matches anyway",
            key="show_low_conf_matches",
        )
        if not show_anyway:
            return

    render_search_results(
        active_query=active_query,
        best_anchor=best_anchor,
        best_anchor_idx=best_anchor_idx,
        anchor_scores=anchor_scores,
        anchors_meta=anchors_meta,
        records=records,
        doc_scores=doc_scores,
        top_indices=top_indices,
        api_ms=api_ms,
        search_ms=search_ms,
    )


if __name__ == "__main__":
    main()
