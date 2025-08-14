from typing import List, Dict, Any

import streamlit as st


def render_header() -> None:
    st.markdown("## 📚 StudyMate — AI-Powered Academic Assistant")
    st.caption(
        "Upload PDFs, ask questions in natural language, and get answers with citations."
    )


def render_footer() -> None:
    st.markdown("---")
    st.caption("Built with Streamlit, PyMuPDF, SentenceTransformers, FAISS, and IBM Watsonx.")


def render_sources(sources: List[Dict[str, Any]]) -> None:
    if not sources:
        st.write("No sources available.")
        return
    # Deduplicate by (source, page)
    seen = set()
    deduped = []
    for s in sources:
        key = (s.get("source"), s.get("page"))
        if key not in seen:
            seen.add(key)
            deduped.append(s)

    for s in deduped:
        st.write(f"- {s.get('source')} — page {s.get('page')} (score: {s.get('score'):.3f})")


def apply_theme(background_hex: str = "#7FB3D6", accent_hex: str = "#F97316") -> None:
    """Inject lightweight CSS for background and accent (buttons/borders/links)."""
    css = f"""
    <style>
    /* Backgrounds */
    html, body, .stApp, [data-testid="stAppViewContainer"], section.main, .block-container {{
        background-color: {background_hex} !important;
        color: #0F172A !important; /* high-contrast body text */
    }}
    [data-testid="stSidebar"] > div:first-child {{
        background-color: {background_hex} !important;
    }}

    /* Headings */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {{
        color: {accent_hex} !important;
    }}

    /* General text */
    .stApp p, .stApp span, .stApp div, .stApp label {{
        color: #0F172A !important;
    }}

    /* Inputs & textareas */
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stSelectbox"] div[role="button"],
    .stMultiSelect [role="combobox"],
    .stNumberInput input {{
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid rgba(11, 46, 78, 0.15) !important;
        border-radius: 8px !important;
    }}
    [data-testid="stTextInput"] input:focus,
    [data-testid="stTextArea"] textarea:focus,
    .stNumberInput input:focus {{
        outline: none !important;
        border: 1px solid {accent_hex} !important;
        box-shadow: 0 0 0 2px rgba(249, 115, 22, 0.2) !important;
    }}

    /* Buttons */
    .stButton > button {{
        background-color: {accent_hex} !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
    }}
    .stButton > button:hover {{
        filter: brightness(0.95) !important;
    }}

    /* Links */
    a, a:visited {{
        color: {accent_hex} !important;
    }}
    
    /* File uploader dropzone */
    [data-testid="stFileUploaderDropzone"] {{
        border: 2px dashed {accent_hex} !important;
        background-color: rgba(249, 115, 22, 0.05) !important;
        border-radius: 10px !important;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


