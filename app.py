import os
import time
import base64
from typing import List, Dict, Any

import streamlit as st
import streamlit.components.v1 as components

from utils.pdf_processor import save_uploaded_files, extract_text_from_pdfs, chunk_documents
from utils.embeddings import EmbeddingIndex
from utils.llm_query import generate_answer
from utils.config import get_huggingface_token
from templates.custom_ui import render_header, render_footer, render_sources, apply_theme
from utils.planner import (
    load_planner_state,
    save_planner_state,
    add_todo_item,
    toggle_todo_done,
    delete_todo_item,
    add_event_item,
    delete_event_item,
    find_due_reminders,
    generate_beep_wav,
)


def _init_session_state() -> None:
    if "embedding_index" not in st.session_state:
        st.session_state["embedding_index"] = None
    if "chunks" not in st.session_state:
        st.session_state["chunks"] = []
    if "retrieval_top_k" not in st.session_state:
        st.session_state["retrieval_top_k"] = 5


def main() -> None:
    st.set_page_config(page_title="StudyMate - AI Academic Assistant", page_icon="📚", layout="wide")
    _init_session_state()

    # Apply initial theme (will be overridden by sidebar selection)
    apply_theme("#F3F4F6", accent_hex="#6B7280")

    render_header()

    with st.sidebar:
        st.subheader("Settings")
        embedding_model_name = st.selectbox(
            "Embedding model",
            options=[
                "sentence-transformers/all-MiniLM-L6-v2",
                "sentence-transformers/all-mpnet-base-v2",
                "multi-qa-MiniLM-L6-cos-v1",
            ],
            index=0,
            help="Model used to embed document chunks and queries",
        )

        chunk_size = st.slider(
            "Chunk size (tokens approx.)",
            min_value=200,
            max_value=1200,
            value=400,
            step=50,
            help="Approximate token-sized chunks; actual split is by words",
        )
        chunk_overlap = st.slider(
            "Chunk overlap",
            min_value=0,
            max_value=300,
            value=60,
            step=10,
            help="Overlap between consecutive chunks to preserve context",
        )
        st.session_state["retrieval_top_k"] = st.slider(
            "Top K (retrieve)", min_value=1, max_value=10, value=2, step=1
        )

        max_answer_tokens = st.slider(
            "Max answer tokens",
            min_value=32,
            max_value=512,
            value=64,
            step=16,
            help="Lower values respond faster; 128 is a good default for brief answers",
        )

        st.markdown("---")
        llm_backend = st.selectbox(
            "Answering model",
            options=["Auto (prefer Watsonx)", "Local (FLAN-T5)", "IBM Watsonx", "Hugging Face (Granite)"],
            index=0,
            help="Choose which LLM backend to use for answering",
        )
        local_model = st.selectbox(
            "Local model (CPU)",
            options=["google/flan-t5-small", "google/flan-t5-base"],
            index=1,
            help="Used when backend is Local or Auto without Watsonx creds",
        )
        hf_token = None
        hf_model = "ibm-granite/granite-8b-instruct"
        if llm_backend == "Hugging Face (Granite)":
            st.markdown("#### Hugging Face settings")
            default_hf = get_huggingface_token() or ""
            hf_token = st.text_input(
                "HF API Token",
                type="password",
                value=default_hf,
                help="Your Hugging Face access token (read permissions). You can also set HUGGINGFACE_API_TOKEN in a .env file.",
            )
            hf_choice = st.selectbox(
                "Model",
                options=[
                    "ibm-granite/granite-8b-instruct",
                    "ibm-granite/granite-7b-instruct",
                    "ibm-granite/granite-13b-instruct",
                    "Custom…",
                ],
                index=0,
                help="Select a Granite model or choose Custom to enter any HF model id",
            )
            if hf_choice == "Custom…":
                hf_model = st.text_input(
                    "Custom model id",
                    value="google/flan-t5-base",
                    help="Any HF model repo id that supports text generation",
                )
            else:
                hf_model = hf_choice
        st.caption(
            "If using IBM Watsonx, set environment variables: WATSONX_API_KEY, WATSONX_URL, and WATSONX_PROJECT_ID or WATSONX_SPACE_ID."
        )

        st.markdown("---")
        theme_color = st.color_picker("Theme color", value="#F3F4F6", help="Background color for app and sidebar")
        # Re-apply theme with user selection
        apply_theme(theme_color, accent_hex="#6B7280")

    tab_chat, tab_planner = st.tabs(["Ask PDF", "Planner"])

    with tab_planner:
        state = load_planner_state()
        st.subheader("To-Do List")
        col_in, col_add = st.columns([4, 1])
        with col_in:
            todo_text = st.text_input("Add a task", placeholder="e.g., Read chapter 5")
        with col_add:
            if st.button("Add", key="add_todo_btn"):
                add_todo_item(state, todo_text)
                save_planner_state(state)
                st.rerun()

        for t in list(state.get("todos", [])):
            c1, c2, c3 = st.columns([0.1, 0.8, 0.1])
            with c1:
                done = st.checkbox("", value=bool(t.get("done")), key=f"todo_{t['id']}")
                if done != bool(t.get("done")):
                    toggle_todo_done(state, t["id"], done)
                    save_planner_state(state)
            with c2:
                st.write(("~~" + t.get("text", "") + "~~") if done else t.get("text", ""))
            with c3:
                if st.button("🗑", key=f"del_{t['id']}"):
                    delete_todo_item(state, t["id"])
                    save_planner_state(state)
                    st.rerun()

        st.markdown("---")
        st.subheader("Schedule (Calendar)")
        with st.form("add_event_form", clear_on_submit=True):
            colA, colB, colC, colD = st.columns([2, 1, 1, 1])
            with colA:
                ev_title = st.text_input("Title", placeholder="e.g., Math exam")
            with colB:
                ev_date = st.date_input("Date")
            with colC:
                ev_time = st.time_input("Time")
            with colD:
                ev_duration = st.number_input("Duration (min)", min_value=5, max_value=600, value=60, step=5)
            notes = st.text_area("Notes", placeholder="Optional notes")
            reminder = st.number_input("Reminder (min before)", min_value=0, max_value=120, value=10, step=5)
            submitted = st.form_submit_button("Add event")
            if submitted:
                add_event_item(state, ev_title, ev_date, ev_time, int(ev_duration), notes, int(reminder))
                save_planner_state(state)
                st.success("Event added.")

        if state.get("events"):
            st.markdown("#### Upcoming events")
            for e in sorted(state["events"], key=lambda x: (x.get("date"), x.get("time"))):
                col1, col2, col3, col4, col5 = st.columns([2, 1, 1, 1, 0.5])
                col1.write(f"{e.get('title')} — {e.get('notes','')}")
                col2.write(e.get("date"))
                col3.write(e.get("time"))
                col4.write(f"{e.get('duration_min')} min")
                if col5.button("🗑", key=f"del_evt_{e['id']}"):
                    delete_event_item(state, e["id"])
                    save_planner_state(state)
                    st.rerun()

        # Reminders check
        due = find_due_reminders(state)
        if due:
            # Visual toast
            try:
                st.toast("Reminder: " + ", ".join([d.get("title", "Event") for d in due]))
            except Exception:
                st.warning("Reminder: " + ", ".join([d.get("title", "Event") for d in due]))

            # Attempt to play a short beep using an embedded audio tag
            try:
                wav_bytes = generate_beep_wav()
                b64 = base64.b64encode(wav_bytes).decode("ascii")
                components.html(
                    f"""
                    <audio autoplay style="display:none">
                      <source src="data:audio/wav;base64,{b64}" type="audio/wav">
                    </audio>
                    """,
                    height=0,
                )
            except Exception:
                pass

        st.caption("Planner data is stored locally under data/planner_state.json")

        # Optional auto-refresh to catch reminders in real-time
        st.checkbox(
            "Live reminders (auto refresh)",
            value=st.session_state.get("planner_live", False),
            key="planner_live",
            help="Auto-refresh every 5s to trigger reminders when Planner is open",
        )
        if st.session_state.get("planner_live"):
            time.sleep(5)
            st.rerun()

    with tab_chat:
        if st.session_state.get("planner_live"):
            col_warn1, col_warn2 = st.columns([0.8, 0.2])
            with col_warn1:
                st.info("Live reminders are enabled and may interrupt Q&A. You can turn them off in Planner tab.")
            with col_warn2:
                if st.button("Turn off", key="disable_live"):
                    st.session_state["planner_live"] = False
                    st.rerun()
        st.markdown("### Upload PDFs")
    uploaded_files = st.file_uploader(
        "Choose one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    col_proc, col_reset = st.columns([1, 1])
    with col_proc:
        process_clicked = st.button("Process documents", type="primary")
    with col_reset:
        reset_clicked = st.button("Reset session")

    if reset_clicked:
        st.session_state["embedding_index"] = None
        st.session_state["chunks"] = []
        st.success("Session cleared.")

    if process_clicked:
        try:
            if not uploaded_files:
                st.warning("Please upload at least one PDF.")
            else:
                data_dir = os.path.join("data", "uploaded_pdfs")
                os.makedirs(data_dir, exist_ok=True)

                with st.spinner("Saving files..."):
                    saved_paths = save_uploaded_files(uploaded_files, data_dir)

                st.success(f"Saved {len(saved_paths)} file(s).")

                with st.spinner("Extracting text from PDFs..."):
                    documents = extract_text_from_pdfs(saved_paths)
                st.info(f"Extracted text from {len(saved_paths)} file(s).")

                with st.spinner("Chunking documents..."):
                    chunks = chunk_documents(documents, chunk_size=chunk_size, overlap=chunk_overlap)
                st.session_state["chunks"] = chunks
                st.write(f"Created {len(chunks)} chunks.")

                with st.spinner("Building FAISS index and computing embeddings..."):
                    index = EmbeddingIndex(model_name=embedding_model_name)
                    index.add_documents(chunks)
                st.session_state["embedding_index"] = index
                st.success("Index ready. You can now ask questions.")
        except Exception as exc:
            st.error(f"Processing failed: {exc}")

    st.markdown("---")
    st.markdown("### Ask a question")
    user_question = st.text_input("Enter your question", placeholder="e.g., Summarize the key findings on page 3")
    ask_clicked = st.button("Ask", disabled=st.session_state.get("embedding_index") is None)

    if ask_clicked:
        if not user_question or not user_question.strip():
            st.warning("Please enter a non-empty question.")
        elif st.session_state.get("embedding_index") is None:
            st.warning("Please process documents first.")
        else:
            try:
                with st.spinner("Searching relevant chunks..."):
                    results = st.session_state["embedding_index"].search(
                        user_question, top_k=st.session_state["retrieval_top_k"]
                    )

                context_blocks = []
                cited_sources: List[Dict[str, Any]] = []
                for res in results:
                    meta = res.get("metadata", {})
                    source_name = os.path.basename(meta.get("source", ""))
                    page = meta.get("page", "?")
                    context_blocks.append(
                        f"[source: {source_name} p. {page}]\n{res['text']}"
                    )
                    cited_sources.append({"source": source_name, "page": page, "score": res.get("score", 0.0)})

                context_text = "\n\n".join(context_blocks)

                with st.spinner("Generating answer with LLM..."):
                    backend_map = {
                        "Auto (prefer Watsonx)": "auto",
                        "Local (FLAN-T5)": "local",
                        "IBM Watsonx": "watsonx",
                        "Hugging Face (Granite)": "hf",
                    }
                    answer_text = generate_answer(
                        question=user_question,
                        context=context_text,
                        backend=backend_map.get(llm_backend, "auto"),
                        local_model=local_model,
                        hf_model=hf_model,
                        hf_token=hf_token,
                        max_new_tokens=max_answer_tokens,
                    )

                st.markdown("### Answer")
                st.write(answer_text)

                st.markdown("### Sources")
                render_sources(cited_sources)

            except Exception as exc:
                st.error(f"Failed to generate answer: {exc}")

    render_footer()


if __name__ == "__main__":
    main()


