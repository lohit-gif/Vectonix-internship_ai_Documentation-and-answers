"""Main Streamlit application for the AI Document Summarizer & QA Tool."""

import html
import tempfile
from pathlib import Path

import streamlit as st

from src.chunking import evaluate_chunking_strategies
from src.config import AppConfig
from src.evaluation import RAGEvaluator
from src.exceptions import DocumentToolError, ScannedPDFError
from src.models import ConversationTurn, ProcessingStatus, QAResponse, SummaryResult
from src.rag import RAGPipeline

_EXEC_ICONS = {
    "Main Topic": "🎯",
    "Research Objective": "🔬",
    "Important Concepts": "🧠",
    "Research Methodology": "⚙️",
    "Major Findings": "📊",
    "Conclusion": "✅",
}
_NOT_STATED = "Not explicitly stated in the provided document."


def load_css() -> None:
    """Inject custom CSS styling from assets/styles.css when present."""
    css_path = Path("assets/styles.css")
    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    """Create and warm up a cached RAGPipeline with cloud-safe storage fallback."""
    config = AppConfig()
    try:
        config.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        config.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
        pipeline = RAGPipeline(config=config)
    except Exception:
        fallback_dir = Path(tempfile.gettempdir()) / "rag_tool_data"
        fallback_dir.mkdir(parents=True, exist_ok=True)
        config.chroma_persist_dir = fallback_dir / "chroma_db"
        config.sqlite_db_path = fallback_dir / "metadata.db"
        pipeline = RAGPipeline(config=config)

    pipeline.load_stored_documents_into_vector_store()
    return pipeline


def _kpi_card(title: str, value: str | int, subtitle: str, icon: str, accent: str) -> str:
    return (
        f'<div class="kpi-card" style="border-top-color:{accent};">'
        f'  <div class="kpi-top"><span class="kpi-title">{html.escape(title)}</span>'
        f'  <span class="kpi-icon">{icon}</span></div>'
        f'  <div class="kpi-value">{html.escape(str(value))}</div>'
        f'  <div class="kpi-sub">{html.escape(subtitle)}</div>'
        f"</div>"
    )


def _render_home_dashboard(pipeline: RAGPipeline) -> None:
    st.subheader("Home Dashboard")
    stats = pipeline.db.get_dashboard_stats()

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        _kpi_card(
            "Uploaded Docs",
            stats["total_documents"],
            "PDF & TXT sources registered",
            "📚",
            "#2563eb",
        ),
        unsafe_allow_html=True,
    )
    c2.markdown(
        _kpi_card(
            "Processed Docs",
            stats["processed_documents"],
            "Extracted & vector-indexed",
            "⚡",
            "#4f46e5",
        ),
        unsafe_allow_html=True,
    )
    c3.markdown(
        _kpi_card(
            "Questions Asked",
            stats["questions_asked"],
            "Grounded RAG queries logged",
            "💬",
            "#059669",
        ),
        unsafe_allow_html=True,
    )
    c4.markdown(
        _kpi_card(
            "Indexed Chunks",
            stats["total_chunks"],
            "Active searchable passages",
            "🧩",
            "#0284c7",
        ),
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    col_sys, col_act = st.columns([1.05, 1.95])
    with col_sys:
        llm_status = (
            f"Configured ({pipeline.config.openai_model})"
            if pipeline.qa_engine.has_configured_llm()
            else "Extractive Fallback (Offline)"
        )
        st.markdown(
            f"""
            <div class="surface-card">
                <h4 style="margin-top:0;">System Health &amp; Backends</h4>
                <p style="margin:0.35rem 0;"><strong>Embedder:</strong>
                    <span class="mono-pill">{html.escape(pipeline.embedder.active_backend)}</span>
                    <span class="mono-pill">{html.escape(pipeline.embedder.model_name)}</span>
                </p>
                <p style="margin:0.45rem 0;"><strong>Vector DB:</strong>
                    <span class="mono-pill">{html.escape(pipeline.vector_store.backend_name)}</span>
                </p>
                <p style="margin:0.45rem 0;"><strong>QA Mode:</strong>
                    <span class="badge-extractive">{html.escape(llm_status)}</span>
                </p>
                <p style="margin:0.45rem 0 0 0;"><strong>Chunker:</strong>
                    <span class="mono-pill">{html.escape(pipeline.chunk_strategy)} ({pipeline.chunk_size} / {pipeline.chunk_overlap})</span>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_act:
        st.markdown('<div class="surface-card"><h4 style="margin-top:0;">Recent Activity</h4>', unsafe_allow_html=True)
        activity = stats["recent_activity"]
        if not activity:
            st.info("No activity recorded yet. Head to **Document Upload** to ingest your first PDF or TXT file.")
        else:
            items_html = []
            for item in activity:
                dot_cls = "dot-upload" if item["type"] == "upload" else "dot-qa"
                items_html.append(
                    f'<div class="activity-item">'
                    f'  <div class="activity-dot {dot_cls}"></div>'
                    f'  <div><div class="activity-text">{html.escape(item["summary"])}</div>'
                    f'  <div class="activity-time">{html.escape(item["timestamp"][:19].replace("T", " "))} UTC</div></div>'
                    f"</div>"
                )
            st.markdown("".join(items_html), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


def _render_document_upload(pipeline: RAGPipeline, chunk_size: int, chunk_overlap: int) -> None:
    st.subheader("Document Upload & Processing")
    st.markdown(
        """
        <div class="stage-strip">
            <span class="stage-chip">1. Validate</span><span class="stage-arrow">&rarr;</span>
            <span class="stage-chip">2. Extract Pages/Lines</span><span class="stage-arrow">&rarr;</span>
            <span class="stage-chip">3. Clean</span><span class="stage-arrow">&rarr;</span>
            <span class="stage-chip">4. Chunk</span><span class="stage-arrow">&rarr;</span>
            <span class="stage-chip">5. Embed</span><span class="stage-arrow">&rarr;</span>
            <span class="stage-chip">6. Index Vector DB</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Drop a .pdf or .txt document here (max 50 MB)",
        type=["pdf", "txt"],
        accept_multiple_files=False,
    )
    col_opt, col_btn = st.columns([3, 1.5])
    overwrite_existing = col_opt.checkbox(
        "Re-index if this exact document already exists",
        value=False,
        help="Duplicate uploads are prevented automatically when unchecked.",
    )
    process_clicked = (
        col_btn.button("Process & Index", type="primary", use_container_width=True)
        if uploaded is not None
        else False
    )

    if uploaded is not None and process_clicked:
        progress_bar = st.progress(0.0)
        status_text = st.empty()

        def on_status(status: ProcessingStatus) -> None:
            progress_bar.progress(min(1.0, max(0.0, status.progress)))
            status_text.info(f"**{status.stage.title()}**: {status.message}")

        try:
            parsed, chunks = pipeline.ingest_uploaded_file(
                uploaded,
                status_callback=on_status,
                overwrite=overwrite_existing,
            )
            st.session_state["last_parsed"] = parsed
            st.session_state["last_chunks"] = chunks
            st.session_state["active_doc_id"] = parsed.document_id

            idx_res = pipeline.last_indexing_result
            if idx_res and idx_res.skipped_duplicate:
                st.warning(idx_res.message)
            else:
                st.success(
                    f"Processed **{parsed.document_name}** (`{parsed.document_id}`) "
                    f"into **{len(chunks)}** chunks."
                )
            for warning in parsed.warnings:
                st.warning(warning)

        except ScannedPDFError as exc:
            progress_bar.empty()
            status_text.empty()
            st.error(str(exc))
            st.info(
                "Tip: Run OCR (such as Tesseract or Adobe OCR) to embed a text "
                "layer into the scanned PDF, then re-upload."
            )
        except DocumentToolError as exc:
            progress_bar.empty()
            status_text.empty()
            st.error(f"Upload / Processing Error: {exc}")

    if "last_parsed" in st.session_state:
        parsed = st.session_state["last_parsed"]
        chunks = st.session_state["last_chunks"]
        st.divider()
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Document ID", parsed.document_id)
        col2.metric("File Type", parsed.file_type.upper())
        col3.metric(
            "Pages / Units",
            f"{parsed.non_empty_pages}/{parsed.total_pages}"
            if parsed.file_type == "pdf"
            else len(parsed.units),
        )
        col4.metric("Total Chunks", len(chunks))

        with st.expander("Preview Extracted Pages / Source Units", expanded=False):
            for unit in parsed.units[:10]:
                st.markdown(
                    f"**{unit.source_reference}** | "
                    f"Chars: `{unit.char_count}` | "
                    f"Uploaded: `{unit.upload_date}`"
                )
                st.text(unit.extracted_text[:600])

        with st.expander("Preview Chunk Metadata", expanded=False):
            st.json([c.to_dict() for c in chunks[:5]])

        with st.expander("Chunking Strategy Comparison (Current Document)", expanded=False):
            benchmarks = evaluate_chunking_strategies(
                parsed, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            st.dataframe(
                [
                    {
                        "Strategy": b.strategy,
                        "Chunks": b.chunk_count,
                        "Avg Chars": b.avg_chars,
                        "Min Chars": b.min_chars,
                        "Max Chars": b.max_chars,
                        "Mid-Sentence Breaks": b.mid_sentence_breaks,
                        "Complete Sentence Rate": b.complete_sentence_rate,
                        "Time (ms)": b.elapsed_ms,
                    }
                    for b in benchmarks
                ],
                use_container_width=True,
            )


def _select_document_for_summary(pipeline: RAGPipeline, key_prefix: str) -> tuple[str | None, dict | None]:
    docs = pipeline.db.list_documents()
    if not docs:
        st.info("Upload and process a document first in **Document Upload**.")
        return None, None
    doc_by_id = {d["document_id"]: d for d in docs}
    doc_map = {
        f"{d['document_name']} ({d['document_id']})": d["document_id"]
        for d in docs
    }
    selected_label = st.selectbox(
        "Select Document", list(doc_map.keys()), key=f"{key_prefix}_doc"
    )
    doc_id = doc_map[selected_label]
    return doc_id, doc_by_id[doc_id]


def _render_document_summary(pipeline: RAGPipeline) -> None:
    st.subheader("Document Summary (Executive Summary)")
    selected_doc_id, doc_info = _select_document_for_summary(pipeline, "sum")
    if not selected_doc_id or not doc_info:
        return

    with st.container(border=True):
        st.markdown("#### Document Information")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Document", doc_info["document_name"])
        d2.metric("Format", doc_info["file_type"].upper())
        d3.metric(
            "Pages",
            f"{doc_info['non_empty_pages']}/{doc_info['total_pages']}"
            if doc_info["file_type"] == "pdf"
            else "Line-Tracked TXT",
        )
        d4.metric("Indexed Chunks", doc_info["chunk_count"])
        st.caption(
            f"Document ID: `{doc_info['document_id']}` · Uploaded: `{doc_info['upload_date']}`"
        )

    c_method, c_points, c_btn = st.columns([2.2, 1.3, 1.3])
    method_label = c_method.selectbox(
        "Summarization Method",
        options=[
            "Extractive — TextRank (Recommended)",
            "Extractive — TF-IDF Ranking",
            "Generative — Optional LLM",
        ],
        index=0,
    )
    method_map = {
        "Extractive — TextRank (Recommended)": "textrank",
        "Extractive — TF-IDF Ranking": "tfidf",
        "Generative — Optional LLM": "generative",
    }
    max_points = c_points.slider("Key Takeaways Count", 3, 12, 6, 1)
    c_btn.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
    generate_clicked = c_btn.button("Generate Summary", type="primary", use_container_width=True)

    if generate_clicked:
        status_box = st.status("Generating multi-tier summary...", expanded=True)
        try:
            status_box.write("Running extractive / hierarchical sentence ranking...")
            with st.spinner("Generating Executive Summary & Key Takeaways..."):
                summary = pipeline.summarize_document(
                    selected_doc_id,
                    max_sentences=max_points,
                    method=method_map[method_label],
                )
            status_box.update(label="Summary generated!", state="complete", expanded=False)
            st.session_state["summaries_by_doc"][selected_doc_id] = summary
        except DocumentToolError as exc:
            status_box.update(label="Summarization failed", state="error")
            st.error(f"Summarization Error: {exc}")

    summary: SummaryResult | None = st.session_state["summaries_by_doc"].get(selected_doc_id)
    if summary:
        if summary.warning:
            st.warning(summary.warning)
        badge_cls = "badge-extractive" if summary.is_extractive else "badge-generative"
        badge_text = "EXTRACTIVE SUMMARY" if summary.is_extractive else "GENERATIVE SUMMARY"
        hier_pill = (
            '<span class="metric-pill">Hierarchical Map-Reduce</span>'
            if summary.hierarchical_used
            else ""
        )
        st.markdown(
            f'<div style="margin:0.65rem 0 1rem 0;">'
            f'<span class="{badge_cls}">{badge_text}</span>'
            f'<span class="metric-pill">Method: {html.escape(summary.summarization_method)}</span>'
            f"{hier_pill}</div>",
            unsafe_allow_html=True,
        )

        st.markdown("### Executive Summary")
        if summary.executive_summary:
            items = list(summary.executive_summary.to_dict().items())
            for row_start in range(0, len(items), 2):
                cols = st.columns(2)
                for col, (sec_title, sec_body) in zip(cols, items[row_start : row_start + 2]):
                    icon = _EXEC_ICONS.get(sec_title, "📌")
                    is_missing = sec_body.strip() == _NOT_STATED
                    card_cls = "exec-card-muted" if is_missing else "exec-card"
                    body_cls = "exec-body-muted" if is_missing else "exec-body"
                    col.markdown(
                        f'<div class="{card_cls}">'
                        f'  <div class="exec-label">{icon} {html.escape(sec_title)}</div>'
                        f'  <div class="{body_cls}">{html.escape(sec_body)}</div>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )


def _render_key_takeaways(pipeline: RAGPipeline) -> None:
    st.subheader("Key Takeaways")
    selected_doc_id, doc_info = _select_document_for_summary(pipeline, "kt")
    if not selected_doc_id or not doc_info:
        return

    c_slider, c_btn = st.columns([3, 1.3])
    max_points = c_slider.slider("Number of Key Takeaways", 3, 12, 6, 1, key="kt_count")
    c_btn.markdown("<div style='height: 1.45rem;'></div>", unsafe_allow_html=True)
    if c_btn.button("Extract Key Takeaways", type="primary", use_container_width=True):
        with st.spinner("Extracting deduplicated key takeaways with page citations..."):
            summary = pipeline.summarize_document(
                selected_doc_id,
                max_sentences=max_points,
                method="textrank",
            )
            st.session_state["summaries_by_doc"][selected_doc_id] = summary

    summary: SummaryResult | None = st.session_state["summaries_by_doc"].get(selected_doc_id)
    if not summary:
        st.info("Click **Extract Key Takeaways** (or generate a summary) for this document.")
        return

    st.markdown(
        f'<div style="margin-bottom:0.85rem;">'
        f'<span class="metric-pill">Document: {html.escape(summary.document_name)}</span>'
        f'<span class="mono-pill">{html.escape(summary.summarization_method)}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )
    if not summary.key_points:
        st.warning("No key takeaways could be extracted from this document.")
        return

    for idx, point in enumerate(summary.key_points, start=1):
        st.markdown(
            f'<div class="takeaway-card">'
            f'  <div class="takeaway-num">{idx}</div>'
            f'  <div>'
            f'    <div class="takeaway-text">{html.escape(point["text"])}</div>'
            f'    <div>'
            f'      <span class="metric-pill">📍 {html.escape(point["source_reference"])}</span>'
            f'      <span class="mono-pill">Chunk: {html.escape(point["chunk_id"])}</span>'
            f"    </div>"
            f"  </div>"
            f"</div>",
            unsafe_allow_html=True,
        )


def _render_ask_ai(pipeline: RAGPipeline, top_k: int) -> None:
    st.subheader("Ask AI (Grounded RAG Question Answering)")
    docs = pipeline.db.list_documents()
    if not docs:
        st.info("Upload and process at least one document before asking questions.")
        return

    scope_options = {"All Uploaded Documents": None}
    for d in docs:
        scope_options[f"{d['document_name']} ({d['document_id']})"] = d["document_id"]

    col_scope, col_clear = st.columns([4, 1])
    scope_label = col_scope.selectbox(
        "Search Scope", list(scope_options.keys()), key="ask_scope"
    )
    selected_scope_id = scope_options[scope_label]

    col_clear.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
    if col_clear.button("Clear Chat", use_container_width=True):
        st.session_state["chat_messages"] = []
        st.session_state["chat_turns"] = []
        st.rerun()

    # Quick suggested prompt pills
    st.caption("Quick prompts:")
    q_cols = st.columns(3)
    quick_prompt = None
    if q_cols[0].button("What is this document about?", use_container_width=True):
        quick_prompt = "What is this document about?"
    if q_cols[1].button("What methodology or architecture is used?", use_container_width=True):
        quick_prompt = "What methodology or architecture is used?"
    if q_cols[2].button("What are the key findings or results?", use_container_width=True):
        quick_prompt = "What are the key findings or results?"

    # Render chat-style conversation history
    for entry in st.session_state["chat_messages"]:
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            resp: QAResponse = entry["response"]
            if resp.refused:
                st.markdown(
                    '<span class="badge-refusal">REFUSED — INSUFFICIENT EVIDENCE</span>',
                    unsafe_allow_html=True,
                )
                st.warning(resp.answer)
            else:
                mode_cls = "badge-generative" if resp.used_llm else "badge-extractive"
                mode_lbl = (
                    "LLM GENERATED (GROUNDED)"
                    if resp.used_llm
                    else "EXTRACTIVE GROUNDED FALLBACK"
                )
                st.markdown(
                    f'<div style="margin-bottom:0.45rem;">'
                    f'<span class="{mode_cls}">{mode_lbl}</span>'
                    f'<span class="metric-pill">Confidence: {resp.confidence:.1%}</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if resp.rewritten_question:
                    st.caption(f"Follow-up context resolved: `{resp.rewritten_question}`")
                st.write(resp.answer)
                if resp.citations:
                    with st.expander("View Citations & Source Passages", expanded=False):
                        for cit in resp.citations:
                            st.markdown(
                                f"**{cit.format_label()}** · Chunk `{cit.chunk_id}` · "
                                f"Score `{cit.score:.3f}`"
                            )
                            st.caption(cit.passage or cit.snippet)

    # Question input + Submit button
    with st.form("ask_ai_form", clear_on_submit=True):
        question_input = st.text_input(
            "Ask a question or follow-up about your uploaded documents",
            placeholder="e.g., What is the main objective of this research?",
        )
        submitted = st.form_submit_button("Submit Question", type="primary")

    active_question = quick_prompt or (question_input if submitted else None)
    if active_question is not None:
        if not active_question.strip():
            st.error("Please enter a non-empty question.")
        else:
            try:
                with st.spinner("Embedding query, retrieving passages, and verifying citations..."):
                    turns: list[ConversationTurn] = st.session_state["chat_turns"]
                    response = pipeline.answer_question(
                        question=active_question,
                        document_id=selected_scope_id,
                        top_k=top_k,
                        conversation_history=turns,
                        remember_turn=False,
                    )
                    if not response.refused:
                        turns.append(
                            ConversationTurn(
                                question=response.rewritten_question or active_question,
                                answer=response.answer,
                                document_id=selected_scope_id,
                                source_references=[
                                    c.source_reference for c in response.citations
                                ],
                            )
                        )
                    st.session_state["chat_messages"].append(
                        {"question": active_question, "response": response}
                    )
                    st.session_state["last_qa_response"] = response
                st.rerun()
            except DocumentToolError as exc:
                st.error(f"Question Answering Error: {exc}")


def _render_citation_viewer(pipeline: RAGPipeline) -> None:
    st.subheader("Citation Viewer")
    history = pipeline.db.get_qa_history()
    latest: QAResponse | None = st.session_state.get("last_qa_response")

    if latest and latest.citations:
        st.markdown("#### Citations from Latest Answer")
        st.markdown(f"**Question:** {latest.question}")
        for cit in latest.citations:
            highlighted = pipeline.citation_generator.highlight_passage_html(
                cit.passage or cit.snippet,
                query=latest.question,
                answer=latest.answer,
            )
            loc_str = (
                f"Page {cit.page_number}"
                if cit.page_number is not None
                else cit.source_reference
            )
            st.markdown(
                f'<div class="citation-card">'
                f'  <div class="citation-meta">'
                f'    <span class="metric-pill">[{cit.citation_number}] {html.escape(cit.document_name)}</span>'
                f'    <span class="metric-pill">📍 {html.escape(loc_str)}</span>'
                f'    <span class="mono-pill">{html.escape(cit.chunk_id)}</span>'
                f'    <span class="mono-pill">Score: {cit.score:.3f}</span>'
                f"  </div>"
                f'  <div class="citation-passage">{highlighted}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
    elif latest and latest.refused:
        st.warning(
            f"The latest question (\"{latest.question}\") was refused due to insufficient "
            "evidence, so no citations were generated."
        )

    st.divider()
    st.markdown("#### Browse Historical Q&A Citations")
    if not history:
        st.info("Ask a question in **Ask AI** to inspect its citations here.")
        return

    qa_options = {
        f"#{item['id']}: {item['question'][:70]} ({item['created_at'][:19]})": item
        for item in history
    }
    chosen_label = st.selectbox("Select Past Question", list(qa_options.keys()))
    chosen = qa_options[chosen_label]

    st.markdown(f"**Answer:** {chosen['answer']}")
    cits = chosen.get("citations", [])
    if not cits:
        st.info("No citations recorded for this entry (refused or empty retrieval).")
    else:
        for cit in cits:
            passage = cit.get("passage") or "Passage stored in source document chunk."
            highlighted = pipeline.citation_generator.highlight_passage_html(
                passage, query=chosen["question"], answer=chosen["answer"]
            )
            loc_str = (
                f"Page {cit['page_number']}"
                if cit.get("page_number") is not None
                else cit.get("source_reference", "N/A")
            )
            st.markdown(
                f'<div class="citation-card">'
                f'  <div class="citation-meta">'
                f'    <span class="metric-pill">[{cit.get("citation_number", 1)}] {html.escape(str(cit.get("document_name", "Unknown")))}</span>'
                f'    <span class="metric-pill">📍 {html.escape(str(loc_str))}</span>'
                f'    <span class="mono-pill">{html.escape(str(cit.get("chunk_id", "N/A")))}</span>'
                f"  </div>"
                f'  <div class="citation-passage">{highlighted}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )


def _render_document_history(pipeline: RAGPipeline, top_k: int) -> None:
    st.subheader("Document History & Q&A Audit Log")
    docs = pipeline.db.list_documents()
    if not docs:
        st.info("No documents stored in SQLite yet.")
    else:
        for doc in docs:
            with st.container(border=True):
                c1, c2 = st.columns([5, 1])
                loc = (
                    f"{doc['non_empty_pages']}/{doc['total_pages']} pages"
                    if doc["file_type"] == "pdf"
                    else "Line-tracked TXT"
                )
                c1.markdown(
                    f"**{doc['document_name']}** (`{doc['document_id']}`)  \n"
                    f"Type: `{doc['file_type'].upper()}` · {loc} · "
                    f"Chunks: `{doc['chunk_count']}` · Uploaded: `{doc['upload_date']}`"
                )
                if c2.button("Delete", key=f"hist_del_{doc['document_id']}", use_container_width=True):
                    pipeline.delete_document(doc["document_id"])
                    st.rerun()

    st.divider()
    st.markdown("#### Recent Q&A Groundedness Audit")
    history = pipeline.db.get_qa_history()
    if not history:
        st.caption("No Q&A interactions logged yet.")
    else:
        evaluator = RAGEvaluator()
        for item in history[:5]:
            retrieved = pipeline.retrieve(
                item["question"], document_id=item["document_id"], top_k=top_k
            )
            grounded = evaluator.groundedness_score(item["answer"], retrieved)
            st.markdown(
                f"- **Q:** {item['question']}  \n"
                f"  **Groundedness:** `{grounded:.1%}` · **Confidence:** `{item['confidence']:.1%}`"
            )


def _render_about_project() -> None:
    st.subheader("About Project")
    st.markdown(
        """
        <div class="stage-strip">
            <span class="stage-chip">User Upload</span><span class="stage-arrow">&rarr;</span>
            <span class="stage-chip">Parser</span><span class="stage-arrow">&rarr;</span>
            <span class="stage-chip">Text Extraction</span><span class="stage-arrow">&rarr;</span>
            <span class="stage-chip">Cleaning</span><span class="stage-arrow">&rarr;</span>
            <span class="stage-chip">Chunking</span><span class="stage-arrow">&rarr;</span>
            <span class="stage-chip">Embeddings</span><span class="stage-arrow">&rarr;</span>
            <span class="stage-chip">ChromaDB</span><span class="stage-arrow">&rarr;</span>
            <span class="stage-chip">Semantic Search</span><span class="stage-arrow">&rarr;</span>
            <span class="stage-chip">Grounded QA</span><span class="stage-arrow">&rarr;</span>
            <span class="stage-chip">Citations</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.markdown(
        '<div class="surface-card"><h4>Milestone 1</h4><p>PDF/TXT upload validation, '
        "page-by-page extraction, scanned PDF OCR detection, 1-based page &amp; line tracking, "
        "and Recursive/Fixed/Sentence chunking.</p></div>",
        unsafe_allow_html=True,
    )
    m2.markdown(
        '<div class="surface-card"><h4>Milestone 2</h4><p>Batched SentenceTransformers '
        "embeddings, persistent ChromaDB with duplicate protection &amp; deletion, "
        "and TextRank / TF-IDF / Map-Reduce Executive Summaries.</p></div>",
        unsafe_allow_html=True,
    )
    m3.markdown(
        '<div class="surface-card"><h4>Milestones 3 &amp; 4</h4><p>Follow-up aware RAG QA, '
        "strict refusal handling, highlighted Citation Viewer, 5-paper ROUGE/MRR evaluation, "
        "and Render/Railway deployment.</p></div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    """Render the complete 8-section Streamlit application."""
    st.set_page_config(
        page_title="AI Document Summarizer & QA Tool",
        page_icon="📄",
        layout="wide",
    )
    load_css()
    pipeline = get_pipeline()

    st.session_state.setdefault("summaries_by_doc", {})
    st.session_state.setdefault("chat_messages", [])
    st.session_state.setdefault("chat_turns", [])

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-eyebrow">RAG Document Intelligence Workspace</div>
            <h1>AI Document Summarizer &amp; Question Answering Tool</h1>
            <p>
                Extract page-tracked PDFs &amp; line-indexed text, generate structured multi-tier summaries,
                and get strictly grounded answers with highlighted source citations.
            </p>
            <div class="hero-pills">
                <span class="hero-pill">Page &amp; Line Citations</span>
                <span class="hero-pill">TextRank Map-Reduce</span>
                <span class="hero-pill">ChromaDB Vector Search</span>
                <span class="hero-pill">Refusal-Safe Grounded QA</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### Workspace Navigation")
        page = st.radio(
            "Select Section",
            options=[
                "Home Dashboard",
                "Document Upload",
                "Document Summary",
                "Key Takeaways",
                "Ask AI",
                "Citation Viewer",
                "Document History",
                "About Project",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("### Pipeline Settings")
        strategy = st.selectbox(
            "Chunking Strategy",
            options=["recursive", "fixed_size", "sentence"],
            index=0,
        )
        chunk_size = st.slider("Chunk Size (chars)", 250, 2000, 800, 50)
        chunk_overlap = st.slider(
            "Chunk Overlap (chars)",
            0,
            min(400, chunk_size - 50),
            min(120, chunk_size - 50),
            20,
        )
        top_k = st.slider("Top-K Retrieved Chunks", 1, 10, 4, 1)

        pipeline.reconfigure_chunking(
            strategy=strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        st.divider()
        st.caption(
            f"Embedder: `{pipeline.embedder.active_backend}` · "
            f"Store: `{pipeline.vector_store.backend_name}`"
        )

    if page == "Home Dashboard":
        _render_home_dashboard(pipeline)
    elif page == "Document Upload":
        _render_document_upload(pipeline, chunk_size, chunk_overlap)
    elif page == "Document Summary":
        _render_document_summary(pipeline)
    elif page == "Key Takeaways":
        _render_key_takeaways(pipeline)
    elif page == "Ask AI":
        _render_ask_ai(pipeline, top_k)
    elif page == "Citation Viewer":
        _render_citation_viewer(pipeline)
    elif page == "Document History":
        _render_document_history(pipeline, top_k)
    else:
        _render_about_project()


if __name__ == "__main__":
    main()
