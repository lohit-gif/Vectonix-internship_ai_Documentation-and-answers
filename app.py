"""Main Streamlit application for the AI Document Summarizer & QA Tool."""

import html
import json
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
_EXEC_COLORS = {
    "Main Topic": "",
    "Research Objective": "exec-indigo",
    "Important Concepts": "exec-violet",
    "Research Methodology": "exec-cyan",
    "Major Findings": "exec-emerald",
    "Conclusion": "exec-amber",
}
_NOT_STATED = "Not explicitly stated in the provided document."

_NAV_ITEMS: list[tuple[str, str, str]] = [
    ("Home Dashboard", "🏠", "Home"),
    ("Document Upload", "📤", "Upload"),
    ("Document Summary", "📑", "Summary"),
    ("Key Takeaways", "💡", "Takeaways"),
    ("Ask AI", "🤖", "Ask AI"),
    ("Citation Viewer", "🔍", "Citations"),
    ("Document History", "📜", "History"),
    ("About Project", "ℹ️", "About"),
]


def load_css() -> None:
    """Load Google Fonts and inject custom SaaS CSS from assets/styles.css."""
    st.markdown(
        '<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">',
        unsafe_allow_html=True,
    )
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


def _navigate_to(page_name: str) -> None:
    st.session_state["active_page"] = page_name


def _section_header(title: str, subtitle: str, show_back_home: bool = True) -> None:
    if show_back_home:
        col_title, col_back = st.columns([5, 1.3])
        col_title.markdown(
            f'<div class="section-header"><div>'
            f'<div class="section-title">{html.escape(title)}</div>'
            f'<div class="section-subtitle">{html.escape(subtitle)}</div>'
            f"</div></div>",
            unsafe_allow_html=True,
        )
        col_back.button(
            "← Home",
            key=f"back_home_{title}",
            use_container_width=True,
            on_click=_navigate_to,
            args=("Home Dashboard",),
        )
    else:
        st.markdown(
            f'<div class="section-header"><div>'
            f'<div class="section-title">{html.escape(title)}</div>'
            f'<div class="section-subtitle">{html.escape(subtitle)}</div>'
            f"</div></div>",
            unsafe_allow_html=True,
        )


def _render_top_navbar(pipeline: RAGPipeline, current_page: str) -> None:
    """Render an always-visible horizontal navigation bar inside a neat box."""
    primary_pages = _NAV_ITEMS[:6]
    with st.container(border=True):
        cols = st.columns([1.0, 1.0, 1.08, 1.12, 0.98, 1.08, 0.55])

        for col, (full_name, icon, short_label) in zip(cols[:6], primary_pages):
            is_active = current_page == full_name
            col.button(
                f"{icon} {short_label}",
                key=f"topnav_{full_name}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
                on_click=_navigate_to,
                args=(full_name,),
            )

        with cols[6]:
            with st.popover("⋮", use_container_width=True, help="More pages & quick settings"):
                st.markdown("**More Workspace Pages**")
                for full_name, icon, _ in _NAV_ITEMS[6:]:
                    is_active = current_page == full_name
                    st.button(
                        f"{icon} {full_name}",
                        key=f"popnav_{full_name}",
                        type="primary" if is_active else "secondary",
                        use_container_width=True,
                        on_click=_navigate_to,
                        args=(full_name,),
                    )
                st.divider()
                st.markdown("**Workspace Status**")
                st.caption(f"Embedder: `{pipeline.embedder.active_backend}`")
                st.caption(f"Vector Store: `{pipeline.vector_store.backend_name}`")
                st.caption(f"Indexed Chunks: `{pipeline.vector_db_manager.total_chunks()}`")
                if st.button("🗑 Clear Ask AI Chat", key="pop_clear_chat", use_container_width=True):
                    st.session_state["chat_messages"] = []
                    st.session_state["chat_turns"] = []
                    st.rerun()


def _kpi_card(
    title: str,
    value: str | int,
    subtitle: str,
    icon: str,
    accent: str,
    theme_cls: str = "kpi-blue",
) -> str:
    return (
        f'<div class="kpi-card {theme_cls}" style="border-top-color:{accent};">'
        f'  <div class="kpi-top"><span class="kpi-title">{html.escape(title)}</span>'
        f'  <span class="kpi-icon-box">{icon}</span></div>'
        f'  <div class="kpi-value">{html.escape(str(value))}</div>'
        f'  <div class="kpi-sub">{html.escape(subtitle)}</div>'
        f"</div>"
    )


def _load_benchmark_snapshot() -> dict | None:
    bench_file = Path("benchmarks/evaluation_results.json")
    if not bench_file.exists():
        return None
    try:
        return json.loads(bench_file.read_text(encoding="utf-8")).get("aggregate")
    except Exception:
        return None


def _render_home_dashboard(pipeline: RAGPipeline) -> None:
    _section_header(
        "Executive Dashboard",
        "Monitor indexed documents, RAG pipeline health, quick workflows, and recent activity.",
        show_back_home=False,
    )
    stats = pipeline.db.get_dashboard_stats()
    docs = pipeline.db.list_documents()

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        _kpi_card("Uploaded Docs", stats["total_documents"], "PDF & TXT sources registered", "📚", "#2563eb", "kpi-blue"),
        unsafe_allow_html=True,
    )
    c2.markdown(
        _kpi_card("Processed Docs", stats["processed_documents"], "Extracted & vector-indexed", "⚡", "#4f46e5", "kpi-indigo"),
        unsafe_allow_html=True,
    )
    c3.markdown(
        _kpi_card("Questions Asked", stats["questions_asked"], "Grounded RAG queries logged", "💬", "#059669", "kpi-emerald"),
        unsafe_allow_html=True,
    )
    c4.markdown(
        _kpi_card("Indexed Chunks", stats["total_chunks"], "Active searchable passages", "🧩", "#0284c7", "kpi-cyan"),
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 1.1rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("#### Quick Actions")
        qa1, qa2, qa3, qa4 = st.columns(4)
        with qa1:
            st.markdown(
                '<div class="action-card"><div class="action-title">📤 Ingest Document</div>'
                '<div class="action-desc">Upload PDF or TXT files with OCR &amp; page tracking.</div></div>',
                unsafe_allow_html=True,
            )
            st.button("Open Upload", key="qa_btn_upload", use_container_width=True, on_click=_navigate_to, args=("Document Upload",))
        with qa2:
            st.markdown(
                '<div class="action-card action-violet"><div class="action-title">📑 Executive Summary</div>'
                '<div class="action-desc">Generate 6-part TextRank &amp; Map-Reduce briefs.</div></div>',
                unsafe_allow_html=True,
            )
            st.button("Open Summary", key="qa_btn_sum", use_container_width=True, on_click=_navigate_to, args=("Document Summary",))
        with qa3:
            st.markdown(
                '<div class="action-card action-emerald"><div class="action-title">🤖 Grounded Ask AI</div>'
                '<div class="action-desc">Ask follow-up questions with strict refusal safety.</div></div>',
                unsafe_allow_html=True,
            )
            st.button("Open Ask AI", key="qa_btn_ask", use_container_width=True, on_click=_navigate_to, args=("Ask AI",))
        with qa4:
            st.markdown(
                '<div class="action-card action-cyan"><div class="action-title">🔍 Citation Viewer</div>'
                '<div class="action-desc">Verify highlighted source passages &amp; page numbers.</div></div>',
                unsafe_allow_html=True,
            )
            st.button("Open Citations", key="qa_btn_cit", use_container_width=True, on_click=_navigate_to, args=("Citation Viewer",))

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1.15, 1.85])
    with col_left:
        llm_status = (
            f"LLM Active ({pipeline.config.openai_model})"
            if pipeline.qa_engine.has_configured_llm()
            else "Extractive Grounded Fallback"
        )
        st.markdown(
            f"""
            <div class="surface-card">
                <h4>System Health &amp; Stack</h4>
                <p style="margin:0.35rem 0;"><strong>Embedder:</strong>
                    <span class="mono-pill">{html.escape(pipeline.embedder.active_backend)}</span>
                    <span class="mono-pill">{html.escape(pipeline.embedder.model_name)}</span>
                </p>
                <p style="margin:0.45rem 0;"><strong>Vector Store:</strong>
                    <span class="mono-pill">{html.escape(pipeline.vector_store.backend_name)}</span>
                </p>
                <p style="margin:0.45rem 0;"><strong>QA Mode:</strong>
                    <span class="badge-extractive">{html.escape(llm_status)}</span>
                </p>
                <p style="margin:0.45rem 0 0 0;"><strong>Chunking:</strong>
                    <span class="mono-pill">{html.escape(pipeline.chunk_strategy)} ({pipeline.chunk_size} / {pipeline.chunk_overlap})</span>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        bench = _load_benchmark_snapshot()
        if bench:
            st.markdown(
                f"""
                <div class="surface-card surface-violet">
                    <h4>5-Paper Evaluation Snapshot</h4>
                    <p style="margin:0.25rem 0; font-size:0.86rem; color:#475569;">
                        Verified across <strong>{bench['total_papers']} arXiv papers</strong> ({bench['total_questions']} queries):
                    </p>
                    <div style="margin-top:0.55rem;">
                        <span class="metric-pill">Recall@4: {bench['retrieval']['avg_recall_at_k']:.0%}</span>
                        <span class="metric-pill">MRR: {bench['retrieval']['avg_mrr']:.3f}</span>
                        <span class="metric-pill">Groundedness: {bench['qa']['avg_groundedness']:.0%}</span>
                        <span class="metric-pill">Refusal Acc: {bench['qa']['unsupported_refusal_accuracy']:.0%}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_right:
        if docs:
            st.markdown('<div class="surface-card surface-cyan"><h4>Indexed Document Distribution (Chunks per Document)</h4>', unsafe_allow_html=True)
            chart_data = {d["document_name"]: d["chunk_count"] for d in docs}
            st.bar_chart(chart_data, height=210)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="surface-card surface-emerald"><h4>Recent Workspace Activity</h4>', unsafe_allow_html=True)
        activity = stats["recent_activity"]
        if not activity:
            st.info("Your workspace is ready. Upload a PDF or TXT document to populate analytics and activity.")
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
    _section_header(
        "Document Upload & Processing",
        "Ingest PDF or TXT files with corruption checks, scanned-PDF OCR detection, and metadata tracking.",
    )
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
        col1.markdown(
            _kpi_card("Document ID", parsed.document_id, parsed.document_name, "🆔", "#2563eb", "kpi-blue"),
            unsafe_allow_html=True,
        )
        col2.markdown(
            _kpi_card("Format", parsed.file_type.upper(), f"{parsed.file_size_bytes:,} bytes", "📄", "#4f46e5", "kpi-indigo"),
            unsafe_allow_html=True,
        )
        col3.markdown(
            _kpi_card(
                "Pages / Units",
                f"{parsed.non_empty_pages}/{parsed.total_pages}"
                if parsed.file_type == "pdf"
                else len(parsed.units),
                "Tracked source segments",
                "📑",
                "#059669",
                "kpi-emerald",
            ),
            unsafe_allow_html=True,
        )
        col4.markdown(
            _kpi_card("Total Chunks", len(chunks), f"Strategy: {pipeline.chunk_strategy}", "🧩", "#0284c7", "kpi-cyan"),
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height: 0.85rem;'></div>", unsafe_allow_html=True)

        with st.expander("Preview Extracted Pages / Source Units", expanded=False):
            for unit in parsed.units[:10]:
                preview = html.escape(unit.extracted_text[:600])
                st.markdown(
                    f'<div class="doc-preview-box">'
                    f'<div style="margin-bottom:0.35rem;">'
                    f'<span class="metric-pill">{html.escape(unit.source_reference)}</span>'
                    f'<span class="mono-pill">{unit.char_count} chars</span>'
                    f"</div>{preview}</div>",
                    unsafe_allow_html=True,
                )

        with st.expander("Preview Chunk Metadata", expanded=False):
            st.dataframe([c.to_metadata_dict() for c in chunks[:10]], use_container_width=True)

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
    _section_header(
        "Document Summary (Executive Summary)",
        "Generate a six-part grounded Executive Summary using TextRank, TF-IDF, or optional LLM.",
    )
    selected_doc_id, doc_info = _select_document_for_summary(pipeline, "sum")
    if not selected_doc_id or not doc_info:
        return

    page_val = (
        f"{doc_info['non_empty_pages']}/{doc_info['total_pages']}"
        if doc_info["file_type"] == "pdf"
        else "Line-Tracked"
    )
    st.markdown(
        f"""
        <div class="surface-card">
            <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:0.5rem;">
                <div>
                    <h4 style="margin:0;">{html.escape(doc_info['document_name'])}</h4>
                    <span class="mono-pill">{html.escape(doc_info['document_id'])}</span>
                    <span class="metric-pill">{html.escape(doc_info['file_type'].upper())}</span>
                    <span class="metric-pill">Pages: {html.escape(page_val)}</span>
                    <span class="metric-pill">Chunks: {doc_info['chunk_count']}</span>
                </div>
                <div class="activity-time">Uploaded: {html.escape(doc_info['upload_date'][:19].replace('T', ' '))} UTC</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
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
                    accent_cls = _EXEC_COLORS.get(sec_title, "")
                    card_cls = "exec-card-muted" if is_missing else f"exec-card {accent_cls}".strip()
                    body_cls = "exec-body-muted" if is_missing else "exec-body"
                    col.markdown(
                        f'<div class="{card_cls}">'
                        f'  <div class="exec-label">{icon} {html.escape(sec_title)}</div>'
                        f'  <div class="{body_cls}">{html.escape(sec_body)}</div>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )


def _render_key_takeaways(pipeline: RAGPipeline) -> None:
    _section_header(
        "Key Takeaways",
        "Deduplicated bullet insights preserving technical terminology and exact source citations.",
    )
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
    _section_header(
        "Ask AI (Grounded RAG Question Answering)",
        "Query single or multiple documents with follow-up memory, citations, and refusal guardrails.",
    )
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

    st.caption("Suggested prompts:")
    q_cols = st.columns(3)
    quick_prompt = None
    if q_cols[0].button("What is this document about?", use_container_width=True):
        quick_prompt = "What is this document about?"
    if q_cols[1].button("What methodology or architecture is used?", use_container_width=True):
        quick_prompt = "What methodology or architecture is used?"
    if q_cols[2].button("What are the key findings or results?", use_container_width=True):
        quick_prompt = "What are the key findings or results?"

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
    _section_header(
        "Citation Viewer",
        "Inspect verbatim source passages, exact page or line references, and highlighted evidence.",
    )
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
    _section_header(
        "Document History & Audit Log",
        "Manage persisted documents, remove stale embeddings, and review Q&A groundedness scores.",
    )
    docs = pipeline.db.list_documents()
    if not docs:
        st.info("No documents stored in SQLite yet.")
    else:
        for doc in docs:
            loc = (
                f"{doc['non_empty_pages']}/{doc['total_pages']} pages"
                if doc["file_type"] == "pdf"
                else "Line-tracked TXT"
            )
            c1, c2 = st.columns([5, 1])
            c1.markdown(
                f'<div class="surface-card" style="margin-bottom:0.55rem;">'
                f'<strong>{html.escape(doc["document_name"])}</strong> '
                f'<span class="mono-pill">{html.escape(doc["document_id"])}</span><br/>'
                f'<span class="metric-pill">{html.escape(doc["file_type"].upper())}</span>'
                f'<span class="metric-pill">{html.escape(loc)}</span>'
                f'<span class="metric-pill">{doc["chunk_count"]} chunks</span>'
                f'<span class="activity-time">Uploaded {html.escape(doc["upload_date"][:19].replace("T", " "))} UTC</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
            c2.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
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
    _section_header(
        "About Project & Architecture",
        "End-to-end RAG architecture, milestone deliverables, and evaluation highlights.",
    )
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
        '<div class="surface-card surface-violet"><h4>Milestone 2</h4><p>Batched SentenceTransformers '
        "embeddings, persistent ChromaDB with duplicate protection &amp; deletion, "
        "and TextRank / TF-IDF / Map-Reduce Executive Summaries.</p></div>",
        unsafe_allow_html=True,
    )
    m3.markdown(
        '<div class="surface-card surface-emerald"><h4>Milestones 3 &amp; 4</h4><p>Follow-up aware RAG QA, '
        "strict refusal handling, highlighted Citation Viewer, 5-paper ROUGE/MRR evaluation, "
        "and Render/Railway deployment.</p></div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    """Render the complete 8-section Streamlit application."""
    st.set_page_config(
        page_title="DocIntel AI — Document Summarizer & QA",
        page_icon="📄",
        layout="wide",
    )
    load_css()
    pipeline = get_pipeline()

    st.session_state.setdefault("active_page", "Home Dashboard")
    st.session_state.setdefault("summaries_by_doc", {})
    st.session_state.setdefault("chat_messages", [])
    st.session_state.setdefault("chat_turns", [])

    page: str = st.session_state["active_page"]

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">📄 DocIntel AI</div>
                <div class="sidebar-brand-sub">RAG Summarizer &amp; Citation QA</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            for full_name, icon, _ in _NAV_ITEMS:
                is_active = page == full_name
                st.button(
                    f"{icon}  {full_name}",
                    key=f"side_nav_{full_name}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                    on_click=_navigate_to,
                    args=(full_name,),
                )

        st.divider()
        with st.expander("Pipeline Settings", expanded=False):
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

        st.caption(
            f"Embedder: `{pipeline.embedder.active_backend}` · "
            f"Store: `{pipeline.vector_store.backend_name}`"
        )

    # Always-accessible top navigation bar + 3-dots menu on every page
    _render_top_navbar(pipeline, page)

    if page == "Home Dashboard":
        st.markdown(
            """
            <div class="hero-card">
                <div class="hero-top-row">
                    <span class="hero-eyebrow">Document Intelligence Workspace</span>
                    <span class="hero-live-status">&#9679; RAG Engine Active</span>
                </div>
                <h1>AI Document Summarizer &amp; Question Answering Tool</h1>
                <p>
                    Upload multi-page PDFs or text files, generate structured multi-tier executive summaries,
                    and ask questions backed by verifiable page citations and strict refusal safety.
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
