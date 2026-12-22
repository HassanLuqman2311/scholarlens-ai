import os
import sys
import tempfile
import time
import uuid
import html
import json
from datetime import datetime
import streamlit as st

# Safe PyTorch import
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from PIL import Image

from src.ingestion import MultiDocumentProcessor
from src.hybrid_store import HybridSearchEngine
from src.rag_pipeline import ScholarLensPipeline
from src.evaluation import HallucinationAuditor
from src.ragas_evaluator import HeuristicRAGEvaluator
from src.session_storage import touch_session_store
from src.ai_detector.ui import render_ai_check_tab
from src.ui.theme import apply_theme
from src.visual_analysis import (
    DEFAULT_VISION_MODEL,
    DEFAULT_LOCAL_VISION_MODEL,
    analyze_docx_images,
    analyze_image_file,
    analyze_pdf_visuals,
)

# ---------------------------------------------------------
# Streamlit Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="ScholarLens",
    page_icon=":material/menu_book:",
    layout="wide",
    initial_sidebar_state="auto"
)

def _session_chroma_dir() -> str:
    """Return a persistent Chroma path isolated to this Streamlit browser session."""
    session_id = st.session_state.setdefault("_scholarlens_store_id", uuid.uuid4().hex)
    return touch_session_store(os.path.join(".", "data", "chroma_sessions"), session_id)


# Refresh the active session heartbeat on every Streamlit rerun so the janitor
# can distinguish an old store from a currently used browser session.
_session_chroma_dir()

apply_theme()

# ---------------------------------------------------------
# Helper Functions & Resource Caching
# ---------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_cached_pipeline(mode: str, model_name: str, api_key: str = ""):
    """Caches pipeline instance in memory across app reruns to prevent model reload thrashing."""
    return ScholarLensPipeline(
        mode=mode,
        local_model_name=model_name,
        gemini_api_key=api_key if api_key else None
    )


def get_hardware_status():
    if HAS_TORCH and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
        return f"{gpu_name} ({vram_gb} GB)", "cuda"
    elif HAS_TORCH and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "Apple Silicon (MPS Hardware)", "mps"
    else:
        return "Multi-Core CPU (Extractive Inference)", "cpu"


def load_benchmark_summary():
    """Reads benchmark metrics from reports/benchmark_results.json."""
    path = "./reports/benchmark_results.json"
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if data.get("schema_version") == 2 else None
        except Exception:
            pass
    return None


def process_uploaded_documents(uploaded_files):
    """Persist uploads only while parsing, and always remove temporary copies."""
    saved_paths = []
    labels = []
    try:
        for uploaded in uploaded_files:
            suffix = os.path.splitext(os.path.basename(uploaded.name))[1].lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getvalue())
                saved_paths.append(tmp.name)
            labels.append(os.path.basename(uploaded.name))
        processor = MultiDocumentProcessor(chunk_size=700, chunk_overlap=150)
        return processor.process_multiple_files(saved_paths, doc_labels=labels)
    finally:
        for path in saved_paths:
            try:
                os.unlink(path)
            except OSError:
                pass


def _safe_ui_error(exc: Exception, secret: str = "") -> str:
    message = str(exc)
    if secret:
        message = message.replace(secret, "[REDACTED]")
    return f"{type(exc).__name__}: {message[:500]}"


hw_desc, hw_device = get_hardware_status()
bm_data = load_benchmark_summary()

st.markdown(
    f'<div class="app-header"><div class="app-title" role="heading" aria-level="1">ScholarLens</div>'
    f'<span>Ask questions about your documents · Running on {html.escape(hw_desc)}</span></div>',
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Sidebar: Knowledge Base & Neural Setup
# ---------------------------------------------------------
with st.sidebar:
    documents_area = st.container()
    st.divider()

    st.subheader("Answer model")
    engine_mode = st.radio(
        "Execution Mode",
        ["Local Model (No API)", "Cloud API (Gemini)"],
        index=0,
        help="Inference runs on your machine after the model files are available locally. Initial setup may download model weights."
    )

    gemini_key = ""
    if engine_mode == "Cloud API (Gemini)":
        gemini_key = st.text_input(
            "Gemini API Key (cloud answers and image analysis)",
            type="password",
            help="Images and figure-bearing PDF pages will be sent to Gemini during indexing.",
        )
    local_model = "Qwen/Qwen2.5-1.5B-Instruct"
    vision_backend = "ollama" if engine_mode == "Local Model (No API)" else "gemini"
    vision_model = DEFAULT_LOCAL_VISION_MODEL if vision_backend == "ollama" else DEFAULT_VISION_MODEL

    if engine_mode == "Local Model (No API)":
        local_model = st.selectbox(
            "Local Model Weights",
            [
                "Qwen/Qwen2.5-1.5B-Instruct",
                "Qwen/Qwen2.5-0.5B-Instruct",
                "meta-llama/Llama-3.2-1B-Instruct"
            ],
            index=0
        )
        vision_model = st.text_input(
            "Local vision model (Ollama)",
            value=DEFAULT_LOCAL_VISION_MODEL,
            help="Run `ollama pull qwen3-vl:2b-instruct` once. Ollama must be running locally.",
        ).strip() or DEFAULT_LOCAL_VISION_MODEL
        st.caption("Text and visual analysis both run locally. No Gemini key is needed.")
    else:
        if not gemini_key:
            st.warning("Enter a Gemini API key before loading or indexing documents in cloud mode.")
    cloud_config_missing = "Cloud" in engine_mode and not gemini_key

    with st.expander("Retrieval model (advanced)"):
        custom_model_exists = os.path.isfile("./models/custom_scholarlens_embedder/modules.json")
        if custom_model_exists:
            st.success("**Active Embedder:** Domain-Adapted Student Network (`./models/custom_scholarlens_embedder`)")
        else:
            st.info("**Active Embedder:** Base `all-MiniLM-L6-v2`")

        if st.button("Train retrieval model", help="Fine-tunes the sentence-transformer with contrastive loss", width="stretch"):
            with st.spinner("Executing Contrastive Training Loop (5 Epochs, AdamW)..."):
                try:
                    from train_model import train_scholarlens_model
                    train_scholarlens_model(epochs=5)
                    if st.session_state.get("doc_loaded"):
                        refreshed_engine = HybridSearchEngine(persist_dir=_session_chroma_dir())
                        refreshed_engine.index_corpus(st.session_state.get("corpus_chunks", []))
                        st.session_state["engine"] = refreshed_engine
                    st.success("Training complete. The active corpus has been re-indexed with the new embedder.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Training failed: {exc}")

    with documents_area:
        st.subheader("Documents")

        # One-Click Sample Paper Quick Loader
        sample_pdf_path = "./data/samples/sample_paper.pdf"
        if os.path.exists(sample_pdf_path):
            if st.button("Load sample paper", help="Index sample_paper.pdf", width="stretch", disabled=cloud_config_missing):
                with st.spinner("Indexing benchmark sample paper..."):
                    t_start = time.time()
                    processor = MultiDocumentProcessor(chunk_size=700, chunk_overlap=150)
                    corpus_chunks, doc_registry = processor.process_multiple_files([sample_pdf_path], doc_labels=["sample_paper.pdf"])
                    if not corpus_chunks:
                        st.error("No extractable text was found in the sample PDF.")
                        st.stop()
                    engine = HybridSearchEngine(persist_dir=_session_chroma_dir())

                    pipeline_mode = "cloud" if "Cloud" in engine_mode else "local"
                    rag_pipeline = get_cached_pipeline(
                        mode=pipeline_mode,
                        model_name=local_model,
                        api_key=gemini_key or ""
                    )

                    st.session_state["engine"] = engine
                    st.session_state["pipeline"] = rag_pipeline
                    st.session_state["auditor"] = HallucinationAuditor()
                    st.session_state["ragas"] = HeuristicRAGEvaluator()
                    st.session_state["doc_loaded"] = True
                    st.session_state["doc_registry"] = doc_registry
                    st.session_state["corpus_chunks"] = corpus_chunks
                    with open(sample_pdf_path, "rb") as sample_file:
                        sample_pdf_bytes = sample_file.read()
                    if vision_backend == "ollama" or gemini_key:
                        try:
                            visual_chunks, visual_pages, visual_errors = analyze_pdf_visuals(
                                sample_pdf_bytes, "sample_paper.pdf", gemini_key,
                                global_id_start=len(corpus_chunks),
                                model_name=vision_model, backend=vision_backend,
                                visual_cache=st.session_state.setdefault("_scholarlens_visual_cache", {}),
                            )
                        except Exception as exc:
                            visual_chunks, visual_pages, visual_errors = [], 0, [_safe_ui_error(exc, gemini_key)]
                    else:
                        visual_chunks, visual_pages, visual_errors = [], 0, []
                    corpus_chunks.extend(visual_chunks)
                    st.session_state["visual_page_count"] = visual_pages
                    st.session_state["visual_image_count"] = 0
                    st.session_state["visual_analysis_errors"] = visual_errors
                    st.session_state["visual_analysis_enabled"] = vision_backend == "ollama" or bool(gemini_key)
                    engine.index_corpus(corpus_chunks)
                    st.session_state["total_chunks"] = len(corpus_chunks)
                    st.session_state["ingestion_time"] = round(time.time() - t_start, 2)
                    st.session_state.messages = []
                    st.success(
                        f"Sample paper loaded and indexed. Visual PDF pages examined: {visual_pages}."
                    )
                    st.rerun()

        uploaded_files = st.file_uploader(
            "Add documents or images",
            type=["pdf", "docx", "txt", "md", "csv", "png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
        )
        st.caption(
            "Scanned or low-text PDF pages use PaddleOCR when its optional package is installed. "
            "Diagram/image understanding uses Ollama locally or Gemini in Cloud mode."
        )

        if uploaded_files:
            if st.button("Index documents", type="primary", width="stretch", disabled=cloud_config_missing):
                oversized = [item.name for item in uploaded_files if len(item.getbuffer()) > 50 * 1024 * 1024]
                if oversized:
                    st.error("These files exceed the 50 MB per-file limit: " + ", ".join(oversized))
                    st.stop()
                with st.spinner("Extracting text and automatically analyzing figures/images..."):
                    t_start = time.perf_counter()
                    stage_metrics = {}
                    try:
                        image_extensions = {".png", ".jpg", ".jpeg", ".webp"}
                        text_documents = [
                            item for item in uploaded_files
                            if os.path.splitext(item.name)[1].lower() not in image_extensions
                        ]
                        parse_started = time.perf_counter()
                        corpus_chunks, doc_registry = process_uploaded_documents(text_documents) if text_documents else ([], {})
                        stage_metrics["text_parse_seconds"] = round(time.perf_counter() - parse_started, 3)
                        ocr_reports = [
                            (name, info.get("ocr", {}))
                            for name, info in doc_registry.items()
                            if info.get("ocr", {}).get("candidate_pages", 0)
                        ]
                        ocr_recovered = sum(report.get("pages_recognized", 0) for _, report in ocr_reports)
                        ocr_limited = sum(report.get("pages_skipped_by_limit", 0) for _, report in ocr_reports)
                        ocr_errors = [error for _, report in ocr_reports for error in report.get("errors", [])]
                        if ocr_recovered:
                            st.success(f"PaddleOCR extracted text from {ocr_recovered} scanned/low-text PDF page(s).")
                        if ocr_limited:
                            st.warning(
                                f"PaddleOCR skipped {ocr_limited} additional page(s) due to the per-PDF limit. "
                                "Set SCHOLARLENS_MAX_OCR_PAGES_PER_PDF to change the limit."
                            )
                        if ocr_errors:
                            st.info(
                                "Some scanned/low-text pages could not be OCR-processed. "
                                "Install the optional OCR dependencies with `pip install -r requirements-ocr.txt`; "
                                "GPU setup instructions are in README.md. Native PDF text extraction is still available."
                            )
                    except Exception as exc:
                        st.error(f"Could not ingest the uploaded documents: {exc}")
                        st.stop()

                    visual_page_count = 0
                    visual_image_count = 0
                    visual_errors = []
                    visual_metrics = []
                    visual_cache = st.session_state.setdefault("_scholarlens_visual_cache", {})
                    if vision_backend == "ollama" or gemini_key:
                        next_global_id = len(corpus_chunks)
                        pdf_names = [name for name, info in doc_registry.items() if info.get("format") == ".PDF"]
                        pdf_uploads = [item for item in uploaded_files if os.path.splitext(item.name)[1].lower() == ".pdf"]
                        for name, item in zip(pdf_names, pdf_uploads):
                            try:
                                metrics = {}
                                chunks, pages_seen, errors = analyze_pdf_visuals(
                                    item.getvalue(), name, gemini_key, next_global_id,
                                    model_name=vision_model, backend=vision_backend, metrics=metrics,
                                    visual_cache=visual_cache,
                                )
                                visual_metrics.append(metrics)
                                corpus_chunks.extend(chunks)
                                next_global_id += len(chunks)
                                visual_page_count += pages_seen
                                visual_errors.extend([f"{name} — {error}" for error in errors])
                            except Exception as exc:
                                visual_errors.append(f"{name}: {_safe_ui_error(exc, gemini_key)}")

                        docx_names = [name for name, info in doc_registry.items() if info.get("format") == ".DOCX"]
                        docx_uploads = [item for item in uploaded_files if os.path.splitext(item.name)[1].lower() == ".docx"]
                        for name, item in zip(docx_names, docx_uploads):
                            try:
                                metrics = {}
                                document_context = "\n".join(
                                    chunk["text"] for chunk in corpus_chunks if chunk.get("doc_name") == name
                                )
                                chunks, images_seen, errors = analyze_docx_images(
                                    item.getvalue(), name, gemini_key, document_context, next_global_id,
                                    model_name=vision_model, backend=vision_backend, metrics=metrics,
                                    visual_cache=visual_cache,
                                )
                                visual_metrics.append(metrics)
                                corpus_chunks.extend(chunks)
                                next_global_id += len(chunks)
                                visual_image_count += images_seen
                                visual_errors.extend([f"{name} — {error}" for error in errors])
                            except Exception as exc:
                                visual_errors.append(f"{name}: {_safe_ui_error(exc, gemini_key)}")

                        image_labels = set(doc_registry)
                        for item in uploaded_files:
                            ext = os.path.splitext(item.name)[1].lower()
                            if ext not in image_extensions:
                                continue
                            name = os.path.basename(item.name)
                            stem, suffix = os.path.splitext(name)
                            duplicate_number = 2
                            while name in image_labels:
                                name = f"{stem} ({duplicate_number}){suffix}"
                                duplicate_number += 1
                            image_labels.add(name)
                            try:
                                mime_type = {
                                    ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                                    ".png": "image/png", ".webp": "image/webp",
                                }[ext]
                                metrics = {}
                                corpus_chunks.append(analyze_image_file(
                                    item.getvalue(), name, mime_type, gemini_key, len(corpus_chunks),
                                    model_name=vision_model, backend=vision_backend, metrics=metrics,
                                    visual_cache=visual_cache,
                                ))
                                visual_metrics.append(metrics)
                                visual_image_count += 1
                                doc_registry[name] = {
                                    "pages": 1, "total_chars": 0, "format": ext.upper(),
                                    "source_unit": "image", "file_path": name,
                                }
                            except Exception as exc:
                                visual_errors.append(f"{name}: {_safe_ui_error(exc, gemini_key)}")

                    if not corpus_chunks:
                        st.error("No readable text or analyzable visual content was found. Start Ollama with the selected vision model, or configure Gemini in Cloud mode.")
                        st.stop()

                    engine = HybridSearchEngine(persist_dir=_session_chroma_dir())
                    index_started = time.perf_counter()
                    engine.index_corpus(corpus_chunks)
                    stage_metrics["index_seconds"] = round(time.perf_counter() - index_started, 3)
                    stage_metrics["total_seconds"] = round(time.perf_counter() - t_start, 3)
                    stage_metrics["visual_analysis"] = visual_metrics

                    pipeline_mode = "cloud" if "Cloud" in engine_mode else "local"
                    rag_pipeline = get_cached_pipeline(
                        mode=pipeline_mode,
                        model_name=local_model,
                        api_key=gemini_key or ""
                    )

                    st.session_state["engine"] = engine
                    st.session_state["pipeline"] = rag_pipeline
                    st.session_state["auditor"] = HallucinationAuditor()
                    st.session_state["ragas"] = HeuristicRAGEvaluator()
                    st.session_state["doc_loaded"] = True
                    st.session_state["doc_registry"] = doc_registry
                    st.session_state["corpus_chunks"] = corpus_chunks
                    st.session_state["visual_page_count"] = visual_page_count
                    st.session_state["visual_image_count"] = visual_image_count
                    st.session_state["visual_analysis_errors"] = visual_errors
                    st.session_state["visual_analysis_enabled"] = vision_backend == "ollama" or bool(gemini_key)
                    st.session_state["total_chunks"] = len(corpus_chunks)
                    st.session_state["ingestion_time"] = stage_metrics["total_seconds"]
                    st.session_state["ingestion_metrics"] = stage_metrics
                    st.session_state.messages = []
                    st.success(
                        f"Indexed {len(corpus_chunks)} chunks across {len(doc_registry)} documents "
                        f"in {st.session_state['ingestion_time']}s. "
                        f"Visual pages analyzed: {visual_page_count}; standalone/DOCX images analyzed: {visual_image_count}."
                    )
                    with st.expander("Ingestion performance details"):
                        st.json(stage_metrics)
                    if vision_backend == "gemini" and not gemini_key:
                        st.warning("No Gemini key provided: text was indexed, but images, diagrams, and scanned pages were not visually analyzed.")
                    for error in visual_errors[:8]:
                        st.warning(f"Some visual content could not be analyzed: {error}")
                    st.rerun()

        if st.session_state.get("doc_loaded"):
            st.divider()
            st.markdown("**Indexed**")
            st.caption(
                "Visual descriptions are stored with the text chunks and can be asked about in the regular chat. "
                "Visual descriptions were generated using the selected vision backend during upload."
            )
            if not st.session_state.get("visual_analysis_enabled", False):
                st.warning("No vision model was used during ingestion, so uploaded pictures, diagrams, and scanned pages were skipped.")
            for visual_error in st.session_state.get("visual_analysis_errors", [])[:8]:
                st.warning(f"Visual analysis issue: {visual_error}")
            reg = st.session_state.get("doc_registry", {})
            for fname, d in reg.items():
                st.markdown(f"• **{fname}** (`{d['pages']}` {d.get('source_unit', 'source units')})")

            col_st1, col_st2 = st.columns(2)
            with col_st1:
                st.metric("Total Chunks", st.session_state.get("total_chunks", 0))
            with col_st2:
                st.metric("Ingest Time", f"{st.session_state.get('ingestion_time')}s")

            if st.button("Reset Corpus", width="stretch"):
                active_engine = st.session_state.get("engine")
                if active_engine is not None:
                    active_engine.reset()
                st.session_state.clear()
                st.rerun()


# ---------------------------------------------------------
# Primary Application Tabs
# ---------------------------------------------------------
tab_chat, tab_ai_check, tab_inspector, tab_evaluation, tab_thesis = st.tabs(
    ["Chat", "AI writing check", "Retrieval inspector", "Benchmarks", "Defense guide"]
)


with tab_ai_check:
    render_ai_check_tab()


# =========================================================
# TAB 1: Grounded Research Chat
# =========================================================
with tab_chat:
    if not st.session_state.get("doc_loaded"):
        st.subheader("No documents yet")
        st.write("Add a PDF, DOCX, text or CSV file in the sidebar, or load the sample paper.")
        st.markdown(
            "1. **Index** your documents.\n"
            "2. **Ask** a question across them.\n"
            "3. **Check** each answer against the cited passages."
        )

    else:
        # Document Filter Selector
        filter_col1, filter_col2 = st.columns([3, 1])
        with filter_col1:
            filter_docs = ["All Documents (Cross-Document Comparative)"] + list(st.session_state.get("doc_registry", {}).keys())
            selected_filter = st.selectbox("Search Target Scope", filter_docs, label_visibility="collapsed")
            active_doc_filter = None if selected_filter == filter_docs[0] else selected_filter
        with filter_col2:
            if st.button("Clear Chat History", width="stretch"):
                st.session_state.messages = []
                st.rerun()

        # Prompt Suggestions Chips
        st.caption("Suggested questions for the sample paper")
        p_col1, p_col2 = st.columns(2)
        p_col3, p_col4 = st.columns(2)
        with p_col1:
            if st.button("What is rank fusion?", width="stretch"):
                st.session_state["pending_prompt"] = "What is Reciprocal Rank Fusion and how is it calculated mathematically?"
                st.rerun()
        with p_col2:
            if st.button("Where does dense search fail?", width="stretch"):
                st.session_state["pending_prompt"] = "Why does pure dense retrieval suffer from lexical blindness?"
                st.rerun()
        with p_col3:
            if st.button("What is the guardrail threshold?", width="stretch"):
                st.session_state["pending_prompt"] = "What is the self-reflective relevance grader threshold?"
                st.rerun()
        with p_col4:
            if st.button("Try an off-topic question", width="stretch"):
                st.session_state["pending_prompt"] = "What is the capital city of Australia?"
                st.rerun()

        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Render Chat History
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if "ragas" in msg and msg["ragas"]:
                    r = msg["ragas"]
                    support_score = r.get("faithfulness")
                    support_label = f"{support_score:.1f}%" if isinstance(support_score, (int, float)) else "N/A"
                    st.caption(
                        f"Similarity support {support_label} · Query similarity {r['answer_relevance']}%"
                        f" · Context ranking {r['context_precision']}%"
                    )
                if "sources" in msg and msg["sources"]:
                    with st.expander("View Source Chunks & Multi-Document Attribution"):
                        for src in msg["sources"]:
                            safe_doc = html.escape(str(src.get('doc_name', '')))
                            safe_text = html.escape(str(src.get('text', '')))
                            st.markdown(f"""
                            <div class="source-box">
                                <div class="source-meta">
                                    <span class="source-pill">{safe_doc}</span>
                                    <span class="source-pill">{html.escape(str(src.get('source_location', 'Unknown location')))}</span>
                                    <span>RRF: <strong>{src.get('rrf_score', 0):.4f}</strong></span>
                                    <span>Dense Rank: <strong>#{src.get('dense_rank', '-')}</strong></span>
                                    <span>BM25 Rank: <strong>#{src.get('sparse_rank', '-')}</strong></span>
                                </div>
                                <div class="source-content">{safe_text}</div>
                            </div>
                            """, unsafe_allow_html=True)

        # Handle Prompts (either from chat input or button click)
        active_query = None
        user_input = st.chat_input("Ask a question across the indexed research corpus...")
        if user_input:
            active_query = user_input
        elif "pending_prompt" in st.session_state and st.session_state["pending_prompt"]:
            active_query = st.session_state.pop("pending_prompt")

        if active_query:
            st.session_state.messages.append({"role": "user", "content": active_query})
            with st.chat_message("user"):
                st.markdown(active_query)

            with st.chat_message("assistant"):
                with st.spinner("Executing Multi-Document Hybrid RRF Retrieval & Cross-Synthesis..."):
                    engine = st.session_state["engine"]
                    pipeline = st.session_state["pipeline"]
                    ragas = st.session_state["ragas"]

                    t0 = time.perf_counter()
                    is_comp = any(k in active_query.lower() for k in ["compare", "difference", "versus", "vs"])
                    query_lower = active_query.lower()
                    is_document_overview = any(marker in query_lower for marker in [
                        "main idea", "main point", "overview", "summarize", "summary",
                        "what is this about", "what is it about", "about this document",
                        "whole document", "entire document", "a to z",
                    ]) and not is_comp
                    retrieval_started = time.perf_counter()
                    coverage_info = None
                    if is_comp and active_doc_filter is None:
                        per_doc_hits = [
                            engine.hybrid_search(active_query, top_k=2, doc_filter=doc_name)
                            for doc_name in st.session_state.get("doc_registry", {})
                        ]
                        per_doc_hits = [hits for hits in per_doc_hits if hits]
                        best_per_doc = [hits[0] for hits in per_doc_hits]
                        best_per_doc.sort(key=lambda hit: hit.get("rrf_score", 0.0), reverse=True)
                        chunks = best_per_doc + [hit for hits in per_doc_hits for hit in hits[1:]]
                        chunks = chunks[:max(4, len(best_per_doc))]
                        if len(best_per_doc) < 2:
                            is_comp = False
                            st.info("A comparison needs at least two documents with matching evidence.")
                    elif is_document_overview:
                        chunks, coverage_info = engine.document_coverage_search(
                            doc_filter=active_doc_filter, max_chunks=30
                        )
                        if coverage_info["full_coverage"]:
                            st.caption(
                                f"Overview context includes all {coverage_info['selected_chunks']} indexed chunks "
                                f"across {coverage_info['documents_covered']} document(s)."
                            )
                        else:
                            st.caption(
                                f"Large corpus: overview uses {coverage_info['selected_chunks']} distributed chunks "
                                f"out of {coverage_info['total_chunks']} across {coverage_info['documents_covered']}/"
                                f"{coverage_info['documents_total']} documents; ask focused follow-up questions for exact details."
                            )
                    else:
                        chunks = engine.hybrid_search(active_query, top_k=6, doc_filter=active_doc_filter)
                        if is_comp and active_doc_filter is not None:
                            is_comp = False
                            st.info("The search is scoped to one document, so this answer will use that document only.")
                    retrieval_seconds = time.perf_counter() - retrieval_started
                    generation_started = time.perf_counter()
                    answer, used_sources, guardrail_triggered, confidence = pipeline.generate_grounded_answer(
                        active_query, chunks, is_comparative=is_comp,
                        is_document_overview=is_document_overview,
                    )
                    generation_seconds = time.perf_counter() - generation_started
                    evaluation_started = time.perf_counter()
                    ragas_metrics = ragas.evaluate_turn(active_query, answer, used_sources)
                    audit_result = st.session_state["auditor"].audit(answer, used_sources)
                    evaluation_seconds = time.perf_counter() - evaluation_started
                    ragas_metrics["faithfulness"] = audit_result["groundedness_score"]
                    ragas_metrics["citation_validation"] = audit_result["citation_validation"]
                    ragas_metrics["generation_status"] = pipeline.last_generation_status
                    ragas_metrics["generation_error"] = pipeline.last_generation_error
                    ragas_metrics["reflection_status"] = pipeline.last_reflection_status
                    latency = round(time.perf_counter() - t0, 3)
                    support_score = ragas_metrics["faithfulness"]
                    support_label = f"{support_score:.1f}%" if isinstance(support_score, (int, float)) else "N/A"

                    if guardrail_triggered:
                        st.warning("**Not enough evidence.** " + answer)
                    else:
                        st.markdown(answer)

                    st.caption(
                        f"Similarity support {support_label} · Query similarity {ragas_metrics['answer_relevance']}%"
                        f" · Context ranking {ragas_metrics['context_precision']}% · {latency}s"
                    )
                    if pipeline.last_reflection_status not in {"disabled", "unavailable"}:
                        st.caption(
                            "Answer review: " + pipeline.last_reflection_status
                            + " (one bounded evidence-check and revision pass; reviewer output can still be wrong)."
                        )

                    citation_check = audit_result["citation_validation"]
                    citation_coverage = audit_result["citation_coverage"]
                    status_labels = {
                        "gemini": "Gemini generated answer",
                        "local_model": "Local model generated answer",
                        "evidence_fallback": "Quoted evidence fallback (model unavailable)",
                        "cloud_failed": "Gemini failed; evidence fallback used",
                        "guardrail_rejected": "Evidence gate rejected the query",
                    }
                    st.caption("Answer path: " + status_labels.get(pipeline.last_generation_status, pipeline.last_generation_status))
                    if pipeline.last_generation_error:
                        st.caption("Model request issue: " + html.escape(pipeline.last_generation_error))
                    if citation_check["status"] == "invalid":
                        st.warning("Citation check found source references that do not match retrieved chunks: " + ", ".join(citation_check["invalid_citations"]))
                    elif citation_check["status"] == "no citations" and not guardrail_triggered:
                        st.warning("This answer has no verifiable source citations.")
                    else:
                        st.caption(f"Source check: {citation_check['valid_count']}/{citation_check['citation_count']} citations match retrieved source locations. This checks citation provenance, not whether a claim is entailed by the source.")
                    if not guardrail_triggered and citation_coverage["coverage_percent"] is not None:
                        st.caption(f"Claim citation coverage estimate: {citation_coverage['coverage_percent']}% of detected answer sentences include an inline citation. This is a formatting check, not a factuality score.")
                    with st.expander("Answer performance breakdown"):
                        st.json({
                            "retrieval_seconds": round(retrieval_seconds, 3),
                            "generation_seconds": round(generation_seconds, 3),
                            "evaluation_seconds": round(evaluation_seconds, 3),
                            "end_to_end_seconds": latency,
                            "candidate_chunks": len(chunks),
                            "document_overview_coverage": coverage_info,
                            "returned_sources": len(used_sources),
                        })

                    if used_sources:
                        with st.expander("View Source Chunks & Multi-Document Attribution"):
                            for src in used_sources:
                                safe_doc = html.escape(str(src.get('doc_name', '')))
                                safe_text = html.escape(str(src.get('text', '')))
                                st.markdown(f"""
                                <div class="source-box">
                                    <div class="source-meta">
                                        <span class="source-pill">{safe_doc}</span>
                                        <span class="source-pill">{html.escape(str(src.get('source_location', 'Unknown location')))}</span>
                                        <span>RRF: <strong>{src.get('rrf_score', 0):.4f}</strong></span>
                                        <span>Dense: <strong>#{src.get('dense_rank', '-')}</strong></span>
                                        <span>BM25: <strong>#{src.get('sparse_rank', '-')}</strong></span>
                                    </div>
                                    <div class="source-content">{safe_text}</div>
                                </div>
                                """, unsafe_allow_html=True)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "ragas": ragas_metrics,
                        "sources": used_sources
                    })


# =========================================================
# TAB 2: Empirical Benchmarks & Curves
# =========================================================
with tab_evaluation:
    st.markdown("### Benchmarks")
    st.write("The benchmark reports measured retrieval keyword-hit rates and guardrail classification metrics on a small labeled sample. These diagnostics are not general quality estimates.")

    # KPI Banner
    if bm_data and "metrics" in bm_data:
        m = bm_data["metrics"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Hybrid hit @ 1", f"{m.get('hybrid_keyword_hit_at_1', 0.0):.1f}%")
        k2.metric("Guardrail accuracy", f"{m.get('guardrail_accuracy', 100.0):.1f}%")
        k3.metric("Mean retrieval time", f"{m.get('hybrid_mean_latency_ms', 0.0):.2f} ms")
        k4.metric("Dense hit @ 1", f"{m.get('dense_keyword_hit_at_1', 0.0):.1f}%")

        with st.expander("Retrieval latency distribution"):
            st.write({
                "minimum_ms": m.get("hybrid_min_latency_ms", "not measured"),
                "median_p50_ms": m.get("hybrid_p50_latency_ms", "not measured"),
                "p95_ms": m.get("hybrid_p95_latency_ms", "not measured"),
                "mean_ms": m.get("hybrid_mean_latency_ms", 0.0),
                "sample_size": bm_data.get("total_queries", "unknown"),
            })


    # Action Button to Re-Run Benchmark Live
    btn_col1, btn_col2 = st.columns([2, 1])
    with btn_col2:
        if st.button("Run benchmark again", width="stretch"):
            with st.spinner("Executing benchmark suite and generating 300-DPI charts..."):
                from benchmark import run_benchmark
                from generate_charts import generate_empirical_ablation_chart, generate_guardrail_metrics_chart, generate_latency_chart
                b_res = run_benchmark()
                if b_res:
                    generate_empirical_ablation_chart(b_res)
                    generate_guardrail_metrics_chart(b_res)
                    generate_latency_chart(b_res)
                    st.success("Benchmark completed. Figures updated.")
                else:
                    st.error("Benchmark could not run because its sample document is unavailable.")
                st.rerun()

    # Publication Figures Grid
    col_fig_a, col_fig_b = st.columns(2)

    with col_fig_a:
        st.markdown("#### Figure 1: Retrieval Keyword Hit Rate")
        p1 = "./reports/figures/fig1_ablation_study.png"
        if bm_data and os.path.exists(p1):
            st.image(Image.open(p1), width="stretch")
            st.caption("Keyword hit rate at rank 1 for this small set of hand-labeled sample queries; it should not be generalized beyond this sample.")
        else:
            st.info("Run `python generate_charts.py` to generate Figure 1.")

    with col_fig_b:
        st.markdown("#### Figure 4: Neural Network Training Convergence")
        p4 = "./reports/figures/fig4_training_loss_curve.png"
        if custom_model_exists and os.path.exists(p4):
            st.image(Image.open(p4), width="stretch")
            st.caption("Measured mean batch training loss from the latest custom embedder training run.")
        else:
            st.info("Run `python train_model.py` to generate Figure 4.")

    col_fig_c, col_fig_d = st.columns(2)

    with col_fig_c:
        st.markdown("#### Figure 2: Guardrail Classification Metrics")
        p2 = "./reports/figures/fig2_guardrail_metrics.png"
        if bm_data and os.path.exists(p2):
            st.image(Image.open(p2), width="stretch")
            st.caption("Precision, recall, F1, and accuracy against the benchmark's manually assigned relevant/noise labels.")
        else:
            st.info("Run `python generate_charts.py` to generate Figure 2.")

    with col_fig_d:
        st.markdown("#### Figure 3: Execution Latency & Guardrail Profile")
        p3 = "./reports/figures/fig3_latency_pareto.png"
        if bm_data and os.path.exists(p3):
            st.image(Image.open(p3), width="stretch")
            st.caption("Measured dense, BM25, and hybrid search latency for each sample query on this machine.")
        else:
            st.info("Run `python generate_charts.py` to generate Figure 3.")


# =========================================================
# TAB 3: Corpus & Retrieval Inspector
# =========================================================
with tab_inspector:
    st.markdown("### Knowledge Base & Retrieval Inspector")
    st.write("Inspect how documents are chunked, tokenized, and indexed inside ChromaDB and BM25.")

    if not st.session_state.get("doc_loaded"):
        st.info("Load or index a document to inspect its chunks and token attributes.")
    else:
        chunks = st.session_state.get("corpus_chunks", [])
        st.markdown(f"**Total Indexed Chunks:** `{len(chunks)}`")

        search_filter = st.text_input("Filter Chunks by Keyword", "")
        filtered = [c for c in chunks if search_filter.lower() in c.get('text', '').lower()] if search_filter else chunks

        st.caption(f"Showing {min(len(filtered), 20)} of {len(filtered)} chunks:")
        for idx, ch in enumerate(filtered[:20]):
            with st.expander(f"Chunk #{idx+1}: {ch.get('doc_name')} ({ch.get('source_location', 'Unknown location')}) — ID: {ch.get('chunk_id')}"):
                c_meta1, c_meta2 = st.columns([1, 3])
                with c_meta1:
                    st.write(f"**Document:** `{ch.get('doc_name')}`")
                    st.write(f"**Source location:** `{ch.get('source_location', 'Unknown location')}`")
                    st.write(f"**Characters:** `{len(ch.get('text', ''))}`")
                with c_meta2:
                    st.code(ch.get('text', ''), language="text")


# =========================================================
# TAB 4: Viva Defense Kit & Thesis Guide
# =========================================================
with tab_thesis:
    st.markdown("### Final-Year Viva Defense & Thesis Structure Kit")
    st.write("Engineered for university viva examiners, technical project committees, and academic paper submissions.")

    # Mathematical Formulations
    st.markdown("#### Formal Mathematical Formulations")
    with st.expander("1. Reciprocal Rank Fusion (RRF) Formulation", expanded=True):
        st.latex(r"RRF(d) = \sum_{m \in \mathcal{M}} \frac{1}{k + r_m(d)}")
        st.markdown(r"""
        Where:
        - $\mathcal{M} = \{\text{Dense Vector Retrieval}, \text{BM25 Okapi}\}$
        - $r_m(d)$ is the 1-based rank of document $d$ within retriever $m$
        - $k$ is the smoothing constant (empirically set to $k=60$ per Cormack et al.)
        - RRF ensures monotonic rank scoring without requiring fragile cross-retriever score calibration.
        """)

    with st.expander("2. Contrastive Loss for Domain Adaptation", expanded=False):
        st.latex(r"\mathcal{L}_{InfoNCE} = -\log \frac{\exp(\text{sim}(q, d^+) / \tau)}{\exp(\text{sim}(q, d^+) / \tau) + \sum_{j} \exp(\text{sim}(q, d_j^-) / \tau)}")
        st.markdown(r"""
        Where:
        - $q$ is the query representation, $d^+$ is the positive passage, and $d_j^-$ are in-batch negative passages.
        - $\tau$ is the temperature hyperparameter.
        - Fine-tuned using AdamW; each epoch reports the observed mean batch loss.
        """)

    with st.expander("3. Self-Reflective Guardrail Decision Boundary", expanded=False):
        st.latex(r"\text{ACCEPT} \iff S_{\text{dense}} \ge 0.35 \;\lor\; (S_{\text{BM25}} \ge 0.50 \land O > 0) \;\lor\; (O \ge 0.40 \land S_{\text{dense}} \ge 0.15)")
        st.markdown(r"""
        The gate evaluates each retrieved chunk independently. A combined dense-match and token-overlap path helps small corpora where raw BM25 scores can be negative. Additional rejection messages diagnose weak matches. This is a heuristic and cannot guarantee zero hallucinations.
        """)

    st.divider()

    # Viva Defense Frequently Asked Questions
    st.markdown("#### Top 6 Viva Examination Questions & Model Answers")

    with st.expander("Q1: Why did you choose Reciprocal Rank Fusion over a weighted linear score combination?"):
        st.markdown("""
        **Model Answer:**
        *"Dense embeddings produce cosine similarities bounded in $[-1, 1]$ (or $[0, 1]$), while BM25 Okapi produces unbounded positive real scores that depend on document length and term frequencies. Linearly combining them ($0.7 \times \text{Dense} + 0.3 \times \text{BM25}$) requires fragile score normalization that breaks as corpus distributions shift. 
        
        Reciprocal Rank Fusion (RRF) uses ordinal rankings rather than combining the raw scores. This avoids choosing a cross-model score scale, though its performance still needs to be measured on the target corpus."*
        """)

    with st.expander("Q2: How does the evidence gate handle weakly supported queries?"):
        st.markdown(r"""
        **Model Answer:**
        *"Before generation, `src/rag_pipeline.py` checks dense similarity, BM25 score, and query-token overlap on each retrieved chunk. It accepts a strong dense match, a BM25 match with token overlap, or a combined moderate dense match and at least 40% content-token overlap. These heuristics can reject answerable questions or admit weak evidence; they do not guarantee zero hallucinations."*
        """)

    with st.expander("Q3: What are the main design choices in this prototype?"):
        st.markdown("""
        **Model Answer:**
        *"The prototype combines dense retrieval and BM25 with Reciprocal Rank Fusion, stores source locations with chunks, and gates generation using similarity and lexical heuristics. PDFs retain physical page locations; DOCX, text, and CSV inputs use block, section, and row-group locations. Optional training fine-tunes a sentence-transformer on a small set of example query/passage pairs. The benchmark covers only a small hand-labeled sample."*
        """)

    with st.expander("Q4: How does multi-document ingestion avoid temp file leaks in citations?"):
        st.markdown("""
        **Model Answer:**
        *"Temporary upload paths are used only while parsing and removed in a `finally` block. Chunks retain the uploaded filename, with a suffix added when names collide. PDFs use physical page numbers; other supported formats use section, block, or row-group locations."*
        """)

    with st.expander("Q5: What do the similarity diagnostics measure?"):
        st.markdown("""
        **Model Answer:**
        *"`src/ragas_evaluator.py` provides heuristic diagnostics, not the RAGAS library or human-verified evaluation. It estimates answer/context similarity, query/answer similarity, rank-weighted context similarity, and query-token coverage. Similarity does not prove entailment, factual correctness, or citation validity."*
        """)

    with st.expander("Q6: How can this system scale to hundreds of thousands of documents?"):
        st.markdown("""
        **Model Answer:**
        *"For enterprise-scale corpora:
        1. Replace SQLite/in-memory ChromaDB with distributed vector databases such as Milvus, Qdrant, or Pinecone with HNSW indexing.
        2. Replace memory-resident BM25 with Elasticsearch or Apache Lucene.
        3. Deploy model inference via vLLM with PagedAttention or TensorRT-LLM for high-throughput batching."*
        """)
