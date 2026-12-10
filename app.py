import os
import sys
import tempfile
import time
from datetime import datetime
import streamlit as st

# Safe PyTorch import
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from PIL import Image

from src.ingestion import MultiDocumentProcessor, stage_uploads
from src.hybrid_store import HybridSearchEngine
from src.rag_pipeline import ScholarLensPipeline
from src.evaluation import HallucinationAuditor
from src.ragas_evaluator import AcademicRagasEvaluator

# Streamlit Page Configuration
st.set_page_config(
    page_title="ScholarLens AI | Final-Year Research Intelligence",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .stMetric { background: rgba(255, 255, 255, 0.05); padding: 10px 14px; border-radius: 10px; }
    .badge-green { background-color: #065f46; color: #d1fae5; padding: 4px 10px; border-radius: 6px; font-weight: bold; }
    .badge-orange { background-color: #92400e; color: #fef3c7; padding: 4px 10px; border-radius: 6px; font-weight: bold; }
    .badge-red { background-color: #991b1b; color: #fee2e2; padding: 4px 10px; border-radius: 6px; font-weight: bold; }
    .source-card { border-left: 3px solid #3b82f6; padding: 10px 14px; background: rgba(59, 130, 246, 0.08); margin-bottom: 8px; border-radius: 0 8px 8px 0; }
    .ragas-badge { background: rgba(99, 102, 241, 0.15); border: 1px solid #6366f1; padding: 4px 8px; border-radius: 6px; font-size: 0.85rem; font-weight: 600; margin-right: 6px; }
</style>
""", unsafe_allow_html=True)


def get_hardware_status():
    if HAS_TORCH and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
        return f"🚀 Hardware: NVIDIA GPU ({gpu_name} - {vram_gb} GB VRAM)", "cuda"
    elif HAS_TORCH and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "🍎 Hardware: Apple Silicon (Metal Performance Shaders)", "mps"
    else:
        return "💻 Hardware: Standard CPU (Multi-threaded)", "cpu"


hw_desc, hw_device = get_hardware_status()

# App Header
col_header_1, col_header_2 = st.columns([3, 1])
with col_header_1:
    st.title("🔬 ScholarLens AI")
    st.caption("Final-Year Capstone: Neural Network Training + Multi-Document Self-Reflective Hybrid RAG")
with col_header_2:
    st.markdown(f"**{hw_desc}**")

# Sidebar
with st.sidebar:
    st.header("🧠 1. Model Training & Embeddings")
    custom_model_exists = os.path.exists("./models/custom_scholarlens_embedder")
    if custom_model_exists:
        st.success("✅ **Active Embedder:** Custom Trained Weights (`models/custom_scholarlens_embedder`)")
    else:
        st.info("ℹ️ **Active Embedder:** Base `all-MiniLM-L6-v2` (Untrained)")

    if st.button("🏋️ Train Custom Neural Network", help="Fine-tunes the embedding weights using contrastive loss"):
        with st.spinner("Executing Contrastive Training Loop (5 Epochs, AdamW)..."):
            from train_model import train_scholarlens_model
            train_scholarlens_model(epochs=5)
            st.success("Training Complete! Custom weights & loss curve saved.")
            st.rerun()

    st.divider()
    st.header("⚙️ 2. Inference Engine")
    engine_mode = st.radio(
        "Backend Architecture",
        ["Local Offline Model (Zero API)", "Cloud API (Gemini Fallback)"],
        index=0,
        help="Local runs 100% offline on your hardware with no internet required."
    )

    gemini_key = None
    local_model = "Qwen/Qwen2.5-1.5B-Instruct"

    if engine_mode == "Local Offline Model (Zero API)":
        local_model = st.selectbox(
            "Local Model Weights",
            [
                "Qwen/Qwen2.5-1.5B-Instruct",
                "Qwen/Qwen2.5-0.5B-Instruct",
                "meta-llama/Llama-3.2-1B-Instruct"
            ],
            index=0
        )
    else:
        gemini_key = st.text_input("Gemini API Key", type="password")

    st.divider()
    st.header("📚 3. Multi-Format Document Ingestion")
    uploaded_files = st.file_uploader(
        "Upload Documents (PDF, Word DOCX, Markdown, Text, CSV)",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True
    )

    if uploaded_files:
        if st.button("🚀 Ingest & Index All Documents", type="primary", use_container_width=True):
            with st.spinner("Extracting multi-format documents, generating embeddings & BM25 indices..."):
                t_start = time.time()
                processor = MultiDocumentProcessor(chunk_size=700, chunk_overlap=150)
                # Uploads are written under their original names (so citations read
                # "paper.pdf", not "tmpab12_paper.pdf") into a folder that is removed
                # once their text has been extracted.
                with tempfile.TemporaryDirectory(prefix="scholarlens_upload_",
                                                 ignore_cleanup_errors=True) as upload_dir:
                    saved_paths = stage_uploads(
                        [(uf.name, uf.getvalue()) for uf in uploaded_files], upload_dir
                    )
                    corpus_chunks, doc_registry = processor.process_multiple_files(saved_paths)

                engine = HybridSearchEngine(persist_dir="./data/chroma_db")
                engine.index_corpus(corpus_chunks)

                pipeline_mode = "cloud" if "Cloud" in engine_mode else "local"
                rag_pipeline = ScholarLensPipeline(
                    mode=pipeline_mode,
                    local_model_name=local_model,
                    gemini_api_key=gemini_key
                )

                auditor = HallucinationAuditor()
                ragas = AcademicRagasEvaluator()

                st.session_state["engine"] = engine
                st.session_state["pipeline"] = rag_pipeline
                st.session_state["auditor"] = auditor
                st.session_state["ragas"] = ragas
                st.session_state["doc_loaded"] = True
                st.session_state["doc_registry"] = doc_registry
                st.session_state["total_chunks"] = len(corpus_chunks)
                st.session_state["ingestion_time"] = round(time.time() - t_start, 2)
                st.session_state.messages = []
                st.success(f"Indexed {len(corpus_chunks)} chunks across {len(doc_registry)} documents in {st.session_state['ingestion_time']}s!")

    if st.session_state.get("doc_loaded"):
        st.divider()
        st.subheader("📑 Corpus Registry")
        reg = st.session_state.get("doc_registry", {})
        for fname, d in reg.items():
            st.markdown(f"• **{fname}** ({d['pages']} pages)")

        st.metric("Total Chunks", st.session_state.get("total_chunks", 0))
        st.caption(f"Ingestion Latency: **{st.session_state.get('ingestion_time')}s**")

        if st.button("🗑️ Reset Corpus", use_container_width=True):
            st.session_state.clear()
            st.rerun()

# Main Application Tabs
tab_chat, tab_evaluation, tab_thesis = st.tabs([
    "💬 Multi-Document Grounded Chat",
    "📊 Empirical RAGAS & Training Convergence",
    "🎓 Thesis Chapters & Defense Kit"
])

# ----------------- TAB 1: Grounded Chat -----------------
with tab_chat:
    if not st.session_state.get("doc_loaded"):
        st.info("👈 **Welcome to ScholarLens AI.** Please train/load your embedder, upload academic PDFs in the sidebar, and click **Ingest & Index All Documents**.")
        
        st.markdown("### Final-Year Architectural Pillars:")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("#### 🧠 Contrastive Model Training")
            st.write("Domain-adapted dense neural network fine-tuned with AdamW and MultipleNegativesRankingLoss.")
        with c2:
            st.markdown("#### 🔄 Cross-Document Synthesis")
            st.write("Cross-references multiple papers simultaneously with `[Doc: X, Page Y]` provenance.")
        with c3:
            st.markdown("#### 📐 Formal RAGAS Telemetry")
            st.write("Sentence-level entailment + Faithfulness, Relevance, and Context Precision.")
    else:
        filter_col1, filter_col2 = st.columns([2, 1])
        with filter_col1:
            filter_docs = ["All Documents (Cross-Document Comparative)"] + list(st.session_state.get("doc_registry", {}).keys())
            selected_filter = st.selectbox("Search Target Scope", filter_docs)
            active_doc_filter = None if "All" in selected_filter else selected_filter

        if "messages" not in st.session_state:
            st.session_state.messages = []

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if "ragas" in msg and msg["ragas"]:
                    r = msg["ragas"]
                    st.markdown(f"""
                    <div>
                        <span class="ragas-badge">🛡️ Faithfulness: {r['faithfulness']}%</span>
                        <span class="ragas-badge">🎯 Relevance: {r['answer_relevance']}%</span>
                        <span class="ragas-badge">🔍 Context Precision: {r['context_precision']}%</span>
                    </div>
                    """, unsafe_allow_html=True)
                if "sources" in msg and msg["sources"]:
                    with st.expander("🔎 View Source Chunks & Multi-Document Attribution"):
                        for src in msg["sources"]:
                            st.markdown(f"""
                            <div class="source-card">
                                <strong>Document: {src['doc_name']} — Page {src['page']}</strong> 
                                <em>(RRF Score: {src['rrf_score']:.4f} | Dense: Rank {src.get('dense_rank')} | BM25: Rank {src.get('sparse_rank')})</em><br/>
                                {src['text']}
                            </div>
                            """, unsafe_allow_html=True)

        if query := st.chat_input("Ask a question across the indexed research corpus..."):
            st.session_state.messages.append({"role": "user", "content": query})
            with st.chat_message("user"):
                st.markdown(query)

            with st.chat_message("assistant"):
                with st.spinner("Executing Multi-Document Hybrid RRF Retrieval & Cross-Synthesis..."):
                    engine = st.session_state["engine"]
                    pipeline = st.session_state["pipeline"]
                    ragas = st.session_state["ragas"]

                    t0 = time.time()
                    chunks = engine.hybrid_search(query, top_k=4, doc_filter=active_doc_filter)
                    is_comp = "compare" in query.lower() or "difference" in query.lower() or "versus" in query.lower()
                    answer, used_sources, guardrail_triggered = pipeline.generate_grounded_answer(
                        query, chunks, is_comparative=is_comp
                    )
                    latency = round(time.time() - t0, 2)

                    ragas_metrics = ragas.evaluate_turn(query, answer, used_sources)

                    st.markdown(answer)
                    st.markdown(f"""
                    <div style="margin-top: 8px;">
                        <span class="ragas-badge">🛡️ Faithfulness: {ragas_metrics['faithfulness']}%</span>
                        <span class="ragas-badge">🎯 Relevance: {ragas_metrics['answer_relevance']}%</span>
                        <span class="ragas-badge">🔍 Context Precision: {ragas_metrics['context_precision']}%</span>
                        <span style="font-size: 0.85rem; color: #94a3b8;">Latency: {latency}s</span>
                    </div>
                    """, unsafe_allow_html=True)

                    if used_sources:
                        with st.expander("🔎 View Source Chunks & Multi-Document Attribution"):
                            for src in used_sources:
                                st.markdown(f"""
                                <div class="source-card">
                                    <strong>Document: {src['doc_name']} — Page {src['page']}</strong> 
                                    <em>(RRF Score: {src['rrf_score']:.4f} | Dense: Rank {src.get('dense_rank')} | BM25: Rank {src.get('sparse_rank')})</em><br/>
                                    {src['text']}
                                </div>
                                """, unsafe_allow_html=True)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "ragas": ragas_metrics,
                        "sources": used_sources
                    })

# ----------------- TAB 2: Evaluation Visuals -----------------
with tab_evaluation:
    st.header("📊 Empirical Benchmarks & Training Curves")
    st.write("Experimental results, loss convergence curves, and ablation studies for your thesis report.")

    st.caption("Every figure is drawn from results measured by this codebase "
               "(reports/benchmark_results.json, reports/training_history.json).")

    chart_paths = [
        ("Figure 4: Embedding Fine-Tuning Convergence", "./reports/figures/fig4_training_loss_curve.png",
         "python train_model.py"),
        ("Figure 1: Retrieval Ablation (Dense vs. BM25 vs. Hybrid RRF)", "./reports/figures/fig1_ablation_study.png",
         "python benchmark.py && python generate_charts.py"),
        ("Figure 5: Self-Reflective Guardrail Separation", "./reports/figures/fig5_guardrail_separation.png",
         "python benchmark.py && python generate_charts.py"),
        ("Figure 2: Answer Quality - Baseline vs. ScholarLens", "./reports/figures/fig2_ragas_evaluation.png",
         "python benchmark.py --generate local && python generate_charts.py"),
        ("Figure 3: Latency vs. Faithfulness by Generator", "./reports/figures/fig3_latency_pareto.png",
         "python benchmark.py --generate local --model <model> (once per model) && python generate_charts.py"),
    ]

    for title, path, command in chart_paths:
        if os.path.exists(path):
            st.subheader(title)
            st.image(Image.open(path), use_container_width=True)
            st.divider()
        else:
            st.info(f"💡 {title} has not been measured yet. Run: `{command}`")

# ----------------- TAB 3: Defense Kit -----------------
with tab_thesis:
    st.header("🎓 Final-Year Viva Defense & Thesis Structure")
    st.markdown("""
    ### Suggested Thesis Outline
    1. **Chapter 1: Introduction:** Context degradation and lexical blindness in standard bi-encoder RAG.
    2. **Chapter 2: Literature Review:** Dense Embeddings vs. Sparse Inverted Indexes and Contrastive Representation Learning.
    3. **Chapter 3: Model Training & Fine-Tuning:**
       - Triplet Loss / MultipleNegativesRankingLoss formulation.
       - AdamW Optimization and Warmup Schedules across epochs.
    4. **Chapter 4: Hybrid RRF & Self-Reflective Architecture:**
       - Reciprocal Rank Fusion ($RRF(d) = \\sum \\frac{1}{k + r(d)}$).
       - Self-Reflective Relevance Gatekeeper: answer only if the best query-evidence cosine
         similarity reaches $\\theta$ (0.15 for all-MiniLM-L6-v2). RRF scores cannot be used for
         this - they encode rank only, so the top chunk always scores at least $1/(k+1)$.
    5. **Chapter 5: Experimental Evaluation & Ablation:**
       - Retrieval ablation, guardrail separation, loss convergence and answer-quality metrics,
         all measured by `benchmark.py` / `train_model.py`.
    6. **Chapter 6: Conclusion & Future Scope.**
    """)
