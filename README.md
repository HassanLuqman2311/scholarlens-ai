# 🔬 ScholarLens AI
### Multi-Document Self-Reflective Hybrid RAG with Source Provenance, RAGAS Evaluation, and Experimental Embedding Fine-Tuning — Final-Year Capstone

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Proprietary%20%2F%20All%20Rights%20Reserved-red.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit%201.67-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Hardware](https://img.shields.io/badge/Inference-CUDA%20%7C%20Apple%20MPS%20%7C%20CPU-purple.svg)](https://pytorch.org/)

> **Academic Standing:** Final-Year Capstone Project / B.Tech / BS / M.Sc Major Project  
> **Specialization:** Natural Language Processing (NLP), Information Retrieval, Generative AI  
> **Inference:** Local model or optional Gemini API. The local model may need to be downloaded on first use.
> **Data handling:** Local mode processes documents on the machine; Cloud mode sends prompts and retrieved excerpts to Gemini.

---

## Design Overview

| Feature | Current implementation |
|---|---|
| Retrieval | Dense embeddings and stopword-filtered BM25 fused with RRF ($k=60$). |
| Evidence gate | Similarity and content-token heuristics before generation; this is not a hallucination guarantee. |
| Source references | PDF page, DOCX block, text section, or CSV row-group locations. |
| Training | Optional reviewed-data contrastive embedding fine-tuning with a held-out retrieval diagnostic (`train_model_advanced.py`); this trains the retriever encoder, not the answer LLM. |
| Visual ingestion | Local mode uses Ollama Qwen3-VL; Cloud mode uses Gemini. PDF figures/pages, DOCX images, and standalone images are described during ingestion and indexed with document text. Optional PaddleOCR extracts text from scanned/low-text PDF pages. |
| Evaluation | Chat displays explicitly heuristic similarity indicators. `evaluate_ragas.py` runs actual RAGAS Faithfulness and Context Utilization; when reference answers are present it reports Faithfulness, Context Precision, and Context Recall on a reviewed JSONL set using a Gemini evaluator. |
| Privacy | Local mode keeps inference local after model files are available. Cloud mode sends prompts and retrieved excerpts to Gemini. |

Broad overview questions (for example, “What is the main idea?”) use document-coverage context: all indexed chunks when the selected corpus has at most 30 chunks, otherwise up to 30 chunks distributed across documents and their span. The UI reports the coverage. Focused questions use hybrid retrieval for relevant passages. A generative model synthesizes an answer from supplied evidence; if model generation fails, the app explicitly labels its output as retrieved excerpts rather than a complete summary. This improves context coverage but cannot guarantee correctness or fit every detail of very large corpora into one answer.

---

## 1. Executive Summary & Core Contributions

**ScholarLens AI** is an experimental Streamlit research assistant for exploring technical documents.

The prototype provides the following components:

1. **Multi-format ingestion:** Reads `.pdf`, `.docx`, `.txt`, `.md`, and `.csv` with source coordinates appropriate to each format.
2. **Hybrid retrieval:** Combines `all-MiniLM-L6-v2` embeddings and content-token BM25 rankings with Reciprocal Rank Fusion ($k=60$).
3. **Heuristic evidence gate:** Applies dense similarity, BM25, and token-overlap checks before generation. It can produce false accepts and false rejections; it is not a factuality guarantee.
4. **Evidence reflection:** After model generation, an optional bounded reviewer pass checks factual claims, citations, question relevance, and uncertainty against the retrieved evidence. It may revise once; the model-as-judge step can still make mistakes and can be disabled with `SCHOLARLENS_SELF_REFLECTION=false`.
5. **Actual RAGAS auditing:** `evaluate_ragas.py` uses RAGAS Faithfulness and Context Utilization without references; when a reference answer is supplied, it instead reports Faithfulness, Context Precision, and Context Recall. It uses a Gemini evaluator and sends evaluation rows to that API. Chat's low-latency similarity indicators are explicitly separate heuristic estimates.
6. **Training and capstone reporting:** `train_model_advanced.py` fine-tunes retrieval embeddings from a human-reviewed JSONL dataset, holds out validation pairs, records before/after retrieval diagnostics, and saves a report. It does not train the generation model. See `CAPSTONE_METHODOLOGY.md` for research questions, metrics, protocol, and limitations.
7. **Multimodal ingestion:** Local mode uses Ollama Qwen3-VL; Cloud mode uses Gemini to analyze figure-bearing PDF pages, embedded DOCX images, and uploaded PNG/JPG/WEBP images during upload. Their descriptions are indexed with source locations for regular chat.

---

## 2. System Architecture

```
[Uploaded Multi-Format Corpus (.pdf, .docx, .txt, .md, .csv)]
                       │
                       ▼
[src/ingestion.py] ── MultiDocumentProcessor (Canonical Lineage & Recursive Chunking)
                       │
                       ├───► ChromaDB / TF-IDF Vector Collection (Dense, 384-dim)
                       └───► BM25 Inverted Index (Content-term filtered)
                       │
[User Query] ──► Multi-Document Hybrid RRF Retrieval (k=60)
                       │
                       ▼
[src/rag_pipeline.py] ── Heuristic Evidence Gate (Similarity & Token Overlap)
                       ├── [REJECT] ──► Evidence-gate refusal
                       └── [ACCEPT] ──► Local Model Inference (Qwen-2.5-1.5B / Extractive / Gemini)
                                              │
                                              ▼
[src/ragas_evaluator.py] ── Similarity Diagnostics (Not Entailment Verification)
                                              │
                                              ▼
[app.py] ── 5-Tab Streamlit Dashboard (Chat, Benchmarks, Inspector, Vision, Defense Guide)
```

---

## 3. Quick Start & Execution

### 1. Installation
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install verified dependencies
pip install -r requirements.txt
```

### 2. Pre-flight Environment & Hardware Check
```bash
python setup_check.py
```

### 3. Run Automated Assertion Tests
```bash
python -m pytest -q
```
*Runs the ingestion, retrieval, visual extraction, citation provenance, session-store lifecycle, and guardrail tests. CI runs this suite on pushes and pull requests.*

### Optional: Run an Actual RAGAS Audit

The chat dashboard's similarity indicators are not RAGAS. To run RAGAS metrics, install the optional dependencies, prepare a manually reviewed JSONL dataset using `data/ragas_eval_template.jsonl`, and set a Gemini API key:

```bash
pip install -r requirements-ragas.txt
export GOOGLE_API_KEY="your-key"
python evaluate_ragas.py --input data/my_ragas_eval.jsonl
```

On Windows PowerShell, set the key with `$env:GOOGLE_API_KEY="your-key"`. The evaluator sends questions, answers, references, and retrieved contexts in that dataset to Gemini and may incur API charges. Scores are estimates; report dataset size, judge model, and human review.

### Optional: Fine-Tune Retrieval Embeddings

Prepare at least 10 human-reviewed query/positive-passage pairs in JSONL (the included template is only a schema/sample, not a validated training set), then run:

```bash
python train_model_advanced.py --input data/my_training_pairs.jsonl --output models/scholarlens_embedder
```

The script uses a deterministic held-out split and reports retrieval rank diagnostics before and after fine-tuning. The small-pool metric is only a diagnostic. Build a larger representative dataset and compare several random seeds before making research-quality claims.

### 4. Run Empirical Benchmark & Generate Measured Figures
```bash
python benchmark.py
python generate_charts.py
```
*Outputs real measured results to `reports/benchmark_results.json` and renders 300-DPI figures in `reports/figures/`.*

### 5. Launch the Web Dashboard
```bash
streamlit run app.py
```
*Open your browser at `http://localhost:8501`.*

---

## 4. Directory Layout

```text
scholarlens-ai/
├── app.py                      # Multi-tab Streamlit dashboard (Cached model & HTML escaped)
├── requirements.txt            # Python dependencies (includes python-docx)
├── setup_check.py              # Hardware & CUDA diagnostic script
├── test_pipeline.py            # Unit & integration test suite with strict assertions
├── benchmark.py                # Empirical ablation benchmark runner (writes benchmark_results.json)
├── generate_charts.py          # Thesis figure generator reading from real benchmark data
├── train_model.py              # Original notebook-compatible fine-tuning script
├── train_model_advanced.py    # Reviewed-data training with held-out retrieval report
├── evaluate_ragas.py          # Actual RAGAS evaluation CLI
├── requirements-ragas.txt     # Optional RAGAS dependencies
├── CAPSTONE_METHODOLOGY.md    # Research protocol and limitations
├── ScholarLensAI_Training.ipynb # Notebook for optional text-embedding fine-tuning
├── run.sh                      # One-click interactive launcher for Linux/macOS
├── run.bat                     # One-click interactive launcher for Windows
├── README.md                   # Complete architectural documentation
├── SCHOLARLENS_MASTER_PLAN.md  # Detailed system engineering specification
├── reports/
│   ├── benchmark_results.json  # Real measured benchmark logs
│   └── figures/                # 300-DPI publication figures
├── data/
│   ├── ragas_eval_template.jsonl # Evaluation data schema/sample
│   ├── training_pairs_template.jsonl # Embedding training schema/sample
│   ├── chroma_db/              # Local vector database storage
│   └── samples/
│       └── sample_paper.pdf    # Bundled 3-page academic paper for instant testing
└── src/
    ├── __init__.py
    ├── ingestion.py            # Universal multi-format document parser & chunking
    ├── hybrid_store.py         # Dense vector + BM25 search with per-channel ranking
    ├── rag_pipeline.py         # Grounded guardrail & local LLM synthesis
    ├── evaluation.py           # Sentence/context similarity support estimator
    ├── ragas_evaluator.py      # Heuristic chat diagnostics; distinct from RAGAS
    └── visual_analysis.py      # PDF page rendering and Gemini vision analysis
```

### Automatic picture and diagram analysis

In **Local Model (No API)** mode, the app sends visual content to Ollama on `localhost` using Qwen3-VL and needs no API key. Install [Ollama](https://ollama.com/download), then run these commands in a terminal:

```bash
ollama pull qwen3-vl:2b-instruct
cd /path/to/ScholarLensAI
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Ollama must remain running on the same computer as the app. In **Cloud API (Gemini)** mode, provide a Gemini API key instead. The app analyzes figure-bearing/scanned PDF pages, inline DOCX images, and standalone PNG/JPG/WEBP uploads at ingestion time. It indexes the descriptions beside extracted text, so the regular chat can answer questions about them. PDF visual analysis is limited to files up to 50 MB and 1,000 pages. Local processing keeps image bytes on the computer; the first Ollama model download requires internet and about 2 GB of disk space. Small labels may still be misread.

### Optional OCR for scanned PDF pages

PDF text extraction remains the default. PaddleOCR is initialized only for pages where native extraction returns fewer than 30 characters; it does not run on ordinary text-rich pages. Processing is capped at 12 candidate pages per PDF by default to keep large uploads responsive. Change `SCHOLARLENS_MAX_OCR_PAGES_PER_PDF` to raise the cap or set it to `0` to disable OCR. OCR text is stored with its original PDF page number and enters the same search index as extracted text. If PaddleOCR is not installed, ingestion continues and reports that OCR was skipped.

Install the optional CPU OCR profile from the project root:

```bash
pip install -r requirements-ocr.txt
```

GPU users should skip the CPU requirements file. Install a PaddlePaddle GPU wheel that matches their operating system, Python, CUDA, and cuDNN from the [official PaddlePaddle installation selector](https://www.paddlepaddle.org.cn/en/install/quick), then install `paddlex[ocr]`. Set `SCHOLARLENS_OCR_DEVICE=auto` (default), `cpu`, or `gpu:0` to select the runtime device. The first OCR run may download model weights and take longer than subsequent runs.

PaddleOCR performs text recognition; it does not explain diagrams. The existing local/cloud vision path handles visual descriptions separately. OCR quality depends on scan resolution, language, layout, and handwriting, so review extracted text for important material.

### Latency, request limits, and citation checks

Cloud calls use a bounded request timeout and retry transient service responses. Configure them before launching Streamlit:

```bash
export SCHOLARLENS_GEMINI_TIMEOUT_SECONDS=360
export SCHOLARLENS_GEMINI_RETRY_ATTEMPTS=2
export SCHOLARLENS_SESSION_TTL_DAYS=30
export SCHOLARLENS_MAX_VISUAL_PAGES_PER_PDF=12
```

On Windows PowerShell, use `$env:SCHOLARLENS_GEMINI_TIMEOUT_SECONDS="360"` and corresponding assignments for the other settings. The UI reports ingestion parsing, visual model calls, indexing, and answer retrieval/generation/evaluation separately. It validates citation locations against retrieved chunks and estimates how many answer sentences include citations. These are provenance and formatting checks; neither proves the passage entails the answer. Per-session Chroma stores are isolated and inactive stores older than the configured TTL are pruned. PDF vision requests default to at most 12 candidate pages per file to bound upload wait time and API use; raise the setting to process more pages. Skipped pages are reported.

---

## AI Writing Check

The **AI Writing Check** tab takes pasted text or a PDF, DOCX, TXT or MD file and shows:

- The share of words rated likely AI, possibly AI, uncertain and likely human by a local classifier
  ([desklib/ai-text-detector-v1.01](https://huggingface.co/desklib/ai-text-detector-v1.01),
  about 1.7 GB, downloaded on first use). Texts under 80 words get no percentage.
- Highlighted sentences and paragraphs from the classifier, plus underlined words and
  phrases that match AI-style rules. The underlines do not feed the percentage.
- A downloadable HTML report.

The result is an estimate, not proof of authorship. It is English-only, can flag human
writing (especially formal or non-native English) and can miss AI or lightly rewritten
text. See the measured error rates below.

To measure it on your own labelled samples:

```bash
python evaluate_ai_detector.py --input data/ai_detector_samples.jsonl
```

To measure it on public data, download the two files named at the top of
`prepare_eval_data.py` into `data/external/`, then run:

```bash
python prepare_eval_data.py
python evaluate_ai_detector.py --input data/external/eval_samples.jsonl --output data/external/results.jsonl
```

A sentence is rated possibly AI from a score of 0.90, and likely AI only when the model score is at least 0.999. That cut-off
was chosen on half of 1,727 samples (at least 80 words each) with
`python calibrate_ai_detector.py`, and measured on the other half. A document counts as
flagged when half its words are rated likely AI:

| Other half | Likely or possibly AI (0.90) | Likely AI only (0.999) |
|---|---|---|
| Non-native TOEFL essays (human, n=48) | 37.5% | 0.0% |
| Beemo answers (human, n=82) | 30.5% | 2.4% |
| US college essays and research abstracts (human, n=102) | about 3% | 0.0% |
| All unedited AI text (n=270) | 77.0% | 34.4% |
| TOEFL essays polished by GPT-4 (n=35) | 100% | 65.7% |

The target of at most 5% wrong flags in every human group was missed on the choosing half
(best: 5.9%). The strict cut-off misses most AI text, and small groups leave wide
uncertainty. No test covers the newest AI models. Do not use the result to judge a person.

`python finetune_ai_detector.py` retrains the top of the model on part of Beemo. With
cut-offs set to about 5% wrong flags on validation answers, it raised the AI answers
caught on unseen Beemo prompts from 21.5% to 45.5%, but lowered those caught on the
never-trained TOEFL set from 44.3% to 33.3%. The app therefore still uses the original
model. The weights are saved under `models/` and are not committed.

To test it on writing you collect yourself, follow
[data/collection/README.md](data/collection/README.md).

Sources and licences of reused material: [src/ai_detector/NOTICE.md](src/ai_detector/NOTICE.md).

---

## License and copyright

This repository's original project code and materials are proprietary and all rights are reserved. No permission is granted for general reuse, modification, redistribution, or commercial use without prior written permission from the applicable rights holder, except as allowed by applicable law. See [LICENSE](LICENSE) and [COPYRIGHT.md](COPYRIGHT.md). Third-party dependencies, models, and other included materials remain under their own licenses and terms.

This repository is public. GitHub's Terms of Service allow viewing and forking through GitHub; that is a limited platform permission, not a general reuse license. Making the repository private is necessary to restrict future public access, but cannot remove existing forks or copies.

## 5. Examiner Viva Defense Cheat Sheet

### Q1: "Why use RRF for hybrid retrieval?"
> **Answer:** "RRF combines the rank order from dense and BM25 retrieval without normalizing their different score scales. The chosen $k=60$ controls how strongly high ranks dominate. Retrieval quality still needs to be measured on the target corpus; RRF rank itself is not an evidence or factuality score."

### Q2: "How do you handle stopword pollution in keyword retrieval?"
> **Answer:** "Common function words ('what', 'is', 'the', 'of') appear with high frequency in every document. Standard BM25 tokenizers match these words, artificially inflating scores for irrelevant queries. ScholarLens implements a content-term tokenizer that strips English stopwords during BM25 indexing and lexical overlap calculation, ensuring only substantive technical nouns, verbs, and acronyms contribute to retrieval."

### Q3: "What do the response support diagnostics tell us?"
> **Answer:** "They compare response sentences with retrieved passages using sentence-embedding or TF-IDF cosine similarity. This is a similarity estimate, not an entailment check; it cannot prove a claim is true or that a citation supports it. Guardrail rejections are reported as not applicable for answer support."
