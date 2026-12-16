# ScholarLens AI Capstone Methodology

## Project identity

**Suggested full title:** *ScholarLens AI: A Multi-Document Hybrid RAG Assistant with Evidence Reflection, RAGAS Evaluation, and Experimental Embedding Fine-Tuning*

**Project type:** Final-year capstone prototype in information retrieval and generative AI. The capstone label describes the academic deliverable; it is not a deployed or independently validated product certification.

## Problem statement

Technical documents combine long-form text, tables, scanned pages, and diagrams. A useful assistant must retrieve relevant passages across multiple files, preserve their source locations, and answer with traceable evidence. Retrieval ranking, answer generation, and citation checking are separate failure points; a single similarity score cannot validate all three.

## Research questions

1. Does dense + BM25 retrieval with reciprocal-rank fusion improve retrieval over dense-only and BM25-only baselines on a reviewed document-question set?
2. Does one evidence-based critique and revision pass reduce unsupported answer claims or invalid citations compared with generation without reflection?
3. How do answer faithfulness, context precision, and context recall vary across the evaluated documents and question types?
4. Does contrastive embedding fine-tuning improve retrieval on held-out queries relative to the base embedding model?

These are hypotheses to test, not results already established by the software.

## System and evaluation boundaries

- **Retrieval:** dense embedding search and BM25 are fused with RRF. Compare each channel and the fused result on the same labeled queries.
- **Evidence gate:** heuristic thresholds can reject or accept imperfect evidence. They are not a factuality guarantee.
- **Reflection:** generated answers receive at most one reviewer pass against retrieved excerpts. The reviewer may revise once. It uses the same configured generator, adds latency and (for Gemini) API cost, and can itself miss errors or make incorrect revisions. Disable with \`SCHOLARLENS_SELF_REFLECTION=false\` for ablations.
- **RAGAS:** \`evaluate_ragas.py\` runs actual RAGAS Faithfulness and Context Utilization when no reference answer is present; with a reference answer it reports Faithfulness, Context Precision, and Context Recall. These are model-judged estimates, not ground truth. Chat's lightweight similarity indicators are separate heuristics.
- **Fine-tuning:** \`train_model_advanced.py\` trains only the sentence embedding retriever using reviewed query/positive-passage pairs. It does not fine-tune the answer-generating LLM. Report validation candidate-pool size and data split alongside scores.

## Recommended experimental protocol

1. Create a document set with permission to use it. Have a human reviewer write answerable questions, the relevant source passages, a reference answer, and expected source locations.
2. Keep train, validation, and final test questions separate. Avoid near-duplicate questions or passages across splits. Use at least two reviewers for a sample and resolve disagreements before evaluation.
3. Run dense-only, BM25-only, and hybrid retrieval with identical corpus, chunking, and top-k settings. Report Recall@k, MRR, nDCG@k, latency, and per-document results.
4. Compare generation with reflection enabled and disabled using the same questions and model settings. Record answer latency, RAGAS scores, citation validity, and human-identified unsupported claims.
5. Compare the base and fine-tuned embedder on the same held-out test queries. Repeat fine-tuning with multiple seeds; do not treat training loss as retrieval quality.
6. Record model names/versions, software versions, hardware, chunk size/overlap, thresholds, random seeds, data-set revision, failed requests, and API cost where available.
7. Report aggregate scores with sample counts and uncertainty intervals. Inspect failures by category (tables, diagrams, scanned text, cross-document synthesis, identifiers, and unanswerable questions).

## Data and privacy

The RAGAS runner sends the selected questions, answers, retrieved contexts, and optional references to Gemini for judge scoring. Use only data authorized for external processing, or use a local judge adapter before evaluating sensitive corpora. Do not commit private documents, API keys, or evaluation data containing confidential content.

## Claims and limitations

- A valid source citation proves that a location was named, not that the location entails the claim.
- RAGAS scores depend on the judge model, prompt, language, and dataset; they can disagree with human judgments.
- One-pass reflection is not a formal proof and does not guarantee fewer errors.
- A small validation pool is only a diagnostic. Generalization requires representative corpora and a held-out test set.
- Fine-tuning results from one seed or one domain should not be generalized to other subjects.
- Diagram descriptions and OCR can omit labels, symbols, or spatial relationships. Evaluate those cases separately.

## Reproduction entry points

- Application: \`streamlit run app.py\`
- Existing retrieval smoke benchmark: \`python benchmark.py\`
- RAGAS evaluation: install \`requirements-ragas.txt\`, set \`GOOGLE_API_KEY\`, then run \`python evaluate_ragas.py --input <reviewed-jsonl>\`
- Embedding fine-tuning: \`python train_model_advanced.py --input <reviewed-training-jsonl>\`

A successful command run is evidence only for the environment, data, model, and configuration used in that run.