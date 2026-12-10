"""
ScholarLens AI - Neural Network Training & Domain Adaptation Module
Fine-tunes a dense sentence-transformer embedding model on academic / technical Q&A pairs
using a contrastive in-batch-negatives loss (MultipleNegativesRankingLoss) with AdamW.

Every point in the convergence figure is logged during this run:
  - train loss: mean contrastive loss over the epoch's batches
  - validation Recall@1 / MRR: retrieval on a held-out query/document set, measured
    before training (epoch 0) and after every epoch
The log is saved to reports/training_history.json alongside the figure.
"""

import json
import os
import random
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer, util

MODEL_OUTPUT_DIR = "./models/custom_scholarlens_embedder"
FIGURES_DIR = "./reports/figures"
HISTORY_PATH = "./reports/training_history.json"
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LOSS_SCALE = 20.0  # same similarity scale as sentence-transformers' MultipleNegativesRankingLoss


# Domain-specific academic training pairs (Query, Positive Context)
# In production, this can be expanded with thousands of academic pairs
TRAINING_PAIRS = [
    ("What are the architectural foundations of hybrid retrieval?",
     "ScholarLens couples dense vector embeddings with sparse BM25 inverted indexes using reciprocal rank fusion."),

    ("How does Reciprocal Rank Fusion calculate document score?",
     "RRF scores each document by summing 1 over the constant k plus its ordinal rank position in each respective retrieval model."),

    ("What prevents the system from hallucinating when context is absent?",
     "A self-reflective relevance gatekeeper evaluates chunk similarity against threshold theta, terminating inference if score is inadequate."),

    ("Why does pure dense retrieval fail on alphanumeric identifiers?",
     "Dense bi-encoder representations compress documents into fixed-dimension vectors, inevitably suffering from lexical blindness on exact tokens."),

    ("How is the groundedness score calculated?",
     "The system evaluates cross-sentence semantic entailment using cosine similarity between generated claims and retrieved source context."),

    ("What is the role of BM25 in technical paper retrieval?",
     "BM25 provides exact keyword and token-frequency matching, ensuring that mathematical variables, gene codes, and acronyms are preserved."),

    ("How does multi-document synthesis maintain provenance?",
     "Every candidate chunk retains permanent lineage metadata including source document name, absolute page number, and offset."),

    ("What are the core evaluation metrics in the RAGAS framework?",
     "RAGAS evaluates Faithfulness, Answer Relevance, Context Precision, and Context Recall across generated and retrieved text.")
]

VALIDATION_QUERIES = {
    "q1": "How does RRF combine rankings?",
    "q2": "What stops hallucinations in RAG?",
    "q3": "Why combine BM25 with embeddings?"
}

VALIDATION_CORPUS = {
    "d1": "RRF fuses rankings by summing inverse ranks with a smoothing constant k.",
    "d2": "Self-reflective thresholding blocks query execution when similarity is low.",
    "d3": "BM25 captures exact lexical terms that dense embeddings compress away.",
    "d4": "Random noise text about weather patterns in southern California."
}

VALIDATION_RELEVANT = {
    "q1": {"d1"},
    "q2": {"d2"},
    "q3": {"d3"}
}


def _embed(model: SentenceTransformer, texts, device: str) -> torch.Tensor:
    """Forward pass with gradients (model.encode() runs without them)."""
    features = model.tokenize(texts)
    # Newer sentence-transformers versions include non-tensor entries; move tensors only.
    features = {k: v.to(device) if torch.is_tensor(v) else v for k, v in features.items()}
    return model(features)["sentence_embedding"]


def evaluate_retrieval(model: SentenceTransformer) -> dict:
    """Recall@1 and MRR of the validation queries over the validation corpus."""
    qids, dids = list(VALIDATION_QUERIES), list(VALIDATION_CORPUS)
    q_emb = model.encode([VALIDATION_QUERIES[q] for q in qids], convert_to_tensor=True)
    d_emb = model.encode([VALIDATION_CORPUS[d] for d in dids], convert_to_tensor=True)
    sims = util.cos_sim(q_emb, d_emb).cpu().numpy()

    recall1, rr = [], []
    for i, qid in enumerate(qids):
        ranked = [dids[j] for j in np.argsort(-sims[i])]
        first = next(r for r, d in enumerate(ranked) if d in VALIDATION_RELEVANT[qid])
        recall1.append(first == 0)
        rr.append(1.0 / (first + 1))
    return {"val_recall@1": round(100 * float(np.mean(recall1)), 1),
            "val_mrr": round(100 * float(np.mean(rr)), 1)}


def plot_history(history: dict) -> str:
    """Figure 4: two panels (loss, validation retrieval) sharing the epoch axis - no dual y-axis."""
    epochs = [e["epoch"] for e in history["epochs"]]
    trained = [e for e in history["epochs"] if e["train_loss"] is not None]

    surface, text_2, grid = "#fcfcfb", "#52514e", "#e4e3df"
    blue, orange = "#2a78d6", "#eb6834"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), facecolor=surface)
    for ax in (ax1, ax2):
        ax.set_facecolor(surface)
        ax.grid(color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(grid)
        ax.tick_params(length=0, colors=text_2)
        ax.set_xlabel("Epoch", color=text_2)
        ax.set_xticks(epochs)

    ax1.plot([e["epoch"] for e in trained], [e["train_loss"] for e in trained],
             color=blue, linewidth=2, marker="o", markersize=6, markeredgecolor=surface, markeredgewidth=1.5)
    ax1.set_ylabel("Contrastive training loss", color=text_2)
    ax1.set_ylim(bottom=0)
    ax1.set_title("Training loss", loc="left", fontsize=11)

    ax2.plot(epochs, [e["val_mrr"] for e in history["epochs"]], color=blue, linewidth=2,
             marker="o", markersize=6, markeredgecolor=surface, markeredgewidth=1.5, label="MRR")
    ax2.plot(epochs, [e["val_recall@1"] for e in history["epochs"]], color=orange, linewidth=2,
             marker="s", markersize=6, markeredgecolor=surface, markeredgewidth=1.5, label="Recall@1")
    ax2.set_ylabel("Validation score (%)", color=text_2)
    ax2.set_ylim(0, 105)
    ax2.set_title("Validation retrieval (epoch 0 = base model)", loc="left", fontsize=11)
    ax2.legend(frameon=False, loc="lower right")

    hp = history["hyperparameters"]
    fig.suptitle(
        f"Figure 4: Embedding fine-tuning convergence - {len(TRAINING_PAIRS)} training pairs, "
        f"{len(VALIDATION_QUERIES)} validation queries, AdamW lr={hp['lr']}, batch {hp['batch_size']}",
        x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()

    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, "fig4_training_loss_curve.png")
    fig.savefig(path, dpi=300, facecolor=surface)
    plt.close(fig)
    return path


def train_scholarlens_model(epochs: int = 5, batch_size: int = 4, lr: float = 2e-5, seed: int = 42):
    print("=" * 70)
    print("🔬 SCHOLARLENS AI - MODEL TRAINING & FINE-TUNING PIPELINE")
    print("=" * 70)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Training Device: {device.upper()}")
    if device == "cuda":
        print(f"[*] GPU Model: {torch.cuda.get_device_name(0)}")

    print(f"\n[1/5] Loading Base Backbone Architecture: {BASE_MODEL}...")
    model = SentenceTransformer(BASE_MODEL, device=device)

    print(f"[2/5] Preparing {len(TRAINING_PAIRS)} Domain-Specific Contrastive Training Pairs...")
    pairs = list(TRAINING_PAIRS)
    batches_per_epoch = len(pairs) // batch_size  # drop a size-1 remainder: its loss is always 0
    if batches_per_epoch == 0:
        raise ValueError("batch_size is larger than the number of training pairs.")
    total_steps = batches_per_epoch * epochs
    warmup_steps = max(1, int(0.1 * total_steps))

    def lr_factor(step: int) -> float:
        """Linear warmup, then linear decay to zero."""
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    history = {
        "base_model": BASE_MODEL,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "device": device,
        "hyperparameters": {"epochs": epochs, "batch_size": batch_size, "lr": lr,
                            "warmup_steps": warmup_steps, "loss_scale": LOSS_SCALE, "seed": seed},
        "epochs": [{"epoch": 0, "train_loss": None, **evaluate_retrieval(model)}],
    }
    base = history["epochs"][0]
    print(f"      Base model validation: Recall@1 {base['val_recall@1']}%, MRR {base['val_mrr']}%")

    print(f"\n[3/5] Training ({epochs} epochs, AdamW, lr={lr}, in-batch negatives loss)...")
    start_time = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(pairs)
        batch_losses = []
        for b in range(batches_per_epoch):
            batch = pairs[b * batch_size:(b + 1) * batch_size]
            q_emb = _embed(model, [q for q, _ in batch], device)
            p_emb = _embed(model, [p for _, p in batch], device)
            # Each query's positive is the matching passage; the other passages are negatives.
            scores = util.cos_sim(q_emb, p_emb) * LOSS_SCALE
            loss = F.cross_entropy(scores, torch.arange(len(batch), device=device))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            batch_losses.append(loss.item())

        model.eval()
        record = {"epoch": epoch, "train_loss": round(float(np.mean(batch_losses)), 4),
                  **evaluate_retrieval(model)}
        history["epochs"].append(record)
        print(f"      Epoch {epoch}: loss {record['train_loss']:.4f} | "
              f"val Recall@1 {record['val_recall@1']}% | val MRR {record['val_mrr']}%")

    total_training_time = round(time.time() - start_time, 2)
    history["training_seconds"] = total_training_time
    print(f"\n[4/5] Training Completed in {total_training_time}s!")
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    model.save(MODEL_OUTPUT_DIR)
    print(f"      Custom model weights saved to: {MODEL_OUTPUT_DIR}/")

    print("\n[5/5] Saving training log and convergence figure...")
    os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    chart_file = plot_history(history)
    print(f"      Log saved: {HISTORY_PATH}")
    print(f"      Figure saved: {chart_file}")
    print("=" * 70)
    print("🎉 MODEL TRAINING COMPLETE! You can now use your custom weights in the app.")
    print("=" * 70)
    return history


if __name__ == "__main__":
    train_scholarlens_model()
