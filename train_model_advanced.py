"""Reproducible contrastive fine-tuning for ScholarLens retrieval embeddings.

Input JSONL rows: {"query": "...", "positive": "..."}
This trains a sentence embedding model for retrieval; it does not train the answer-generating LLM.
The held-out score is a small-pool diagnostic, not evidence of general performance.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

try:
    import torch
    from torch.utils.data import DataLoader
    from sentence_transformers import SentenceTransformer, losses
except (ImportError, OSError) as exc:
    raise RuntimeError(
        "Embedding fine-tuning requires the core PyTorch and sentence-transformers dependencies."
    ) from exc


def load_pairs(path: Path) -> list[tuple[str, str]]:
    pairs = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                row: dict[str, Any] = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            query, positive = row.get("query"), row.get("positive")
            if not isinstance(query, str) or not query.strip():
                raise ValueError(f"{path}:{line_no}: query must be a non-empty string")
            if not isinstance(positive, str) or not positive.strip():
                raise ValueError(f"{path}:{line_no}: positive must be a non-empty string")
            pairs.append((query.strip(), positive.strip()))
    if len(pairs) < 10:
        raise ValueError(
            f"Need at least 10 reviewed query/positive pairs for a train/validation split; found {len(pairs)}."
        )
    if len(set(pairs)) != len(pairs):
        raise ValueError("Duplicate query/positive pairs found; deduplicate the training data first.")
    normalized_passages = [positive.casefold() for _, positive in pairs]
    if len(set(normalized_passages)) != len(normalized_passages):
        raise ValueError("Repeated positive passages can become false negatives in in-batch contrastive training.")
    return pairs


def retrieval_diagnostics(model: SentenceTransformer, pairs: list[tuple[str, str]]) -> dict[str, float]:
    queries = [q for q, _ in pairs]
    passages = [p for _, p in pairs]
    query_vectors = model.encode(queries, convert_to_tensor=True, normalize_embeddings=True)
    passage_vectors = model.encode(passages, convert_to_tensor=True, normalize_embeddings=True)
    similarities = query_vectors @ passage_vectors.T
    ranked = torch.argsort(similarities, dim=1, descending=True)
    correct_ranks = []
    for index, row in enumerate(ranked):
        matches = (row == index).nonzero(as_tuple=True)[0]
        correct_ranks.append(int(matches[0]) + 1 if len(matches) else len(pairs))
    return {
        "heldout_recall_at_1": sum(rank == 1 for rank in correct_ranks) / len(correct_ranks),
        "heldout_mrr": sum(1 / rank for rank in correct_ranks) / len(correct_ranks),
        "candidate_pool_size": float(len(pairs)),
    }


def train(
    input_path: Path,
    output_dir: Path,
    epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 2e-5,
    validation_fraction: float = 0.2,
    seed: int = 42,
    base_model: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> dict[str, Any]:
    if epochs < 1 or batch_size < 2 or learning_rate <= 0:
        raise ValueError("epochs and batch_size must be positive (batch_size >= 2); learning_rate must be positive")
    if not 0.1 <= validation_fraction <= 0.4:
        raise ValueError("validation_fraction must be between 0.1 and 0.4")
    pairs = load_pairs(input_path)
    random.Random(seed).shuffle(pairs)
    validation_count = max(2, round(len(pairs) * validation_fraction))
    validation_pairs = pairs[:validation_count]
    training_pairs = pairs[validation_count:]
    if len(training_pairs) < batch_size:
        raise ValueError("Training split is smaller than batch_size; add more reviewed pairs or lower batch_size.")

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(base_model, device=device)
    baseline = retrieval_diagnostics(model, validation_pairs)

    train_loss = losses.MultipleNegativesRankingLoss(model)
    optimizer = torch.optim.AdamW(train_loss.parameters(), lr=learning_rate)
    loader = DataLoader(
        training_pairs,
        shuffle=True,
        batch_size=batch_size,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed),
    )
    start = time.perf_counter()
    epoch_losses = []
    for epoch in range(epochs):
        model.train()
        running, batches = 0.0, 0
        for queries, passages in loader:
            features = [model.tokenize(list(queries)), model.tokenize(list(passages))]
            features = [
                {key: value.to(device) if hasattr(value, "to") else value for key, value in item.items()}
                for item in features
            ]
            optimizer.zero_grad()
            loss = train_loss(features, None)
            loss.backward()
            optimizer.step()
            running += float(loss.detach().cpu())
            batches += 1
        epoch_losses.append(running / max(1, batches))
        print(f"epoch {epoch + 1}/{epochs}: mean_batch_loss={epoch_losses[-1]:.5f}")

    final_scores = retrieval_diagnostics(model, validation_pairs)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(output_dir))
    report = {
        "task": "contrastive sentence-embedding fine-tuning for retrieval",
        "base_model": base_model,
        "training_pairs": len(training_pairs),
        "validation_pairs": len(validation_pairs),
        "seed": seed,
        "device": device,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "epoch_mean_losses": epoch_losses,
        "validation_before": baseline,
        "validation_after": final_scores,
        "training_seconds": round(time.perf_counter() - start, 2),
        "limitations": [
            "Validation ranks only against this held-out candidate pool.",
            "A small or unrepresentative dataset does not establish domain-wide retrieval quality.",
            "Human-reviewed, representative data and repeated seeds are required for capstone claims.",
        ],
    }
    report_path = output_dir / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved model and report under {output_dir}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Human-reviewed JSONL query/positive pairs")
    parser.add_argument("--output", type=Path, default=Path("models/scholarlens_embedder"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()
    train(args.input, args.output, args.epochs, args.batch_size, args.learning_rate,
          args.validation_fraction, args.seed, args.base_model)


if __name__ == "__main__":
    main()
