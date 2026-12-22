"""Fine-tune the AI-text classifier on part of Beemo and compare it with the original.

Training uses only Beemo rows. Test data is (a) Beemo prompts never trained on and
(b) the whole TOEFL-bias set, which has different writers, topics and AI model.
The weights go to models/ai_detector_finetuned/ and are not used by the app.
"""

import hashlib
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file

from prepare_eval_data import BEEMO_COLUMNS, FOLDER, LLM_EDIT_COLUMNS, TOEFL_DOMAINS, _edit_text
from src.ai_detector.classifier import AIClassifier
from src.ai_detector.engine import MIN_WORDS, analyze_text
from src.ai_detector.segmentation import build_windows, count_words, split_sentences

OUTPUT = Path("models/ai_detector_finetuned/model.safetensors")
SCORES = FOLDER / "finetune_scores.jsonl"
SEED = 13
FROZEN_LAYERS = 18  # of 24; only the top of the network learns
EPOCHS = 2
BATCH = 16
MAX_TOKENS = 256  # training passages are about 90 words, as in the app
TEST_PER_GROUP = 200


def split_of(key: str) -> str:
    bucket = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 10
    return "train" if bucket < 6 else "validation" if bucket == 6 else "test"


def load_documents() -> list[dict]:
    documents = []
    for row in pq.read_table(FOLDER / "beemo.parquet").to_pylist():
        split = split_of(f"prompt-{row['prompt_id']}")  # one prompt stays on one side
        for column, (label, group) in BEEMO_COLUMNS.items():
            value = row[column] or ""
            text = _edit_text(value) if column in LLM_EDIT_COLUMNS else value
            documents.append({"split": split, "label": label, "group": group, "text": text})
    for row in json.loads((FOLDER / "toefl_all_data.json").read_text(encoding="utf-8")):
        label, group = TOEFL_DOMAINS[row["domain"]]
        documents.append({"split": "unseen", "label": label, "group": group, "text": row["text"]})
    return documents


def training_passages(documents: list[dict]) -> list[tuple[str, int]]:
    human, ai = [], []
    for document in documents:
        if document["split"] != "train":
            continue
        text = document["text"]
        sentences = split_sentences(text)
        for window in build_windows(sentences):
            passage = text[sentences[window.first].start:sentences[window.last].end]
            if count_words(passage) >= 40:
                (human if document["label"] == "human" else ai).append(passage)
    rng = random.Random(SEED)
    size = min(len(human), len(ai), 4000)
    examples = [(t, 0) for t in rng.sample(human, size)] + [(t, 1) for t in rng.sample(ai, size)]
    rng.shuffle(examples)
    print(f"training passages: {size} human + {size} AI", flush=True)
    return examples


def train(classifier: AIClassifier, examples: list[tuple[str, int]]) -> None:
    net, device = classifier.net, classifier.device
    frozen = ("model.embeddings", "model.encoder.rel_embeddings", "model.encoder.LayerNorm") + tuple(
        f"model.encoder.layer.{i}." for i in range(FROZEN_LAYERS))
    for name, parameter in net.named_parameters():
        parameter.requires_grad = not name.startswith(frozen)
    learning = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(learning, lr=1e-5, weight_decay=0.01)
    steps = EPOCHS * ((len(examples) + BATCH - 1) // BATCH)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, 0.0, steps)
    scaler = torch.amp.GradScaler("cuda")
    loss_of = torch.nn.BCEWithLogitsLoss()
    torch.manual_seed(SEED)
    net.train()
    done = 0
    for epoch in range(EPOCHS):
        random.Random(SEED + epoch).shuffle(examples)
        for start in range(0, len(examples), BATCH):
            texts, labels = zip(*examples[start:start + BATCH])
            batch = classifier.tokenizer(list(texts), padding=True, truncation=True,
                                         max_length=MAX_TOKENS, return_tensors="pt").to(device)
            # Smoothed targets keep scores from piling up at exactly 0 and 1.
            target = torch.tensor(labels, dtype=torch.float32, device=device) * 0.9 + 0.05
            with torch.autocast("cuda", dtype=torch.float16):
                logits = net(batch["input_ids"], batch["attention_mask"]).view(-1)
            loss = loss_of(logits.float(), target)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(learning, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            done += 1
            if done % 100 == 0:
                print(f"step {done}/{steps} loss {loss.item():.3f}", flush=True)
    net.eval()


def pick(documents: list[dict]) -> list[dict]:
    """Validation and test documents long enough to score, capped per Beemo group."""
    chosen, groups = [], {}
    for document in documents:
        if document["split"] != "train" and count_words(document["text"]) >= MIN_WORDS:
            groups.setdefault((document["split"], document["group"]), []).append(document)
    for items in groups.values():
        chosen.extend(random.Random(SEED).sample(items, min(len(items), TEST_PER_GROUP)))
    return chosen


def score(classifier: AIClassifier, documents: list[dict], model: str) -> list[dict]:
    rows = []
    for document in documents:
        analysis = analyze_text(document["text"], classifier.score)
        total = sum(s.words for s in analysis.sentences)
        rows.append({
            "model": model, "split": document["split"], "label": document["label"], "group": document["group"],
            "mean": sum(s.score * s.words for s in analysis.sentences) / total,
            "sentences": [[s.words, s.score] for s in analysis.sentences],
        })
    print(f"scored {len(rows)} documents with the {model} model", flush=True)
    return rows


def main() -> None:
    documents = load_documents()
    examples = training_passages(documents)
    held_out = pick(documents)
    classifier = AIClassifier()
    rows = score(classifier, held_out, "original")
    train(classifier, examples)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous().cpu() for k, v in classifier.net.state_dict().items()}, OUTPUT)
    rows += score(classifier, held_out, "retrained")
    SCORES.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
