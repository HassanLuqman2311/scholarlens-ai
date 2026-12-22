"""Turn the downloaded public datasets into one JSONL file for evaluate_ai_detector.py.

Expects (not committed; they carry their own licences):
  data/external/beemo.parquet        huggingface.co/datasets/toloka/beemo
  data/external/toefl_all_data.json  huggingface.co/datasets/WxWx/ChatGPT-Detector-Bias
"""

import ast
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

from src.ai_detector.engine import MIN_WORDS
from src.ai_detector.segmentation import count_words

FOLDER = Path("data/external")
PER_GROUP = 200
SEED = 13

BEEMO_COLUMNS = {
    "human_output": ("human", "Beemo: human answer"),
    "model_output": ("ai", "Beemo: AI answer"),
    "human_edits": ("ai_edited", "Beemo: AI, edited by a person"),
    "gpt-4o_edits": ("ai_edited", "Beemo: AI, edited by GPT-4o"),
    "llama-3.1-70b_edits": ("ai_edited", "Beemo: AI, edited by Llama 3.1"),
}
LLM_EDIT_COLUMNS = {"gpt-4o_edits", "llama-3.1-70b_edits"}
TOEFL_DOMAINS = {
    "TOEFL_real_91": ("human", "Human: non-native TOEFL essays"),
    "CollegeEssay_real_70": ("human", "Human: US college essays"),
    "CS224N_real_145": ("human", "Human: research abstracts"),
    "TOEFL_gpt4polished_91": ("ai_edited", "TOEFL essays polished by GPT-4"),
    "CollegeEssay_gpt3_31": ("ai", "GPT-3.5 college essays"),
    "CollegeEssay_gpt3PromptEng_31": ("ai", "GPT-3.5 college essays, reworded prompt"),
    "CS224N_gpt3_145": ("ai", "GPT-3.5 abstracts"),
    "CS224N_gpt3PromptEng_145": ("ai", "GPT-3.5 abstracts, reworded prompt"),
}


def _edit_text(value: str) -> str:
    """LLM edits are stored as the text of a list of {prompt name: rewrite}; use P1."""
    try:
        return next(item["P1"] for item in ast.literal_eval(value) if "P1" in item)
    except (ValueError, SyntaxError, TypeError, StopIteration):
        return ""


def main() -> None:
    beemo = pq.read_table(FOLDER / "beemo.parquet").to_pylist()
    rows, skipped = [], {}

    def add(group: str, label: str, items: list, limit: int | None) -> None:
        long_enough = [(i, t) for i, t in items if count_words(t) >= MIN_WORDS]
        skipped[group] = f"{len(items) - len(long_enough)} of {len(items)} too short or unreadable"
        if limit and len(long_enough) > limit:
            long_enough = random.Random(SEED).sample(long_enough, limit)
        rows.extend({"id": i, "group": group, "label": label, "text": t} for i, t in long_enough)

    for column, (label, group) in BEEMO_COLUMNS.items():
        read = _edit_text if column in LLM_EDIT_COLUMNS else str
        add(group, label, [(f"beemo-{column}-{r['id']}", read(r[column] or "")) for r in beemo], PER_GROUP)

    toefl = json.loads((FOLDER / "toefl_all_data.json").read_text(encoding="utf-8"))
    for domain, (label, group) in TOEFL_DOMAINS.items():
        items = [(f"{domain}-{n}", r["text"]) for n, r in enumerate(toefl) if r["domain"] == domain]
        add(group, label, items, None)

    out = FOLDER / "eval_samples.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    for group, note in skipped.items():
        print(f"{group}: {note}")
    print(f"{len(rows)} samples written to {out}")


if __name__ == "__main__":
    main()
