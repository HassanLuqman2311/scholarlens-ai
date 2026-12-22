"""Turn the filled collection sheet into JSONL for evaluate_ai_detector.py.

See data/collection/README.md for the columns.
"""

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path

from src.ai_detector.engine import MIN_WORDS
from src.ai_detector.segmentation import count_words

LABELS = ("human", "ai", "ai_edited")
LANGUAGE = {"yes": "first language", "no": "other first language"}
USED = ("writer_code", "consent", "label", "english_first_language", "ai_tool", "text")


def read_rows(path: Path) -> list[dict]:
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252")  # Excel's plain "CSV" format on Windows
    return list(csv.DictReader(io.StringIO(text, newline="")))


def convert(rows: list[dict]) -> tuple[list[dict], Counter]:
    samples, skipped = [], Counter()
    for number, row in enumerate(rows, 2):  # row 1 is the header
        value = {key: (row.get(key) or "").strip() for key in USED}
        label = value["label"].lower()
        if value["consent"].lower() != "yes":
            skipped["no consent"] += 1
        elif label not in LABELS:
            skipped["label is not human, ai or ai_edited"] += 1
        elif count_words(value["text"]) < MIN_WORDS:
            skipped[f"under {MIN_WORDS} words"] += 1
        else:
            if label == "human":
                language = value["english_first_language"].lower()
                group = f"human, {LANGUAGE.get(language, 'language not given')}"
            else:
                group = f"{label}, {value['ai_tool'] or 'tool not given'}"
            samples.append({"id": f"row{number}-{value['writer_code']}", "label": label,
                            "group": group, "text": value["text"]})
    return samples, skipped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/collection/collected.csv")
    parser.add_argument("--output", default="data/collection/collected.jsonl")
    args = parser.parse_args()
    if not Path(args.input).is_file():
        print(f"{args.input} not found. Copy data/collection/template.csv to it and fill it in.")
        return 1
    samples, skipped = convert(read_rows(Path(args.input)))
    Path(args.output).write_text("".join(json.dumps(s) + "\n" for s in samples), encoding="utf-8")
    for group, count in sorted(Counter(s["group"] for s in samples).items()):
        print(f"{count:>5}  {group}")
    for reason, count in skipped.items():
        print(f"skipped {count}: {reason}")
    print(f"{len(samples)} samples written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
