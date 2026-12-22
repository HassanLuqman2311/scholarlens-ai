"""Measure the AI writing check on labelled samples.

Input: JSONL rows {"id", "label": "human"|"ai"|"ai_edited", "text", "group" (optional)}.
A document counts as flagged when at least half of its words are rated likely AI.
"""

import argparse
import json
import math
import sys
from pathlib import Path

from src.ai_detector.classifier import AIClassifier
from src.ai_detector.engine import analyze_text

LABELS = ("human", "ai", "ai_edited")
FLAG_AT = 50.0


def wilson_interval(hits: int, total: int) -> tuple[float, float]:
    """95% confidence interval for a proportion, as percentages."""
    z = 1.96
    share = hits / total
    centre = share + z * z / (2 * total)
    margin = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return 100 * max(0.0, (centre - margin) / scale), 100 * min(1.0, (centre + margin) / scale)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/ai_detector_samples.jsonl")
    parser.add_argument("--output", help="Write per-sample scores to this JSONL file")
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    unknown = {row["label"] for row in rows} - set(LABELS)
    if unknown:
        print(f"Unknown labels: {sorted(unknown)}", file=sys.stderr)
        return 1
    classifier = AIClassifier()
    groups: dict[tuple[str, str], list[dict]] = {}
    scored, short = [], 0

    for number, row in enumerate(rows, 1):
        analysis = analyze_text(row["text"], classifier.score)
        if analysis.ai_percent is None:
            short += 1
            continue
        words = sum(s.words for s in analysis.sentences)
        result = {
            "id": row["id"], "label": row["label"], "group": row.get("group", row["label"]),
            "ai_percent": analysis.ai_percent, "possible_percent": analysis.possible_percent,
            "uncertain_percent": analysis.uncertain_percent,
            "mean_score": round(sum(s.score * s.words for s in analysis.sentences) / words, 4),
            # Kept so calibrate_ai_detector.py can try other cut-offs without rescoring.
            "sentences": [[s.words, s.score, s.label] for s in analysis.sentences],
        }
        scored.append(result)
        groups.setdefault((result["label"], result["group"]), []).append(result)
        if number % 100 == 0:
            print(f"... {number}/{len(rows)}", file=sys.stderr, flush=True)

    if args.output:
        Path(args.output).write_text("".join(json.dumps(r) + "\n" for r in scored), encoding="utf-8")

    print(f"{'group':<42}{'label':<11}{'n':>5}{'flagged':>9}{'95% range':>13}{'unsure words':>14}")
    for (label, group), items in sorted(groups.items()):
        hits = sum(r["ai_percent"] >= FLAG_AT for r in items)
        low, high = wilson_interval(hits, len(items))
        unsure = sum(r["uncertain_percent"] for r in items) / len(items)
        print(f"{group:<42}{label:<11}{len(items):>5}{100 * hits / len(items):>8.1f}%"
              f"{f'{low:.0f}-{high:.0f}%':>13}{unsure:>13.1f}%")
    if short:
        print(f"{short} samples skipped: fewer words than the minimum")
    print("For human groups, 'flagged' is the false positive rate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
