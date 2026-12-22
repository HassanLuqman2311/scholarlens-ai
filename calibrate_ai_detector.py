"""Choose the "likely AI" cut-off on half the samples and report it on the other half.

Reads the file written by: evaluate_ai_detector.py --output data/external/results.jsonl
The rule: take the lowest cut-off at which every human group, in the choosing half,
is wrongly flagged no more often than the target. If none does, take the lowest
cut-off with the smallest worst-group rate and say that the target was missed.
"""

import argparse
import hashlib
import json
from pathlib import Path

CANDIDATES = (0.90, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9995)  # first one is the old value
TARGET_PERCENT = 5.0
FLAG_AT = 50.0


def is_choosing_half(sample_id: str) -> bool:
    # Beemo columns share a row number; keep related texts on the same side.
    key = sample_id.rsplit("-", 1)[-1] if sample_id.startswith("beemo-") else sample_id
    return hashlib.sha256(key.encode()).digest()[0] % 2 == 0


def flagged(row: dict, cutoff: float) -> bool:
    # A stored "ai" label already means the passage was long enough to be rated.
    total = sum(words for words, _, _ in row["sentences"])
    ai = sum(words for words, score, label in row["sentences"] if label in ("ai", "possible") and score >= cutoff)
    return 100 * ai / total >= FLAG_AT


def rate(rows: list[dict], cutoff: float) -> float:
    return 100 * sum(flagged(r, cutoff) for r in rows) / len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/external/results.jsonl")
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line]

    halves = {True: [], False: []}
    for row in rows:
        halves[is_choosing_half(row["id"])].append(row)
    groups = sorted({(r["label"], r["group"]) for r in rows})

    print("Choosing half: worst human group flagged, and all unedited AI caught")
    chosen, results = None, {}
    for cutoff in CANDIDATES:
        worst = max(rate([r for r in halves[True] if r["group"] == group], cutoff)
                    for label, group in groups if label == "human")
        caught = rate([r for r in halves[True] if r["label"] == "ai"], cutoff)
        results[cutoff] = worst
        print(f"  cut-off {cutoff}: {worst:5.1f}%  {caught:5.1f}%")
        if chosen is None and worst <= TARGET_PERCENT:
            chosen = cutoff
    if chosen is None:
        # min() returns the first, so the lowest cut-off with the best rate.
        chosen = min(results, key=results.get)
        print(f"No candidate keeps every human group at or below {TARGET_PERCENT}%; "
              f"using the closest ({results[chosen]:.1f}%).")

    print(f"\nChosen cut-off: {chosen}\nOther half (not used to choose it):")
    print(f"{'group':<42}{'n':>5}{'at 0.90':>10}{'at ' + str(chosen):>11}")
    samples = [(group, [r for r in halves[False] if r["group"] == group]) for _, group in groups]
    samples.append(("All unedited AI", [r for r in halves[False] if r["label"] == "ai"]))
    for name, sample in samples:
        print(f"{name:<42}{len(sample):>5}{rate(sample, CANDIDATES[0]):>9.1f}%{rate(sample, chosen):>10.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
