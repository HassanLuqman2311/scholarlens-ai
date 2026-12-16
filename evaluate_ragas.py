"""Run real RAGAS metrics against a manually reviewed JSONL evaluation set.

Each line must contain question, answer, and retrieved_contexts (a list of strings).
Add reference to enable context_recall. Set GOOGLE_API_KEY; evaluation sends these
fields to the configured Gemini evaluator and may incur provider charges.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from statistics import mean
from typing import Any

from google import genai
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecision, ContextRecall, ContextUtilization, Faithfulness


def read_dataset(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            for field in ("question", "answer", "retrieved_contexts"):
                if field not in row:
                    raise ValueError(f"{path}:{line_no}: missing required field {field!r}")
            if not isinstance(row["question"], str) or not row["question"].strip():
                raise ValueError(f"{path}:{line_no}: question must be a non-empty string")
            if not isinstance(row["answer"], str) or not row["answer"].strip():
                raise ValueError(f"{path}:{line_no}: answer must be a non-empty string")
            contexts = row["retrieved_contexts"]
            if not isinstance(contexts, list) or not all(isinstance(c, str) for c in contexts):
                raise ValueError(f"{path}:{line_no}: retrieved_contexts must be a list of strings")
            if not contexts:
                raise ValueError(f"{path}:{line_no}: retrieved_contexts cannot be empty")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no evaluation rows found")
    return rows


async def run_evaluation(rows: list[dict[str, Any]], model_name: str) -> list[dict[str, Any]]:
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Set GOOGLE_API_KEY (or GEMINI_API_KEY) for RAGAS's Gemini judge.")
    client = genai.Client(api_key=api_key)
    judge = llm_factory(model_name, provider="google", client=client)
    faithfulness = Faithfulness(llm=judge)
    precision = ContextPrecision(llm=judge)
    utilization = ContextUtilization(llm=judge)
    recall = ContextRecall(llm=judge)

    results = []
    for index, row in enumerate(rows, start=1):
        inputs = {
            "user_input": row["question"],
            "response": row["answer"],
            "retrieved_contexts": row["retrieved_contexts"],
        }
        faith = await faithfulness.ascore(**inputs)
        scores = {"faithfulness": float(faith.value)}
        reference = row.get("reference")
        if isinstance(reference, str) and reference.strip():
            precision_score = await precision.ascore(
                user_input=row["question"],
                reference=reference,
                retrieved_contexts=row["retrieved_contexts"],
            )
            recall_score = await recall.ascore(
                user_input=row["question"],
                reference=reference,
                retrieved_contexts=row["retrieved_contexts"],
            )
            scores["context_precision"] = float(precision_score.value)
            scores["context_recall"] = float(recall_score.value)
        else:
            utilization_score = await utilization.ascore(**inputs)
            scores["context_utilization"] = float(utilization_score.value)
        results.append({"case": index, **scores})
        print(f"Evaluated {index}/{len(rows)}: {scores}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Reviewed JSONL dataset")
    parser.add_argument("--output", type=Path, default=Path("reports/ragas_results.json"))
    parser.add_argument("--model", default=os.getenv("RAGAS_MODEL", os.getenv("SCHOLARLENS_GEMINI_MODEL", "gemini-3.8-flash")))
    args = parser.parse_args()

    rows = read_dataset(args.input)
    results = asyncio.run(run_evaluation(rows, args.model))
    metric_names = sorted({name for result in results for name in result if name != "case"})
    summary = {
        "evaluator": "RAGAS",
        "judge_model": args.model,
        "cases": len(results),
        "metrics": {
            name: round(mean(row[name] for row in results if name in row), 4)
            for name in metric_names
        },
        "results": results,
        "limitations": [
            "LLM-as-judge scores are estimates and should be reviewed against human judgments.",
            "Dataset quality and source coverage determine what these scores mean.",
            "The API evaluator receives the supplied questions, answers, references, and contexts.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"RAGAS summary written to {args.output}")
    print(json.dumps(summary["metrics"], indent=2))


if __name__ == "__main__":
    main()
