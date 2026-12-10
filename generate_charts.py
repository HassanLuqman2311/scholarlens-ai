"""
ScholarLens AI - Thesis Figure Generator

Plots the MEASURED results written by benchmark.py (reports/benchmark_results.json):
  Figure 1: Retrieval ablation - Dense vs. BM25 vs. Hybrid RRF
  Figure 2: Answer quality - no-guardrail dense baseline vs. ScholarLens
            (needs `python benchmark.py --generate local|cloud`)
  Figure 3: Latency vs. faithfulness across generator models
            (one point per model you benchmarked with --generate)
  Figure 5: Guardrail separation - best evidence similarity of in-scope vs.
            off-topic queries against the threshold
Figure 4 (training convergence) is produced by train_model.py from its own logged history.

A figure whose data has not been measured yet is not drawn, and any stale copy is removed,
so the reports folder never shows numbers that were not produced by this codebase.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_PATH = "./reports/benchmark_results.json"
OUTPUT_DIR = "./reports/figures"

# Reference palette (dataviz skill): first three categorical slots, validated all-pairs.
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # blue, orange, aqua

plt.rcParams.update({
    "font.size": 10,
    "font.family": "sans-serif",
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_2,
    "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "text.color": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.dpi": 300,
})


def _style_axis(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _titles(ax, title, caption, fontsize=12):
    """Bold title with a grey caption line underneath, both left-aligned above the plot."""
    ax.set_title(title, loc="left", fontweight="bold", fontsize=fontsize, pad=22)
    ax.text(0, 1.02, caption, transform=ax.transAxes, fontsize=9, color=TEXT_2, va="bottom")


def _save(fig, name):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, name)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"[+] Generated: {path}")


def _remove_stale(name, reason):
    path = os.path.join(OUTPUT_DIR, name)
    if os.path.exists(path):
        os.remove(path)
        print(f"[-] Removed stale {path} ({reason})")
    else:
        print(f"[ ] Skipped {name} ({reason})")


def _corpus_caption(results):
    docs = results["corpus"]
    names = ", ".join(docs) if len(docs) <= 2 else f"{len(docs)} documents"
    return f"{results['queries']['in_scope']} labelled queries · {names} · {results['n_chunks']} chunks"


def figure_ablation(results):
    """Figure 1: grouped bars, one group per metric, one bar per retrieval mode."""
    k = results.get("retrieval_k", 4)
    metrics = [("precision@1", "Precision@1"), ("hit@3", "Hit@3"), ("precision@3", "Precision@3"),
               ("mrr", "MRR"), ("context_recall", f"Context Recall@{k}")]
    modes = [
        ("dense", f"Dense only ({results['embedding_model']})"),
        ("sparse", "BM25 only"),
        ("hybrid", "Hybrid RRF (ScholarLens)"),
    ]
    retrieval = results["retrieval"]

    x = np.arange(len(metrics))
    width = 0.26
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for i, (mode, label) in enumerate(modes):
        values = [retrieval[mode][key] for key, _ in metrics]
        latency = retrieval[mode]["latency_ms"]
        bars = ax.bar(x + (i - 1) * width, values, width * 0.92, color=SERIES[i],
                      label=f"{label} · {latency:.1f} ms/query" if latency < 10 else f"{label} · {latency:.0f} ms/query", edgecolor=SURFACE, linewidth=1.5)
        if mode == "hybrid":  # selective labels: the proposed system only
            ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9, color=TEXT)

    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics])
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    _style_axis(ax)
    _titles(ax, "Figure 1: Retrieval ablation", _corpus_caption(results))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8.5)
    _save(fig, "fig1_ablation_study.png")


def _short_device(run):
    """'NVIDIA GPU (NVIDIA GeForce RTX 5050 Laptop GPU)' -> 'RTX 5050 Laptop GPU'."""
    device = run.get("device") or ""
    if "(" in device and device.endswith(")"):
        device = device[device.index("(") + 1:-1]
    for prefix in ("NVIDIA GeForce ", "NVIDIA "):
        if device.startswith(prefix):
            device = device[len(prefix):]
    return device


def _short_model(run):
    return run["label"].split("/")[-1]  # drop the Hugging Face org prefix


def _device_suffix(run):
    """' on <device>' for runs that recorded where the generator ran (older runs did not)."""
    device = _short_device(run)
    return f" on {device}" if device else ""


def _latest_generation_run(results):
    runs = list(results.get("generation_runs", {}).values())
    return max(runs, key=lambda r: r["generated_at"]) if runs else None


def figure_answer_quality(results):
    """Figure 2: baseline vs. ScholarLens on the evaluator's answer metrics."""
    run = _latest_generation_run(results)
    if run is None:
        _remove_stale("fig2_ragas_evaluation.png",
                      "no answer-generation run - use `python benchmark.py --generate local`")
        return

    metrics = [("faithfulness", "Faithfulness"), ("answer_relevance", "Answer relevance"),
               ("context_precision", "Context precision")]
    configs = [
        ("baseline", "Baseline: dense top-k, no guardrail", SERIES[1]),
        ("scholarlens", "ScholarLens: hybrid RRF + guardrail", SERIES[0]),
    ]
    x = np.arange(len(metrics))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, (key, label, color) in enumerate(configs):
        r = run[key]
        values = [r[m] if r[m] is not None else 0 for m, _ in metrics]
        bars = ax.bar(x + (i - 0.5) * width, values, width * 0.92, color=color, edgecolor=SURFACE,
                      linewidth=1.5, label=f"{label} ({r['answered']} answered)")
        ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9, color=TEXT)

    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics])
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    _style_axis(ax)
    _titles(ax, "Figure 2: Answer quality (embedding-similarity approximations of RAGAS metrics)",
            f"Generator: {_short_model(run)}{_device_suffix(run)} · {_corpus_caption(results)}", fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8.5)
    _save(fig, "fig2_ragas_evaluation.png")


def figure_latency_tradeoff(results):
    """Figure 3: one point per benchmarked generator (ScholarLens configuration)."""
    runs = [r for r in results.get("generation_runs", {}).values()
            if r["scholarlens"]["faithfulness"] is not None]
    if not runs:
        _remove_stale("fig3_latency_pareto.png",
                      "no answer-generation run - benchmark one or more models with --generate")
        return

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for r in runs:
        lat, faith = r["scholarlens"]["latency_s"], r["scholarlens"]["faithfulness"]
        ax.scatter(lat, faith, s=70, color=SERIES[0], edgecolors=SURFACE, linewidths=2, zorder=3)
        device = _short_device(r)
        ax.annotate(_short_model(r) + (f"\n{device}" if device else ""), (lat, faith),
                    textcoords="offset points", xytext=(8, -4), fontsize=9, color=TEXT, va="center")

    ax.set_xlabel("Mean end-to-end latency per query (s)")
    ax.set_ylabel("Faithfulness (%)")
    ax.set_ylim(0, 105)
    # Leave room right of the slowest point for its label.
    ax.set_xlim(0, max(r["scholarlens"]["latency_s"] for r in runs) * 1.8 + 0.5)
    _style_axis(ax, grid_axis="both")
    note = "" if len(runs) > 1 else " · only one model benchmarked so far"
    _titles(ax, "Figure 3: Latency vs. faithfulness by generator", f"{_corpus_caption(results)}{note}")
    _save(fig, "fig3_latency_pareto.png")


def figure_guardrail(results):
    """Figure 5: strip plot of the gate's evidence score per query, with the threshold."""
    g = results["guardrail"]
    rows = [r for r in g["per_query"] if r["best_score"] is not None]
    if not rows:
        _remove_stale("fig5_guardrail_separation.png", "no guardrail scores recorded")
        return

    groups = [
        (True, f"In-scope ({g['in_scope_accepted']}/{g['in_scope_total']} answered)", SERIES[0]),
        (False, f"Off-topic ({g['out_of_scope_rejected']}/{g['out_of_scope_total']} rejected)", SERIES[1]),
    ]
    rng = np.random.default_rng(0)  # fixed jitter so the figure is reproducible
    fig, ax = plt.subplots(figsize=(8, 3.6))
    lexical_rescued = []
    for y, (in_scope, label, color) in enumerate(groups):
        group = [r for r in rows if r["in_scope"] == in_scope]
        jitter = rng.uniform(-0.12, 0.12, len(group))
        for r, dy in zip(group, jitter):
            rescued = r.get("reason") == "exact-term match"
            # Hollow marker = answered via the exact-term rule rather than cosine similarity.
            ax.scatter(r["best_score"], y + dy, s=60, zorder=3,
                       color=SURFACE if rescued else color,
                       edgecolors=color if rescued else SURFACE, linewidths=2)
            if rescued:
                lexical_rescued.append((r, y + dy))
    for r, y in lexical_rescued:
        ax.annotate(f"{r['query']}  (exact-term rule)", (r["best_score"], y),
                    textcoords="offset points", xytext=(10, 10), fontsize=8.5, color=TEXT_2,
                    bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec="none"), zorder=4)
    ax.set_yticks([0, 1])
    ax.set_yticklabels([g_[1] for g_ in groups])
    ax.set_ylim(-0.6, 1.6)
    ax.invert_yaxis()

    ax.axvline(g["threshold"], color=TEXT_2, linewidth=1.5, linestyle="--", zorder=2)
    ax.text(g["threshold"], -0.55, f"  threshold {g['threshold']:.2f}", color=TEXT_2,
            fontsize=9, va="top")
    ax.set_xlabel(f"Best query-evidence similarity ({g['signal']})")
    ax.set_xlim(min(0, min(r["best_score"] for r in rows)) - 0.02,
                max(1.0, max(r["best_score"] for r in rows)) + 0.02)
    _style_axis(ax, grid_axis="x")
    _titles(ax, "Figure 5: Self-reflective guardrail separation", _corpus_caption(results))
    _save(fig, "fig5_guardrail_separation.png")


def main():
    print("=" * 65)
    print("Generating thesis figures from measured benchmark results")
    print("=" * 65)
    if not os.path.exists(RESULTS_PATH):
        print(f"[!] {RESULTS_PATH} not found. Run `python benchmark.py` first.")
        for name in ("fig1_ablation_study.png", "fig2_ragas_evaluation.png",
                     "fig3_latency_pareto.png", "fig5_guardrail_separation.png"):
            _remove_stale(name, "no benchmark results")
        sys.exit(1)

    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        results = json.load(f)
    print(f"[*] Using results from {results['generated_at']}")

    figure_ablation(results)
    figure_answer_quality(results)
    figure_latency_tradeoff(results)
    figure_guardrail(results)
    print("=" * 65)


if __name__ == "__main__":
    main()
