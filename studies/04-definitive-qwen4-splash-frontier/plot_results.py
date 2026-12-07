#!/usr/bin/env python3
"""Generate publication-grade multi-panel figures for the Definitive Local Stack & Qwen4 M4 Max study.

Authors: Chengyi Xu and Nexora — Nexora Research
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "figures"


def _load(name: str) -> dict | None:
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def make_figures(artifact_dir: Path | None = None) -> list[Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 180,
    })

    created: list[Path] = []

    # ------------------------------------------------------------------
    # Figure 1: Engine Evolution, Weight Mode, Active RAM & 8K Escalation
    # ------------------------------------------------------------------
    strata = _load("strata-inkling-0.1.73.json")
    ink173 = _load("inkling-173-auto.json")
    ink177 = _load("inkling-177-wauto-auto.json")
    ink_tail = _load("inkling-177-tail-effort.json")
    q36_orig = _load("qwen36-35b-a3b-177-woriginal.json")
    q36_auto = _load("qwen36-35b-a3b-177-wauto.json")
    q4_stock = _load("qwen4-stock-orig-pleauto.json")
    q4_tail_orig = _load("qwen4-tail-orig-pleauto.json")
    q4_tail_auto = _load("qwen4-tail-wauto-pleauto.json")
    q4_rested = _load("qwen4-rested-paired-weights.json")
    q4_loop = _load("qwen4-looped-t2-cd015.json")

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2))

    # Panel A: Sustained Decode Throughput (Median + Worst-Case Error Bar)
    labels_a, med_a, worst_a, colors_a = [], [], [], []
    if strata:
        labels_a.append("Inkling\nStrata 0.1.73")
        med_a.append(strata["kv_auto_summary"]["decode_med_tps"])
        worst_a.append(strata["kv_auto_summary"]["decode_worst_tps"])
        colors_a.append("#9aa0a6")
    if ink173:
        labels_a.append("Inkling\nSplash 1.7.3")
        med_a.append(ink173["summary"]["sql_cached_replay"]["decode_med_tps"])
        worst_a.append(ink173["summary"]["sql_cached_replay"]["decode_worst_tps"])
        colors_a.append("#5f6368")
    if ink177:
        labels_a.append("Inkling\nSplash 1.7.7")
        med_a.append(ink177["summary"]["sql_cached_replay"]["decode_med_tps"])
        worst_a.append(ink177["summary"]["sql_cached_replay"]["decode_worst_tps"])
        colors_a.append("#4285f4")
    if q36_orig:
        labels_a.append("Qwen3.6 35B\nweights=orig")
        med_a.append(q36_orig["summary"]["sql_fresh"]["decode_med_tps"])
        worst_a.append(q36_orig["summary"]["sql_fresh"]["decode_worst_tps"])
        colors_a.append("#fbbc04")
    if q36_auto:
        labels_a.append("Qwen3.6 35B\nweights=auto")
        med_a.append(q36_auto["summary"]["sql_fresh"]["decode_med_tps"])
        worst_a.append(q36_auto["summary"]["sql_fresh"]["decode_worst_tps"])
        colors_a.append("#ea8600")
    if q4_rested:
        labels_a.append("Qwen4 MLX\nweights=auto")
        med_a.append(q4_rested["auto"]["summary"]["sql_fresh"]["decode_med_tps"])
        worst_a.append(q4_rested["auto"]["summary"]["sql_fresh"]["decode_worst_tps"])
        colors_a.append("#34a853")
        labels_a.append("Qwen4 MLX\nweights=orig")
        med_a.append(q4_rested["original"]["summary"]["sql_fresh"]["decode_med_tps"])
        worst_a.append(q4_rested["original"]["summary"]["sql_fresh"]["decode_worst_tps"])
        colors_a.append("#137333")
    elif q4_tail_orig:
        labels_a.append("Qwen4 MLX\nweights=orig")
        med_a.append(q4_tail_orig["summary"]["sql_fresh"]["decode_med_tps"])
        worst_a.append(q4_tail_orig["summary"]["sql_fresh"]["decode_worst_tps"])
        colors_a.append("#137333")
    if q4_loop:
        labels_a.append("Looped-Qwen4\nT=2 + LoopCD")
        med_a.append(q4_loop["summary"]["exec_python_low"]["decode_med_tps"])
        worst_a.append(q4_loop["summary"]["exec_python_low"]["decode_worst_tps"])
        colors_a.append("#d93025")

    x_a = np.arange(len(labels_a))
    err_low = [max(m - w, 0.0) for m, w in zip(med_a, worst_a)]
    bars = axes[0].bar(x_a, med_a, color=colors_a, width=0.62, edgecolor="none")
    axes[0].errorbar(x_a, med_a, yerr=[err_low, [0.0] * len(med_a)], fmt="none", ecolor="#202124", capsize=4, lw=1.3)
    axes[0].set_xticks(x_a)
    axes[0].set_xticklabels(labels_a, fontsize=8.2, rotation=22, ha="right")
    axes[0].set_ylabel("Decode Throughput (tok/s, whisker = worst trial)")
    axes[0].set_title("A. Decode Speed on 64 GB M4 Max")
    for b, m in zip(bars, med_a):
        axes[0].text(b.get_x() + b.get_width() / 2, m + 3, f"{m:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_ylim(0, max(med_a + [160]) * 1.18)

    # Panel B: 8K Effort-Escalation Latency (Head vs Tail Template)
    labels_b, vals_b, worst_b, colors_b = [], [], [], []
    if ink177:
        labels_b.append("Inkling\nHead Effort\n(cached=0)")
        vals_b.append(ink177["summary"]["long8k_escalate_effort"]["wall_med_s"])
        worst_b.append(ink177["summary"]["long8k_escalate_effort"]["wall_worst_s"])
        colors_b.append("#d93025")
    if ink_tail:
        labels_b.append("Inkling\nTail Effort\n(100% hit)")
        vals_b.append(ink_tail["summary"]["long8k_escalate_effort"]["wall_med_s"])
        worst_b.append(ink_tail["summary"]["long8k_escalate_effort"]["wall_worst_s"])
        colors_b.append("#4285f4")
    if q4_stock:
        labels_b.append("Qwen4 Stock\nHead Effort\n(cached=0)")
        vals_b.append(q4_stock["summary"]["long8k_escalate_effort"]["wall_med_s"])
        worst_b.append(q4_stock["summary"]["long8k_escalate_effort"]["wall_worst_s"])
        colors_b.append("#ea8600")
    if q4_tail_orig:
        labels_b.append("Qwen4 Frontier\nTail Effort\n(99.8% hit)")
        vals_b.append(q4_tail_orig["summary"]["long8k_escalate_effort"]["wall_med_s"])
        worst_b.append(q4_tail_orig["summary"]["long8k_escalate_effort"]["wall_worst_s"])
        colors_b.append("#137333")

    x_b = np.arange(len(labels_b))
    err_hi = [max(w - m, 0.0) for m, w in zip(vals_b, worst_b)]
    bars_b = axes[1].bar(x_b, vals_b, color=colors_b, width=0.56)
    axes[1].errorbar(x_b, vals_b, yerr=[[0.0] * len(vals_b), err_hi], fmt="none", ecolor="#202124", capsize=4, lw=1.3)
    axes[1].set_xticks(x_b)
    axes[1].set_xticklabels(labels_b, fontsize=8.5)
    axes[1].set_ylabel("Wall Time (seconds, lower is better)")
    axes[1].set_title("B. 8K Effort Escalation (none → low)")
    for b, m in zip(bars_b, vals_b):
        axes[1].text(b.get_x() + b.get_width() / 2, m + 1.0, f"{m:.2f}s", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    axes[1].set_ylim(0, max(worst_b + [45]) * 1.16)

    # Panel C: Active Unified Memory Footprint (GiB)
    labels_c, mem_c, colors_c = [], [], []
    if strata:
        labels_c.append("Strata 0.1.73\nInkling")
        mem_c.append(strata["kv_auto_summary"]["total_alloc_gib"])
        colors_c.append("#9aa0a6")
    if ink173:
        labels_c.append("Splash 1.7.3\nInkling")
        mem_c.append(ink173["memory"]["phys_footprint_mb"] / 1024.0)
        colors_c.append("#5f6368")
    if ink177:
        labels_c.append("Splash 1.7.7\nInkling")
        mem_c.append(ink177["memory"]["phys_footprint_mb"] / 1024.0)
        colors_c.append("#4285f4")
    if q36_auto:
        labels_c.append("Splash 1.7.7\nQwen3.6 35B")
        mem_c.append(q36_auto["memory"]["phys_footprint_mb"] / 1024.0)
        colors_c.append("#ea8600")
    if q4_tail_auto and q4_tail_auto["memory"].get("phys_footprint_mb"):
        labels_c.append("Splash Frontier\nQwen4 MLX")
        mem_c.append(q4_tail_auto["memory"]["phys_footprint_mb"] / 1024.0)
        colors_c.append("#137333")

    x_c = np.arange(len(labels_c))
    bars_c = axes[2].bar(x_c, mem_c, color=colors_c, width=0.56)
    axes[2].axhline(64.0, color="#d93025", ls="--", lw=1.1, label="64 GiB Host RAM")
    axes[2].set_xticks(x_c)
    axes[2].set_xticklabels(labels_c, fontsize=8.5)
    axes[2].set_ylabel("Active Metal Footprint (GiB)")
    axes[2].set_title("C. Unified Memory Footprint")
    for b, m in zip(bars_c, mem_c):
        axes[2].text(b.get_x() + b.get_width() / 2, m + 1.0, f"{m:.1f} GiB", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[2].set_ylim(0, 68)
    axes[2].legend(loc="upper right", frameon=False, fontsize=8.5)

    fig.tight_layout()
    f1 = FIG_DIR / "m4max-stack-comparison.png"
    fig.savefig(f1, bbox_inches="tight")
    plt.close(fig)
    created.append(f1)

    # ------------------------------------------------------------------
    # Figure 2: Test-Time Compute, PR #1000 Thinking Budget & Repair
    # ------------------------------------------------------------------
    ink_ttc = _load("frontier-pr1000-escalation.json")
    q4_ttc = _load("qwen4-frontier-ttc-acceptance.json")

    fig2, axes2 = plt.subplots(1, 2, figsize=(13.5, 4.8))

    if ink_ttc:
        pols = ink_ttc["policies"]
        ink_pts = [
            ("Inkling Direct\n(1536)", pols["P1_direct_1536"]["total_wall_s"], pols["P1_direct_1536"]["passed"] * 10, pols["P1_direct_1536"]["truncated"], (6, 8)),
            ("Inkling High\nNo Budget", pols["P3_high_1536_nobudget"]["total_wall_s"], pols["P3_high_1536_nobudget"]["passed"] * 10, pols["P3_high_1536_nobudget"]["truncated"], (-95, 6)),
            ("Inkling High\nPR#1000 b=950", pols["P4_high_1536_budget950_pr1000"]["total_wall_s"], pols["P4_high_1536_budget950_pr1000"]["passed"] * 10, pols["P4_high_1536_budget950_pr1000"]["truncated"], (8, -18)),
            ("Inkling Low\n(2048)", pols["P2_low_2048"]["total_wall_s"], pols["P2_low_2048"]["passed"] * 10, pols["P2_low_2048"]["truncated"], (-10, 10)),
            ("Inkling High 4096\nPR#1000 b=2800", pols["P5_high_4096_budget2800_pr1000"]["total_wall_s"], pols["P5_high_4096_budget2800_pr1000"]["passed"] * 10, pols["P5_high_4096_budget2800_pr1000"]["truncated"], (-115, 8)),
        ]
        xs = [p[1] for p in ink_pts]
        ys = [p[2] for p in ink_pts]
        axes2[0].plot(xs, ys, "o--", color="#4285f4", lw=1.6, ms=7, label="Inkling-2-Mini Uncensored")
        for lbl, x, y, tr, off in ink_pts:
            axes2[0].annotate(f"{lbl} ({tr}/10 trunc)", (x, y), textcoords="offset points", xytext=off, fontsize=7.6, color="#1a73e8")

    if q4_ttc:
        qp = q4_ttc["policies"]
        q_pts = [
            ("Qwen4 Direct", qp["Q_P1_direct_1536"]["total_wall_s"], qp["Q_P1_direct_1536"]["passed"] * 10, (-18, 10)),
            ("Qwen4 High NoBudg", qp["Q_P3_high_1536_nobudget"]["total_wall_s"], qp["Q_P3_high_1536_nobudget"]["passed"] * 10, (-108, -4)),
            ("Qwen4 b=950", qp["Q_P4_high_1536_budget950_pr1000"]["total_wall_s"], qp["Q_P4_high_1536_budget950_pr1000"]["passed"] * 10, (-82, -14)),
            ("Qwen4 Low (2048)", qp["Q_P2_low_2048"]["total_wall_s"], qp["Q_P2_low_2048"]["passed"] * 10, (8, -4)),
            ("Qwen4 High 4096\nPR#1000 b=2800", qp["Q_P5_high_4096_budget2800_pr1000"]["total_wall_s"], qp["Q_P5_high_4096_budget2800_pr1000"]["passed"] * 10, (8, -18)),
        ]
        axes2[0].plot([p[1] for p in q_pts], [p[2] for p in q_pts], "s-", color="#137333", lw=2.0, ms=7.5, label="Qwen4-35B-A3B Uncensored MLX")
        for lbl, x, y, off in q_pts:
            axes2[0].annotate(f"{lbl} ({y}%)", (x, y), textcoords="offset points", xytext=off, fontsize=7.9, color="#137333", fontweight="bold")
        cr = q4_ttc["conditional_repairs"]
        axes2[0].scatter([cr["combined_wall_s"]], [cr["combined_pass_count"] * 10], marker="*", s=190, color="#ea8600", zorder=5, label="Qwen4 Direct + Conditional Verifier Repair")
        axes2[0].annotate(f"Qwen4 + Verifier Repair ({cr['combined_pass_count']*10}%)", (cr["combined_wall_s"], cr["combined_pass_count"] * 10), textcoords="offset points", xytext=(-75, 11), fontsize=8.1, color="#c26401", fontweight="bold")

    axes2[0].set_xlabel("Total Suite Wall Time Across 10 Executable Tasks (seconds)")
    axes2[0].set_ylabel("Executable Pass Rate (%)")
    axes2[0].set_ylim(12, 105)
    axes2[0].set_title("A. Test-Time Compute & PR #1000 Thinking Budget Pareto")
    axes2[0].legend(loc="lower right", frameon=False, fontsize=8.5)

    # Panel B: Two-Regime Abliterated DFlash 2 Acceptance Speed (0 Refusals)
    acc_src = q4_ttc["two_regime_acceptance"] if q4_ttc else (ink_ttc["two_regime_acceptance"] if ink_ttc else [])
    if acc_src:
        cats = [r["category"].replace("_", "\n") for r in acc_src]
        med_tps = [r["steady_256tok_med_tps"] for r in acc_src]
        worst_tps = [r["steady_256tok_worst_tps"] for r in acc_src]
        xc = np.arange(len(cats))
        col_acc = ["#137333" if "benign" in r["category"] else "#ea8600" for r in acc_src]
        b_acc = axes2[1].bar(xc, med_tps, color=col_acc, width=0.58)
        axes2[1].errorbar(xc, med_tps, yerr=[[m - w for m, w in zip(med_tps, worst_tps)], [0.0] * len(cats)], fmt="none", ecolor="#202124", capsize=4, lw=1.3)
        axes2[1].set_xticks(xc)
        axes2[1].set_xticklabels(cats, fontsize=8.5)
        axes2[1].set_ylabel("256-Token Decode Throughput (tok/s, 0/15 Refusals)")
        title_model = "Qwen4 MLX" if q4_ttc else "Inkling-2-Mini"
        axes2[1].set_title(f"B. Abliterated DFlash 2 Acceptance ({title_model}, 0 Refusals)")
        for b, m in zip(b_acc, med_tps):
            axes2[1].text(b.get_x() + b.get_width() / 2, m + 2.0, f"{m:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        axes2[1].set_ylim(0, max(med_tps) * 1.22)

    fig2.tight_layout()
    f2 = FIG_DIR / "ttc-budget-escalation.png"
    fig2.savefig(f2, bbox_inches="tight")
    plt.close(fig2)
    created.append(f2)

    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        for fp in created:
            shutil.copy2(fp, artifact_dir / fp.name)
    return created


if __name__ == "__main__":
    out = make_figures()
    print("Generated figures:", [str(p) for p in out])
