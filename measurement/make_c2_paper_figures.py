"""C2 / RQ2 paper figures and tables, drawn only from the canonical paper-analysis outputs.

    python measurement/c2_paper_analysis.py per-question
    python measurement/c2_paper_analysis.py paper-numbers
    python measurement/c2_paper_analysis.py variant-deltas
    python measurement/c2_paper_analysis.py compact-mediation
    python measurement/make_c2_paper_figures.py [--analysis results/analysis/c2_paper]
        [--out-figures results/figures/c2_paper] [--out-tables results/tables/c2_paper]
        [--only fig1 fig2 fig3 fig4 figA1 table1 table2]

Inputs (all under --analysis, all written by measurement/c2_paper_analysis.py):
    run_summary.json            per-operation GPU energy (Figure 2)
    baseline_systems.csv        Table 1, Figure 1
    cross_system_comparisons.csv  Table 1 Pareto column, Figure 1 frontier
    trajectory_growth.csv       Figure 3 (descriptive: medians/IQR only, no fitted lines)
    variant_deltas.csv          Table 2, Figure 4
    compact_mediation_strata.csv  appendix Figure A1

Nothing is computed here beyond formatting and grouping operation labels for
display: every number is read from those files. No per-question cache and no
output of the older, superseded figure scripts is read.

Outputs:
    fig1_f1_vs_gpu_energy           F1 vs GPU Wh/question, Pareto frontier
    fig2_operation_gpu_energy       attributed GPU-energy shares by operation
    fig3_trajectory_growth          trajectory GPU energy vs architecture-specific search progress
    fig4_intervention_response      local vs behaviour vs trajectory response of the two probes
    figA1_compact_behavioural_chain share of the Rank-Compact energy increase by root-selection stratum
  each as .pdf (vector) and .png; and
    table1_baselines.{csv,tex}, table2_interventions.{csv,tex}

All energy is NVML GPU counter energy (CPU/DRAM not measured).
"""

import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

SYSTEMS = ("PoG", "ToG", "CoR")
DATASETS = ("webqsp", "cwq")
DS_NAME = {"webqsp": "WebQSP", "cwq": "CWQ"}
# Fixed categorical order (validated: first three slots pass all-pairs CVD/normal-vision checks).
SYS_COLOR = {"PoG": "#2a78d6", "ToG": "#eb6834", "CoR": "#1baf7a"}
DS_MARKER = {"webqsp": "o", "cwq": "s"}
DS_LINE = {"webqsp": "-", "cwq": "--"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

# Full-width ACL figure* is ~6.3 in; a single column ~3.0 in.
FULL_W = 6.3

# Display groups for Figure 2, in stacking order (slots of the validated categorical order, plus a
# neutral grey for the remainder; stack-adjacent pairs pass the CVD and normal-vision checks).
# PoG's stages stay separate; "Reverse retrieval" joins the two calls of PoG's one reverse-retrieval
# mechanism. "Other" holds only the small residual operations: answer filtering, closed-book
# fallback, and GPU energy while waiting for graph calls (kg:*) or embedding pruning (embedding:*).
OTHER_GREY = "#b9b8b2"
OP_GROUPS = [
    ("Relation ranking", "#2a78d6", {"llm:relation_rank"}),
    ("Reasoning", "#1baf7a", {"llm:reason"}),
    ("Entity pruning", "#eb6834", {"llm:entity_prune"}),
    ("Subquestion decomposition", "#6250d6", {"llm:subquestion_decompose"}),
    ("Memory update", "#eda100", {"llm:memory_update"}),
    ("Reverse retrieval", "#e87ba4", {"llm:reverse_retrieval_decision", "llm:reverse_entity_select"}),
    ("Other", OTHER_GREY, {"llm:answer_filter", "llm:direct_answer"}),  # + kg:* and embedding:*
]
DARK_TEXT_FILLS = {"#e87ba4", "#eda100", OTHER_GREY}  # light fills: label them in dark ink (green Reasoning: white)

PROBES = [("PoG-Rank-Score-Stop", "Score-Stop", "PoG"), ("CoR-Rank-Compact", "Rank-Compact", "CoR")]
OUTPUTS = ("fig1", "fig2", "fig3", "fig4", "figA1", "table1", "table2")


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": INK2,
        "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "figure.dpi": 150})


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def f(r, k):
    return float(r[k]) if r[k] not in ("", None) else None


def save(fig, out, stem):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{stem}.{ext}"), dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"  -> {os.path.relpath(os.path.join(out, stem), ROOT)}.{{pdf,png}}")


# ---------------------------------------------------------------- Figure 1

FIG1_YMAX = {"webqsp": 0.85, "cwq": 1.5}


def fig1(base, pairs, out):
    """F1 on x, GPU energy on y: lower-right is better. Dominance is stated in the caption, not encoded."""
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.45))
    for ax, ds in zip(axes, DATASETS):
        rows = {r["system"]: r for r in base if r["dataset"] == ds}
        lo = min(f(r, "f1_ci_low") for r in rows.values())
        hi = max(f(r, "f1_ci_high") for r in rows.values())
        pad = (hi - lo) * 0.12
        x0, x1, ymax = lo - pad, hi + pad * 3.2, FIG1_YMAX[ds]
        # Frontier as the staircase bounding the dominated region (lower F1 and higher energy than a
        # frontier point), traced from low-F1/low-energy to high-F1/high-energy frontier points.
        front = sorted((r for r in rows.values() if r["pareto_frontier"] == "True"), key=lambda r: f(r, "f1"))
        xs, ys = [x0], [f(front[0], "gpu_wh_per_q")]
        for i, r in enumerate(front):
            xs.append(f(r, "f1"))
            ys.append(f(r, "gpu_wh_per_q"))
            nxt = front[i + 1] if i + 1 < len(front) else None
            xs.append(f(r, "f1"))
            ys.append(f(nxt, "gpu_wh_per_q") if nxt else ymax)
        for s in SYSTEMS:
            r = rows[s]
            x, y = f(r, "f1"), f(r, "gpu_wh_per_q")
            on = r["pareto_frontier"] == "True"
            ax.errorbar(x, y, xerr=[[x - f(r, "f1_ci_low")], [f(r, "f1_ci_high") - x]],
                        yerr=[[y - f(r, "gpu_wh_ci_low")], [f(r, "gpu_wh_ci_high") - y]], fmt="none",
                        ecolor=SYS_COLOR[s], elinewidth=0.9, capsize=1.8, zorder=2)
            ax.plot(x, y, marker="o", ms=1.8, mfc=SYS_COLOR[s], mec=SYS_COLOR[s], mew=1.4, ls="none", zorder=3)
            if on:
                # PoG sits just left of CoR on CWQ: PoG labelled below-left, CoR above-right.
                left = s == "PoG"
                ax.annotate(s, (x, y), xytext=(-5 if left else 5, -11 if left else 5), textcoords="offset points",
                            fontsize=8, fontweight="bold", color=INK, ha="right" if left else "left")
            else:
                # Name above the point so it does not cover the horizontal F1 interval.
                ax.annotate(s, (x, y), xytext=(0, 7), textcoords="offset points", fontsize=8, fontweight="bold",
                            color=INK, ha="center", va="bottom")
        # Frontier drawn last and on top, so error bars and markers do not hide it.
        ax.plot(xs, ys, color=INK2, lw=0.8, ls=":", zorder=4)
        ax.set_title(DS_NAME[ds], loc="left", fontweight="bold")
        ax.set_xlabel("F1")
        ax.set_ylabel("GPU energy per question (Wh)")
        ax.set_xlim(x0, x1)
        ax.set_ylim(0, ymax)
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "fig1_f1_vs_gpu_energy")


# ---------------------------------------------------------------- Figure 2

def group_of(label):
    for name, _c, labels in OP_GROUPS:
        if labels and label in labels:
            return name
    if label.startswith("kg:") or label.startswith("embedding:"):
        return "Other"
    raise KeyError(f"operation label {label} has no display group")


def fig2(summary, out):
    shares = {}
    for o in summary["operations"]:
        key = (o["system"], o["dataset"])
        if o["system"] in SYSTEMS:
            g = shares.setdefault(key, {})
            g[group_of(o["operation_label"])] = g.get(group_of(o["operation_label"]), 0.0) + o["pct_attributed"]
    order = [(s, ds) for s in SYSTEMS for ds in DATASETS]
    fig, ax = plt.subplots(figsize=(FULL_W, 2.3))
    ys = []
    for i, (s, ds) in enumerate(order):
        y = len(order) - 1 - i - (0.35 if i >= 2 else 0) - (0.35 if i >= 4 else 0)
        ys.append(y)
        left = 0.0
        for name, color, _ in OP_GROUPS:
            v = shares[(s, ds)].get(name, 0.0)
            if v <= 0:
                continue
            ax.barh(y, v, left=left, height=0.72, color=color, edgecolor="white", linewidth=0.8)
            if v >= 6:
                ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                        color=INK if color in DARK_TEXT_FILLS else "white")
            left += v
    # Two-level labels: dataset beside each bar, paradigm once, centred on its two rows.
    ax.set_yticks(ys, [DS_NAME[ds] for _, ds in order])
    for k, s in enumerate(SYSTEMS):
        ax.annotate(s, xy=(0, (ys[2 * k] + ys[2 * k + 1]) / 2), xycoords=ax.get_yaxis_transform(),
                    xytext=(-46, 0), textcoords="offset points", ha="right", va="center", fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of attributed GPU energy (%)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    handles = [Patch(facecolor=c, edgecolor="none", label=n) for n, c, _ in OP_GROUPS]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), handletextpad=0.4,
               columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    save(fig, out, "fig2_operation_gpu_energy")


# ---------------------------------------------------------------- Figure 3

XLABEL = {"CoR": "DFS states visited", "PoG": "Iterations\n(planning + depth rounds)",
          "ToG": "Depth rounds\n(whole-frontier expansion)"}
# Direct dataset labels: offset (points) from each curve's rightmost point, chosen to clear lines and whiskers.
CURVE_LABEL_OFFSET = {("CoR", "cwq"): (-8, 6), ("CoR", "webqsp"): (6, -30),
                      ("PoG", "cwq"): (-7, 0), ("PoG", "webqsp"): (-7, 0),
                      ("ToG", "cwq"): (-7, 0), ("ToG", "webqsp"): (-7, 0)}


def fig3(growth, out):
    cols = ("PoG", "ToG", "CoR")
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.5), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1.8]})
    for j, s in enumerate(cols):
        top = axes[j]
        for ds in DATASETS:
            rows = sorted((r for r in growth if r["system"] == s and r["dataset"] == ds),
                          key=lambda r: int(r["iteration_count"]))
            x = [int(r["iteration_count"]) for r in rows]
            med = [f(r, "median_wh") for r in rows]
            lo = [m - f(r, "p25_wh") for m, r in zip(med, rows)]
            hi = [f(r, "p75_wh") - m for m, r in zip(med, rows)]
            off = -0.08 if ds == "webqsp" else 0.08
            xo = [v + off for v in x]
            top.errorbar(xo, med, yerr=[lo, hi], fmt="none", ecolor=SYS_COLOR[s], elinewidth=0.8, capsize=1.5,
                         alpha=0.8)
            top.plot(xo, med, color=SYS_COLOR[s], ls=DS_LINE[ds], lw=1.2)
            for xi, mi in zip(xo, med):
                top.plot(xi, mi, marker=DS_MARKER[ds], ms=2.0, ls="none", mec=SYS_COLOR[s], mew=1.0,
                         mfc=SYS_COLOR[s])
            top.annotate(DS_NAME[ds], (xo[-1], med[-1]), xytext=CURVE_LABEL_OFFSET[(s, ds)],
                         textcoords="offset points", fontsize=7.5, color=INK, ha="right", va="center")
        # Descriptive only: no fitted lines for any system (search units differ across paradigms).
        if s == "CoR":
            ticks = list(range(2, 16))
            top.set_xticks(ticks, [str(t) if t < 15 else "15+" for t in ticks])
            top.tick_params(axis="x", labelsize=6.8)  # 14 ticks: keeps "14" and "15+" apart
        else:
            ticks = sorted({int(r["iteration_count"]) for r in growth if r["system"] == s})
            top.set_xticks(ticks, [str(t) for t in ticks])
            top.set_xlim(min(ticks) - 0.5, max(ticks) + 0.5)
        top.set_title(f"({'abc'[j]}) {s}", loc="left", fontweight="bold")
        top.set_xlabel(XLABEL[s], fontsize=7.5)
    axes[0].set_ylabel("Trajectory GPU energy\n(Wh; median, IQR)")
    fig.tight_layout(w_pad=0.8)
    save(fig, out, "fig3_trajectory_growth")


# ---------------------------------------------------------------- Figure 4

def probe_rows(deltas):
    rows = []
    for variant, name, sys_ in PROBES:
        for ds in DATASETS:
            r = next(x for x in deltas if x["variant"] == variant and x["dataset"] == ds)
            rows.append((f"{name} · {DS_NAME[ds]}", sys_, ds, r))
    return rows


# Per-row y-ranges, shared by both probes so magnitudes compare directly.
FIG4_YLIM = {"local": (-30, 6), "agree": (0, 100), "traj": (-12, 30), "f1": (-8.5, 3.5)}


def fig4_bars(ax, vals, color, fmt, inside=False):
    """Two dataset bars (WebQSP, CWQ) with the value printed at the bar end (or inside the bar)."""
    lo, hi = ax.get_ylim()
    off = (hi - lo) * 0.035
    for i, v in enumerate(vals):
        ax.bar(i, v, width=0.5, color=color, edgecolor="none", zorder=2)
        if inside:
            ax.text(i, v / 2, fmt(v), ha="center", va="center", fontsize=7.5, color="white")
        else:
            ax.text(i, v + (off if v >= 0 else -off), fmt(v), ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=7.5, color=INK)


def fig4_points(ax, rows, key, ci, color, fmt):
    """Measured dataset points with 95% paired bootstrap intervals; value printed above the upper cap."""
    lo_y, hi_y = ax.get_ylim()
    for i, (_, _, ds, r) in enumerate(rows):
        e, lo, hi = f(r, key), f(r, f"{ci}_ci_low"), f(r, f"{ci}_ci_high")
        ax.errorbar(i, e, yerr=[[e - lo], [hi - e]], fmt=DS_MARKER[ds], ms=5.5, color=color, elinewidth=1.1,
                    capsize=2.5, zorder=3)
        ax.text(i, hi + (hi_y - lo_y) * 0.03, fmt(e), ha="center", va="bottom", fontsize=7.5, color=INK,
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"), zorder=4)


def fig4(deltas, out):
    """Two probe columns; rows read local operation -> behaviour -> trajectory outcome.

    Explanations (PoG-only reference, downstream workload, ranking-saving-only change) live in the
    caption and Table 2, not in the plot."""
    fig = plt.figure(figsize=(FULL_W, 4.4))
    gs = fig.add_gridspec(3, 5, width_ratios=[1, 1, 0.25, 1, 1], left=0.12, right=0.99, top=0.9,
                          bottom=0.085, hspace=0.62, wspace=0.5)
    first = {}

    def panel(spec, kind, title, wide=False):
        ax = fig.add_subplot(spec, sharey=first.get(kind))
        first.setdefault(kind, ax)
        ax.set_ylim(*FIG4_YLIM[kind])
        ax.set_title(title, loc="left", fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_xticks([0, 1], [DS_NAME[ds] for ds in DATASETS])
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(*((-1.0, 2.0) if wide else (-0.6, 1.6)))
        if kind != "agree":
            ax.axhline(0, color=INK2, lw=0.7, zorder=1)
        return ax

    pct = lambda v: f"{v:+.1f}%".replace("-", "−")  # noqa: E731
    pts = lambda v: f"{v:+.1f}".replace("-", "−")  # noqa: E731
    all_rows = probe_rows(deltas)
    for k, (variant, name, sys_) in enumerate(PROBES):
        rows = [x for x in all_rows if x[3]["variant"] == variant]
        c, c0 = SYS_COLOR[sys_], 3 * k
        cx = (gs[0, c0].get_position(fig).x0 + gs[0, c0 + 1].get_position(fig).x1) / 2
        fig.text(cx, 0.975, f"{name} ({sys_})", ha="center", va="top", fontsize=9, fontweight="bold")

        ax = panel(gs[0, c0:c0 + 2], "local", "Δ GPU energy per ranking call (%)", wide=True)
        fig4_bars(ax, [f(r, "rank_wh_per_call_pct") for *_, r in rows], c, pct)

        ax = panel(gs[1, c0:c0 + 2], "agree", "Same root selection as baseline (%)", wide=True)
        fig4_bars(ax, [f(r, "root_same_ordered_pct") for *_, r in rows], c, lambda v: f"{v:.0f}%", inside=True)
        if sys_ == "PoG":  # the cross-run reference exists only for PoG's unchanged prompt
            for i, (*_, r) in enumerate(rows):
                ref = f(r, "root_same_ordered_reference_pct")
                ax.plot([i - 0.36, i + 0.36], [ref, ref], color=INK, lw=1.0, ls=(0, (2, 1.2)), zorder=4)

        ax = panel(gs[2, c0], "traj", "Δ trajectory GPU\nenergy/q (%)")
        fig4_points(ax, rows, "wh_per_q_pct", "wh_per_q_pct", c, pts)
        ax = panel(gs[2, c0 + 1], "f1", "Δ F1 (points)")
        fig4_points(ax, rows, "f1_diff_pts", "f1_diff", c, pts)

    # Row labels: a reading order, not a causal chain.
    for i, lab in enumerate(("Local\noperation", "Behaviour", "Trajectory\noutcome")):
        pos = gs[i, 0].get_position(fig)
        fig.text(0.008, (pos.y0 + pos.y1) / 2, lab, rotation=90, ha="left", va="center", fontsize=8,
                 fontweight="bold", color=INK2, linespacing=1.0)
    handles = [Line2D([], [], color=INK, lw=1.0, ls=(0, (2, 1.2)), label="PoG cross-run reference"),
               Line2D([], [], marker="o", ls="none", color=INK2, ms=5, label="mean, 95% paired bootstrap CI")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.01), handletextpad=0.4,
               columnspacing=2.0)
    save(fig, out, "fig4_intervention_response")


# ---------------------------------------------------------------- Appendix Figure A1

STRATUM_LABEL = {
    "different_top1_kept_more": "top-1 changed, kept more",
    "different_top1_same_number": "top-1 changed, same number",
    "different_top1_kept_fewer": "top-1 changed, kept fewer",
    "same_top1_kept_more": "top-1 same, kept more",
    "same_top1_same_number": "top-1 same, same number",
    "same_top1_kept_fewer": "top-1 same, kept fewer",
}


def figA1(strata, out):
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.4), sharey=True)
    keys = list(STRATUM_LABEL)
    for ax, ds in zip(axes, DATASETS):
        rows = {r["stratum"]: r for r in strata if r["dataset"] == ds and r["family"] == "top1_x_breadth"}
        ident = next(r for r in strata if r["dataset"] == ds and r["stratum"] == "identical_ordered")
        for i, k in enumerate(keys):
            r = rows[k]
            v = f(r, "share_of_total_d_wh_pct")
            hl = k == "different_top1_kept_more"
            ax.barh(len(keys) - 1 - i, v, height=0.68, color=SYS_COLOR["CoR"] if hl else "#b9b8b2")
            # Labels always right of the larger of bar end and zero, so negative bars never collide
            # with the stratum names on the left.
            ax.text(max(v, 0) + 2, len(keys) - 1 - i,
                    f"{v:+.0f}%  ({f(r, 'pct_of_questions'):.0f}% of q, ΔWh/q {f(r, 'd_trajectory_gpu_wh_mean'):+.2f})",
                    va="center", ha="left", fontsize=6.3, color=INK)
        ax.axvline(0, color=INK2, lw=0.7)
        ax.set_xlim(-30, 290)
        ax.set_title(f"{DS_NAME[ds]}", loc="left", fontweight="bold", pad=13)
        ax.text(1.0, 1.02, f"identical root selection: {f(ident, 'pct_of_questions'):.0f}% of q, "
                f"ΔWh/q {f(ident, 'd_trajectory_gpu_wh_mean'):+.3f}", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=6.5, color=INK2)
        ax.set_xlabel("Share of net trajectory ΔWh (%)")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(keys)), [STRATUM_LABEL[k] for k in reversed(keys)])
    fig.tight_layout(w_pad=2.5)
    save(fig, out, "figA1_compact_behavioural_chain")


# ---------------------------------------------------------------- tables

def pareto_status(r):
    if r["pareto_frontier"] == "True":
        return "frontier"
    doms = r["dominated_by"].split(";")
    res = set(filter(None, r["dominated_by_resolved_both_axes"].split(";")))
    parts = [d if d in res else f"{d}†" for d in doms]
    return "dominated by " + ", ".join(parts)


def table1(base, out):
    rows = []
    for ds in DATASETS:
        for s in SYSTEMS:
            r = next(x for x in base if x["dataset"] == ds and x["system"] == s)
            rows.append({"Dataset": DS_NAME[ds], "Agent": s, "F1": f"{f(r, 'f1'):.2f}", "H@1": f"{f(r, 'hit1'):.2f}",
                         "GPU Wh/q": f"{f(r, 'gpu_wh_per_q'):.3f}",
                         "GPU Wh/q 95% CI": f"[{f(r, 'gpu_wh_ci_low'):.3f}, {f(r, 'gpu_wh_ci_high'):.3f}]",
                         "Energy ratio to lowest": f"{f(r, 'ratio_to_lowest_energy'):.2f}",
                         "LLM calls/q": f"{f(r, 'llm_calls_per_q'):.2f}",
                         "Output tokens/q": f"{f(r, 'output_tokens_per_q'):.0f}",
                         "Fallback %": f"{f(r, 'fallback_pct'):.1f}", "Pareto status": pareto_status(r)})
    with open(os.path.join(out, "table1_baselines.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tex = [r"\begin{tabular}{llrrrrrrrl}", r"\toprule",
           r"Dataset & Agent & F1 & H@1 & GPU Wh/q [95\% CI] & $\times$ lowest & LLM calls/q & Out.\ tok/q & "
           r"Fallback \% & Pareto \\", r"\midrule"]
    for i, r in enumerate(rows):
        if i == 3:
            tex.append(r"\midrule")
        ci = r["GPU Wh/q 95% CI"].strip("[]").replace(", ", ", ")
        status = r["Pareto status"].replace("†", r"$^\dagger$")
        tex.append(f"{r['Dataset'] if i % 3 == 0 else ''} & {r['Agent']} & {r['F1']} & {r['H@1']} & "
                   f"{r['GPU Wh/q']} [{ci}] & {r['Energy ratio to lowest']} & {r['LLM calls/q']} & "
                   f"{r['Output tokens/q']} & {r['Fallback %']} & {status} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(out, "table1_baselines.tex"), "w") as fh:
        fh.write("% Generated by measurement/make_c2_paper_figures.py from results/analysis/c2_paper/"
                 "baseline_systems.csv and cross_system_comparisons.csv. Do not edit by hand.\n"
                 "% $^\\dagger$: dominance on point estimates only; the paired 95% bootstrap F1 interval includes 0.\n")
        fh.write("\n".join(tex) + "\n")
    print(f"  -> {os.path.relpath(os.path.join(out, 'table1_baselines'), ROOT)}.{{csv,tex}}")


def pm(v, d=1):
    return f"{v:+.{d}f}"


def table2(deltas, out):
    rows = []
    for label, s, ds, r in probe_rows(deltas):
        compact = s == "CoR"
        rows.append({
            "Probe": label,
            "Δ out tok/call %": pm(f(r, "rank_out_tok_per_call_pct")),
            "Δ rank Wh/call %": pm(f(r, "rank_wh_per_call_pct")),
            "Δ runtime/call %": pm(f(r, "rank_runtime_s_per_call_pct")),
            "Root same selection %": f"{f(r, 'root_same_ordered_pct'):.1f}",
            "Reference %": f"{f(r, 'root_same_ordered_reference_pct'):.1f}",
            "Root kept relations": f"{f(r, 'root_kept_base'):.2f} → {f(r, 'root_kept_variant'):.2f}",
            "Δ rank calls/q %": pm(f(r, "rank_calls_per_q_pct")),
            "Δ reason calls/q %": pm(f(r, "reason_calls_per_q_pct")),
            "Δ iterations/q %": pm(f(r, "iterations_per_q_pct")),
            "Iteration unit": "DFS states" if compact else "planning + depth rounds",
            "Δ input tok/q %": pm(f(r, "input_tokens_per_q_pct")),
            "ΔE GPU Wh/q": pm(f(r, "delta_e_wh_per_q"), 4),
            "ΔE 95% CI": f"[{pm(f(r, 'delta_e_ci_low'), 4)}, {pm(f(r, 'delta_e_ci_high'), 4)}]",
            "GPU Wh/q change %": pm(f(r, "wh_per_q_pct")),
            "GPU Wh/q change 95% CI": f"[{pm(f(r, 'wh_per_q_pct_ci_low'))}, {pm(f(r, 'wh_per_q_pct_ci_high'))}]",
            "Δ F1 pts": pm(f(r, "f1_diff_pts"), 2),
            "Δ F1 95% CI": f"[{pm(f(r, 'f1_diff_ci_low'), 2)}, {pm(f(r, 'f1_diff_ci_high'), 2)}]",
        })
    with open(os.path.join(out, "table2_interventions.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tex = [r"\begin{tabular}{l rrr rrrrrrr rrr}", r"\toprule",
           r" & \multicolumn{3}{c}{Local (ranking call)} & \multicolumn{7}{c}{Behaviour} & "
           r"\multicolumn{3}{c}{Trajectory} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-11}\cmidrule(lr){12-14}",
           r"Probe & $\Delta$out tok & $\Delta$Wh & $\Delta$time & Same root & Ref. & Kept & "
           r"$\Delta$rank & $\Delta$reason & $\Delta$iter. & $\Delta$in tok & $\Delta_E$ [95\% CI] & "
           r"Change [95\% CI] & $\Delta_{F_1}$ [95\% CI] \\",
           r" & \% & \% & \% & \% & \% & rel. & \% & \% & \% & \% & Wh/q & \% & pts \\", r"\midrule"]
    for i, r in enumerate(rows):
        if i == 2:
            tex.append(r"\midrule")
        tex.append(" & ".join([
            r["Probe"].replace("·", "--"), r["Δ out tok/call %"], r["Δ rank Wh/call %"], r["Δ runtime/call %"],
            r["Root same selection %"], r["Reference %"], r["Root kept relations"].replace("→", r"$\to$"),
            r["Δ rank calls/q %"], r["Δ reason calls/q %"], r["Δ iterations/q %"], r["Δ input tok/q %"],
            f"{r['ΔE GPU Wh/q']} {r['ΔE 95% CI']}",
            f"{r['GPU Wh/q change %']} {r['GPU Wh/q change 95% CI']}", f"{r['Δ F1 pts']} {r['Δ F1 95% CI']}"])
            .replace("%", r"\%") + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(out, "table2_interventions.tex"), "w") as fh:
        fh.write("% Generated by measurement/make_c2_paper_figures.py from results/analysis/c2_paper/"
                 "variant_deltas.csv. Do not edit by hand.\n"
                 "% Iterations: planning + depth rounds for Score-Stop (PoG), DFS states for Rank-Compact (CoR).\n"
                 "% Ref.: root agreement between two runs of PoG's unchanged ranking prompt (no CoR reference).\n"
                 "% Delta_E, Delta_F1: intervention minus baseline mean (Wh/question; F1 points). "
                 "Change: descriptive percentage change of mean GPU Wh/question, not Delta_E.\n")
        fh.write("\n".join(tex) + "\n")
    print(f"  -> {os.path.relpath(os.path.join(out, 'table2_interventions'), ROOT)}.{{csv,tex}}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", default=os.path.join(ROOT, "results/analysis/c2_paper"))
    ap.add_argument("--out-figures", default=os.path.join(ROOT, "results/figures/c2_paper"))
    ap.add_argument("--out-tables", default=os.path.join(ROOT, "results/tables/c2_paper"))
    ap.add_argument("--only", nargs="+", choices=OUTPUTS, default=list(OUTPUTS),
                    help="write only these outputs (default: all)")
    args = ap.parse_args()
    os.makedirs(args.out_figures, exist_ok=True)
    os.makedirs(args.out_tables, exist_ok=True)
    a = args.analysis

    def need(*names):
        return any(n in args.only for n in names)

    if need("fig2"):
        with open(os.path.join(a, "run_summary.json")) as fh:
            summary = json.load(fh)
    if need("fig1", "table1"):
        base = read_csv(os.path.join(a, "baseline_systems.csv"))
        pairs = read_csv(os.path.join(a, "cross_system_comparisons.csv"))
    if need("fig3"):
        growth = read_csv(os.path.join(a, "trajectory_growth.csv"))
    if need("fig4", "table2"):
        deltas = read_csv(os.path.join(a, "variant_deltas.csv"))
    if need("figA1"):
        strata = read_csv(os.path.join(a, "compact_mediation_strata.csv"))
    style()
    if need("fig1"):
        fig1(base, pairs, args.out_figures)
    if need("fig2"):
        fig2(summary, args.out_figures)
    if need("fig3"):
        fig3(growth, args.out_figures)
    if need("fig4"):
        fig4(deltas, args.out_figures)
    if need("figA1"):
        figA1(strata, args.out_figures)
    if need("table1"):
        table1(base, args.out_tables)
    if need("table2"):
        table2(deltas, args.out_tables)


if __name__ == "__main__":
    main()
