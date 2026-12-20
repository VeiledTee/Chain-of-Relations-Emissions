"""C2 / RQ2 paper analyses, regenerated from the frozen C2 run artifacts.

This is the reproducible source of the paper's effectiveness, energy, trajectory
and intervention numbers; docs/REPRODUCE.md maps each paper result to the
subcommand and output file below. "Section N" references in this docstring and
in comments refer to an internal analysis audit that is not distributed; the
outputs themselves are self-contained. Subcommands:

    python measurement/c2_paper_analysis.py per-question \
        [--out results/analysis/c2_paper]
    python measurement/c2_paper_analysis.py rank-repeats [--out results/analysis/c2_paper]
    python measurement/c2_paper_analysis.py variant-deltas \
        [--table results/analysis/c2_paper/per_question.csv]

per-question    One row per (system, dataset, question) for the 12 full runs
                (6 frozen baselines + 6 variant runs): trajectory and attributed
                GPU Wh, iteration / traversal-depth maxima, call counts by
                semantic role, tokens, canonical F1 / H@1, fallback, coverage.
                Writes per_question.csv and run_summary.json into --out. The
                summary holds per-run effectiveness/energy totals (audit
                Section 4), per-operation tables (Section 5), energy vs
                iterations, per-call position, single-predictor R², outcome
                and tail statistics (Section 13 A-E), and NVML cadence /
                counter-vs-integrated-power ratios (Section 12.2).
rank-repeats    Exact-repeat relation_rank audit on the frozen PoG/ToG/CoR
                baselines, agreement of in-run identical requests, and cache-hit
                reconciliation for the PoG-Rank-Cache runs (Section 9).
                Prints one line per run and writes the same statistics,
                unrounded, to rank_repeats.csv in --out.
variant-deltas  Variant-vs-frozen deltas on the counter and integrated-power
                bases with a paired bootstrap over questions, behavioural
                deltas, and root-state paired selection agreement
                (Sections 10.2, 11.2). dE (delta_e_*) is intervention minus
                baseline mean trajectory GPU Wh/question; wh_per_q_pct* is the
                descriptive percentage change. Writes variant_deltas.csv (adds paired
                F1 CIs, targeted-operation per-call effects from
                run_summary.json and the local counterfactual). Needs
                per_question.csv and run_summary.json.
energy-tests    One-sided paired tests of H0: dE >= 0 vs H1: dE < 0, with
                dE = mean intervention - mean baseline trajectory GPU energy
                in Wh/question (the same intervention-minus-baseline
                convention as dF1), for the six intervention-dataset
                comparisons (PoG baseline for Score-Stop / Rank-Cache, CoR for
                Rank-Compact). Questions matched by ID; stops if the sets
                differ. Null-imposed studentized paired bootstrap
                (paper_bootstrap.paired_reduction_test), alpha = 0.05, no
                multiple-testing adjustment. Writes energy_reduction_tests.csv
                (dE and its paired 95% CI, one-sided p-value, decision, and the
                percentage change of the means with its CI as a separately
                labelled descriptive measure) into --out. Reads only the frozen
                trajectory_summary.csv files.
paper-numbers   Paper Table 1 / Section 4.1 / Figure 3 numbers: per-system
                baseline rows with the canonical Table 1 bootstrap
                (baseline_systems.csv), paired cross-system energy ratios and F1
                gaps with Pareto status, point vs CI-resolved
                (cross_system_comparisons.csv), per-iteration-count workload
                (trajectory_growth.csv) and energy-vs-iteration fits plus
                per-call position statistics (trajectory_growth_models.json).
compact-mediation
                Paired per-question behavioural-chain analysis for
                CoR-Rank-Compact: root-selection breadth/identity vs downstream
                rank/reason calls, DFS states, tokens, energy and F1, with
                stratified bootstrap means and Spearman correlations
                (audit Section 16, A5). Writes compact_mediation.csv
                (paired rows) and compact_mediation_strata.csv (stratum
                summaries incl. the top-1 x breadth cross-tab) into --out.
                Needs per_question.csv.

hypothesis-tests
                Two-sided, unadjusted p-values for the paper's Section 4.1,
                4.3 and 4.4 claims (hypothesis_tests.csv): the three pairwise baseline
                comparisons per dataset on mean whole-trajectory GPU energy and
                mean F1 (paired studentized bootstrap, paper_bootstrap.
                paired_mean_test), and WebQSP deepest-depth vs shallower
                fully-correct rate per system (two-sample, paper_bootstrap.
                two_sample_mean_test), and Figure 4's not-fully-correct vs
                fully-correct mean energy ratio per system and dataset
                (two-sample, checked against correctness_energy_summary.csv).
                Estimates and 95% CIs are the existing
                percentile intervals and are checked against
                cross_system_comparisons.csv. Needs per_question.csv and the
                frozen run directories (read-only).

Run order: per-question first; the other subcommands read its outputs.

Inputs (read-only): measurement/runs/<run>/{events_attributed.jsonl,
trajectory_summary.csv, power.csv}, results/<system>/<dataset>/... predict.jsonl
and per-question step histories. Effectiveness is scored by
measurement/export_outcomes.py, this project's one evaluator. Energy is NVML GPU
energy only; CPU/DRAM were not measured in these runs.

Everything is deterministic: no sampling except the bootstrap, which is the
canonical measurement/paper_bootstrap.py convention (100,000 resamples,
default_rng(42), 95% percentile intervals; paired designs resample one shared
question index for both arms).
"""

import argparse
import ast
import csv
import json
import os
import statistics
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import export_outcomes  # noqa: E402
import paper_bootstrap as pb  # noqa: E402

J_PER_WH = 3600.0
BOOTSTRAP_SEED = pb.SEED
BOOTSTRAP_REPS = pb.N_RESAMPLES

# (system, dataset, run dir under measurement/runs, results dir with predict.jsonl
# and one <question_id>.json step history per question). The frozen C2 runs.
RUNS = [
    ("PoG", "webqsp", "pog_webqsp_gemma4b_0905_0856", "results/pog/webqsp/gemma-3-4b-it"),
    ("ToG", "webqsp", "tog_webqsp_gemma4b_0905_0856", "results/tog/webqsp/gemma-3-4b-it"),
    ("CoR", "webqsp", "cor_webqsp_gemma4b_0905_0856", "results/cor/webqsp/gemma-3-4b-it"),
    ("PoG", "cwq", "gemma4b_full_pog_cwq_0919_1646", "results/pog/cwq/gemma-3-4b-it"),
    ("ToG", "cwq", "gemma4b_full_tog_cwq_0918_2049", "results/tog/cwq/gemma-3-4b-it"),
    ("CoR", "cwq", "gemma4b_full_cor_cwq_0917_0031", "results/cor/cwq/gemma-3-4b-it"),
    ("PoG-Rank-Cache", "webqsp", "full_pog-rank-cache_webqsp", "results/pog-rank-cache/webqsp"),
    ("PoG-Rank-Cache", "cwq", "full_pog-rank-cache_cwq", "results/pog-rank-cache/cwq"),
    ("CoR-Rank-Compact", "webqsp", "full_cor-rank-compact_webqsp", "results/cor-rank-compact/webqsp"),
    ("CoR-Rank-Compact", "cwq", "full_cor-rank-compact_cwq", "results/cor-rank-compact/cwq"),
    ("PoG-Rank-Score-Stop", "webqsp", "full_pog-rank-score-stop_webqsp", "results/pog-rank-score-stop/webqsp"),
    ("PoG-Rank-Score-Stop", "cwq", "full_pog-rank-score-stop_cwq", "results/pog-rank-score-stop/cwq"),
]
BASELINE_OF = {"PoG-Rank-Cache": "PoG", "PoG-Rank-Score-Stop": "PoG", "CoR-Rank-Compact": "CoR"}

# Semantic role groups for the per-question call-count columns.
RANK = {"llm:relation_rank"}
REASON = {"llm:reason"}
PRUNE = {"llm:entity_prune", "llm:answer_filter", "embedding:prune", "llm:reverse_entity_select"}


def run_entry(system, dataset):
    for entry in RUNS:
        if entry[0] == system and entry[1] == dataset:
            return entry
    raise KeyError((system, dataset))


# ---------------------------------------------------------------- statistics

def avg_rank(v):
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(len(v))
    sv = v[order]
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.corrcoef(avg_rank(x), avg_rank(y))[0, 1])


def r2_linear(columns, y):
    X = np.column_stack([np.ones(len(y))] + [np.asarray(c, float) for c in columns])
    y = np.asarray(y, float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return float(1 - resid.var() / y.var()), beta.tolist()


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else None


def paired_ratio_bootstrap(a, b):
    """Percent change of mean(b) over mean(a), with a paired percentile bootstrap.

    Each replicate recomputes (mean(b*) / mean(a*) - 1) x 100 on one shared
    resample of questions (paper_bootstrap.paired)."""
    return pb.paired(a, b, pb.mean_pct_change, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED)


def mean_diff_wh(a, b):
    """(mean(b) - mean(a)) / 3600: ΔE in Wh/question from per-question joules."""
    return pb.mean_diff(a, b) / J_PER_WH


def paired_delta_e_bootstrap(a, b):
    """ΔE = mean intervention - mean baseline energy, in Wh/question (a, b in J per question),
    with a paired percentile bootstrap (paper_bootstrap.paired, same resamples as every paired CI)."""
    return pb.paired(a, b, mean_diff_wh, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED)


# ---------------------------------------------------------------- per-question

def power_ratio(run_dir):
    """Run-level NVML counter energy over trapezoid-integrated sampled power."""
    t, w, e = [], [], []
    backward = 0
    with open(os.path.join(run_dir, "power.csv")) as f:
        rd = csv.reader(f)
        next(rd)
        for row in rd:
            try:
                tt, ww, ee = float(row[0]), float(row[1]), float(row[2])
            except (ValueError, IndexError):
                continue
            if t and tt < t[-1]:
                backward += 1
            t.append(tt)
            w.append(ww)
            e.append(ee)
    t, w, e = np.array(t), np.array(w), np.array(e)
    dt = np.diff(t)
    ok = dt > 0
    integrated = float(np.sum(((w[1:] + w[:-1]) / 2 * dt)[ok]))
    counter = float((e[-1] - e[0]) / 1000.0)
    duration = float(t[-1] - t[0])
    return {"samples": len(t), "duration_s": duration,
            "sampler_hz": (len(t) - 1) / duration if duration else None,
            "counter_j": counter, "integrated_power_j": integrated,
            "counter_over_integrated": counter / integrated if integrated else None,
            "power_csv_backward_steps": backward}


def analyse_run(system, dataset, run, resdir):
    rd = os.path.join(ROOT, "measurement/runs", run)
    traj = {}
    with open(os.path.join(rd, "trajectory_summary.csv")) as f:
        for row in csv.DictReader(f):
            traj[row["question_id"]] = row
    outcomes = {r["question_id"]: r for r in
                export_outcomes.score(os.path.join(ROOT, resdir, "predict.jsonl"), dataset, system)}

    ops = defaultdict(lambda: {"n": 0, "e": [], "in": [], "out": [], "dur": [], "status": Counter(),
                               "type": None, "e_none": 0})
    q = defaultdict(lambda: {"labels": Counter(), "in": 0, "out": 0, "llm": 0, "kg": 0,
                             "llm_pos": 0, "fallback": False, "n_events": 0, "failed": 0})
    pos_rows = []  # (llm position within question, label, energy J, input tok, output tok)
    status_all = Counter()
    n_events = 0
    with open(os.path.join(rd, "events_attributed.jsonl")) as f:
        for line in f:
            ev = json.loads(line)
            n_events += 1
            lab = ev["operation_label"]
            o = ops[lab]
            o["n"] += 1
            o["type"] = ev["operation_type"]
            ge = ev.get("gpu_energy_j")
            if ge is None:
                o["e_none"] += 1
            else:
                o["e"].append(ge)
            if ev.get("input_tokens") is not None:
                o["in"].append(ev["input_tokens"])
            if ev.get("output_tokens") is not None:
                o["out"].append(ev["output_tokens"])
            o["dur"].append(ev.get("duration_s") or 0.0)
            o["status"][ev["status"]] += 1
            status_all[ev["status"]] += 1
            qq = q[ev["question_id"]]
            qq["labels"][lab] += 1
            qq["n_events"] += 1
            if ev["status"] != "ok":
                qq["failed"] += 1
            if ev["operation_type"] == "llm":
                qq["llm"] += 1
                qq["in"] += ev.get("input_tokens") or 0
                qq["out"] += ev.get("output_tokens") or 0
                qq["llm_pos"] += 1
                pos_rows.append((qq["llm_pos"], lab, ge, ev.get("input_tokens"), ev.get("output_tokens")))
                if lab == "llm:direct_answer":
                    qq["fallback"] = True
            elif ev["operation_type"] == "kg":
                qq["kg"] += 1

    total_attributed = sum(sum(o["e"]) for o in ops.values())
    op_rows = []
    for lab, o in sorted(ops.items(), key=lambda kv: -sum(kv[1]["e"])):
        e = o["e"]
        op_rows.append({
            "system": system, "dataset": dataset, "operation_type": o["type"], "operation_label": lab,
            "calls": o["n"], "gpu_wh_total": sum(e) / J_PER_WH,
            "wh_per_call_mean": (sum(e) / len(e) / J_PER_WH) if e else None,
            "wh_per_call_median": (statistics.median(e) / J_PER_WH) if e else None,
            "pct_attributed": 100 * sum(e) / total_attributed if total_attributed else None,
            "zero_energy_events_pct": 100 * sum(1 for v in e if v == 0) / len(e) if e else None,
            "input_tokens_total": sum(o["in"]) if o["in"] else None,
            "output_tokens_total": sum(o["out"]) if o["out"] else None,
            "in_tok_mean": statistics.mean(o["in"]) if o["in"] else None,
            "in_tok_median": statistics.median(o["in"]) if o["in"] else None,
            "out_tok_mean": statistics.mean(o["out"]) if o["out"] else None,
            "out_tok_median": statistics.median(o["out"]) if o["out"] else None,
            "runtime_s_total": sum(o["dur"]), "runtime_s_mean": statistics.mean(o["dur"]),
            "status": dict(o["status"]), "events_missing_energy": o["e_none"],
        })

    qrows = []
    for qid, t in traj.items():
        qq = q.get(qid)
        oc = outcomes.get(qid, {})
        labs = qq["labels"] if qq else Counter()
        llm = qq["llm"] if qq else 0
        qrows.append({
            "system": system, "dataset": dataset, "question_id": qid,
            "trajectory_gpu_wh": float(t["trajectory_gpu_energy_j"]) / J_PER_WH if t["trajectory_gpu_energy_j"] else None,
            "attributed_gpu_wh": float(t["sum_attributed_gpu_energy_j"]) / J_PER_WH if t["sum_attributed_gpu_energy_j"] else None,
            # 0-based index; the iteration count is max_iteration + 1
            "max_iteration": int(t["max_iteration"]) if t["max_iteration"] not in ("", None) else None,
            "max_traversal_depth": int(t["max_traversal_depth"]) if t["max_traversal_depth"] not in ("", None) else None,
            "llm_calls": llm,
            "rank_calls": sum(labs[label] for label in RANK),
            "reason_calls": sum(labs[label] for label in REASON),
            "prune_filter_calls": sum(labs[label] for label in PRUNE),
            "other_llm_calls": llm - sum(labs[label] for label in RANK | REASON | (PRUNE - {"embedding:prune"})),
            "kg_calls": qq["kg"] if qq else 0,
            "input_tokens": qq["in"] if qq else 0,
            "output_tokens": qq["out"] if qq else 0,
            "f1": float(oc["f1"]) if oc else None,
            "hit1": int(oc["hit1"]) if oc else None,
            "fallback": qq["fallback"] if qq else None,
            "failed_events": qq["failed"] if qq else 0,
            "wall_s": float(t["trajectory_wall_s"]),
            "coverage": float(t["coverage_gpu_energy_j"]) if t["coverage_gpu_energy_j"] else None,
            "n_events": qq["n_events"] if qq else 0,
        })
    return op_rows, qrows, pos_rows, n_events, status_all, outcomes


def summarise_run(system, dataset, run, op_rows, qrows, pos_rows, n_events, status_all, outcomes):
    rd = os.path.join(ROOT, "measurement/runs", run)
    E = np.array([r["trajectory_gpu_wh"] for r in qrows])
    n = len(qrows)
    f1 = np.array([r["f1"] for r in qrows])
    s = {"system": system, "dataset": dataset, "run": run, "N": n, "events": n_events, "status": dict(status_all)}
    oc = list(outcomes.values())
    s["F1"] = 100 * np.mean([float(r["f1"]) for r in oc])
    s["P"] = 100 * np.mean([float(r["precision"]) for r in oc])
    s["R"] = 100 * np.mean([float(r["recall"]) for r in oc])
    s["H1"] = 100 * np.mean([int(r["hit1"]) for r in oc])
    s["n_scored"] = len(oc)
    s["total_wh"] = float(E.sum())
    s["wh_per_q"] = float(E.mean())
    s["llm_calls"] = int(sum(r["llm_calls"] for r in qrows))
    s["in_tok"] = int(sum(r["input_tokens"] for r in qrows))
    s["out_tok"] = int(sum(r["output_tokens"] for r in qrows))
    fb = np.array([bool(r["fallback"]) for r in qrows])
    s["fallback_n"] = int(fb.sum())
    s["fallback_pct"] = 100 * fb.mean()
    s["KGR_dagger"] = 100 - 100 * fb.mean()
    attr = np.array([r["attributed_gpu_wh"] for r in qrows])
    s["coverage_total_pct"] = 100 * attr.sum() / E.sum()
    cov = np.array([r["coverage"] for r in qrows if r["coverage"] is not None])
    s["coverage_q_median"] = float(np.median(cov))
    s["coverage_q_gt_1.02"] = int((cov > 1.02).sum())
    s["coverage_q_lt_0.98"] = int((cov < 0.98).sum())

    # E. tail concentration
    srt = np.sort(E)[::-1]
    k = int(np.ceil(0.10 * n))
    s["tail"] = {"median": pct(E, 50), "p75": pct(E, 75), "p90": pct(E, 90), "p95": pct(E, 95),
                 "max": float(E.max()), "top10pct_share": float(srt[:k].sum() / E.sum() * 100),
                 "top1pct_share": float(srt[:int(np.ceil(0.01 * n))].sum() / E.sum() * 100)}

    # A. energy vs iteration count (within agent only: the unit differs per agent)
    iters = np.array([r["max_iteration"] if r["max_iteration"] is not None else -1 for r in qrows], float) + 1
    s["iter"] = {"min": float(iters.min()), "max": float(iters.max()), "median": float(np.median(iters)),
                 "spearman_E": spearman(iters, E)}
    r2l, bl = r2_linear([iters], E)
    r2q, _ = r2_linear([iters, iters ** 2], E)
    s["iter"]["r2_linear"] = r2l
    s["iter"]["slope_wh_per_iter"] = bl[1]
    s["iter"]["r2_quadratic"] = r2q
    m = (iters > 0) & (E > 0)
    s["iter"]["loglog_slope"] = float(np.polyfit(np.log(iters[m]), np.log(E[m]), 1)[0])
    bins = defaultdict(list)
    for i_, e_ in zip(iters, E):
        bins[int(i_)].append(e_)
    s["iter"]["by_count"] = {k_: {"n": len(v), "median_wh": float(np.median(v)), "mean_wh": float(np.mean(v))}
                             for k_, v in sorted(bins.items())}

    # C. single-predictor fits of trajectory energy
    preds = {"iterations": iters}
    for col in ("llm_calls", "input_tokens", "output_tokens", "kg_calls", "rank_calls", "reason_calls", "wall_s"):
        preds[col] = np.array([r[col] for r in qrows], float)
    s["predictors"] = {k_: {"spearman": spearman(v, E), "r2": r2_linear([v], E)[0]} for k_, v in preds.items()}
    r2io, bio = r2_linear([preds["input_tokens"], preds["output_tokens"]], E)
    s["predictors"]["in+out_tokens_ols"] = {"r2": r2io, "J_per_1k_in": bio[1] * J_PER_WH * 1000,
                                            "J_per_out": bio[2] * J_PER_WH}

    # D. energy by outcome
    def group(mask):
        v = E[mask]
        return {"n": int(mask.sum()), "mean_wh": float(v.mean()) if len(v) else None,
                "median_wh": float(np.median(v)) if len(v) else None,
                "share_of_energy_pct": float(v.sum() / E.sum() * 100),
                "share_of_questions_pct": float(mask.mean() * 100)}
    s["outcome"] = {"f1_eq_0": group(f1 == 0), "f1_gt_0": group(f1 > 0), "f1_eq_1": group(f1 == 1),
                    "fallback": group(fb), "non_fallback": group(~fb),
                    "fallback_and_f1_0": group(fb & (f1 == 0))}
    top = E >= srt[k - 1]
    s["outcome"]["top_decile"] = {"n": int(top.sum()), "pct_f1_0": float((f1[top] == 0).mean() * 100),
                                  "pct_fallback": float(fb[top].mean() * 100),
                                  "rest_pct_f1_0": float((f1[~top] == 0).mean() * 100)}

    # B. per-LLM-call energy vs position in the trajectory (positions >= 15 pooled)
    dominant = op_rows[0]["operation_label"]
    pos_all = defaultdict(lambda: {"e": [], "in": [], "out": []})
    pos_dom = defaultdict(lambda: {"e": [], "in": [], "out": []})
    for p, lab, ge, ti, to in pos_rows:
        targets = [pos_all[min(p, 15)]] + ([pos_dom[min(p, 15)]] if lab == dominant else [])
        for b in targets:
            if ge is not None:
                b["e"].append(ge)
            if ti is not None:
                b["in"].append(ti)
            if to is not None:
                b["out"].append(to)

    def by_pos(d):
        return {b: {"n": len(v["e"]), "median_wh": float(np.median(v["e"]) / J_PER_WH),
                    "median_in": float(np.median(v["in"])) if v["in"] else None,
                    "median_out": float(np.median(v["out"])) if v["out"] else None}
                for b, v in sorted(d.items()) if v["e"]}
    s["position"] = by_pos(pos_all)
    s["position_dominant_op"] = {"label": dominant, "by_pos": by_pos(pos_dom)}
    ppos = np.array([r[0] for r in pos_rows], float)
    pe = np.array([r[2] if r[2] is not None else np.nan for r in pos_rows], float)
    pin = np.array([r[3] if r[3] is not None else np.nan for r in pos_rows], float)
    pout = np.array([r[4] if r[4] is not None else np.nan for r in pos_rows], float)
    ok = ~np.isnan(pe) & ~np.isnan(pin) & ~np.isnan(pout)
    s["position_spearman"] = {"energy": spearman(ppos[ok], pe[ok]), "in_tok": spearman(ppos[ok], pin[ok]),
                              "out_tok": spearman(ppos[ok], pout[ok])}

    # NVML cadence: 2 in-band counter reads per event, plus the run-level sampler ratio
    wall = sum(r["wall_s"] for r in qrows)
    s["nvml"] = {"inband_reads": 2 * n_events, "trajectory_wall_s_sum": wall,
                 "inband_reads_per_s": 2 * n_events / wall if wall else None, **power_ratio(rd)}
    return s


def cmd_per_question(args):
    os.makedirs(args.out, exist_ok=True)
    all_q, all_ops, summaries = [], [], []
    for system, dataset, run, resdir in RUNS:
        op_rows, qrows, pos_rows, n_events, status_all, outcomes = analyse_run(system, dataset, run, resdir)
        summaries.append(summarise_run(system, dataset, run, op_rows, qrows, pos_rows, n_events, status_all, outcomes))
        all_q += qrows
        all_ops += op_rows
        s = summaries[-1]
        print(f"{system:20s} {dataset:6s} N={s['N']} F1={s['F1']:.2f} Wh/q={s['wh_per_q']:.4f} "
              f"total={s['total_wh']:.2f} Wh fallback={s['fallback_n']} coverage={s['coverage_total_pct']:.2f}% "
              f"ctr/int={s['nvml']['counter_over_integrated']:.3f}", flush=True)
    with open(os.path.join(args.out, "per_question.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_q[0].keys()))
        w.writeheader()
        w.writerows(all_q)
    with open(os.path.join(args.out, "run_summary.json"), "w") as f:
        json.dump({"runs": summaries, "operations": all_ops}, f, indent=1, default=str)
    print(f"wrote {len(all_q)} rows to {os.path.join(args.out, 'per_question.csv')} and run_summary.json")


# ---------------------------------------------------------------- rank repeats

def nonempty(parsed):
    if parsed is None:
        return False
    if isinstance(parsed, str):
        return parsed.strip() not in ("", "[]", "None", "null")
    return bool(parsed)


def rank_steps(resdir, qid):
    path = os.path.join(ROOT, resdir, qid + ".json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        d = json.load(f)
    return [s for s in d.get("step_history", [])
            if s.get("step_type", "llm") == "llm" and s.get("operation_type") == "relation_prune"]


def parsed_selection(step, with_direction):
    p = step.get("parsed_result")
    if isinstance(p, str):
        try:
            p = ast.literal_eval(p)
        except (ValueError, SyntaxError):
            return None
    if with_direction:
        return tuple((x["id"], x.get("left")) if isinstance(x, dict) else str(x) for x in (p or []))
    return tuple(x["id"] if isinstance(x, dict) else str(x) for x in (p or []))


def cmd_rank_repeats(args):
    print("Exact-repeat relation_rank calls (strict: identical prompt earlier in the question whose reply "
          "parsed to a non-empty selection; loose: any identical earlier prompt)")
    rows = []
    baseline_total_j = {}  # (system, dataset) -> frozen baseline trajectory GPU energy (J)
    for system, dataset, run, resdir in RUNS:
        if system not in ("PoG", "ToG", "CoR", "PoG-Rank-Cache"):
            continue
        rd = os.path.join(ROOT, "measurement/runs", run)
        traj = {}
        with open(os.path.join(rd, "trajectory_summary.csv")) as f:
            for row in csv.DictReader(f):
                traj[row["question_id"]] = float(row["trajectory_gpu_energy_j"])
        rank_ev = defaultdict(list)
        with open(os.path.join(rd, "events_attributed.jsonl")) as f:
            for line in f:
                ev = json.loads(line)
                if ev["operation_label"] == "llm:relation_rank":
                    rank_ev[ev["question_id"]].append(ev["gpu_energy_j"])
        n_calls = n_strict = n_loose = 0
        e_strict = e_loose = 0.0
        q_strict = set()
        mismatch = missing = 0
        hits = lookups = 0
        hit_src_e = 0.0
        all_rank_e = []
        agree_n = agree_sel = agree_reply = 0
        for qid in traj:
            steps = rank_steps(resdir, qid)
            if steps is None:
                missing += 1
                continue
            is_hit = [isinstance(s.get("rank_cache"), dict) and s["rank_cache"].get("status") == "hit" for s in steps]
            evs = rank_ev.get(qid, [])
            if sum(not h for h in is_hit) != len(evs):
                mismatch += 1
                continue
            # steps <-> events by position once cache hits (which emit no event) are removed
            energy_of, trace_energy = {}, {}
            it = iter(evs)
            for s, h in zip(steps, is_hit):
                if not h:
                    e = next(it)
                    energy_of[id(s)] = e
                    trace_energy[s.get("trace_id")] = e
                    all_rank_e.append(e)
            if system == "PoG-Rank-Cache":
                for s, h in zip(steps, is_hit):
                    lookups += 1
                    if h:
                        hits += 1
                        hit_src_e += trace_energy.get(s["rank_cache"].get("source_trace_id"), 0.0)
                continue
            seen_ok, seen_any = set(), set()
            first_ok = {}
            for s in steps:
                n_calls += 1
                prompt = s.get("prompt")
                e = energy_of[id(s)]
                if prompt in seen_ok:
                    n_strict += 1
                    e_strict += e
                    q_strict.add(qid)
                if prompt in seen_any:
                    n_loose += 1
                    e_loose += e
                seen_any.add(prompt)
                if nonempty(s.get("parsed_result")):
                    seen_ok.add(prompt)
                # agreement of an identical request with the first earlier one that selected something
                sel = parsed_selection(s, with_direction=True)
                if prompt in first_ok and first_ok[prompt][0]:
                    agree_n += 1
                    agree_sel += sel == first_ok[prompt][0]
                    agree_reply += s.get("response") == first_ok[prompt][1]
                elif sel:
                    first_ok.setdefault(prompt, (sel, s.get("response")))
        total = sum(traj.values())
        baseline_total_j[(system, dataset)] = total
        # One CSV row per run with the same quantities the stdout line prints (unrounded).
        # Columns that do not apply to a run (repeat stats for the cache run, cache stats
        # for the baselines) are left empty, never zero.
        row = {"system": system, "dataset": dataset, "run": run, "n_questions": len(traj),
               "trajectory_gpu_wh_total": total / J_PER_WH,
               "step_event_mismatches": mismatch, "missing_step_files": missing}
        for k in ("rank_calls", "strict_repeats", "strict_repeat_pct_of_rank_calls", "strict_repeat_questions",
                  "strict_repeat_gpu_wh", "strict_repeat_pct_of_trajectory_energy", "loose_repeats",
                  "loose_repeat_pct_of_rank_calls", "loose_repeat_gpu_wh", "loose_repeat_pct_of_trajectory_energy",
                  "identical_request_n", "identical_request_selection_agreement_pct",
                  "identical_request_byte_identical_reply_pct",
                  "cache_lookups", "cache_hits", "cache_hit_rate_pct", "avoided_source_call_gpu_wh",
                  "avoided_source_call_pct_of_run_plus_avoided", "avoided_hits_x_mean_rank_gpu_wh",
                  "avoided_hits_x_mean_rank_pct_of_run", "avoided_source_call_pct_of_baseline_trajectory"):
            row[k] = None
        if system == "PoG-Rank-Cache":
            mean_rank = sum(all_rank_e) / len(all_rank_e)
            row.update({"cache_lookups": lookups, "cache_hits": hits, "cache_hit_rate_pct": 100 * hits / lookups,
                        "avoided_source_call_gpu_wh": hit_src_e / J_PER_WH,
                        "avoided_source_call_pct_of_run_plus_avoided": 100 * hit_src_e / (total + hit_src_e),
                        "avoided_hits_x_mean_rank_gpu_wh": hits * mean_rank / J_PER_WH,
                        "avoided_hits_x_mean_rank_pct_of_run": 100 * hits * mean_rank / total,
                        # Numerator: GPU energy of the original (source) ranking calls that the cache hits
                        # replaced. Denominator: the frozen PoG baseline's total trajectory GPU energy.
                        # This is the "% of baseline trajectory energy" quoted in Section 4.3.
                        "avoided_source_call_pct_of_baseline_trajectory":
                            100 * hit_src_e / baseline_total_j[("PoG", dataset)]})
            print(f"{system} {dataset}: lookups={lookups} hits={hits} hit_rate={100 * hits / lookups:.2f}% "
                  f"avoided(source-call energy)={hit_src_e / J_PER_WH:.2f} Wh = "
                  f"{100 * hit_src_e / (total + hit_src_e):.2f}% of (run+avoided) | "
                  f"avoided(hits x mean rank)={hits * mean_rank / J_PER_WH:.2f} Wh = "
                  f"{100 * hits * mean_rank / total:.2f}% of run; run total {total / J_PER_WH:.2f} Wh; "
                  f"step/event mismatches={mismatch} missing={missing}")
        else:
            row.update({"rank_calls": n_calls, "strict_repeats": n_strict,
                        "strict_repeat_pct_of_rank_calls": 100 * n_strict / max(n_calls, 1),
                        "strict_repeat_questions": len(q_strict), "strict_repeat_gpu_wh": e_strict / J_PER_WH,
                        "strict_repeat_pct_of_trajectory_energy": 100 * e_strict / total,
                        "loose_repeats": n_loose, "loose_repeat_pct_of_rank_calls": 100 * n_loose / max(n_calls, 1),
                        "loose_repeat_gpu_wh": e_loose / J_PER_WH,
                        "loose_repeat_pct_of_trajectory_energy": 100 * e_loose / total,
                        "identical_request_n": agree_n})
            if agree_n:
                row["identical_request_selection_agreement_pct"] = 100 * agree_sel / agree_n
                row["identical_request_byte_identical_reply_pct"] = 100 * agree_reply / agree_n
            agree = (f"identical-request agreement: selection {100 * agree_sel / agree_n:.1f}%, "
                     f"byte-identical reply {100 * agree_reply / agree_n:.1f}% (n={agree_n})" if agree_n else "")
            print(f"{system} {dataset}: rank_calls={n_calls} strict={n_strict} ({100 * n_strict / max(n_calls, 1):.2f}%) "
                  f"in {len(q_strict)}/{len(traj)} q, {e_strict / J_PER_WH:.2f} Wh = {100 * e_strict / total:.2f}% of "
                  f"trajectory | loose={n_loose} ({100 * n_loose / max(n_calls, 1):.2f}%) {e_loose / J_PER_WH:.2f} Wh = "
                  f"{100 * e_loose / total:.2f}% | total {total / J_PER_WH:.2f} Wh; mismatches={mismatch} "
                  f"missing={missing}. {agree}")
        sys.stdout.flush()
        rows.append(row)
    os.makedirs(args.out, exist_ok=True)
    write_rows(os.path.join(args.out, "rank_repeats.csv"), rows)


# ---------------------------------------------------------------- variant deltas

def first_rank_state(resdir, qid):
    steps = rank_steps(resdir, qid)
    if not steps:
        return None
    return steps[0].get("prompt"), parsed_selection(steps[0], with_direction=False)


def load_energy(run):
    """question_id -> (counter trajectory GPU J, integrated-power estimate J or nan)."""
    out = {}
    with open(os.path.join(ROOT, "measurement/runs", run, "trajectory_summary.csv")) as f:
        for row in csv.DictReader(f):
            out[row["question_id"]] = (float(row["trajectory_gpu_energy_j"]),
                                       float(row["sampled_gpu_energy_estimate_j"] or "nan"))
    return out


def cmd_variant_deltas(args):
    if not os.path.exists(args.table):
        sys.exit(f"{args.table} not found; run the per-question subcommand first")
    table = defaultdict(dict)
    with open(args.table) as f:
        for r in csv.DictReader(f):
            table[(r["system"], r["dataset"])][r["question_id"]] = r

    with open(args.summary) as f:
        ops = {(o["system"], o["dataset"], o["operation_label"]): o for o in json.load(f)["operations"]}
    out_rows, root_reference = [], {}
    for variant in ("PoG-Rank-Cache", "CoR-Rank-Compact", "PoG-Rank-Score-Stop"):
        for dataset in ("webqsp", "cwq"):
            base = BASELINE_OF[variant]
            _, _, base_run, base_res = run_entry(base, dataset)
            _, _, var_run, var_res = run_entry(variant, dataset)
            A, B = load_energy(base_run), load_energy(var_run)
            ids = sorted(set(A) & set(B))
            ca = np.array([A[i][0] for i in ids])
            cb = np.array([B[i][0] for i in ids])
            sa = np.array([A[i][1] for i in ids])
            sb = np.array([B[i][1] for i in ids])
            ok = ~np.isnan(sa) & ~np.isnan(sb)
            de = paired_delta_e_bootstrap(ca, cb)
            e1 = paired_ratio_bootstrap(ca, cb)
            e2 = paired_ratio_bootstrap(sa[ok], sb[ok])
            print(f"{variant:20s} {dataset:6s} n={len(ids)} dE {de[0]:+.4f} Wh/q [{de[1]:+.4f},{de[2]:+.4f}] | "
                  f"counter change {e1[0]:+.1f}% [{e1[1]:+.1f},{e1[2]:+.1f}] | "
                  f"integrated-power change {e2[0]:+.1f}% [{e2[1]:+.1f},{e2[2]:+.1f}] | counter/integrated "
                  f"base {ca.sum() / sa[ok].sum():.4f} variant {cb.sum() / sb[ok].sum():.4f}")
            # delta_e_*: ΔE = intervention - baseline mean trajectory GPU Wh/question (paired CI).
            # wh_per_q_pct*: descriptive percentage change of the means, not ΔE.
            row = {"variant": variant, "dataset": dataset, "baseline": base, "n": len(ids),
                   "wh_per_q_base": float(ca.mean() / J_PER_WH), "wh_per_q_variant": float(cb.mean() / J_PER_WH),
                   "delta_e_wh_per_q": de[0], "delta_e_ci_low": de[1], "delta_e_ci_high": de[2],
                   "wh_per_q_pct": e1[0], "wh_per_q_pct_ci_low": e1[1], "wh_per_q_pct_ci_high": e1[2],
                   "wh_per_q_integrated_pct": e2[0], "wh_per_q_integrated_pct_ci_low": e2[1],
                   "wh_per_q_integrated_pct_ci_high": e2[2]}
            PA, PB = table[(base, dataset)], table[(variant, dataset)]
            for col in ("rank_calls", "reason_calls", "llm_calls", "max_iteration", "max_traversal_depth",
                        "input_tokens", "output_tokens"):
                a = np.array([float(PA[i][col] or 0) for i in ids])
                b = np.array([float(PB[i][col] or 0) for i in ids])
                if col == "max_iteration":  # report the count, not the 0-based index
                    a, b = a + 1, b + 1
                name = "iterations" if col == "max_iteration" else col
                row[f"{name}_per_q_base"], row[f"{name}_per_q_variant"] = float(a.mean()), float(b.mean())
                row[f"{name}_per_q_pct"] = (b.mean() / a.mean() - 1) * 100
                if col == "rank_calls":
                    d_rank = np.sort(b - a)[::-1]
                print(f"     {col:20s} {a.mean():9.3f} -> {b.mean():9.3f} ({(b.mean() / a.mean() - 1) * 100:+.1f}%)")
            f1a = np.array([float(PA[i]["f1"]) for i in ids])
            f1b = np.array([float(PB[i]["f1"]) for i in ids])
            fd = paired_bootstrap(f1a, f1b, mean_diff_pts)
            row.update({"f1_base": 100 * f1a.mean(), "f1_variant": 100 * f1b.mean(), "f1_diff_pts": fd[0],
                        "f1_diff_ci_low": fd[1], "f1_diff_ci_high": fd[2],
                        "identical_f1_pct": 100 * float(np.mean(np.isclose(f1a, f1b)))})
            print(f"     F1 {100 * f1a.mean():.2f} -> {100 * f1b.mean():.2f} ({fd[0]:+.2f} [{fd[1]:+.2f},{fd[2]:+.2f}]); "
                  f"questions with identical F1: {row['identical_f1_pct']:.1f}%")
            # Targeted-operation (relation_rank) per-call effect and the local counterfactual:
            # (base Wh/call - variant Wh/call) x variant rank calls / base run total.
            ra_, rb_ = ops[(base, dataset, "llm:relation_rank")], ops[(variant, dataset, "llm:relation_rank")]
            for key, field in (("rank_wh_per_call", "wh_per_call_mean"), ("rank_out_tok_per_call", "out_tok_mean"),
                               ("rank_in_tok_per_call", "in_tok_mean"), ("rank_runtime_s_per_call", "runtime_s_mean")):
                row[f"{key}_base"], row[f"{key}_variant"] = ra_[field], rb_[field]
                row[f"{key}_pct"] = (rb_[field] / ra_[field] - 1) * 100
            row["local_counterfactual_saving_pct"] = 100 * (ra_["wh_per_call_mean"] - rb_["wh_per_call_mean"]) \
                * rb_["calls"] / (ca.sum() / J_PER_WH)
            ua, ub = ops.get((base, dataset, "llm:reason")), ops.get((variant, dataset, "llm:reason"))
            row["untouched_reason_wh_per_call_pct"] = (ub["wh_per_call_mean"] / ua["wh_per_call_mean"] - 1) * 100 \
                if ua and ub else None
            # Root state: the first relation_rank call of a question. When baseline and variant
            # rendered the identical user prompt there, compare their ordered selections.
            n = same_prompt = same_sel = same_set = same_top1 = 0
            kept_a, kept_b = [], []
            for qid in ids:
                ra, rb = first_rank_state(base_res, qid), first_rank_state(var_res, qid)
                if not ra or not rb:
                    continue
                n += 1
                if ra[0] == rb[0]:
                    same_prompt += 1
                    same_sel += ra[1] == rb[1]
                    same_set += set(ra[1]) == set(rb[1])
                    same_top1 += bool(ra[1]) and bool(rb[1]) and ra[1][0] == rb[1][0]
                    kept_a.append(len(ra[1]))
                    kept_b.append(len(rb[1]))
            print(f"     root states {n}, identical user prompt {same_prompt}; ordered selection identical "
                  f"{100 * same_sel / max(same_prompt, 1):.1f}%, same set {100 * same_set / max(same_prompt, 1):.1f}%; "
                  f"kept relations {np.mean(kept_a):.2f} -> {np.mean(kept_b):.2f}")
            row.update({"root_states": n, "root_identical_prompt": same_prompt,
                        "root_same_ordered_pct": 100 * same_sel / max(same_prompt, 1),
                        "root_same_set_pct": 100 * same_set / max(same_prompt, 1),
                        "root_same_top1_pct": 100 * same_top1 / max(same_prompt, 1),
                        "root_kept_base": float(np.mean(kept_a)), "root_kept_variant": float(np.mean(kept_b))})
            if variant == "PoG-Rank-Cache":
                # Two separately executed runs of PoG's unchanged ranking prompt: the cross-run
                # sampling reference for root-selection agreement (no CoR equivalent exists).
                root_reference[dataset] = row["root_same_ordered_pct"]
            row["root_same_ordered_reference_pct"] = root_reference[dataset]
            row["root_reference_source"] = "PoG-Rank-Cache vs PoG (unchanged PoG ranking prompt)"
            # Descriptive: concentration of the change in relation_rank call counts (paired per question).
            # rank_calls_added_top5_questions = sum of the five largest per-question increases.
            row["rank_calls_added_net"] = float(d_rank.sum())
            row["rank_calls_added_top5_questions"] = float(d_rank[:5].sum())
            out_rows.append(row)
            sys.stdout.flush()
    write_rows(os.path.join(args.out, "variant_deltas.csv"), out_rows)


# ---------------------------------------------------------------- energy tests

ENERGY_TEST_ALPHA = 0.05
EXPECTED_N = {"webqsp": 1639, "cwq": 3520}


def cmd_energy_tests(args):
    """One-sided paired energy-reduction test for each of the six intervention-dataset comparisons."""
    rows = []
    for variant in ("PoG-Rank-Score-Stop", "CoR-Rank-Compact", "PoG-Rank-Cache"):
        for dataset in ("webqsp", "cwq"):
            base = BASELINE_OF[variant]
            A = load_energy(run_entry(base, dataset)[2])
            B = load_energy(run_entry(variant, dataset)[2])
            if set(A) != set(B) or len(A) != EXPECTED_N[dataset]:
                sys.exit(f"{variant} vs {base} {dataset}: question sets differ or n != {EXPECTED_N[dataset]} "
                         f"(baseline {len(A)}, intervention {len(B)}, shared {len(set(A) & set(B))})")
            ids = sorted(A)
            a = np.array([A[i][0] for i in ids])
            b = np.array([B[i][0] for i in ids])
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                sys.exit(f"{variant} vs {base} {dataset}: missing trajectory energy")
            est, lo, hi = paired_delta_e_bootstrap(a, b)
            pct, pct_lo, pct_hi = paired_ratio_bootstrap(a, b)
            _, p = pb.paired_reduction_test(a, b, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED)
            if np.sign(est) != np.sign(pct):
                sys.exit(f"{variant} vs {base} {dataset}: dE and percentage change disagree in sign")
            r = {"intervention": variant, "baseline": base, "dataset": dataset, "n": len(ids),
                 "wh_per_q_base": float(a.mean() / J_PER_WH), "wh_per_q_intervention": float(b.mean() / J_PER_WH),
                 "delta_e_wh_per_q": est, "delta_e_ci95_low": lo, "delta_e_ci95_high": hi,
                 "p_one_sided": p, "alpha": ENERGY_TEST_ALPHA, "reject_h0": p <= ENERGY_TEST_ALPHA,
                 "energy_pct_change": pct, "energy_pct_change_ci95_low": pct_lo,
                 "energy_pct_change_ci95_high": pct_hi,
                 "bootstrap_resamples": BOOTSTRAP_REPS, "bootstrap_seed": BOOTSTRAP_SEED}
            rows.append(r)
            print(f"{variant:20s} {dataset:6s} n={r['n']} dE {est:+.4f} Wh/q [{lo:+.4f}, {hi:+.4f}] "
                  f"p={p:.4f} {'reject H0' if r['reject_h0'] else 'retain H0'} "
                  f"(descriptive change {pct:+.2f}% [{pct_lo:+.2f}, {pct_hi:+.2f}])")
    write_rows(os.path.join(args.out, "energy_reduction_tests.csv"), rows)


# ---------------------------------------------------------------- paper numbers

BASELINES = ("PoG", "ToG", "CoR")
DATASETS = ("webqsp", "cwq")
COR_STATE_CAP = 15  # CoR DFS-state bins: exact counts 2..14, then a pooled 15+ bin


def paired_bootstrap(a, b, stat):
    """stat(a, b) with a paired percentile bootstrap over questions (paper_bootstrap.paired).

    stat is vectorised: arrays of shape (k, n) -> k values."""
    return pb.paired(a, b, stat, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED)


def mean_ratio(a, b):
    """mean(b) / mean(a), the reported energy ratio."""
    return pb.mean_ratio(a, b)


def mean_diff_pts(a, b):
    """100 x (mean(b) - mean(a)): F1 difference in points."""
    return 100 * pb.mean_diff(a, b)


def write_rows(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {len(rows)} rows to {path}")


def load_table(path):
    if not os.path.exists(path):
        sys.exit(f"{path} not found; run the per-question subcommand first")
    table = defaultdict(dict)
    with open(path) as f:
        for r in csv.DictReader(f):
            table[(r["system"], r["dataset"])][r["question_id"]] = r
    return table


def col(rows, name):
    return np.array([float(r[name] or 0) for r in rows])


def cmd_paper_numbers(args):
    """Cross-system comparisons, Pareto status and trajectory-growth tables (audit 16 A2)."""
    table = load_table(args.table)
    with open(args.summary) as f:
        summary = {(s["system"], s["dataset"]): s for s in json.load(f)["runs"]}
    sys.path.insert(0, HERE)
    import thesis_figures  # Table 1 per-system marginal bootstrap (paper_bootstrap convention)

    # Per-system baseline rows (Table 1) and paired cross-system comparisons (Section 4.1).
    systems, pairs = [], []
    for ds in DATASETS:
        E, F1 = {}, {}
        for s in BASELINES:
            rows = list(table[(s, ds)].values())
            e = col(rows, "trajectory_gpu_wh")
            lo, hi = thesis_figures.bootstrap_ci(list(e), statistics.mean)
            f_lo, f_hi = thesis_figures.bootstrap_ci(list(100 * col(rows, "f1")), statistics.mean)
            rs = summary[(s, ds)]
            E[s], F1[s] = e.mean(), rs["F1"]
            systems.append({"dataset": ds, "system": s, "n": len(rows), "f1": rs["F1"],
                            "f1_ci_low": f_lo, "f1_ci_high": f_hi, "hit1": rs["H1"],
                            "precision": rs["P"], "recall": rs["R"], "gpu_wh_per_q": float(e.mean()),
                            "gpu_wh_ci_low": lo, "gpu_wh_ci_high": hi, "gpu_wh_total": float(e.sum()),
                            "llm_calls_per_q": float(col(rows, "llm_calls").mean()),
                            "input_tokens_per_q": float(col(rows, "input_tokens").mean()),
                            "output_tokens_per_q": float(col(rows, "output_tokens").mean()),
                            "fallback_pct": rs["fallback_pct"], "kgr_dagger": rs["KGR_dagger"]})
        cheapest = min(BASELINES, key=lambda s: E[s])
        for r in systems[-3:]:
            r["ratio_to_lowest_energy"] = float(E[r["system"]] / E[cheapest])
            r["lowest_energy_system"] = cheapest
        stats = {}
        for a_sys, b_sys in (("PoG", "ToG"), ("CoR", "ToG"), ("PoG", "CoR")):
            ids = sorted(set(table[(a_sys, ds)]) & set(table[(b_sys, ds)]))
            A = [table[(a_sys, ds)][i] for i in ids]
            B = [table[(b_sys, ds)][i] for i in ids]
            er = paired_bootstrap(col(A, "trajectory_gpu_wh"), col(B, "trajectory_gpu_wh"), mean_ratio)
            fd = paired_bootstrap(col(A, "f1"), col(B, "f1"), mean_diff_pts)
            stats[(a_sys, b_sys)] = (er, fd)
            pairs.append({"dataset": ds, "comparison": f"{b_sys}/{a_sys}", "n_paired": len(ids),
                          "energy_ratio": er[0], "energy_ratio_ci_low": er[1], "energy_ratio_ci_high": er[2],
                          "f1_diff_pts": fd[0], "f1_diff_ci_low": fd[1], "f1_diff_ci_high": fd[2],
                          "energy_resolved": er[1] > 1 or er[2] < 1, "f1_resolved": fd[1] > 0 or fd[2] < 0})
        # Pareto: x dominates y on point estimates if it is no worse on both axes and better on one;
        # "resolved" additionally needs every strict inequality to be backed by a CI that excludes 0/1.
        for p in pairs[-3:]:
            b_sys, a_sys = p["comparison"].split("/")
            er, fd = stats[(a_sys, b_sys)]
            lower_e = "b" if er[0] < 1 else "a"       # which side spends less
            higher_f = "b" if fd[0] > 0 else "a"      # which side scores higher
            if lower_e == higher_f:
                dom = b_sys if lower_e == "b" else a_sys
                p["point_dominance"] = f"{dom} dominates {a_sys if dom == b_sys else b_sys}"
                p["dominance_resolved_energy"] = p["energy_resolved"]
                p["dominance_resolved_f1"] = p["f1_resolved"]
            else:
                p["point_dominance"] = "mutually non-dominated"
                p["dominance_resolved_energy"] = ""
                p["dominance_resolved_f1"] = ""
        for r in systems[-3:]:
            dominators = [p["point_dominance"].split(" dominates ")[0] for p in pairs[-3:]
                          if p["point_dominance"].endswith(f"dominates {r['system']}")]
            r["pareto_frontier"] = not dominators
            r["dominated_by"] = ";".join(sorted(dominators))
            r["dominated_by_resolved_both_axes"] = ";".join(sorted(
                d for d in dominators for p in pairs[-3:]
                if p["point_dominance"] == f"{d} dominates {r['system']}"
                and p["dominance_resolved_energy"] and p["dominance_resolved_f1"]))
    write_rows(os.path.join(args.out, "baseline_systems.csv"), systems)
    write_rows(os.path.join(args.out, "cross_system_comparisons.csv"), pairs)
    for p in pairs:
        print(f"  {p['dataset']:6s} {p['comparison']:8s} E {p['energy_ratio']:.3f} [{p['energy_ratio_ci_low']:.3f},"
              f"{p['energy_ratio_ci_high']:.3f}]  F1 {p['f1_diff_pts']:+.2f} [{p['f1_diff_ci_low']:+.2f},"
              f"{p['f1_diff_ci_high']:+.2f}]  {p['point_dominance']}"
              + (f" (resolved: energy {p['dominance_resolved_energy']}, F1 {p['dominance_resolved_f1']})"
                 if "non" not in p["point_dominance"] else ""))
    frontier_ok = all((r["system"] == "ToG") != r["pareto_frontier"] for r in systems)
    print("canonical Pareto wording holds:" if frontier_ok else "WARNING: canonical Pareto wording does NOT hold:",
          "No single paradigm dominates the entire frontier. ToG is Pareto-dominated on both datasets; "
          "PoG and CoR remain mutually non-dominated.")

    # Trajectory growth (Section 4.3): per architecture-specific iteration count.
    growth, models = [], {}
    for ds in DATASETS:
        for s in BASELINES:
            rows = list(table[(s, ds)].values())
            bins = defaultdict(list)
            for r in rows:
                it = int(r["max_iteration"]) + 1  # count, not the 0-based index
                bins[min(it, COR_STATE_CAP) if s == "CoR" else it].append(r)
            unit = {"CoR": "dfs_states", "PoG": "planning_plus_depth_rounds", "ToG": "depth_rounds"}[s]
            for k in sorted(bins):
                B = bins[k]
                e, calls = col(B, "trajectory_gpu_wh"), col(B, "llm_calls")
                out = col(B, "output_tokens")
                growth.append({"dataset": ds, "system": s, "iteration_unit": unit, "iteration_count": k,
                               "bin_pooled_upward": s == "CoR" and k == COR_STATE_CAP, "n": len(B),
                               "median_wh": float(np.median(e)), "p25_wh": pct(e, 25), "p75_wh": pct(e, 75),
                               "mean_wh": float(e.mean()), "mean_llm_calls": float(calls.mean()),
                               "mean_input_tokens": float(col(B, "input_tokens").mean()),
                               "mean_output_tokens": float(out.mean()),
                               "wh_per_llm_call": float(e.sum() / calls.sum()),
                               "median_wh_per_llm_call": float(np.median(e[calls > 0] / calls[calls > 0])),
                               "j_per_output_token": float(e.sum() * J_PER_WH / out.sum())})
            it = col(rows, "max_iteration") + 1
            e = col(rows, "trajectory_gpu_wh")
            r2l, bl = r2_linear([it], e)
            r2q, bq = r2_linear([it, it ** 2], e)
            m = (it > 0) & (e > 0)
            rs = summary[(s, ds)]
            models[f"{s}/{ds}"] = {
                "iteration_unit": unit, "n": len(rows),
                "iterations_min": float(it.min()), "iterations_median": float(np.median(it)),
                "iterations_max": float(it.max()), "spearman_energy_iterations": spearman(it, e),
                "linear": {"intercept_wh": bl[0], "slope_wh_per_iteration": bl[1], "r2": r2l},
                "quadratic": {"coef": bq, "r2": r2q},
                "loglog_slope_descriptive_only": float(np.polyfit(np.log(it[m]), np.log(e[m]), 1)[0]),
                "position": {"dominant_operation": rs["position_dominant_op"]["label"],
                             "dominant_op_median_wh_by_llm_position": rs["position_dominant_op"]["by_pos"],
                             "all_llm_median_wh_by_llm_position": rs["position"],
                             "spearman_position_vs": rs["position_spearman"],
                             "note": "LLM-call position within the question; positions >= 15 pooled"}}
    write_rows(os.path.join(args.out, "trajectory_growth.csv"), growth)
    path = os.path.join(args.out, "trajectory_growth_models.json")
    with open(path, "w") as f:
        json.dump(models, f, indent=1)
    print(f"wrote {len(models)} models to {path}")
    for k, v in models.items():
        print(f"  {k:10s} slope {v['linear']['slope_wh_per_iteration']:.3f} Wh/it  R2 lin {v['linear']['r2']:.3f} "
              f"quad {v['quadratic']['r2']:.3f}  loglog {v['loglog_slope_descriptive_only']:.2f}  "
              f"pos-rho {v['position']['spearman_position_vs']['energy']:+.2f}")


# ---------------------------------------------------------------- compact mediation

def bootstrap_mean(v):
    """Mean of v (paired per-question deltas) with a percentile bootstrap CI over questions."""
    v = np.asarray(v, float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    return pb.one_sample(v, pb.mean, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED)


def cmd_compact_mediation(args):
    """Behavioural-chain evidence for CoR-Rank-Compact, paired per question.

    Chain tested: compact prompt -> different/broader root relation selection ->
    more downstream search -> more energy -> lower F1. Associational only: each
    per-question delta also carries run-to-run sampling noise, and CoR has no
    repeated baseline, so no per-question noise reference exists.
    """
    if not os.path.exists(args.table):
        sys.exit(f"{args.table} not found; run the per-question subcommand first")
    table = defaultdict(dict)
    with open(args.table) as f:
        for r in csv.DictReader(f):
            table[(r["system"], r["dataset"])][r["question_id"]] = r
    outcomes = ("rank_calls", "reason_calls", "llm_calls", "states", "input_tokens", "output_tokens",
                "trajectory_gpu_wh", "f1")
    rows_out, strata_rows = [], []
    for dataset in ("webqsp", "cwq"):
        _, _, _, base_res = run_entry("CoR", dataset)
        _, _, _, var_res = run_entry("CoR-Rank-Compact", dataset)
        PA, PB = table[("CoR", dataset)], table[("CoR-Rank-Compact", dataset)]
        rows = []
        for qid in sorted(set(PA) & set(PB)):
            sa, sb = rank_steps(base_res, qid), rank_steps(var_res, qid)
            if not sa or not sb or sa[0].get("prompt") != sb[0].get("prompt"):
                continue
            ra = parsed_selection(sa[0], with_direction=False) or ()
            rb = parsed_selection(sb[0], with_direction=False) or ()
            ka = [len(parsed_selection(s, with_direction=False) or ()) for s in sa]
            kb = [len(parsed_selection(s, with_direction=False) or ()) for s in sb]
            row = {"dataset": dataset, "question_id": qid,
                   "root_kept_base": len(ra), "root_kept_compact": len(rb),
                   "d_root_kept": len(rb) - len(ra),
                   "root_same_ordered": int(ra == rb), "root_same_set": int(set(ra) == set(rb)),
                   "root_same_top1": int(bool(ra) and bool(rb) and ra[0] == rb[0]),
                   "d_mean_kept_per_rank_call": float(np.mean(kb)) - float(np.mean(ka))}
            for col in outcomes:
                src = "max_iteration" if col == "states" else col
                a, b = float(PA[qid][src] or 0), float(PB[qid][src] or 0)
                if col == "states":  # DFS states visited = 0-based max_iteration + 1
                    a, b = a + 1, b + 1
                row[f"base_{col}"], row[f"compact_{col}"], row[f"d_{col}"] = a, b, b - a
            rows.append(row)
        rows_out += rows
        n = len(rows)
        d = {col: np.array([r[f"d_{col}"] for r in rows]) for col in outcomes}
        total_dwh = d["trajectory_gpu_wh"].sum()
        print(f"\n=== CoR-Rank-Compact vs CoR, {dataset}: {n} questions with an identical root prompt")
        print(f"root kept relations {np.mean([r['root_kept_base'] for r in rows]):.2f} -> "
              f"{np.mean([r['root_kept_compact'] for r in rows]):.2f}; same ordered "
              f"{100 * np.mean([r['root_same_ordered'] for r in rows]):.1f}%, same set "
              f"{100 * np.mean([r['root_same_set'] for r in rows]):.1f}%, same top-1 "
              f"{100 * np.mean([r['root_same_top1'] for r in rows]):.1f}%")
        print(f"total delta: {total_dwh:+.2f} Wh ({total_dwh / n:+.4f} Wh/q)")

        def report(name, mask):
            m = np.asarray(mask, bool)
            k = int(m.sum())
            if k == 0:
                print(f"  {name:28s} n=0")
                return
            parts = [f"  {name:28s} n={k:4d} ({100 * k / n:4.1f}%)  "
                     f"share of total dWh {100 * d['trajectory_gpu_wh'][m].sum() / total_dwh:+6.1f}%"]
            for col in outcomes:
                mean, lo, hi = bootstrap_mean(d[col][m])
                scale = 100 if col == "f1" else 1
                parts.append(f"      d_{col:18s} mean {scale * mean:+9.3f} [{scale * lo:+9.3f}, {scale * hi:+9.3f}]"
                             f"  median {scale * float(np.median(d[col][m])):+9.3f}"
                             f"  base mean {scale * np.mean([r[f'base_{col}'] for r, x in zip(rows, m) if x]):9.3f}")
            print("\n".join(parts))

        dk = np.array([r["d_root_kept"] for r in rows])
        print("-- stratified by change in root kept relations (compact - base)")
        report("compact kept MORE", dk > 0)
        report("same number", dk == 0)
        report("compact kept FEWER", dk < 0)
        print("-- stratified by root selection identity")
        same = np.array([r["root_same_ordered"] for r in rows], bool)
        top1 = np.array([r["root_same_top1"] for r in rows], bool)
        report("identical ordered selection", same)
        report("same top-1, rest differs", top1 & ~same)
        report("different top-1", ~top1)
        # Persisted strata (Section 4.7 / appendix figure): one-way and top-1 x breadth cross-tab.
        breadth = {"kept_more": dk > 0, "same_number": dk == 0, "kept_fewer": dk < 0}
        top = {"identical_ordered": same, "same_top1_rest_differs": top1 & ~same, "different_top1": ~top1}
        strata = [("breadth", k, m) for k, m in breadth.items()] + [("root_identity", k, m) for k, m in top.items()]
        strata += [("top1_x_breadth", f"{t}_{b}", tm & bm) for t, tm in (("same_top1", top1), ("different_top1", ~top1))
                   for b, bm in breadth.items()]
        strata.append(("all", "all", np.ones(n, bool)))
        for family, name, m in strata:
            k = int(m.sum())
            srow = {"dataset": dataset, "family": family, "stratum": name, "n": k, "pct_of_questions": 100 * k / n,
                    "share_of_total_d_wh_pct": 100 * float(d["trajectory_gpu_wh"][m].sum()) / total_dwh,
                    "f1_pts_contribution_to_total": 100 * float(d["f1"][m].sum()) / n}
            for c in ("trajectory_gpu_wh", "states", "reason_calls", "rank_calls", "f1"):
                mean, lo, hi = bootstrap_mean(d[c][m])
                scale = 100 if c == "f1" else 1
                srow.update({f"d_{c}_mean": scale * mean, f"d_{c}_ci_low": scale * lo, f"d_{c}_ci_high": scale * hi})
            strata_rows.append(srow)
        print("-- Spearman rho of breadth change vs downstream deltas (all questions)")
        dmk = np.array([r["d_mean_kept_per_rank_call"] for r in rows])
        for col in outcomes:
            print(f"  d_{col:18s} vs d_root_kept {spearman(dk, d[col]):+.3f}   "
                  f"vs d_mean_kept/rank call {spearman(dmk, d[col]):+.3f}")
        print("-- Spearman rho along the chain")
        for x, y in (("states", "trajectory_gpu_wh"), ("reason_calls", "trajectory_gpu_wh"),
                     ("input_tokens", "trajectory_gpu_wh"), ("states", "f1"), ("trajectory_gpu_wh", "f1")):
            print(f"  d_{x} vs d_{y}: {spearman(d[x], d[y]):+.3f}")
        sys.stdout.flush()
    out = os.path.join(args.out, "compact_mediation.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print(f"\nwrote {len(rows_out)} paired rows to {out}")
    write_rows(os.path.join(args.out, "compact_mediation_strata.csv"), strata_rows)


# ---------------------------------------------------------------- hypothesis tests

def _depth_groups(system, dataset):
    """Scoreable questions of a frozen baseline run split into deepest-observed vs shallower
    (CoR depth-0 fallback-only exits excluded), as 0/1 fully-correct indicators."""
    import correctness_coverage_analysis as cca
    entry = next(r for r in cca.RUNS if r[0] == system and r[1] == dataset)
    rows = [r for r in cca.load_run(*entry) if not r["empty_gold"]]
    if system == "CoR":
        rows = [r for r in rows if r["max_depth"] >= 1]
    deepest = max(r["max_depth"] for r in rows)
    fc = lambda g: np.array([1.0 if r["f1"] == 1.0 else 0.0 for r in g])
    return (deepest, fc([r for r in rows if r["max_depth"] < deepest]),
            fc([r for r in rows if r["max_depth"] == deepest]))


def cmd_hypothesis_tests(args):
    """Two-sided unadjusted studentized-bootstrap tests for the Section 4.1, 4.3 and 4.4 claims."""
    table = load_table(args.table)
    existing = {(r["dataset"], r["comparison"]): r
                for r in csv.DictReader(open(os.path.join(args.out, "cross_system_comparisons.csv")))}
    common = {"bootstrap_resamples": BOOTSTRAP_REPS, "bootstrap_seed": BOOTSTRAP_SEED, "adjustment": "none"}
    rows = []
    for ds in DATASETS:
        for a_sys, b_sys in (("PoG", "ToG"), ("CoR", "ToG"), ("PoG", "CoR")):
            ids = sorted(set(table[(a_sys, ds)]) & set(table[(b_sys, ds)]))
            A = [table[(a_sys, ds)][i] for i in ids]
            B = [table[(b_sys, ds)][i] for i in ids]
            ex = existing[(ds, f"{b_sys}/{a_sys}")]
            for metric, name, stat, unit, key in (
                    ("trajectory_gpu_wh", "mean trajectory GPU energy", mean_ratio, "ratio", ("energy_ratio", "energy_ratio_ci_low", "energy_ratio_ci_high")),
                    ("f1", "mean F1", mean_diff_pts, "pts", ("f1_diff_pts", "f1_diff_ci_low", "f1_diff_ci_high"))):
                a, b = col(A, metric), col(B, metric)
                est, lo, hi = paired_bootstrap(a, b, stat)
                old = [float(ex[k]) for k in key]
                if not np.allclose([est, lo, hi], old, rtol=1e-4, atol=1e-6):
                    sys.exit(f"{ds} {b_sys}/{a_sys} {metric}: estimate/CI differ from cross_system_comparisons.csv")
                t, p = pb.paired_mean_test(a, b, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED)
                rows.append({"section": "4.1", "dataset": ds, "comparison": f"{b_sys} vs {a_sys}",
                             "metric": name, "design": "paired", "effect": f"{b_sys}/{a_sys} {unit}",
                             "n": len(ids), "estimate": est, "ci_low": lo, "ci_high": hi,
                             "t_observed": t, "p_two_sided": p, **common})
    for system in BASELINES:
        deepest, shallow, deep = _depth_groups(system, "webqsp")
        est = 100 * (deep.mean() - shallow.mean())
        r = pb.two_sample({"x": shallow}, {"x": deep}, {"fc": (lambda x: x.mean(axis=-1), ("x",))},
                          reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED)["fc"]
        t, p = pb.two_sample_mean_test(shallow, deep, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED)
        rows.append({"section": "4.3", "dataset": "webqsp", "comparison": f"{system} depth {deepest} vs shallower",
                     "metric": "fully-correct rate", "design": "two-sample", "effect": "deepest - shallower pts",
                     "n": f"{len(deep)}/{len(shallow)}", "estimate": est, "ci_low": 100 * r[0], "ci_high": 100 * r[1],
                     "t_observed": t, "p_two_sided": p, **common})
    # Section 4.4 / Figure 4: not-fully-correct vs fully-correct mean trajectory GPU energy, using
    # correctness_coverage_analysis's groups (empty-gold questions excluded) and its published summary.
    import correctness_coverage_analysis as cca
    summ = {(r["dataset"], r["system"]): r for r in csv.DictReader(open(
        os.path.join(ROOT, "results/tables/correctness_coverage/correctness_energy_summary.csv")))
        if r["stratum"] == "all_scoreable"}
    for ds in DATASETS:
        for system in BASELINES:
            run = next(r for r in cca.RUNS if r[0] == system and r[1] == ds)
            scoreable = [r for r in cca.load_run(*run) if r["group"] != cca.EMPTY]
            fc = np.array([r["gpu_j"] for r in scoreable if r["group"] == cca.FC]) / cca.J_PER_WH
            nfc = np.array([r["gpu_j"] for r in scoreable if r["group"] == cca.NFC]) / cca.J_PER_WH
            ratio = pb.two_sample({"x": fc}, {"x": nfc}, {"m": (lambda x: x.mean(axis=-1), ("x",))},
                                  reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED)["m"]
            est = nfc.mean() / fc.mean()
            ex = summ[(ds, system)]
            old = [float(ex[k]) for k in ("mean_ratio_nfc_over_fc", "ratio_ci_low", "ratio_ci_high")]
            if (len(fc), len(nfc)) != (int(ex["n_fully_correct"]), int(ex["n_not_fully_correct"])) \
                    or not np.allclose([est, ratio[2], ratio[3]], old, rtol=1e-4, atol=1e-6):
                sys.exit(f"{ds} {system}: Figure 4 ratio/CI/group sizes differ from correctness_energy_summary.csv")
            t, p = pb.two_sample_mean_test(fc, nfc, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED)
            rows.append({"section": "4.4", "dataset": ds, "comparison": f"{system} not fully correct vs fully correct",
                         "metric": "mean trajectory GPU energy", "design": "two-sample", "effect": "NFC/FC ratio",
                         "n": f"{len(nfc)}/{len(fc)}", "estimate": est, "ci_low": ratio[2], "ci_high": ratio[3],
                         "t_observed": t, "p_two_sided": p, **common})
    for r in rows:
        print(f"{r['section']} {r['dataset']:6s} {r['comparison']:24s} {r['metric']:28s} n={r['n']!s:10s} "
              f"{r['estimate']:+9.3f} [{r['ci_low']:+8.3f}, {r['ci_high']:+8.3f}] t={r['t_observed']:+7.2f} "
              f"p={r['p_two_sided']:.3g}")
    write_rows(os.path.join(args.out, "hypothesis_tests.csv"), rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("per-question")
    p.add_argument("--out", default=os.path.join(ROOT, "results/analysis/c2_paper"))
    p.set_defaults(func=cmd_per_question)
    p = sub.add_parser("rank-repeats")
    p.add_argument("--out", default=os.path.join(ROOT, "results/analysis/c2_paper"))
    p.set_defaults(func=cmd_rank_repeats)
    p = sub.add_parser("variant-deltas")
    p.add_argument("--table", default=os.path.join(ROOT, "results/analysis/c2_paper/per_question.csv"))
    p.add_argument("--summary", default=os.path.join(ROOT, "results/analysis/c2_paper/run_summary.json"))
    p.add_argument("--out", default=os.path.join(ROOT, "results/analysis/c2_paper"))
    p.set_defaults(func=cmd_variant_deltas)
    p = sub.add_parser("energy-tests")
    p.add_argument("--out", default=os.path.join(ROOT, "results/analysis/c2_paper"))
    p.set_defaults(func=cmd_energy_tests)
    p = sub.add_parser("paper-numbers")
    p.add_argument("--table", default=os.path.join(ROOT, "results/analysis/c2_paper/per_question.csv"))
    p.add_argument("--summary", default=os.path.join(ROOT, "results/analysis/c2_paper/run_summary.json"))
    p.add_argument("--out", default=os.path.join(ROOT, "results/analysis/c2_paper"))
    p.set_defaults(func=cmd_paper_numbers)
    p = sub.add_parser("compact-mediation")
    p.add_argument("--table", default=os.path.join(ROOT, "results/analysis/c2_paper/per_question.csv"))
    p.add_argument("--out", default=os.path.join(ROOT, "results/analysis/c2_paper"))
    p.set_defaults(func=cmd_compact_mediation)
    p = sub.add_parser("hypothesis-tests")
    p.add_argument("--table", default=os.path.join(ROOT, "results/analysis/c2_paper/per_question.csv"))
    p.add_argument("--out", default=os.path.join(ROOT, "results/analysis/c2_paper"))
    p.set_defaults(func=cmd_hypothesis_tests)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
