"""Correctness vs trajectory energy, fallback cost, graph coverage and root candidates.

Analysis-only re-audit (2026-11-04) of the older correctness-energy tables
(`measurement/correctness_energy.py`, `results/tables/cross_dataset/
cross_dataset_correctness_energy.csv`) on the six frozen C2 baselines that the
paper uses (`c2_paper_analysis.RUNS[:6]`), plus the gold-entity graph-coverage
diagnostic and the root candidate-generation oracle.

    python measurement/correctness_coverage_analysis.py [core|mechanisms|forest|three-way|all] \
        [--out results/tables/correctness_coverage] \
        [--fig results/figures/correctness_coverage] \
        [--forest-path results/figures/c2_paper/fig4_correctness_energy.pdf]

Stages: `core` (default) writes the Part A-D tables; `mechanisms` writes the
supporting mechanism tables (search_depth_outcome, correctness_energy_by_fallback,
pog_repeat_rank_calls, tog_entity_prune_discards); `forest` draws the paper's
correctness-energy forest figure from correctness_energy_summary.csv;
`three-way` writes the fully correct / partially correct / zero-F1 tables
(correctness_energy_threeway{,_pairwise,_pattern,_fallback_reasons}.csv,
correctness_energy_continuous.csv) and the appendix candidate figure
fig_threeway_correctness_energy.{pdf,png}. It does not touch Figure 4.

Three-way   fully correct F1 == 1, partially correct 0 < F1 < 1, zero-F1
            F1 == 0; empty-gold questions are a fourth, separate group. Pairwise
            comparisons (partial/full, zero/full, zero/partial, and zero vs
            F1 > 0 for the older claim) use the two-sample bootstrap below with
            all statistics of one comparison on shared resamples. Groups with
            n < 20 get point estimates only. Strata: all, non_fallback,
            fallback_only. Spearman rho(F1, trajectory Wh) over scoreable
            questions, questions resampled jointly (one-sample bootstrap),
            same seed and resample count.

Needs `results/tables/correctness_coverage/gold_entity_presence.csv`, built by
`scripts/build_gold_entity_presence.py` against the local Virtuoso Freebase.
Nothing here queries the graph or changes a run artifact.

Definitions
-----------
Scoring     `export_outcomes.score` (the project's one evaluator; WebQSP best F1
            over official parses). Groups: fully correct F1 == 1, not fully
            correct F1 < 1. Questions whose gold is empty for the scorer
            (`empty_gold`, the 11 official WebQSP ones) are a separate group and
            never enter either side.
Energy      `trajectory_gpu_energy_j` from trajectory_summary.csv (NVML counter
            over the whole question), in Wh. CPU/DRAM were not measured.
Work        LLM / KG calls, tokens from events_attributed.jsonl; wall time,
            iterations (max_iteration + 1) and max traversal depth from
            trajectory_summary.csv. For CoR an iteration is one DFS state; for
            PoG / ToG it is one depth round.
J/out-token ratio of group totals: sum(trajectory GPU J) / sum(output tokens).
Fallback    a question with an event whose meta.fallback is true (always an
            llm:direct_answer event; exactly one per fallback question).
            "Before" share, attributed basis: GPU J of events ordered before the
            fallback event / all attributed GPU J of the question (the older
            fig4 definition). Trajectory basis: 1 - fallback-call J / trajectory J
            (an upper bound; unattributed gap energy cannot be ordered).
Bootstrap   two-sample percentile bootstrap over questions: each group resampled
            with replacement independently, 10,000 resamples, numpy
            default_rng(20261104), 2.5 / 97.5 percentiles. A difference is
            called resolved only if its CI excludes 0 (ratio CI excludes 1).
Root oracle a gold relation = any `ns:<relation>` token of the dataset's stored
            gold SPARQL (WebQSP: Parses[0], the only query in webqsp.json).
            Root candidates = every relation listed in the prompts of the
            question's root-depth llm:relation_rank calls (CoR depth 0, PoG/ToG
            depth 1), read from the step history (positional join to the rank
            events; counts checked). Available = candidates ∩ gold ≠ ∅;
            selected = the root rank replies' parsed selection ∩ gold ≠ ∅.
"""

import argparse
import ast
import collections
import csv
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import export_outcomes  # noqa: E402

J_PER_WH = 3600.0
SEED = 20261104
REPS = 10_000
CHUNK = 1_000

#: The six frozen C2 baselines (same entries as c2_paper_analysis.RUNS[:6]).
RUNS = [
	("PoG", "webqsp", "pog_webqsp_gemma4b_0905_0856", "results/pog/webqsp/gemma-3-4b-it"),
	("ToG", "webqsp", "tog_webqsp_gemma4b_0905_0856", "results/tog/webqsp/gemma-3-4b-it"),
	("CoR", "webqsp", "cor_webqsp_gemma4b_0905_0856", "results/cor/webqsp/gemma-3-4b-it"),
	("PoG", "cwq", "gemma4b_full_pog_cwq_0919_1646", "results/pog/cwq/gemma-3-4b-it"),
	("ToG", "cwq", "gemma4b_full_tog_cwq_0918_2049", "results/tog/cwq/gemma-3-4b-it"),
	("CoR", "cwq", "gemma4b_full_cor_cwq_0917_0031", "results/cor/cwq/gemma-3-4b-it"),
]
N_QUESTIONS = {"webqsp": 1639, "cwq": 3520}
ROOT_DEPTH = {"PoG": 1, "ToG": 1, "CoR": 0}
GOLD_SPARQL = {"webqsp": "datasets/webqsp/webqsp.json", "cwq": "datasets/cwq/cwq.json"}

FC, NFC, EMPTY = "fully_correct", "not_fully_correct", "empty_gold"
ROLE = {"llm:relation_rank": "rank", "llm:reason": "reason", "llm:direct_answer": "direct_answer",
        "llm:entity_prune": "prune_filter", "llm:answer_filter": "prune_filter",
        "llm:reverse_entity_select": "prune_filter"}
ROLES = ("rank", "reason", "prune_filter", "direct_answer", "other_llm")

GOLD_REL_RE = re.compile(r"ns:([A-Za-z_][\w]*(?:\.[\w]+)+)")
MID_RE = re.compile(r"^[mg]\.[0-9a-z_]+$")


# ------------------------------------------------------------------ statistics

def group_of(f1, empty_gold):
	"""fully_correct / not_fully_correct / empty_gold for one scored question."""
	if empty_gold:
		return EMPTY
	return FC if f1 == 1.0 else NFC


def bootstrap_two_sample(a, b, stat, reps=REPS, seed=SEED):
	"""95% percentile CI of stat(b) - stat(a) and stat(b) / stat(a).

	a, b: 1-D arrays (or tuples of arrays sharing a length, for ratio-of-totals
	statistics); each group is resampled with replacement on its own.
	"""
	a = a if isinstance(a, tuple) else (a,)
	b = b if isinstance(b, tuple) else (b,)
	rng = np.random.default_rng(seed)
	na, nb = len(a[0]), len(b[0])
	diffs, ratios = [], []
	done = 0
	while done < reps:
		k = min(CHUNK, reps - done)
		ia = rng.integers(0, na, size=(k, na))
		ib = rng.integers(0, nb, size=(k, nb))
		sa = stat(*(x[ia] for x in a))
		sb = stat(*(x[ib] for x in b))
		diffs.append(sb - sa)
		ratios.append(sb / sa)
		done += k
	d, r = np.concatenate(diffs), np.concatenate(ratios)
	return (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)),
	        float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5)))


def mean_stat(x):
	return x.mean(axis=-1)


def ratio_of_totals(num, den):
	return num.sum(axis=-1) / den.sum(axis=-1)


def verdict(lo, hi, null=0.0):
	if lo > null:
		return "higher_when_not_fully_correct"
	if hi < null:
		return "lower_when_not_fully_correct"
	return "not_resolved"


# ------------------------------------------------------------------ loading

def read_events(run_dir):
	"""question_id -> per-question workload, fallback split, root rank calls."""
	q = collections.defaultdict(lambda: {"llm": 0, "kg": 0, "in": 0, "out": 0,
	                                     "roles": collections.Counter(), "events": []})
	with open(os.path.join(run_dir, "events_attributed.jsonl")) as f:
		for line in f:
			if not line.strip():
				continue
			e = json.loads(line)
			r = q[e["question_id"]]
			r["events"].append(e)
			if e["operation_type"] == "llm":
				r["llm"] += 1
				r["in"] += e.get("input_tokens") or 0
				r["out"] += e.get("output_tokens") or 0
				r["roles"][ROLE.get(e["operation_label"], "other_llm")] += 1
			elif e["operation_type"] == "kg":
				r["kg"] += 1
	for r in q.values():
		ev = sorted(r.pop("events"), key=lambda e: e["step_index"])
		r["rank_depths"] = [e.get("traversal_depth") for e in ev
		                    if e["operation_label"] == "llm:relation_rank"]
		marks = [i for i, e in enumerate(ev) if (e.get("meta") or {}).get("fallback") is True]
		r["fallback_reason"] = None
		if marks:
			if len(marks) != 1:
				raise SystemExit(f"{run_dir}: {len(marks)} fallback events in one question")
			i = marks[0]
			g = lambda xs: sum(x.get("gpu_energy_j") or 0.0 for x in xs)  # noqa: E731
			r["fallback_reason"] = ev[i]["meta"].get("fallback_reason") or "(unlabelled)"
			r["fb_before_j"], r["fb_in_j"], r["fb_after_j"] = g(ev[:i]), g([ev[i]]), g(ev[i + 1:])
	return q


def load_run(system, dataset, run, resdir):
	rd = os.path.join(ROOT, "measurement", "runs", run)
	with open(os.path.join(rd, "trajectory_summary.csv")) as f:
		traj = {r["question_id"]: r for r in csv.DictReader(f)}
	scored = {r["question_id"]: r for r in
	          export_outcomes.score(os.path.join(ROOT, resdir, "predict.jsonl"), dataset, system)}
	events = read_events(rd)
	if set(traj) != set(scored) or len(traj) != N_QUESTIONS[dataset]:
		raise SystemExit(f"{system}/{dataset}: question sets differ (traj {len(traj)}, scored {len(scored)})")
	rows = []
	for qid, t in traj.items():
		s, e = scored[qid], events.get(qid)
		if e is None or not t["trajectory_gpu_energy_j"]:
			raise SystemExit(f"{system}/{dataset}/{qid}: missing events or trajectory energy")
		row = {
			"system": system, "dataset": dataset, "question_id": qid,
			"f1": float(s["f1"]), "hit1": int(s["hit1"]), "empty_gold": bool(s["empty_gold"]),
			"gpu_j": float(t["trajectory_gpu_energy_j"]),
			"wall_s": float(t["trajectory_wall_s"]),
			"iterations": (int(t["max_iteration"]) + 1) if t["max_iteration"] not in ("", None) else 0,
			"max_depth": int(t["max_traversal_depth"]) if t["max_traversal_depth"] not in ("", None) else 0,
			"llm_calls": e["llm"], "kg_calls": e["kg"],
			"input_tokens": e["in"], "output_tokens": e["out"],
			"fallback_reason": e["fallback_reason"],
			"fb_before_j": e.get("fb_before_j"), "fb_in_j": e.get("fb_in_j"),
			"fb_after_j": e.get("fb_after_j"),
			"rank_depths": e["rank_depths"],
		}
		for role in ROLES:
			row[f"{role}_calls"] = e["roles"][role]
		row["group"] = group_of(row["f1"], row["empty_gold"])
		rows.append(row)
	return rows


def check_against_per_question(rows, path):
	"""Count disagreements with the canonical c2_paper per_question.csv (if present)."""
	if not os.path.exists(path):
		return None
	ref = {}
	with open(path) as f:
		for r in csv.DictReader(f):
			ref[(r["system"], r["dataset"], r["question_id"])] = r
	bad = 0
	for r in rows:
		p = ref.get((r["system"], r["dataset"], r["question_id"]))
		if (p is None or abs(float(p["trajectory_gpu_wh"]) * J_PER_WH - r["gpu_j"]) > 1e-6
				or abs(float(p["f1"]) - r["f1"]) > 1e-12 or int(p["llm_calls"]) != r["llm_calls"]
				or int(p["output_tokens"]) != r["output_tokens"] or int(p["kg_calls"]) != r["kg_calls"]
				or float(p["wall_s"]) != r["wall_s"]):
			bad += 1
	return bad


# ------------------------------------------------------------------ Part A / C

def median_stat(x):
	return np.median(x, axis=-1)


def compare(rows, label, n_empty_excluded=0):
	"""One summary row: fully correct vs not fully correct within `rows`.

	Empty-gold questions never enter either side; `n_empty_excluded` only
	records how many were set aside before this comparison.
	"""
	a = [r for r in rows if r["group"] == FC]
	b = [r for r in rows if r["group"] == NFC]
	out = {"stratum": label, "n_fully_correct": len(a), "n_not_fully_correct": len(b),
	       "n_empty_gold_excluded": n_empty_excluded}
	if not a or not b:
		return out
	ea = np.array([r["gpu_j"] for r in a]) / J_PER_WH
	eb = np.array([r["gpu_j"] for r in b]) / J_PER_WH
	oa = np.array([r["output_tokens"] for r in a], float)
	ob = np.array([r["output_tokens"] for r in b], float)
	lo, hi, rlo, rhi = bootstrap_two_sample(ea, eb, mean_stat)
	mlo, mhi, mrlo, mrhi = bootstrap_two_sample(ea, eb, median_stat)
	tlo, thi, _, _ = bootstrap_two_sample(oa, ob, mean_stat)
	jlo, jhi, jrlo, jrhi = bootstrap_two_sample((ea * J_PER_WH, oa), (eb * J_PER_WH, ob), ratio_of_totals)
	jpt_a, jpt_b = ea.sum() * J_PER_WH / oa.sum(), eb.sum() * J_PER_WH / ob.sum()
	out.update({
		"fc_mean_wh": ea.mean(), "fc_median_wh": float(np.median(ea)),
		"nfc_mean_wh": eb.mean(), "nfc_median_wh": float(np.median(eb)),
		"mean_ratio_nfc_over_fc": eb.mean() / ea.mean(), "ratio_ci_low": rlo, "ratio_ci_high": rhi,
		"median_ratio_nfc_over_fc": float(np.median(eb) / np.median(ea)),
		"median_ratio_ci_low": mrlo, "median_ratio_ci_high": mrhi,
		"mean_diff_wh": eb.mean() - ea.mean(), "diff_ci_low": lo, "diff_ci_high": hi,
		"energy_verdict": verdict(lo, hi),
		"median_diff_wh": float(np.median(eb) - np.median(ea)),
		"median_diff_ci_low": mlo, "median_diff_ci_high": mhi,
		"median_energy_verdict": verdict(mlo, mhi),
		"fc_mean_output_tokens": oa.mean(), "nfc_mean_output_tokens": ob.mean(),
		"output_tokens_ratio": ob.mean() / oa.mean(),
		"output_tokens_diff_ci_low": tlo, "output_tokens_diff_ci_high": thi,
		"output_tokens_verdict": verdict(tlo, thi),
		"fc_j_per_output_token": jpt_a, "nfc_j_per_output_token": jpt_b,
		"j_per_output_token_diff": jpt_b - jpt_a,
		"j_per_output_token_diff_ci_low": jlo, "j_per_output_token_diff_ci_high": jhi,
		"j_per_output_token_ratio": jpt_b / jpt_a,
		"j_per_output_token_ratio_ci_low": jrlo, "j_per_output_token_ratio_ci_high": jrhi,
		"j_per_output_token_verdict": verdict(jlo, jhi),
	})
	return out


def workload(rows, group):
	"""One workload row (means over the group's questions)."""
	g = [r for r in rows if r["group"] == group] if group else rows
	n = len(g)
	row = {"group": group or "all", "n": n}
	if not n:
		return row
	m = lambda k: float(np.mean([r[k] for r in g]))  # noqa: E731
	e = np.array([r["gpu_j"] for r in g])
	o = np.array([r["output_tokens"] for r in g], float)
	row.update({
		"mean_gpu_wh": e.mean() / J_PER_WH, "median_gpu_wh": float(np.median(e)) / J_PER_WH,
		"mean_input_tokens": m("input_tokens"), "mean_output_tokens": m("output_tokens"),
		"mean_llm_calls": m("llm_calls"),
		**{f"mean_{role}_calls": m(f"{role}_calls") for role in ROLES},
		"mean_kg_calls": m("kg_calls"), "mean_wall_s": m("wall_s"),
		"mean_iterations": m("iterations"), "mean_max_traversal_depth": m("max_depth"),
		"fallback_pct": 100.0 * sum(1 for r in g if r["fallback_reason"]) / n,
		"j_per_output_token": e.sum() / o.sum() if o.sum() else None,
		"mean_f1": m("f1"),
	})
	return row


def fallback_rows(rows):
	"""Per reason (and 'all'): count, outcome, energy, pre-fallback share."""
	fb = [r for r in rows if r["fallback_reason"]]
	out = []
	reasons = [x for x, _ in collections.Counter(r["fallback_reason"] for r in fb).most_common()]
	for reason in ["all"] + reasons:
		g = fb if reason == "all" else [r for r in fb if r["fallback_reason"] == reason]
		before = np.array([r["fb_before_j"] for r in g])
		inside = np.array([r["fb_in_j"] for r in g])
		after = np.array([r["fb_after_j"] for r in g])
		traj = np.array([r["gpu_j"] for r in g])
		attributed = before + inside + after
		scoreable = [r for r in g if not r["empty_gold"]]
		out.append({
			"fallback_reason": reason, "n": len(g),
			"pct_of_questions": 100.0 * len(g) / len(rows),
			"pct_of_fallbacks": 100.0 * len(g) / len(fb),
			"fully_correct_pct": 100.0 * sum(1 for r in scoreable if r["f1"] == 1.0) / len(scoreable)
			if scoreable else None,
			"mean_f1": float(np.mean([r["f1"] for r in scoreable])) if scoreable else None,
			"mean_gpu_wh": traj.mean() / J_PER_WH, "median_gpu_wh": float(np.median(traj)) / J_PER_WH,
			"mean_fallback_call_wh": inside.mean() / J_PER_WH,
			"pct_before_fallback_attributed": 100.0 * before.sum() / attributed.sum(),
			"pct_after_fallback_attributed": 100.0 * after.sum() / attributed.sum(),
			"median_q_pct_before_fallback_attributed": float(np.median(100.0 * before / attributed)),
			"pct_not_in_fallback_call_trajectory": 100.0 * (1 - inside.sum() / traj.sum()),
		})
	return out


# ------------------------------------------------------------------ Part D

def gold_relations(dataset):
	"""question_id -> set of relations in the stored gold SPARQL."""
	with open(os.path.join(ROOT, GOLD_SPARQL[dataset])) as f:
		data = json.load(f)
	return {q["id"]: {m for m in GOLD_REL_RE.findall(q.get("sparql") or "") if not MID_RE.match(m)}
	        for q in data}


def prompt_candidates(prompt):
	"""Relations listed in one relation-rank prompt (all three prompt formats).

	The first line is the question. Header lines (`# TopicEntity(...)`,
	`Subobjectives: ...`), the `Answer:` cue and the `Relations:` prefix are not
	candidates; everything else is a `;`-separated relation list.
	"""
	out = []
	for line in prompt.split("\n")[1:]:
		line = line.strip()
		if not line or line.startswith("#") or line.startswith("Subobjectives:") or line.startswith("Answer:"):
			continue
		if line.startswith("Relations:"):
			line = line[len("Relations:"):]
		out.extend(x.strip() for x in line.split(";") if x.strip())
	return out


def parsed_selection(parsed):
	"""Relation ids a rank reply selected (CoR: list of str; PoG/ToG: list of dict)."""
	if isinstance(parsed, str):
		try:
			parsed = ast.literal_eval(parsed)
		except (ValueError, SyntaxError):
			return set()
	out = set()
	for x in parsed or []:
		if isinstance(x, dict) and x.get("id"):
			out.add(str(x["id"]))
		elif isinstance(x, str):
			out.add(x)
	return out


def root_candidates(rows, system, dataset, resdir, gold_rel):
	"""Annotates rows with root-oracle fields; returns (rows, count_mismatches, size_mismatches)."""
	mism = size_bad = 0
	for r in rows:
		with open(os.path.join(ROOT, resdir, f"{r['question_id']}.json")) as f:
			hist = json.load(f)["step_history"]
		steps = [s for s in hist if s.get("operation_type") == "relation_prune"]
		if len(steps) != len(r["rank_depths"]):
			mism += 1
			r["root_status"] = "join_mismatch"
			continue
		root = [s for s, d in zip(steps, r["rank_depths"]) if d == ROOT_DEPTH[system]]
		gold = gold_rel.get(r["question_id"], set())
		r["n_gold_relations"] = len(gold)
		if not gold:
			r["root_status"] = "no_gold_relation"
			continue
		if not root:
			r["root_status"] = "no_root_rank_call"
			continue
		cands, sel = set(), set()
		for s in root:
			c = prompt_candidates(s.get("prompt") or "")
			# candidate_size counts head + tail relations; PoG/ToG's "unified"
			# rendering de-duplicates them (tools/relation_prune.py), so a prompt
			# may list fewer, never more.
			if s.get("candidate_size") not in (None, -1) and len(c) > s["candidate_size"]:
				size_bad += 1
			cands |= set(c)
			sel |= parsed_selection(s.get("parsed_result"))
		r["root_status"] = "ok"
		r["root_available"] = bool(cands & gold)
		r["root_selected"] = bool(sel & gold)
	return mism, size_bad


def root_summary(rows):
	ok = [r for r in rows if r.get("root_status") == "ok"]
	av = [r for r in ok if r["root_available"]]
	un = [r for r in ok if not r["root_available"]]
	fc = lambda g: 100.0 * sum(1 for r in g if r["group"] == FC) / len(g) if g else None  # noqa: E731
	status = collections.Counter(r.get("root_status") for r in rows)
	return {
		"n_questions": len(rows), "n_evaluable": len(ok),
		"n_no_gold_relation": status["no_gold_relation"],
		"n_no_root_rank_call": status["no_root_rank_call"],
		"n_join_mismatch": status["join_mismatch"],
		"root_gold_relation_available_pct": 100.0 * len(av) / len(ok) if ok else None,
		"n_root_gold_unavailable": len(un),
		"root_gold_selected_given_available_pct":
			100.0 * sum(1 for r in av if r["root_selected"]) / len(av) if av else None,
		"fully_correct_pct_if_available": fc(av),
		"fully_correct_pct_if_unavailable": fc(un),
		"fully_correct_pct_if_selected": fc([r for r in av if r["root_selected"]]),
		"fully_correct_pct_if_available_not_selected": fc([r for r in av if not r["root_selected"]]),
		"pct_of_not_fully_correct_with_root_unavailable":
			100.0 * sum(1 for r in un if r["group"] == NFC) / max(1, sum(1 for r in ok if r["group"] == NFC)),
	}


# ------------------------------------------------------------------ mechanisms
#
# Supporting mechanism analyses persisted from the 2026-11-04 findings audit
# (formerly a scratch script). All read the same frozen artifacts as above.

def run_params(resdir):
	"""argparse block of the run's param.json (depth, max_token, ...)."""
	with open(os.path.join(ROOT, resdir, "param.json")) as f:
		return json.load(f)["argparse"]


def depth_outcome(rows, depth_limit):
	"""One row per observed max traversal depth: share of questions and energy, outcome.

	Fully-correct rate excludes empty-gold questions; energy share uses all
	questions (empty-gold ones still consumed energy).
	"""
	total_j = sum(r["gpu_j"] for r in rows)
	depths = sorted({r["max_depth"] for r in rows})
	out = []
	for d in depths:
		g = [r for r in rows if r["max_depth"] == d]
		sc = [r for r in g if r["group"] != EMPTY]
		e = np.array([r["gpu_j"] for r in g]) / J_PER_WH
		out.append({
			"max_traversal_depth": d, "depth_limit": depth_limit,
			"is_deepest_observed": d == depths[-1], "is_depth_limit": d == depth_limit,
			"n": len(g), "pct_of_questions": 100.0 * len(g) / len(rows),
			"energy_share_pct": 100.0 * e.sum() * J_PER_WH / total_j,
			"mean_gpu_wh": e.mean(), "median_gpu_wh": float(np.median(e)),
			"n_scoreable": len(sc),
			"fully_correct_pct": 100.0 * sum(1 for r in sc if r["group"] == FC) / len(sc) if sc else None,
			"fallback_pct": 100.0 * sum(1 for r in g if r["fallback_reason"]) / len(g),
		})
	return out


def fallback_split(rows):
	"""compare() within non-fallback and within fallback-only scoreable questions."""
	sc = [r for r in rows if r["group"] != EMPTY]
	return [compare([r for r in sc if not r["fallback_reason"]], "non_fallback"),
	        compare([r for r in sc if r["fallback_reason"]], "fallback_only")]


REVERSE_LABELS = ("llm:reverse_entity_select", "llm:reverse_retrieval_decision")


def question_repeats(labels, rank_steps):
	"""Exact repeated relation-rank calls in one question.

	labels: operation labels of the question's events in step order.
	rank_steps: (prompt, parsed_result) of its relation_prune steps, aligned
	one-to-one with the llm:relation_rank events in `labels`.
	A repeat is a rank call whose prompt equals an earlier rank call's prompt
	that returned a non-empty selection. Returns (repeat_indices,
	n_repeats_with_reverse_event_between_original_and_repeat).
	"""
	pos = [i for i, x in enumerate(labels) if x == "llm:relation_rank"]
	if len(pos) != len(rank_steps):
		raise ValueError("rank steps and rank events differ in number")
	seen, reps, between = {}, [], 0
	for j, (prompt, parsed) in enumerate(rank_steps):
		if prompt in seen:
			reps.append(j)
			if any(x in REVERSE_LABELS for x in labels[pos[seen[prompt]]:pos[j]]):
				between += 1
		elif parsed_selection(parsed):
			seen[prompt] = j
	return reps, between


def pog_repeats(rows, run, resdir):
	"""PoG repeated relation-rank calls and their co-occurrence with reverse retrieval."""
	evq = events_by_question(run)
	total_j = sum(r["gpu_j"] for r in rows)
	n_rank = n_rep = between = q_rep = q_rev = q_both = q_both_sel = 0
	rep_j = 0.0
	for r in rows:
		evs = evq[r["question_id"]]
		labels = [e["operation_label"] for e in evs]
		rank_ev = [e for e in evs if e["operation_label"] == "llm:relation_rank"]
		steps = [s for s in step_history(resdir, r["question_id"]) if s.get("operation_type") == "relation_prune"]
		reps, b = question_repeats(labels, [(s.get("prompt"), s.get("parsed_result")) for s in steps])
		has_rev = any(x in REVERSE_LABELS for x in labels)
		n_rank += len(rank_ev)
		n_rep += len(reps)
		rep_j += sum(rank_ev[j].get("gpu_energy_j") or 0.0 for j in reps)
		between += b
		q_rep += bool(reps)
		q_rev += has_rev
		q_both += bool(reps) and has_rev
		q_both_sel += bool(reps) and "llm:reverse_entity_select" in labels
	return {
		"n_questions": len(rows), "rank_calls": n_rank, "repeat_rank_calls": n_rep,
		"repeat_pct_of_rank_calls": 100.0 * n_rep / n_rank,
		"repeat_gpu_pct_of_trajectory_energy": 100.0 * rep_j / total_j,
		"questions_with_repeat": q_rep, "questions_with_reverse_retrieval": q_rev,
		"questions_with_repeat_and_reverse_retrieval": q_both,
		"questions_with_repeat_and_reverse_entity_select": q_both_sel,
		"repeats_with_reverse_event_between": between,
	}


PRUNE_SIZE_BINS = ("2-19", "20-499", "500+")


def prune_size_bin(size):
	"""Candidate-count bin. Original ToG samples 5 entities when >= 20 exist; this
	implementation only samples above sample_entity_threshold (500)."""
	return "2-19" if size < 20 else ("20-499" if size < 500 else "500+")


def classify_prune_reply(response, size, output_tokens, max_tokens):
	"""Why a ToG entity-score reply is used or replaced by uniform scores.

	Mirrors tools/entity_prune.py: scores are kept only when the parsed
	`entity_score` list has exactly one score per candidate; otherwise
	_normalize_scores substitutes uniform scores (as clean_scores does in the
	original ToG code). Returns one of: used, empty_response,
	truncated_no_json, no_json_complete, invalid_score_field,
	fewer_scores, more_scores (the last two suffixed _truncated when the
	reply hit max_tokens).
	"""
	from chain_of_relations.tools import entity_prune as ep
	if not response:
		return "empty_response"
	scores, source = ep._extract_entity_scores(response, [f"__{i}" for i in range(size)])
	if len(scores) == size:
		return "used"
	truncated = (output_tokens or 0) >= max_tokens
	if source == "json_not_found":
		return "truncated_no_json" if truncated else "no_json_complete"
	if source in ("json_missing_entity_score", "json_invalid_entity_score"):
		return "invalid_score_field"
	cause = "fewer_scores" if len(scores) < size else "more_scores"
	return cause + ("_truncated" if truncated else "")


def tog_prune_discards(rows, run, resdir, max_tokens):
	"""Per (size bin, cause) and totals: ToG LLM-scored entity-prune calls.

	Steps with a single candidate (or none) make no LLM call and have no event,
	so they are excluded before the positional join (input_tokens > 0).
	"""
	evq = events_by_question(run)
	total_j = sum(r["gpu_j"] for r in rows)
	acc = collections.defaultdict(lambda: {"n": 0, "j": 0.0, "out": []})
	join_bad = 0
	for r in rows:
		pev = [e for e in evq[r["question_id"]] if e["operation_label"] == "llm:entity_prune"]
		ps = [s for s in step_history(resdir, r["question_id"])
		      if s.get("operation_type") == "entity_pruning" and (s.get("input_tokens") or 0) > 0]
		if len(ps) != len(pev):
			join_bad += 1
			continue
		for s, e in zip(ps, pev):
			size = int(s.get("filtered_candidate_size") or 0)
			cause = classify_prune_reply(s.get("response"), size, e.get("output_tokens"), max_tokens)
			for key in ((prune_size_bin(size), cause), ("all", cause), (prune_size_bin(size), "all"), ("all", "all")):
				acc[key]["n"] += 1
				acc[key]["j"] += e.get("gpu_energy_j") or 0.0
				acc[key]["out"].append(e.get("output_tokens") or 0)
	n_all = acc[("all", "all")]["n"]
	out = []
	for (b, cause), a in sorted(acc.items(), key=lambda kv: (kv[0][0] != "all", kv[0][0], kv[0][1] != "all", kv[0][1])):
		used = acc.get((b, "used"), {"n": 0})["n"]
		out.append({
			"candidate_bin": b, "cause": cause, "n_calls": a["n"],
			"pct_of_all_scored_calls": 100.0 * a["n"] / n_all,
			"pct_within_bin": 100.0 * a["n"] / acc[(b, "all")]["n"],
			"discarded_pct_within_bin": 100.0 * (1 - used / acc[(b, "all")]["n"]) if cause == "all" else None,
			"gpu_wh": a["j"] / J_PER_WH, "pct_of_trajectory_gpu_energy": 100.0 * a["j"] / total_j,
			"median_output_tokens": float(np.median(a["out"])),
			"max_tokens": max_tokens, "n_questions_join_mismatch": join_bad,
		})
	return out


_EVENTS_CACHE = {}


def events_by_question(run):
	"""question_id -> events in step order (cached per run)."""
	if run not in _EVENTS_CACHE:
		q = collections.defaultdict(list)
		with open(os.path.join(ROOT, "measurement", "runs", run, "events_attributed.jsonl")) as f:
			for line in f:
				if line.strip():
					e = json.loads(line)
					q[e["question_id"]].append(e)
		for v in q.values():
			v.sort(key=lambda e: e["step_index"])
		_EVENTS_CACHE.clear()
		_EVENTS_CACHE[run] = q
	return _EVENTS_CACHE[run]


def step_history(resdir, qid):
	with open(os.path.join(ROOT, resdir, f"{qid}.json")) as f:
		return json.load(f)["step_history"]


def mechanisms(out_dir):
	depth, split, rep, disc = [], [], [], []
	for system, dataset, run, resdir in RUNS:
		rows = load_run(system, dataset, run, resdir)
		params = run_params(resdir)
		key = {"dataset": dataset, "system": system}
		depth += [{**key, **r} for r in depth_outcome(rows, int(params["depth"]))]
		split += [{**key, **r} for r in fallback_split(rows)]
		if system == "PoG":
			rep.append({**key, **pog_repeats(rows, run, resdir)})
		if system == "ToG":
			disc += [{**key, **r} for r in tog_prune_discards(rows, run, resdir, int(params["max_token"]))]
		print(f"{system}/{dataset}: mechanisms done")
	write_csv(os.path.join(out_dir, "search_depth_outcome.csv"), depth)
	write_csv(os.path.join(out_dir, "correctness_energy_by_fallback.csv"), split)
	write_csv(os.path.join(out_dir, "pog_repeat_rank_calls.csv"), rep)
	write_csv(os.path.join(out_dir, "tog_entity_prune_discards.csv"), disc)


# ------------------------------------------------------------------ three-way outcomes
#
# Fully correct (F1 = 1) / partially correct (0 < F1 < 1) / zero-F1 (F1 = 0),
# empty-gold questions kept apart exactly as in the binary analysis. Supersedes
# the older uncorrected three-way table (measurement/correctness_energy.py,
# results/tables/{webqsp,cwq}/all_systems/correctness_threeway.csv), which put
# the 11 empty-gold WebQSP questions into the outcome groups and had no CIs.

FULL, PART, ZERO = "fully_correct", "partially_correct", "zero_f1"
OUTCOMES3 = (FULL, PART, ZERO)
#: (name, reference group, compared group); ratios are compared / reference.
COMPARISONS3 = (("partial_vs_full", FULL, PART), ("zero_vs_full", FULL, ZERO),
                ("zero_vs_partial", PART, ZERO))
#: Comparison of the older "F1 = 0 vs F1 > 0" claim, re-run on current definitions.
POSITIVE = "f1_positive"
MIN_N3 = 20  # below this many questions in a group, no interval is computed
STRATA3 = ("all", "non_fallback", "fallback_only")
ITERATION_METRIC = {"CoR": "dfs_states", "PoG": "depth_rounds", "ToG": "depth_rounds"}
#: Per-question columns bootstrapped as ratios of group means.
WORK_KEYS = ("output_tokens", "input_tokens", "llm_calls", "kg_calls", "iterations", "max_depth", "wall_s")
PATTERNS = ("graded_increase_supported", "partial_zero_similar_both_above_full", "only_zero_f1_differs",
            "only_partial_differs", "non_monotonic", "no_clear_separation")


def outcome3(f1, empty_gold):
	"""fully_correct / partially_correct / zero_f1 / empty_gold for one scored question.

	Empty-gold questions are never placed in an outcome group, including the
	scorer edge case where an empty prediction against empty gold gets F1 = 1.
	"""
	if empty_gold:
		return EMPTY
	if f1 == 1.0:
		return FULL
	if f1 == 0.0:
		return ZERO
	if 0.0 < f1 < 1.0:
		return PART
	raise ValueError(f"F1 outside [0, 1]: {f1!r}")


def split_strata(rows):
	"""(stratum, rows) for all questions, non-fallback only, fallback only."""
	return [("all", rows), ("non_fallback", [r for r in rows if not r["fallback_reason"]]),
	        ("fallback_only", [r for r in rows if r["fallback_reason"]])]


def check_partition(rows, n_expected):
	"""Fully + partial + zero-F1 + empty-gold must equal the run's question count."""
	c = collections.Counter(r["outcome3"] for r in rows)
	if sum(c[g] for g in (*OUTCOMES3, EMPTY)) != n_expected or len(rows) != n_expected:
		raise SystemExit(f"outcome groups {dict(c)} do not sum to {n_expected}")
	return c


def ci_position(lo, hi, null):
	"""Where a 95% CI sits relative to the null value: above / below / includes."""
	if lo is None or hi is None:
		return None
	return "above" if lo > null else ("below" if hi < null else "includes")


def bootstrap_many(a, b, stats, reps=REPS, seed=SEED):
	"""Two-sample percentile bootstrap of several statistics on shared resamples.

	a, b: dict column -> 1-D array (one entry per question of that group).
	stats: dict name -> (fn, columns); fn maps resampled column arrays
	(shape reps x n) to one value per resample.
	Returns name -> (diff_lo, diff_hi, ratio_lo, ratio_hi) for stat(b) - stat(a)
	and stat(b) / stat(a); a ratio CI is None when any resampled denominator is
	0. Draws are identical to bootstrap_two_sample with the same seed and group
	sizes, so every statistic here sees the same resampled questions.
	"""
	rng = np.random.default_rng(seed)
	na, nb = len(next(iter(a.values()))), len(next(iter(b.values())))
	acc = {k: ([], []) for k in stats}
	done = 0
	while done < reps:
		k = min(CHUNK, reps - done)
		ia = rng.integers(0, na, size=(k, na))
		ib = rng.integers(0, nb, size=(k, nb))
		for name, (fn, cols) in stats.items():
			sa = fn(*(a[c][ia] for c in cols))
			sb = fn(*(b[c][ib] for c in cols))
			acc[name][0].append(sb - sa)
			with np.errstate(divide="ignore", invalid="ignore"):
				acc[name][1].append(sb / sa)
		done += k
	out = {}
	for name, (d, r) in acc.items():
		d, r = np.concatenate(d), np.concatenate(r)
		ok = np.isfinite(r).all()
		out[name] = (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)),
		             float(np.percentile(r, 2.5)) if ok else None, float(np.percentile(r, 97.5)) if ok else None)
	return out


def one_sample_ci(x, reps=REPS, seed=SEED):
	"""Percentile 95% CIs of the mean and the median of one group."""
	rng = np.random.default_rng(seed)
	means, meds = [], []
	done = 0
	while done < reps:
		k = min(CHUNK, reps - done)
		s = x[rng.integers(0, len(x), size=(k, len(x)))]
		means.append(s.mean(1))
		meds.append(np.median(s, 1))
		done += k
	m, d = np.concatenate(means), np.concatenate(meds)
	return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)),
	        float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))


def columns(rows):
	"""Per-question arrays used by the three-way statistics (energy in Wh)."""
	return {
		"wh": np.array([r["gpu_j"] for r in rows], float) / J_PER_WH,
		"j": np.array([r["gpu_j"] for r in rows], float),
		"fallback": np.array([1.0 if r["fallback_reason"] else 0.0 for r in rows]),
		**{k: np.array([r[k] for r in rows], float) for k in WORK_KEYS},
	}


def group_row3(rows, outcome, n_scoreable, depth_limit, system):
	"""Descriptive row for one outcome group (any stratum)."""
	g = [r for r in rows if r["outcome3"] == outcome]
	row = {"outcome": outcome, "n": len(g), "scoreable": outcome != EMPTY,
	       "pct_of_scoreable": 100.0 * len(g) / n_scoreable if outcome != EMPTY and n_scoreable else None}
	if not g:
		return row
	c = columns(g)
	wh, out = c["wh"], c["output_tokens"]
	row.update({
		"mean_gpu_wh": wh.mean(), "median_gpu_wh": float(np.median(wh)),
		"p25_gpu_wh": float(np.percentile(wh, 25)), "p75_gpu_wh": float(np.percentile(wh, 75)),
		"p90_gpu_wh": float(np.percentile(wh, 90)),
	})
	if len(g) >= MIN_N3:
		lo, hi, mlo, mhi = one_sample_ci(wh)
		row.update({"mean_ci_low": lo, "mean_ci_high": hi, "median_ci_low": mlo, "median_ci_high": mhi})
	row.update({
		"mean_output_tokens": out.mean(), "median_output_tokens": float(np.median(out)),
		"mean_input_tokens": c["input_tokens"].mean(), "mean_llm_calls": c["llm_calls"].mean(),
		"mean_kg_calls": c["kg_calls"].mean(),
		"iteration_metric": ITERATION_METRIC[system], "mean_iterations": c["iterations"].mean(),
		"mean_max_traversal_depth": c["max_depth"].mean(),
		"pct_at_depth_limit": 100.0 * float((c["max_depth"] == depth_limit).mean()),
		"mean_wall_s": c["wall_s"].mean(), "fallback_pct": 100.0 * c["fallback"].mean(),
		"j_per_output_token": c["j"].sum() / out.sum() if out.sum() else None,
		"mean_f1": float(np.mean([r["f1"] for r in g])),
	})
	return row


def pairwise3(ref, cmp_):
	"""Two-sample comparison of `cmp_` against `ref` (lists of question rows).

	Energy: mean and median difference (Wh) and ratio. Workload: ratio of group
	means for WORK_KEYS, fallback-rate difference (percentage points),
	J/output-token ratio of group totals. Groups below MIN_N3 get point
	estimates only.
	"""
	row = {"n_ref": len(ref), "n_cmp": len(cmp_)}
	if not ref or not cmp_:
		row["note"] = "empty group"
		return row
	a, b = columns(ref), columns(cmp_)
	jpt = lambda c: c["j"].sum() / c["output_tokens"].sum()  # noqa: E731
	row.update({
		"ref_mean_wh": a["wh"].mean(), "cmp_mean_wh": b["wh"].mean(),
		"mean_diff_wh": b["wh"].mean() - a["wh"].mean(), "mean_ratio": b["wh"].mean() / a["wh"].mean(),
		"ref_median_wh": float(np.median(a["wh"])), "cmp_median_wh": float(np.median(b["wh"])),
		"median_diff_wh": float(np.median(b["wh"]) - np.median(a["wh"])),
		"median_ratio": float(np.median(b["wh"]) / np.median(a["wh"])),
	})
	for k in WORK_KEYS:
		row[f"{k}_ratio"] = b[k].mean() / a[k].mean() if a[k].mean() else None
	row["ref_fallback_pct"], row["cmp_fallback_pct"] = 100 * a["fallback"].mean(), 100 * b["fallback"].mean()
	row["fallback_pct_diff"] = row["cmp_fallback_pct"] - row["ref_fallback_pct"]
	row["ref_j_per_output_token"], row["cmp_j_per_output_token"] = jpt(a), jpt(b)
	row["j_per_output_token_ratio"] = jpt(b) / jpt(a)
	if min(len(ref), len(cmp_)) < MIN_N3:
		row["note"] = f"a group has n < {MIN_N3}: no intervals"
		return row
	stats = {"mean": (mean_stat, ("wh",)), "median": (median_stat, ("wh",)),
	         "fallback": (mean_stat, ("fallback",)), "jpt": (ratio_of_totals, ("j", "output_tokens")),
	         **{k: (mean_stat, (k,)) for k in WORK_KEYS}}
	ci = bootstrap_many(a, b, stats)
	for s in ("mean", "median"):
		lo, hi, rlo, rhi = ci[s]
		row.update({f"{s}_diff_ci_low": lo, f"{s}_diff_ci_high": hi,
		            f"{s}_ratio_ci_low": rlo, f"{s}_ratio_ci_high": rhi,
		            f"{s}_diff_ci_vs_0": ci_position(lo, hi, 0.0),
		            f"{s}_ratio_ci_vs_1": ci_position(rlo, rhi, 1.0)})
	for k in WORK_KEYS:
		row[f"{k}_ratio_ci_low"], row[f"{k}_ratio_ci_high"] = ci[k][2], ci[k][3]
	row["fallback_pct_diff_ci_low"], row["fallback_pct_diff_ci_high"] = 100 * ci["fallback"][0], 100 * ci["fallback"][1]
	row["j_per_output_token_ratio_ci_low"], row["j_per_output_token_ratio_ci_high"] = ci["jpt"][2], ci["jpt"][3]
	row["j_per_output_token_ratio_ci_vs_1"] = ci_position(ci["jpt"][2], ci["jpt"][3], 1.0)
	return row


def order_string(values):
	"""'fully_correct < partially_correct < zero_f1' style ordering of point estimates."""
	ks = sorted(values, key=values.get)
	return " < ".join(ks)


def classify_pattern(a, b, c):
	"""Pattern label from CI positions of A partial/full, B zero/full, C zero/partial.

	Each argument is 'above' / 'below' / 'includes' (ratio CI vs 1) or None when
	no interval exists. 'below' anywhere contradicts the full < partial < zero
	ordering and gives non_monotonic.
	"""
	if None in (a, b, c):
		return "insufficient_n"
	if "below" in (a, b, c):
		return "non_monotonic"
	if a == b == c == "above":
		return "graded_increase_supported"
	if a == b == "above":
		return "partial_zero_similar_both_above_full"
	if a == "includes" and b == "above":
		return "only_zero_f1_differs"
	if a == "above" and b == "includes":
		return "only_partial_differs"
	return "no_clear_separation"


def pattern_row(pairs, groups):
	"""One classification row for a run/stratum from its three pairwise rows."""
	row = {}
	for s in ("mean", "median"):
		vals = {g["outcome"]: g.get(f"{s}_gpu_wh") for g in groups if g["outcome"] in OUTCOMES3}
		if all(v is not None for v in vals.values()) and len(vals) == 3:
			row[f"{s}_order"] = order_string(vals)
			row[f"{s}_descriptively_graded"] = vals[FULL] < vals[PART] < vals[ZERO]
		pos = [pairs[name].get(f"{s}_ratio_ci_vs_1") for name, _, _ in COMPARISONS3]
		for (name, _, _), p in zip(COMPARISONS3, pos):
			row[f"{s}_{name}_ci_vs_1"] = p
		row[f"pattern_{s}"] = classify_pattern(*pos)
	row["mean_median_patterns_agree"] = row["pattern_mean"] == row["pattern_median"]
	return row


def rankdata_rows(x):
	"""Average ranks along the last axis (ties share their mean rank)."""
	from scipy.stats import rankdata
	return rankdata(x, axis=-1)


def spearman_rows(x, y):
	"""Spearman rho per row of two (k x n) arrays (Pearson on average ranks)."""
	rx, ry = rankdata_rows(x), rankdata_rows(y)
	rx = rx - rx.mean(-1, keepdims=True)
	ry = ry - ry.mean(-1, keepdims=True)
	with np.errstate(invalid="ignore", divide="ignore"):
		return (rx * ry).sum(-1) / np.sqrt((rx ** 2).sum(-1) * (ry ** 2).sum(-1))


def spearman_ci(f1, energy, reps=REPS, seed=SEED):
	"""Spearman rho of per-question F1 vs energy and its percentile bootstrap CI.

	Questions are resampled jointly (the pair stays together), 10,000 resamples.
	Resamples where either variable is constant (rho undefined) are dropped and
	counted.
	"""
	rho = float(spearman_rows(f1[None, :], energy[None, :])[0])
	rng = np.random.default_rng(seed)
	vals, done = [], 0
	while done < reps:
		k = min(CHUNK, reps - done)
		i = rng.integers(0, len(f1), size=(k, len(f1)))
		vals.append(spearman_rows(f1[i], energy[i]))
		done += k
	v = np.concatenate(vals)
	bad = int((~np.isfinite(v)).sum())
	v = v[np.isfinite(v)]
	return rho, float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), bad


def continuous_row(rows):
	sc = [r for r in rows if r["outcome3"] != EMPTY]
	f1 = np.array([r["f1"] for r in sc])
	e = np.array([r["gpu_j"] for r in sc]) / J_PER_WH
	rho, lo, hi, bad = spearman_ci(f1, e)
	return {"n": len(sc), "n_distinct_f1": int(len(np.unique(f1))),
	        "pct_f1_0": 100.0 * float((f1 == 0).mean()), "pct_f1_1": 100.0 * float((f1 == 1).mean()),
	        "spearman_rho": rho, "rho_ci_low": lo, "rho_ci_high": hi,
	        "rho_ci_vs_0": ci_position(lo, hi, 0.0), "undefined_resamples": bad}


def reason_rows(rows, depth_limit):
	"""Fallback reason (or 'none') x outcome group: size, energy, search shape."""
	out = []
	sc = [r for r in rows if r["outcome3"] != EMPTY]
	reasons = ["none"] + [x for x, _ in collections.Counter(
		r["fallback_reason"] for r in sc if r["fallback_reason"]).most_common()]
	for reason in reasons:
		rr = [r for r in sc if (r["fallback_reason"] or "none") == reason]
		for outcome in ("all",) + OUTCOMES3:
			g = rr if outcome == "all" else [r for r in rr if r["outcome3"] == outcome]
			row = {"fallback_reason": reason, "outcome": outcome, "n": len(g),
			       "pct_of_reason": 100.0 * len(g) / len(rr) if rr else None,
			       "pct_of_scoreable": 100.0 * len(g) / len(sc)}
			if g:
				c = columns(g)
				row.update({
					"mean_gpu_wh": c["wh"].mean(), "median_gpu_wh": float(np.median(c["wh"])),
					"p25_gpu_wh": float(np.percentile(c["wh"], 25)), "p75_gpu_wh": float(np.percentile(c["wh"], 75)),
					"mean_iterations": c["iterations"].mean(), "mean_max_traversal_depth": c["max_depth"].mean(),
					"pct_at_depth_limit": 100.0 * float((c["max_depth"] == depth_limit).mean()),
					"mean_llm_calls": c["llm_calls"].mean(), "mean_kg_calls": c["kg_calls"].mean(),
					"mean_output_tokens": c["output_tokens"].mean(),
				})
			out.append(row)
	return out


def three_way(out_dir, fig_dir):
	groups, pairs, patterns, cont, reasons = [], [], [], [], []
	all_rows = []
	for system, dataset, run, resdir in RUNS:
		rows = load_run(system, dataset, run, resdir)
		all_rows += rows
		for r in rows:
			r["outcome3"] = outcome3(r["f1"], r["empty_gold"])
		counts = check_partition(rows, N_QUESTIONS[dataset])
		depth_limit = int(run_params(resdir)["depth"])
		key = {"dataset": dataset, "system": system}
		print(f"{system}/{dataset}: full {counts[FULL]}, partial {counts[PART]}, zero {counts[ZERO]}, "
		      f"empty-gold {counts[EMPTY]} (sum {sum(counts.values())})")
		for stratum, rs in split_strata(rows):
			sc = [r for r in rs if r["outcome3"] != EMPTY]
			skey = {**key, "stratum": stratum}
			grs = [{**skey, **group_row3(rs, o, len(sc), depth_limit, system)} for o in (*OUTCOMES3, EMPTY)]
			groups += grs
			by = {o: [r for r in sc if r["outcome3"] == o] for o in OUTCOMES3}
			prs = {}
			for name, ref, cmp_ in COMPARISONS3:
				prs[name] = pairwise3(by[ref], by[cmp_])
				pairs.append({**skey, "comparison": name, "ref_group": ref, "cmp_group": cmp_, **prs[name]})
			pairs.append({**skey, "comparison": "zero_vs_positive", "ref_group": POSITIVE, "cmp_group": ZERO,
			              **pairwise3(by[FULL] + by[PART], by[ZERO])})
			patterns.append({**skey, "n_fully_correct": len(by[FULL]), "n_partially_correct": len(by[PART]),
			                 "n_zero_f1": len(by[ZERO]), **pattern_row(prs, grs)})
			if stratum != "fallback_only":
				cont.append({**skey, **continuous_row(rs)})
		reasons += [{**key, **r} for r in reason_rows(rows, depth_limit)]
	bad = check_against_per_question(all_rows, os.path.join(ROOT, "results/analysis/c2_paper/per_question.csv"))
	print(f"cross-check vs results/analysis/c2_paper/per_question.csv: "
	      f"{'not found' if bad is None else f'{bad} disagreeing rows'}")
	write_csv(os.path.join(out_dir, "correctness_energy_threeway.csv"), groups)
	write_csv(os.path.join(out_dir, "correctness_energy_threeway_pairwise.csv"), pairs)
	write_csv(os.path.join(out_dir, "correctness_energy_threeway_pattern.csv"), patterns)
	write_csv(os.path.join(out_dir, "correctness_energy_continuous.csv"), cont)
	write_csv(os.path.join(out_dir, "correctness_energy_threeway_fallback_reasons.csv"), reasons)
	threeway_figure(os.path.join(out_dir, "correctness_energy_threeway.csv"),
	                os.path.join(fig_dir, "fig_threeway_correctness_energy.pdf"))


OUTCOME_TICK = {FULL: "Fully\ncorrect", PART: "Partially\ncorrect", ZERO: "Zero-F1"}


def threeway_figure(groups_csv, path):
	"""Appendix candidate: 2 x 3 panels (dataset rows, system columns).

	x = outcome group in fixed order; mean (filled circle) and median (hollow
	diamond) trajectory GPU energy, each with its percentile bootstrap 95% CI,
	read unchanged from correctness_energy_threeway.csv (stratum 'all').
	Each panel has its own y-axis starting at 0.
	"""
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	with open(groups_csv) as f:
		rec = {(r["dataset"], r["system"], r["outcome"]): r for r in csv.DictReader(f) if r["stratum"] == "all"}
	ink, muted, grid, col = "#1f1f1f", "#6b6b6b", "#d9d9d9", "#2a5d8f"
	plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": muted})
	fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.9))
	for i, dataset in enumerate(("webqsp", "cwq")):
		for j, system in enumerate(("PoG", "ToG", "CoR")):
			ax = axes[i, j]
			top = 0.0
			for x, o in enumerate(OUTCOMES3):
				r = rec[(dataset, system, o)]
				for off, s, mk, filled in ((-0.13, "mean", "o", True), (0.13, "median", "D", False)):
					v, lo, hi = (float(r[f"{s}_gpu_wh"]), float(r[f"{s}_ci_low"]), float(r[f"{s}_ci_high"]))
					ax.plot([x + off] * 2, [lo, hi], color=col, lw=1.2, solid_capstyle="butt")
					ax.plot(x + off, v, mk, ms=5 if filled else 4.4, mfc=col if filled else "white",
					        mec=col, mew=1.2, zorder=3)
					top = max(top, hi)
				ax.text(x, -0.0, f"n={int(r['n']):,}", transform=ax.get_xaxis_transform(), ha="center",
				        va="bottom", fontsize=6, color=muted)
			ax.set_ylim(0, top * 1.12)
			ax.set_xlim(-0.5, 2.5)
			ax.set_xticks(range(3), [OUTCOME_TICK[o] for o in OUTCOMES3] if i == 1 else [""] * 3, fontsize=7)
			ax.tick_params(axis="x", length=0)
			ax.spines[["top", "right"]].set_visible(False)
			ax.grid(axis="y", color=grid, lw=0.5)
			ax.set_axisbelow(True)
			if i == 0:
				ax.set_title(system, fontsize=9, color=ink)
			if j == 0:
				ax.set_ylabel(f"{DATASET_NAME[dataset]}\nGPU energy (Wh/question)", color=ink)
	axes[0, 2].plot([], [], "o", ms=5, mfc=col, mec=col, label="Mean")
	axes[0, 2].plot([], [], "D", ms=4.4, mfc="white", mec=col, mew=1.2, label="Median")
	axes[0, 2].legend(loc="upper left", frameon=False, fontsize=7, handletextpad=0.3)
	fig.tight_layout(h_pad=1.6)
	fig.savefig(path)
	fig.savefig(os.path.splitext(path)[0] + ".png", dpi=200)
	plt.close(fig)
	print(f"wrote {os.path.relpath(path, ROOT)} (+ .png)")


# ------------------------------------------------------------------ paper forest figure

FOREST_ROWS = [("webqsp", "PoG"), ("webqsp", "ToG"), ("webqsp", "CoR"),
               ("cwq", "PoG"), ("cwq", "ToG"), ("cwq", "CoR")]
DATASET_NAME = {"webqsp": "WebQSP", "cwq": "CWQ"}


def forest_figure(summary_csv, path):
	"""Single-column forest plot over six dataset x system rows (paper Figure 4).

	NFC/FC ratio of mean (filled) and median (hollow) trajectory GPU energy, each
	with its two-sample percentile bootstrap 95% CI, read unchanged from
	correctness_energy_summary.csv. The per-output-token ratio is reported in
	the caption/text rather than drawn.
	"""
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	def num(v):
		try:
			return float(v)
		except ValueError:
			return v
	with open(summary_csv) as f:
		rec = {(r["dataset"], r["system"]): {k: num(v) for k, v in r.items()} for r in csv.DictReader(f)}
	ink, muted, grid, col = "#1f1f1f", "#6b6b6b", "#d9d9d9", "#2a5d8f"
	ys = [0, 1, 2, 3.6, 4.6, 5.6]  # gap between dataset blocks
	plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": muted})
	fig, ax = plt.subplots(figsize=(3.1, 2.75))
	for y, (d, s) in zip(ys, FOREST_ROWS):
		r = rec[(d, s)]
		for off, m, lo, hi, filled in ((-0.14, r["mean_ratio_nfc_over_fc"], r["ratio_ci_low"], r["ratio_ci_high"], True),
		                               (0.14, r["median_ratio_nfc_over_fc"], r["median_ratio_ci_low"],
		                                r["median_ratio_ci_high"], False)):
			ax.plot([lo, hi], [y + off] * 2, color=col, lw=1.2, solid_capstyle="butt")
			ax.plot(m, y + off, "o" if filled else "D", ms=5 if filled else 4.4,
			        mfc=col if filled else "white", mec=col, mew=1.2, zorder=3)
			ax.text(hi + 0.05, y + off, f"{m:.2f}", va="center", fontsize=6.8, color=ink)
	ax.axvline(1.0, color=muted, lw=0.8, ls=(0, (3, 2)), zorder=0)
	ax.text(1.025, -0.68, "same energy", fontsize=6.0, color="#8a8a8a", va="center", ha="left", style="italic")
	ax.axhline(2.8, color=grid, lw=0.6)
	ax.spines[["top", "right", "left"]].set_visible(False)
	ax.tick_params(axis="y", length=0)
	ax.grid(axis="x", color=grid, lw=0.5)
	ax.set_axisbelow(True)
	ax.set_yticks(ys, [s for _, s in FOREST_ROWS])
	ax.set_ylim(6.15, -0.95)
	for y0, d in ((1, "webqsp"), (4.6, "cwq")):
		ax.text(-0.2, y0, DATASET_NAME[d], transform=ax.get_yaxis_transform(), rotation=90,
		        va="center", ha="center", fontsize=8.5, fontweight="bold", color=ink)
	ax.set_xlim(0.6, 3.15)
	ax.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0], ["1", "1.5", "2", "2.5", "3"])
	ax.set_xlabel("Trajectory GPU energy ratio", color=ink, labelpad=2)
	ax.text(0.5, -0.175, "not fully correct ÷ fully correct", transform=ax.transAxes,
	        ha="center", va="top", fontsize=6.8, color=muted)
	ax.plot([], [], "o", ms=5, mfc=col, mec=col, label="Mean")
	ax.plot([], [], "D", ms=4.4, mfc="white", mec=col, mew=1.2, label="Median")
	ax.legend(loc="lower right", frameon=False, fontsize=7, handletextpad=0.3, borderaxespad=0.2)
	fig.subplots_adjust(left=0.2, right=0.97, top=0.98, bottom=0.185)
	fig.savefig(path)
	fig.savefig(os.path.splitext(path)[0] + ".png", dpi=200)
	plt.close(fig)
	print(f"wrote {os.path.relpath(path, ROOT)} (+ .png)")


# ------------------------------------------------------------------ output

def write_csv(path, rows):
	fields = []
	for r in rows:
		for k in r:
			if k not in fields:
				fields.append(k)
	with open(path, "w", newline="") as f:
		w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
		w.writeheader()
		for r in rows:
			w.writerow({k: ("" if r.get(k) is None else (round(r[k], 6) if isinstance(r[k], float) else r[k]))
			            for k in fields})
	print(f"wrote {os.path.relpath(path, ROOT)} ({len(rows)} rows)")


def load_presence(path):
	with open(path) as f:
		return {(r["dataset"], r["question_id"]): r for r in csv.DictReader(f)}


def strata(rows, presence):
	"""(label, rows) pairs for the graph-availability stratification."""
	def p(r):
		return presence[(r["dataset"], r["question_id"])]
	answerable = [r for r in rows if p(r)["any_gold_present"] == "True"]
	absent = [r for r in rows if p(r)["any_gold_present"] == "False"]
	no_mid = [r for r in rows if p(r)["empty_or_unrecoverable_gold"] == "True" and not r["empty_gold"]]
	return [("all_scoreable", rows), ("any_gold_entity_present", answerable),
	        ("no_gold_entity_present", absent), ("no_gold_mid_recoverable_scoreable", no_mid)]


def make_figure(summary, path):
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	rows = [r for r in summary if r["stratum"] == "all_scoreable"]
	fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=False)
	colours = {FC: "#2a7fb8", NFC: "#b8651c"}
	markers = {FC: "o", NFC: "s"}
	for ax, dataset, title in zip(axes, ("webqsp", "cwq"), ("WebQSP", "CWQ")):
		rs = [r for r in rows if r["dataset"] == dataset]
		for i, r in enumerate(rs):
			for off, key, grp in ((-0.12, "fc", FC), (0.12, "nfc", NFC)):
				m, lo, hi = r[f"{key}_mean_wh"], r[f"{key}_mean_ci_low"], r[f"{key}_mean_ci_high"]
				ax.errorbar(i + off, m, yerr=[[m - lo], [hi - m]], fmt=markers[grp], color=colours[grp],
				            capsize=3, ms=5, label=(None if i else
				            ("Fully correct (F1 = 1)" if grp == FC else "Not fully correct (F1 < 1)")))
			tag = "" if r["energy_verdict"] != "not_resolved" else " (n.s.)"
			ax.text(i, max(r["fc_mean_ci_high"], r["nfc_mean_ci_high"]) * 1.04,
			        f"×{r['mean_ratio_nfc_over_fc']:.2f}{tag}", ha="center", fontsize=8)
		ax.set_xticks(range(len(rs)), [r["system"] for r in rs])
		ax.set_xlim(-0.5, len(rs) - 0.5)
		ax.set_title(title, fontsize=10)
		ax.set_ylim(0, max(max(r["fc_mean_ci_high"], r["nfc_mean_ci_high"]) for r in rs) * 1.2)
		ax.spines[["top", "right"]].set_visible(False)
		ax.grid(axis="y", lw=0.4, alpha=0.4)
	axes[0].set_ylabel("Mean trajectory GPU energy (Wh)")
	handles, labels = axes[0].get_legend_handles_labels()
	fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=2)
	fig.tight_layout(rect=(0, 0.08, 1, 1))
	fig.savefig(path)
	print(f"wrote {os.path.relpath(path, ROOT)}")


def group_mean_ci(rows, group):
	e = np.array([r["gpu_j"] for r in rows if r["group"] == group]) / J_PER_WH
	rng = np.random.default_rng(SEED)
	means = np.concatenate([e[rng.integers(0, len(e), size=(CHUNK, len(e)))].mean(1)
	                        for _ in range(REPS // CHUNK)])
	return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main(argv=None):
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--out", default=os.path.join(ROOT, "results/tables/correctness_coverage"))
	ap.add_argument("--fig", default=os.path.join(ROOT, "results/figures/correctness_coverage"))
	ap.add_argument("--presence", default=None, help="gold_entity_presence.csv (default: in --out)")
	ap.add_argument("stage", nargs="?", default="core",
	                choices=("core", "mechanisms", "forest", "three-way", "all"),
	                help="core: Parts A-D tables (default); mechanisms: supporting mechanism tables; "
	                     "forest: paper forest figure from correctness_energy_summary.csv; "
	                     "three-way: fully / partially correct / zero-F1 tables and appendix figure; "
	                     "all: everything")
	ap.add_argument("--forest-path", default=os.path.join(ROOT, "results/figures/c2_paper/fig4_correctness_energy.pdf"))
	args = ap.parse_args(argv)
	os.makedirs(args.out, exist_ok=True)
	os.makedirs(args.fig, exist_ok=True)
	if args.stage in ("core", "all"):
		core(args)
	if args.stage in ("mechanisms", "all"):
		mechanisms(args.out)
	if args.stage in ("three-way", "all"):
		three_way(args.out, args.fig)
	if args.stage in ("forest", "all"):
		forest_figure(os.path.join(args.out, "correctness_energy_summary.csv"), args.forest_path)
	return 0


def core(args):
	presence = load_presence(args.presence or os.path.join(args.out, "gold_entity_presence.csv"))
	gold_rel = {d: gold_relations(d) for d in N_QUESTIONS}

	summary, work, avail, fall, root = [], [], [], [], []
	all_rows = []
	for system, dataset, run, resdir in RUNS:
		rows = load_run(system, dataset, run, resdir)
		all_rows += rows
		mism, size_bad = root_candidates(rows, system, dataset, resdir, gold_rel[dataset])
		key = {"dataset": dataset, "system": system}
		print(f"{system}/{dataset}: {len(rows)} q, empty_gold {sum(r['empty_gold'] for r in rows)}, "
		      f"rank join mismatches {mism}, candidate-size mismatches {size_bad}")
		scoreable = [r for r in rows if r["group"] != EMPTY]
		n_empty = len(rows) - len(scoreable)
		for label, rs in strata(scoreable, presence):
			c = compare(rs, label, n_empty)
			if label == "all_scoreable" and c.get("fc_mean_wh") is not None:
				c["fc_mean_ci_low"], c["fc_mean_ci_high"] = group_mean_ci(rs, FC)
				c["nfc_mean_ci_low"], c["nfc_mean_ci_high"] = group_mean_ci(rs, NFC)
			(summary if label == "all_scoreable" else avail).append({**key, **c})
			if label == "all_scoreable":
				avail.append({**key, **{k: v for k, v in c.items() if "mean_ci" not in k}})
		for group in (FC, NFC, EMPTY, None):
			work.append({**key, **workload(rows, group)})
		for r in fallback_rows(rows):
			fall.append({**key, **r})
		root.append({**key, **root_summary(rows)})

	bad = check_against_per_question(all_rows, os.path.join(ROOT, "results/analysis/c2_paper/per_question.csv"))
	print(f"cross-check vs results/analysis/c2_paper/per_question.csv: "
	      f"{'not found' if bad is None else f'{bad} disagreeing rows'}")

	write_csv(os.path.join(args.out, "correctness_energy_summary.csv"), summary)
	write_csv(os.path.join(args.out, "correctness_workload.csv"), work)
	write_csv(os.path.join(args.out, "correctness_energy_by_graph_availability.csv"), avail)
	write_csv(os.path.join(args.out, "fallback_energy.csv"), fall)
	write_csv(os.path.join(args.out, "root_candidate_availability.csv"), root)
	make_figure(summary, os.path.join(args.fig, "fig_correctness_vs_energy.pdf"))
	return 0


if __name__ == "__main__":
	sys.exit(main())
