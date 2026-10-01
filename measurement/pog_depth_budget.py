"""PoG depth budget: what a lower --depth cap would have cost and scored.

Question: how much effectiveness does each additional PoG search depth buy for
the GPU energy it consumes?

Baseline PoG loops `for current_depth in range(1, self.depth + 1)` and reads
self.depth nowhere else, so under a lower cap every operation up to the cap is
what the frozen run already executed, and the run then makes the closed-book
depth_exhausted call (question-only prompt). A frozen trajectory therefore
reconstructs a capped run as follows, per question:

    answered from the graph at depth <= cap   unchanged
    ended in closed-book fallback             events up to the cap + its own
                                              closed-book call; frozen answer
    answered from the graph at depth > cap    events up to the cap + ONE new
      ("replaced")                            closed-book call; that call's answer

Only the replaced questions need new inference. `plan` lists them; they are
then run through the normal measured pipeline with --method pog-depth-fallback
(chain_of_relations/methods/pog_depth_fallback); `report` joins the two.

    python measurement/pog_depth_budget.py plan --dataset webqsp --cap 1
    python measurement/measure_run.py --tag depthfb_webqsp_cap1 -- \
        --method pog-depth-fallback --dataset webqsp --kb freebase --depth 1 \
        --question_ids_file results/pog-depth-budget/webqsp_cap1/replaced_question_ids.txt \
        --output_dir results/pog-depth-budget/webqsp_cap1/fallback \
        --temperature_exploration 0.01 --temperature_reasoning 0.01 --save_detail true
    python measurement/pog_depth_budget.py report --dataset webqsp --cap 1 \
        --fallback-run measurement/runs/depthfb_webqsp_cap1

What is measured and what is reconstructed
------------------------------------------
Measured: the frozen events' GPU energy, the new closed-book calls, and the
canonical score of every answer (measurement/export_outcomes.py). Reconstructed:
the capped run itself, on the assumption that its trajectory up to the cap is
the frozen one. Inference is not deterministic, so this is a paired estimate of
a capped run, not a replay of one. Energy is attributed event energy (GPU
only); CPU and DRAM are not measured on this host and are not reported.

Writes into --out only. The frozen run and predictions are read, never written.
"""

import argparse
import collections
import csv
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import export_outcomes  # noqa: E402

DIRECT = "llm:direct_answer"
REASON = "llm:reason"
J_PER_WH = 3600.0
METRICS = ("hit1", "precision", "recall", "f1")
FROZEN = {
	"webqsp": ("measurement/runs/pog_webqsp_gemma4b_0905_0856", "results/pog/webqsp/gemma-3-4b-it/predict.jsonl", 3),
	"cwq": ("measurement/runs/gemma4b_full_pog_cwq_0919_1646", "results/pog/cwq/gemma-3-4b-it/predict.jsonl", 4),
}
CALL_FIELDS = ("question_id", "prompt", "raw_reply", "parsed_answer", "input_tokens", "output_tokens",
               "gpu_energy_j", "frozen_answer_depth", "frozen_hit1", "frozen_f1", "fallback_hit1",
               "fallback_precision", "fallback_recall", "fallback_f1", "hit1_transition")
SUMMARY_FIELDS = ("dataset", "depth_cap", "n_questions", "hit1", "precision", "recall", "f1", "kgr",
                  "gpu_wh_per_question", "gpu_wh_total", "fallback_rate", "stopped_by_cap_rate",
                  "replaced_questions")


def load_events(run_dir):
	path = os.path.join(run_dir, "events_attributed.jsonl")
	with open(path) as f:
		return [json.loads(line) for line in f if line.strip()]


def is_fallback_event(event):
	meta = event.get("meta") or {}
	return bool(meta.get("fallback")) or meta.get("fallback_reason") is not None


def profile(events):
	"""Per question: its events, whether it fell back, and its answer depth."""
	by_question = collections.defaultdict(list)
	for event in events:
		by_question[event["question_id"]].append(event)
	out = {}
	for question_id, group in by_question.items():
		group.sort(key=lambda e: e.get("step_index") or 0)
		reason_depths = [e.get("traversal_depth") for e in group if e["operation_label"] == REASON]
		depths = [e["traversal_depth"] for e in group if e.get("traversal_depth") is not None]
		out[question_id] = {
			"events": group,
			"fallback": any(is_fallback_event(e) for e in group),
			"answer_depth": reason_depths[-1] if reason_depths else None,
			"max_depth": max(depths) if depths else 0,
		}
	return out


def replaced_questions(profiles, cap):
	"""Questions the frozen run answered from the graph at a depth beyond the cap."""
	return sorted(q for q, p in profiles.items()
	              if not p["fallback"] and (p["answer_depth"] or 0) > cap)


def kept_events(question_profile, cap):
	"""Frozen events a capped run would also execute.

	Everything up to the cap, plus the question's own closed-book call wherever
	it happened: a question that fell back beyond the cap falls back at the cap
	instead, with the same question-only prompt.
	"""
	return [e for e in question_profile["events"]
	        if e["operation_label"] == DIRECT
	        or e.get("traversal_depth") is None or e["traversal_depth"] <= cap]


def reconstruct(profiles, scores, cap, fallback_events=None, fallback_scores=None):
	"""One row per question for a run capped at `cap`.

	fallback_events / fallback_scores: {question_id: event} and {question_id:
	score row} for the replaced questions. Both are required for every replaced
	question; a missing one raises rather than being filled in.
	"""
	replaced = set(replaced_questions(profiles, cap))
	rows = {}
	for question_id, p in profiles.items():
		events = kept_events(p, cap)
		row = {"replaced": question_id in replaced, "stopped_by_cap": p["max_depth"] > cap,
		       "depth_reached": min(p["max_depth"], cap)}
		if question_id in replaced:
			if fallback_events is None or question_id not in fallback_events:
				raise KeyError(f"no measured closed-book call for replaced question {question_id}")
			if fallback_scores is None or question_id not in fallback_scores:
				raise KeyError(f"no scored closed-book answer for replaced question {question_id}")
			events = events + [fallback_events[question_id]]
			score = fallback_scores[question_id]
			row["fallback"] = True
		else:
			score = scores[question_id]
			row["fallback"] = p["fallback"]
		energies = [e.get("gpu_energy_j") for e in events]
		if any(v is None for v in energies):
			raise ValueError(f"an event of {question_id} has no GPU energy; refusing to sum")
		row["gpu_energy_j"] = sum(energies)
		row["events"] = events
		for metric in METRICS:
			row[metric] = float(score[metric])
		rows[question_id] = row
	return rows


def summarize(rows):
	n = len(rows)
	out = {"n_questions": n}
	for metric in METRICS:
		out[metric] = 100.0 * sum(r[metric] for r in rows.values()) / n
	out["fallback_rate"] = 100.0 * sum(r["fallback"] for r in rows.values()) / n
	out["kgr"] = 100.0 - out["fallback_rate"]
	out["gpu_wh_total"] = sum(r["gpu_energy_j"] for r in rows.values()) / J_PER_WH
	out["gpu_wh_per_question"] = out["gpu_wh_total"] / n
	out["stopped_by_cap_rate"] = 100.0 * sum(r["stopped_by_cap"] for r in rows.values()) / n
	out["replaced_questions"] = sum(r["replaced"] for r in rows.values())
	return out


def operation_table(rows):
	"""{label: (calls per question, Wh per question)} over the rows' events."""
	n = len(rows)
	calls, energy = collections.Counter(), collections.Counter()
	for row in rows.values():
		for event in row["events"]:
			calls[event["operation_label"]] += 1
			energy[event["operation_label"]] += event["gpu_energy_j"]
	return {label: (calls[label] / n, energy[label] / J_PER_WH / n) for label in calls}


def paired_ci(base_rows, new_rows, key, scale=1.0):
	"""Mean paired difference and its 95% bootstrap CI (questions resampled)."""
	from thesis_figures import bootstrap_ci
	diffs = [(new_rows[q][key] - base_rows[q][key]) * scale for q in sorted(base_rows)]
	low, high = bootstrap_ci(diffs, statistics.fmean)
	return statistics.fmean(diffs), low, high


def score_index(predictions, dataset):
	return {row["question_id"]: row for row in export_outcomes.score(predictions, dataset, "PoG")}


def _resolve(path):
	return path if os.path.isabs(path) else os.path.join(ROOT, path)


def _case_dir(out, dataset, cap):
	return os.path.join(_resolve(out), f"{dataset}_cap{cap}")


def cmd_plan(args):
	run_dir, predictions, baseline_cap = FROZEN[args.dataset]
	profiles = profile(load_events(_resolve(args.run or run_dir)))
	scores = score_index(_resolve(args.predictions or predictions), args.dataset)
	ids = replaced_questions(profiles, args.cap)
	case = _case_dir(args.out, args.dataset, args.cap)
	os.makedirs(case, exist_ok=True)
	path = os.path.join(case, "replaced_question_ids.txt")
	with open(path, "w") as f:
		f.write("\n".join(ids) + "\n")
	correct = sum(scores[q]["hit1"] for q in ids)
	print(f"{args.dataset}: frozen cap {baseline_cap} -> cap {args.cap}")
	print(f"  questions answered from the graph beyond depth {args.cap}: {len(ids)} "
	      f"({correct:.0f} of them Hit@1-correct in the frozen run)")
	print(f"  these need one closed-book call each; ids written to {path}")
	return 0


def _fallback_details(predictions_dir):
	"""{question_id: (prompt, raw reply, parsed answer)} from the fallback run's detail files."""
	out = {}
	for name in os.listdir(predictions_dir):
		if not name.endswith(".json") or name == "param.json":
			continue
		with open(os.path.join(predictions_dir, name)) as f:
			detail = json.load(f)
		steps = [s for s in detail.get("step_history", []) if s.get("operation_type") == "generate_directly"]
		if steps:
			out[detail["id"]] = (steps[-1].get("prompt"), steps[-1].get("response"),
			                     "; ".join(r.get("name", "") for r in detail.get("results", [])))
	return out


def cmd_report(args):
	run_dir, predictions, baseline_cap = FROZEN[args.dataset]
	frozen_events = load_events(_resolve(args.run or run_dir))
	profiles = profile(frozen_events)
	scores = score_index(_resolve(args.predictions or predictions), args.dataset)
	case = _case_dir(args.out, args.dataset, args.cap)
	fallback_predictions = _resolve(args.fallback_predictions
	                                or os.path.join(case, "fallback", "predict.jsonl"))
	fb_events_all = load_events(_resolve(args.fallback_run))
	fb_direct = collections.defaultdict(list)
	for event in fb_events_all:
		if event["operation_label"] == DIRECT:
			fb_direct[event["question_id"]].append(event)
	problems = [q for q, evs in fb_direct.items() if len(evs) != 1 or evs[0].get("status") != "ok"]
	if problems:
		sys.exit(f"ERROR: {len(problems)} replaced question(s) lack exactly one successful "
		         f"closed-book call, e.g. {problems[:3]}")
	fb_events = {q: evs[0] for q, evs in fb_direct.items()}
	fb_scores = score_index(fallback_predictions, args.dataset)
	for key in ("model_name", "model_revision"):
		frozen_v = {e.get(key) for e in frozen_events}
		new_v = {e.get(key) for e in fb_events_all}
		if frozen_v != new_v:
			sys.exit(f"ERROR: {key} differs between the frozen run {sorted(map(str, frozen_v))} "
			         f"and the fallback run {sorted(map(str, new_v))}")

	base = reconstruct(profiles, scores, baseline_cap)
	capped = reconstruct(profiles, scores, args.cap, fb_events, fb_scores)
	replaced = sorted(q for q, r in capped.items() if r["replaced"])
	sb, sc = summarize(base), summarize(capped)

	print(f"=== PoG depth budget: {args.dataset}, depth {baseline_cap} (frozen) -> {args.cap} (reconstructed) ===")
	print(f"{'':28}{'depth ' + str(baseline_cap):>12}{'depth ' + str(args.cap):>12}{'delta':>10}")
	for label, key, digits in (("H@1", "hit1", 2), ("Precision", "precision", 2), ("Recall", "recall", 2),
	                           ("F1", "f1", 2), ("KGR (1 - fallback rate)", "kgr", 2),
	                           ("GPU Wh/question", "gpu_wh_per_question", 4), ("GPU Wh total", "gpu_wh_total", 1),
	                           ("fallback rate %", "fallback_rate", 2),
	                           ("stopped by cap %", "stopped_by_cap_rate", 2)):
		print(f"{label:28}{sb[key]:12.{digits}f}{sc[key]:12.{digits}f}{sc[key] - sb[key]:+10.{digits}f}")
	pct = 100.0 * (sc["gpu_wh_per_question"] - sb["gpu_wh_per_question"]) / sb["gpu_wh_per_question"]
	print(f"GPU energy change: {pct:+.1f}%")

	print("\npaired differences, capped - frozen (95% bootstrap CI over questions):")
	for label, key, scale in (("GPU Wh/question", "gpu_energy_j", 1.0 / J_PER_WH), ("H@1 points", "hit1", 100.0),
	                          ("F1 points", "f1", 100.0)):
		mean, low, high = paired_ci(base, capped, key, scale)
		print(f"  {label:18} {mean:+.4f} [{low:+.4f}, {high:+.4f}]")

	trans = collections.Counter()
	for q in replaced:
		trans[(int(scores[q]["hit1"]), int(fb_scores[q]["hit1"]))] += 1
	print(f"\nreplaced questions (graph answer beyond depth {args.cap} -> closed-book): {len(replaced)}")
	print(f"  frozen correct, closed-book correct (recovered): {trans[(1, 1)]}")
	print(f"  frozen correct, closed-book wrong   (lost)     : {trans[(1, 0)]}")
	print(f"  frozen wrong,   closed-book correct (improved) : {trans[(0, 1)]}")
	print(f"  frozen wrong,   closed-book wrong              : {trans[(0, 0)]}")
	f1_up = sum(fb_scores[q]["f1"] > scores[q]["f1"] for q in replaced)
	f1_down = sum(fb_scores[q]["f1"] < scores[q]["f1"] for q in replaced)
	print(f"  F1 higher with closed-book: {f1_up}, lower: {f1_down}, equal: {len(replaced) - f1_up - f1_down}")
	details = _fallback_details(os.path.dirname(fallback_predictions))
	empty = sum(1 for q in replaced if not (details.get(q) or ("", "", ""))[2])
	print(f"  empty closed-book answers (baseline would use frontier names; not replayable): {empty}")
	fb_j = [fb_events[q]["gpu_energy_j"] for q in replaced]
	if fb_j:
		print(f"  new closed-book calls: mean {statistics.fmean(fb_j) / J_PER_WH:.4f} Wh, "
		      f"total {sum(fb_j) / J_PER_WH:.2f} Wh")

	print("\ndepth reached (share of questions):")
	for name, rows in (("frozen", base), ("capped", capped)):
		dist = collections.Counter(r["depth_reached"] for r in rows.values())
		print(f"  {name}: " + "  ".join(f"d{d}={100.0 * c / len(rows):.1f}%" for d, c in sorted(dist.items())))

	ob, oc = operation_table(base), operation_table(capped)
	print("\noperation (calls/question, Wh/question): frozen -> capped")
	for label in sorted(set(ob) | set(oc), key=lambda k: -ob.get(k, (0, 0))[1]):
		b, c = ob.get(label, (0.0, 0.0)), oc.get(label, (0.0, 0.0))
		if b[1] < 1e-4 and c[1] < 1e-4:
			continue
		print(f"  {label:34} {b[0]:6.2f} -> {c[0]:6.2f}   {b[1]:.4f} -> {c[1]:.4f}")

	os.makedirs(case, exist_ok=True)
	with open(os.path.join(case, "fallback_calls.csv"), "w", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=CALL_FIELDS, lineterminator="\n")
		writer.writeheader()
		for q in replaced:
			prompt, reply, answer = details.get(q, ("", "", ""))
			event = fb_events[q]
			writer.writerow({
				"question_id": q, "prompt": prompt, "raw_reply": reply, "parsed_answer": answer,
				"input_tokens": event.get("input_tokens"), "output_tokens": event.get("output_tokens"),
				"gpu_energy_j": event["gpu_energy_j"], "frozen_answer_depth": profiles[q]["answer_depth"],
				"frozen_hit1": scores[q]["hit1"], "frozen_f1": scores[q]["f1"],
				"fallback_hit1": fb_scores[q]["hit1"], "fallback_precision": fb_scores[q]["precision"],
				"fallback_recall": fb_scores[q]["recall"], "fallback_f1": fb_scores[q]["f1"],
				"hit1_transition": f"{int(scores[q]['hit1'])}->{int(fb_scores[q]['hit1'])}"})
	with open(os.path.join(case, "summary.csv"), "w", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, lineterminator="\n")
		writer.writeheader()
		for cap, summary in ((baseline_cap, sb), (args.cap, sc)):
			writer.writerow(dict({k: summary[k] for k in SUMMARY_FIELDS if k in summary},
			                     dataset=args.dataset, depth_cap=cap))
	print(f"\nwrote {case}/fallback_calls.csv and summary.csv")
	return 0


def main(argv=None):
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	sub = ap.add_subparsers(dest="command", required=True)
	for name in ("plan", "report"):
		p = sub.add_parser(name)
		p.add_argument("--dataset", required=True, choices=sorted(FROZEN))
		p.add_argument("--cap", required=True, type=int, help="lower depth cap to reconstruct")
		p.add_argument("--run", default="", help="frozen PoG run directory (default: the C2 run)")
		p.add_argument("--predictions", default="", help="frozen PoG predict.jsonl (default: the C2 file)")
		p.add_argument("--out", default="results/pog-depth-budget")
	report = sub.choices["report"]
	report.add_argument("--fallback-run", required=True, help="measured pog-depth-fallback run directory")
	report.add_argument("--fallback-predictions", default="",
	                    help="its predict.jsonl (default: <out>/<dataset>_cap<k>/fallback/predict.jsonl)")
	args = ap.parse_args(argv)
	return cmd_plan(args) if args.command == "plan" else cmd_report(args)


if __name__ == "__main__":
	sys.exit(main())
