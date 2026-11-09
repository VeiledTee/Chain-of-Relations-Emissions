"""Correctness/coverage analysis and the gold-entity-presence checker: pure logic only."""

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "measurement"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import build_gold_entity_presence as gp  # noqa: E402
import correctness_coverage_analysis as cc  # noqa: E402


def q(qid, f1, gpu_j, out=100, empty=False, **kw):
	r = {"question_id": qid, "f1": f1, "empty_gold": empty, "gpu_j": gpu_j,
	     "output_tokens": out, "group": cc.group_of(f1, empty)}
	r.update(kw)
	return r


class GroupTest(unittest.TestCase):
	def test_boundaries(self):
		self.assertEqual(cc.group_of(1.0, False), cc.FC)
		for f1 in (0.0, 0.5, 0.9999999):
			self.assertEqual(cc.group_of(f1, False), cc.NFC)

	def test_empty_gold_is_its_own_group_even_with_f1_1(self):
		# the canonical scorer gives F1 = 1 to an empty prediction on empty gold
		self.assertEqual(cc.group_of(1.0, True), cc.EMPTY)
		self.assertEqual(cc.group_of(0.0, True), cc.EMPTY)

	def test_compare_ignores_empty_gold_rows(self):
		rows = [q("a", 1.0, 3600), q("b", 1.0, 7200), q("c", 0.0, 10800),
		        q("d", 0.2, 14400), q("e", 1.0, 99999, empty=True)]
		c = cc.compare(rows, "all", n_empty_excluded=1)
		self.assertEqual((c["n_fully_correct"], c["n_not_fully_correct"]), (2, 2))
		self.assertAlmostEqual(c["fc_mean_wh"], 1.5)
		self.assertAlmostEqual(c["nfc_mean_wh"], 3.5)
		self.assertAlmostEqual(c["mean_ratio_nfc_over_fc"], 3.5 / 1.5)
		self.assertEqual(c["n_empty_gold_excluded"], 1)

	def test_compare_with_an_empty_side_reports_counts_only(self):
		c = cc.compare([q("a", 0.0, 10)], "s")
		self.assertEqual(c["n_fully_correct"], 0)
		self.assertNotIn("mean_diff_wh", c)


class BootstrapTest(unittest.TestCase):
	def test_deterministic_and_brackets_true_difference(self):
		rng = np.random.default_rng(1)
		a, b = rng.normal(10, 1, 400), rng.normal(12, 1, 300)
		r1 = cc.bootstrap_two_sample(a, b, cc.mean_stat, reps=2000)
		r2 = cc.bootstrap_two_sample(a, b, cc.mean_stat, reps=2000)
		self.assertEqual(r1, r2)
		lo, hi, rlo, rhi = r1
		self.assertLess(lo, b.mean() - a.mean())
		self.assertGreater(hi, b.mean() - a.mean())
		self.assertGreater(lo, 0)
		self.assertLess(rlo, b.mean() / a.mean())
		self.assertGreater(rhi, b.mean() / a.mean())
		self.assertEqual(cc.verdict(lo, hi), "higher_when_not_fully_correct")

	def test_identical_groups_not_resolved(self):
		a = np.arange(100, dtype=float)
		lo, hi, _, _ = cc.bootstrap_two_sample(a, a.copy(), cc.mean_stat, reps=2000)
		self.assertEqual(cc.verdict(lo, hi), "not_resolved")

	def test_ratio_of_totals_is_not_mean_of_ratios(self):
		num, den = np.array([[10.0, 30.0]]), np.array([[10.0, 10.0]])
		self.assertAlmostEqual(float(cc.ratio_of_totals(num, den)[0]), 2.0)
		num, den = np.array([[10.0, 30.0]]), np.array([[1.0, 29.0]])
		self.assertAlmostEqual(float(cc.ratio_of_totals(num, den)[0]), 40 / 30)


class FallbackTest(unittest.TestCase):
	def test_before_share_attributed_and_trajectory_basis(self):
		rows = [q("a", 0.0, 100.0, fallback_reason="x", fb_before_j=90.0, fb_in_j=10.0, fb_after_j=0.0),
		        q("b", 1.0, 50.0, fallback_reason=None)]
		allrow = cc.fallback_rows(rows)[0]
		self.assertEqual(allrow["fallback_reason"], "all")
		self.assertEqual(allrow["n"], 1)
		self.assertAlmostEqual(allrow["pct_before_fallback_attributed"], 90.0)
		self.assertAlmostEqual(allrow["pct_not_in_fallback_call_trajectory"], 90.0)
		self.assertAlmostEqual(allrow["pct_of_questions"], 50.0)


class RootOracleTest(unittest.TestCase):
	COR = ("Q: what does jamaican people speak?\n# TopicEntity(Jamaica) ?relation ?x\n"
	       "a.b.c; location.country.languages_spoken;\n# ?x ?relation TopicEntity(Jamaica)\n"
	       "d.e.f; http://rdf.freebase.com/key/wikipedia.en;\n\nAnswer: ")
	POG = ("Q: q?\nSubobjectives: ['x.y.z sub']\nRelations: a.b.c; location.country.languages_spoken;\n"
	       "Answer: ")

	def test_prompt_candidates_cor(self):
		self.assertEqual(cc.prompt_candidates(self.COR),
		                 ["a.b.c", "location.country.languages_spoken", "d.e.f",
		                  "http://rdf.freebase.com/key/wikipedia.en"])

	def test_prompt_candidates_pog_skips_subobjectives(self):
		self.assertEqual(cc.prompt_candidates(self.POG), ["a.b.c", "location.country.languages_spoken"])

	def test_parsed_selection_formats(self):
		self.assertEqual(cc.parsed_selection("['a.b.c']"), {"a.b.c"})
		self.assertEqual(cc.parsed_selection("[{'id': 'a.b.c', 'left': True, 'score': 0.9}]"), {"a.b.c"})
		self.assertEqual(cc.parsed_selection("not python"), set())

	def test_gold_relation_regex_skips_mids(self):
		sparql = ("PREFIX ns: <http://rdf.freebase.com/ns/>\nSELECT ?x WHERE { "
		          "ns:m.03_r3 ns:location.country.languages_spoken ?x . ?x ns:common.topic.notable_types ns:m.01m9 }")
		rels = {m for m in cc.GOLD_REL_RE.findall(sparql) if not cc.MID_RE.match(m)}
		self.assertEqual(rels, {"location.country.languages_spoken", "common.topic.notable_types"})


class GoldPresenceTest(unittest.TestCase):
	def present(self, mids, named=()):
		mids = set(mids)
		return {"in_any_triple": mids, "as_subject": mids, "as_object": mids, "has_name": set(named) or mids}

	def test_categories(self):
		self.assertEqual(gp.category({"parses": [], "n_values": 0, "n_bad": 0, "n_answers": 0}), gp.EMPTY_GOLD)
		self.assertEqual(gp.category({"parses": [set()], "n_values": 2, "n_bad": 0, "n_answers": 2}), gp.VALUE_ONLY)
		self.assertEqual(gp.category({"parses": [set()], "n_values": 0, "n_bad": 2, "n_answers": 2}), gp.ID_MISSING)
		self.assertEqual(gp.category({"parses": [{"m.1"}], "n_values": 1, "n_bad": 0, "n_answers": 2}), gp.MIXED)
		self.assertEqual(gp.category({"parses": [{"m.1"}], "n_values": 0, "n_bad": 0, "n_answers": 1}), gp.ENTITY)

	def test_all_present_is_parse_aware(self):
		g = {"parses": [{"m.a", "m.b"}, {"m.a"}], "n_values": 0, "n_bad": 0, "n_answers": 3}
		r = gp.question_row("Q", "webqsp", g, self.present({"m.a"}))
		self.assertEqual(r["n_gold_entities"], 2)
		self.assertEqual(r["n_present"], 1)
		self.assertTrue(r["any_gold_present"])
		self.assertTrue(r["all_gold_present"])          # parse 2 fully present
		self.assertFalse(r["all_gold_present_union"])   # m.b missing

	def test_absent_and_unrecoverable(self):
		g = {"parses": [{"m.a"}], "n_values": 0, "n_bad": 0, "n_answers": 1}
		r = gp.question_row("Q", "cwq", g, self.present(set()))
		self.assertEqual((r["any_gold_present"], r["all_gold_present"]), (False, False))
		e = gp.question_row("E", "webqsp", {"parses": [set()], "n_values": 0, "n_bad": 0, "n_answers": 0},
		                    self.present(set()))
		self.assertTrue(e["empty_or_unrecoverable_gold"])
		self.assertIsNone(e["any_gold_present"])

	def test_summary_excludes_unrecoverable_from_denominator(self):
		rows = [gp.question_row("A", "cwq", {"parses": [{"m.a"}], "n_values": 0, "n_bad": 0, "n_answers": 1},
		                        self.present({"m.a"})),
		        gp.question_row("B", "cwq", {"parses": [{"m.b"}], "n_values": 0, "n_bad": 0, "n_answers": 1},
		                        self.present({"m.a"})),
		        gp.question_row("C", "cwq", {"parses": [set()], "n_values": 0, "n_bad": 1, "n_answers": 1},
		                        self.present({"m.a"}))]
		s = gp.summarise(rows)[0]
		self.assertEqual((s["n_entity_gold"], s["n_id_missing_gold"]), (2, 1))
		self.assertAlmostEqual(s["pct_any_gold_present"], 50.0)
		self.assertAlmostEqual(s["pct_no_gold_present"], 50.0)

	def test_mid_regex_rejects_injection(self):
		self.assertTrue(gp.MID_RE.match("m.0117q3yz"))
		self.assertTrue(gp.MID_RE.match("g.11b60fcs_w"))
		self.assertFalse(gp.MID_RE.match("m.01> } DROP"))
		self.assertFalse(gp.MID_RE.match(""))


class RatioCITest(unittest.TestCase):
	def test_median_and_per_token_ratio_cis_bracket_point_estimates(self):
		rng = np.random.default_rng(0)
		rows = [q(f"f{i}", 1.0, 5.0 * t, out=int(t)) for i, t in enumerate(rng.integers(200, 400, 60))]
		rows += [q(f"n{i}", 0.0, 5.0 * t, out=int(t)) for i, t in enumerate(rng.integers(400, 800, 60))]
		c = cc.compare(rows, "all")
		self.assertLess(c["median_ratio_ci_low"], c["median_ratio_nfc_over_fc"])
		self.assertGreater(c["median_ratio_ci_high"], c["median_ratio_nfc_over_fc"])
		self.assertGreater(c["median_ratio_ci_low"], 1.0)
		# energy exactly proportional to output tokens: per-token ratio and its CI are 1
		self.assertAlmostEqual(c["j_per_output_token_ratio_ci_low"], 1.0, places=9)
		self.assertAlmostEqual(c["j_per_output_token_ratio_ci_high"], 1.0, places=9)
		self.assertAlmostEqual(c["j_per_output_token_ratio"], 1.0, places=9)


def dq(f1, gpu_j, depth, fb=None, empty=False):
	r = q("x", f1, gpu_j, empty=empty)
	r.update(max_depth=depth, fallback_reason=fb)
	return r


class DepthOutcomeTest(unittest.TestCase):
	def test_shares_outcome_and_flags(self):
		rows = [dq(1.0, 100, 1), dq(0.0, 100, 1), dq(0.0, 600, 3, fb="depth_exhausted"),
		        dq(1.0, 200, 3, empty=True)]
		out = {r["max_traversal_depth"]: r for r in cc.depth_outcome(rows, depth_limit=3)}
		self.assertEqual(sorted(out), [1, 3])
		self.assertAlmostEqual(sum(r["energy_share_pct"] for r in out.values()), 100.0)
		self.assertAlmostEqual(out[3]["energy_share_pct"], 80.0)
		# empty-gold row counts for energy but not for the fully-correct rate
		self.assertEqual((out[3]["n"], out[3]["n_scoreable"]), (2, 1))
		self.assertEqual(out[3]["fully_correct_pct"], 0.0)
		self.assertEqual(out[1]["fully_correct_pct"], 50.0)
		self.assertTrue(out[3]["is_deepest_observed"] and out[3]["is_depth_limit"])
		self.assertFalse(out[1]["is_deepest_observed"])
		self.assertEqual(out[3]["fallback_pct"], 50.0)


class FallbackSplitTest(unittest.TestCase):
	def test_split_excludes_empty_gold_and_partitions_by_fallback(self):
		rows = [dq(1.0, 100, 1), dq(0.0, 300, 1), dq(1.0, 200, 2, fb="x"), dq(0.0, 100, 2, fb="x"),
		        dq(0.0, 999, 2, fb="x", empty=True)]
		nf, fo = cc.fallback_split(rows)
		self.assertEqual((nf["stratum"], fo["stratum"]), ("non_fallback", "fallback_only"))
		self.assertEqual((nf["n_fully_correct"], nf["n_not_fully_correct"]), (1, 1))
		self.assertEqual((fo["n_fully_correct"], fo["n_not_fully_correct"]), (1, 1))
		self.assertAlmostEqual(nf["mean_ratio_nfc_over_fc"], 3.0)
		self.assertAlmostEqual(fo["mean_ratio_nfc_over_fc"], 0.5)


class RepeatTest(unittest.TestCase):
	R, X, S = "llm:relation_rank", "kg:relation_search", "llm:reverse_entity_select"

	def test_repeat_needs_earlier_nonempty_selection(self):
		labels = [self.R, self.X, self.R, self.R]
		steps = [("p1", "[]"), ("p1", "['a']"), ("p1", "['a']")]
		reps, between = cc.question_repeats(labels, steps)
		# first p1 selected nothing, so only the third call repeats the second
		self.assertEqual((reps, between), ([2], 0))

	def test_reverse_event_between_original_and_repeat(self):
		labels = [self.R, self.S, self.R, self.R]
		steps = [("p1", "[{'id': 'a'}]"), ("p1", "[{'id': 'a'}]"), ("p2", "[]")]
		reps, between = cc.question_repeats(labels, steps)
		self.assertEqual((reps, between), ([1], 1))

	def test_misaligned_join_raises(self):
		with self.assertRaises(ValueError):
			cc.question_repeats([self.R], [("p", "[]"), ("p", "[]")])


class PruneDiscardTest(unittest.TestCase):
	def reply(self, names, scores):
		import json
		return "```json\n" + json.dumps({"rationale": "r", "entity_by_relevance": names,
		                                 "entity_score": scores}) + "\n```"

	def test_size_bins(self):
		self.assertEqual([cc.prune_size_bin(n) for n in (2, 19, 20, 499, 500)],
		                 ["2-19", "2-19", "20-499", "20-499", "500+"])

	def test_causes(self):
		c = cc.classify_prune_reply
		self.assertEqual(c(self.reply(["a", "b"], [0.7, 0.3]), 2, 80, 512), "used")
		self.assertEqual(c(self.reply(["a", "b"], [1.0]), 2, 80, 512), "fewer_scores")
		self.assertEqual(c(self.reply(["a", "b", "c"], [0.5, 0.3, 0.2]), 2, 80, 512), "more_scores")
		self.assertEqual(c(self.reply(["a"], [1.0]), 40, 512, 512), "fewer_scores_truncated")
		self.assertEqual(c('{"rationale": "x", "entity_score": [0.1, 0.1,', 40, 512, 512), "truncated_no_json")
		self.assertEqual(c("no json here", 3, 20, 512), "no_json_complete")
		self.assertEqual(c('{"rationale": "x"}', 3, 20, 512), "invalid_score_field")
		self.assertEqual(c('{"entity_score": ["high", 0.1]}', 2, 20, 512), "invalid_score_field")
		self.assertEqual(c(None, 3, 0, 512), "empty_response")

	def test_used_matches_tool_behaviour(self):
		# the classifier calls the tool's own parser; uniform fallback iff not "used"
		from chain_of_relations.tools import entity_prune as ep
		r = self.reply(["a", "b"], [1.0])
		parsed, _ = ep._extract_entity_scores(r, ["a", "b"])
		self.assertEqual(ep._normalize_scores(parsed, 2), [0.5, 0.5])


class ForestFigureTest(unittest.TestCase):
	def test_renders_from_summary_csv(self):
		import csv
		import tempfile
		keys = ["mean_ratio_nfc_over_fc", "ratio_ci_low", "ratio_ci_high", "median_ratio_nfc_over_fc",
		        "median_ratio_ci_low", "median_ratio_ci_high", "j_per_output_token_ratio",
		        "j_per_output_token_ratio_ci_low", "j_per_output_token_ratio_ci_high"]
		with tempfile.TemporaryDirectory() as d:
			p = os.path.join(d, "s.csv")
			with open(p, "w", newline="") as f:
				w = csv.DictWriter(f, ["dataset", "system", "stratum"] + keys)
				w.writeheader()
				for ds, sy in cc.FOREST_ROWS:
					w.writerow({"dataset": ds, "system": sy, "stratum": "all_scoreable",
					            **dict(zip(keys, [1.2, 1.1, 1.3, 0.9, 0.85, 0.95, 1.0, 0.99, 1.01]))})
			out = os.path.join(d, "f.pdf")
			cc.forest_figure(p, out)
			self.assertTrue(os.path.getsize(out) > 0 and os.path.exists(out[:-4] + ".png"))


def tq(f1, gpu_j, out=100, fb=None, empty=False, **kw):
	"""A per-question row with every column the three-way stage reads."""
	r = q("x", f1, gpu_j, out=out, empty=empty)
	r.update({"fallback_reason": fb, "input_tokens": 10 * out, "llm_calls": 2, "kg_calls": 3,
	          "iterations": 1, "max_depth": 1, "wall_s": 1.0})
	r.update(kw)
	r["outcome3"] = cc.outcome3(f1, empty)
	return r


class ThreeWayGroupTest(unittest.TestCase):
	def test_boundaries(self):
		self.assertEqual(cc.outcome3(1.0, False), cc.FULL)
		self.assertEqual(cc.outcome3(0.0, False), cc.ZERO)
		for f1 in (1e-9, 0.5, 0.9999999):
			self.assertEqual(cc.outcome3(f1, False), cc.PART)
		with self.assertRaises(ValueError):
			cc.outcome3(1.5, False)

	def test_empty_gold_never_enters_an_outcome_group(self):
		# includes the scorer edge case: empty prediction vs empty gold scores F1 = 1
		for f1 in (0.0, 0.5, 1.0):
			self.assertEqual(cc.outcome3(f1, True), cc.EMPTY)

	def test_partition_counts_must_sum(self):
		rows = [tq(1.0, 1), tq(0.5, 1), tq(0.0, 1), tq(1.0, 1, empty=True)]
		c = cc.check_partition(rows, 4)
		self.assertEqual((c[cc.FULL], c[cc.PART], c[cc.ZERO], c[cc.EMPTY]), (1, 1, 1, 1))
		with self.assertRaises(SystemExit):
			cc.check_partition(rows, 5)

	def test_group_rows_exclude_empty_gold_from_scoreable_share(self):
		rows = [tq(1.0, 3600), tq(0.0, 7200), tq(0.0, 10800), tq(1.0, 99999, empty=True)]
		full = cc.group_row3(rows, cc.FULL, 3, 1, "CoR")
		zero = cc.group_row3(rows, cc.ZERO, 3, 1, "CoR")
		empty = cc.group_row3(rows, cc.EMPTY, 3, 1, "CoR")
		self.assertEqual((full["n"], zero["n"], empty["n"]), (1, 2, 1))
		self.assertAlmostEqual(full["mean_gpu_wh"], 1.0)
		self.assertAlmostEqual(zero["mean_gpu_wh"], 2.5)
		self.assertAlmostEqual(full["pct_of_scoreable"] + zero["pct_of_scoreable"], 100.0)
		self.assertIsNone(empty["pct_of_scoreable"])
		self.assertEqual(full["iteration_metric"], "dfs_states")

	def test_fallback_split_partitions_rows(self):
		rows = [tq(1.0, 1), tq(0.0, 1, fb="depth_exhausted"), tq(0.5, 1, fb="no_branches"), tq(0.0, 1)]
		s = dict(cc.split_strata(rows))
		self.assertEqual(len(s["all"]), 4)
		self.assertEqual(len(s["non_fallback"]) + len(s["fallback_only"]), 4)
		self.assertTrue(all(r["fallback_reason"] for r in s["fallback_only"]))
		self.assertFalse(any(r["fallback_reason"] for r in s["non_fallback"]))


class ThreeWayStatsTest(unittest.TestCase):
	def groups(self, seed=3):
		rng = np.random.default_rng(seed)
		ref = [tq(1.0, 5.0 * t, out=int(t)) for t in rng.integers(200, 400, 80)]
		cmp_ = [tq(0.0, 5.0 * t, out=int(t), fb="x" if i % 2 else None)
		        for i, t in enumerate(rng.integers(400, 800, 90))]
		return ref, cmp_

	def test_bootstrap_many_matches_single_statistic_bootstrap(self):
		rng = np.random.default_rng(5)
		a, b = rng.normal(10, 1, 70), rng.normal(11, 2, 50)
		many = cc.bootstrap_many({"v": a}, {"v": b}, {"m": (cc.mean_stat, ("v",)),
		                                              "d": (cc.median_stat, ("v",))}, reps=3000)
		self.assertEqual(many["m"], cc.bootstrap_two_sample(a, b, cc.mean_stat, reps=3000))
		self.assertEqual(many["d"], cc.bootstrap_two_sample(a, b, cc.median_stat, reps=3000))

	def test_deterministic_seed(self):
		ref, cmp_ = self.groups()
		self.assertEqual(cc.pairwise3(ref, cmp_), cc.pairwise3(ref, cmp_))

	def test_pairwise_mean_median_and_workload(self):
		ref, cmp_ = self.groups()
		p = cc.pairwise3(ref, cmp_)
		for s in ("mean", "median"):
			self.assertLess(p[f"{s}_ratio_ci_low"], p[f"{s}_ratio"])
			self.assertGreater(p[f"{s}_ratio_ci_high"], p[f"{s}_ratio"])
			self.assertEqual(p[f"{s}_ratio_ci_vs_1"], "above")
			self.assertEqual(p[f"{s}_diff_ci_vs_0"], "above")
		# energy proportional to output tokens: per-token ratio is exactly 1
		self.assertAlmostEqual(p["j_per_output_token_ratio"], 1.0, places=9)
		self.assertAlmostEqual(p["j_per_output_token_ratio_ci_low"], 1.0, places=9)
		self.assertAlmostEqual(p["llm_calls_ratio"], 1.0)
		self.assertAlmostEqual(p["fallback_pct_diff"], 100.0 * 45 / 90)
		# a constant reference fallback rate of 0 makes the fallback ratio undefined, not the diff
		self.assertLess(p["fallback_pct_diff_ci_low"], p["fallback_pct_diff"])

	def test_small_group_gets_no_interval(self):
		ref, cmp_ = self.groups()
		p = cc.pairwise3(ref, cmp_[:cc.MIN_N3 - 1])
		self.assertIn("note", p)
		self.assertNotIn("mean_ratio_ci_low", p)
		self.assertIn("mean_ratio", p)

	def test_ci_position(self):
		self.assertEqual(cc.ci_position(1.1, 1.3, 1.0), "above")
		self.assertEqual(cc.ci_position(0.7, 0.9, 1.0), "below")
		self.assertEqual(cc.ci_position(0.9, 1.1, 1.0), "includes")
		self.assertIsNone(cc.ci_position(None, 1.1, 1.0))

	def test_classify_pattern(self):
		c = cc.classify_pattern
		self.assertEqual(c("above", "above", "above"), "graded_increase_supported")
		self.assertEqual(c("above", "above", "includes"), "partial_zero_similar_both_above_full")
		self.assertEqual(c("includes", "above", "above"), "only_zero_f1_differs")
		self.assertEqual(c("above", "includes", "includes"), "only_partial_differs")
		self.assertEqual(c("above", "includes", "below"), "non_monotonic")
		self.assertEqual(c("includes", "includes", "includes"), "no_clear_separation")
		self.assertEqual(c(None, "above", "above"), "insufficient_n")
		self.assertTrue(set(cc.PATTERNS) >= {c(*x) for x in [("above",) * 3, ("includes",) * 3]})


class SpearmanTest(unittest.TestCase):
	def test_matches_scipy_with_ties(self):
		from scipy.stats import spearmanr
		rng = np.random.default_rng(2)
		f1 = rng.choice([0.0, 0.5, 1.0], 300)
		e = rng.normal(1, 0.2, 300) - 0.3 * f1
		rho = float(cc.spearman_rows(f1[None, :], e[None, :])[0])
		self.assertAlmostEqual(rho, spearmanr(f1, e).statistic, places=12)

	def test_bootstrap_deterministic_and_brackets(self):
		rng = np.random.default_rng(4)
		f1 = rng.choice([0.0, 1.0], 400)
		e = rng.normal(1, 0.2, 400) - 0.2 * f1
		r1 = cc.spearman_ci(f1, e, reps=2000)
		self.assertEqual(r1, cc.spearman_ci(f1, e, reps=2000))
		rho, lo, hi, bad = r1
		self.assertTrue(lo < rho < hi < 0)
		self.assertEqual(bad, 0)

	def test_continuous_row_excludes_empty_gold(self):
		rows = [tq(f, 100 * (2 - f)) for f in (0.0, 0.0, 0.5, 1.0, 1.0)] + [tq(1.0, 1e6, empty=True)]
		r = cc.continuous_row(rows)
		self.assertEqual(r["n"], 5)
		self.assertAlmostEqual(r["spearman_rho"], -1.0)


class NoScratchInputsTest(unittest.TestCase):
	def test_inputs_and_default_outputs_are_tracked_repo_paths(self):
		paths = [os.path.join("measurement", "runs", run) for _, _, run, _ in cc.RUNS]
		paths += [resdir for _, _, _, resdir in cc.RUNS] + list(cc.GOLD_SPARQL.values())
		for p in paths:
			self.assertFalse(os.path.isabs(p), p)
			self.assertFalse(any(s in p.lower() for s in ("tmp", "temp", "scratch")), p)
		import inspect
		src = inspect.getsource(cc.main) + inspect.getsource(cc.three_way)
		self.assertIn("results/tables/correctness_coverage", src)
		self.assertNotRegex(src.lower(), r"/tmp|scratch|tempfile")
		# the three-way stage reads only the frozen run directories and the
		# canonical per-question cross-check, both rooted in the repository
		self.assertIn("results/analysis/c2_paper/per_question.csv", src)


if __name__ == "__main__":
	unittest.main()
