"""Canonical paper bootstrap (measurement/paper_bootstrap.py): deterministic synthetic checks."""

import csv
import os
import statistics
import sys
import tempfile
import types
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "measurement"))

import paper_bootstrap as pb  # noqa: E402


class ConventionTest(unittest.TestCase):
	def test_constants(self):
		self.assertEqual(pb.N_RESAMPLES, 100_000)
		self.assertEqual(pb.SEED, 42)
		self.assertEqual(pb.CI_LEVEL, 0.95)

	def test_percentile_ci_is_linear_2_5_and_97_5(self):
		np.testing.assert_allclose(pb.percentile_ci(np.arange(101.0)), (2.5, 97.5), rtol=1e-12)
		np.testing.assert_allclose(pb.percentile_ci(np.arange(1001.0)), (25.0, 975.0), rtol=1e-12)
		# linear interpolation between order statistics, not a nearest-rank pick
		np.testing.assert_allclose(pb.percentile_ci([0.0, 10.0]), (0.25, 9.75), rtol=1e-12)

	def test_percentile_ci_rejects_nonfinite_and_empty(self):
		with self.assertRaises(ValueError):
			pb.percentile_ci([1.0, np.nan])
		with self.assertRaises(ValueError):
			pb.percentile_ci([])

	def test_default_draw_count(self):
		self.assertEqual(len(pb.one_sample_draws(np.arange(5.0), pb.mean)), 100_000)

	def test_deterministic_and_independent_of_call_order(self):
		rng = np.random.default_rng(0)
		a, b = rng.gamma(2, 1, 60), rng.gamma(2, 1.2, 60)
		first = pb.paired(a, b, pb.mean_ratio)
		pb.paired(b, a, pb.mean_diff)  # an unrelated call in between must not shift the stream
		self.assertEqual(first, pb.paired(a, b, pb.mean_ratio))

	def test_draws_match_seed_42_reference(self):
		"""Replicates are default_rng(42) indices in CHUNK blocks, statistic recomputed per replicate."""
		x = np.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0])
		rng = np.random.default_rng(42)
		idx = np.concatenate([rng.integers(0, 7, size=(pb.CHUNK, 7)) for _ in range(3)])
		expected = x[idx].mean(1)
		np.testing.assert_array_equal(pb.one_sample_draws(x, pb.mean, reps=3 * pb.CHUNK), expected)
		lo, hi = np.percentile(expected, [2.5, 97.5])
		self.assertEqual(pb.one_sample(x, pb.mean, reps=3 * pb.CHUNK), (x.mean(), lo, hi))


class PairedTest(unittest.TestCase):
	def test_zero_difference_gives_degenerate_interval(self):
		a = np.array([0.5, 2.0, 7.0, 1.0, 3.5])
		self.assertEqual(pb.paired(a, a.copy(), pb.mean_diff), (0.0, 0.0, 0.0))
		self.assertEqual(pb.paired(a, a.copy(), pb.mean_ratio), (1.0, 1.0, 1.0))
		self.assertEqual(pb.paired(a, a.copy(), pb.mean_pct_change), (0.0, 0.0, 0.0))

	def test_constant_negative_shift_is_exact_only_when_paired(self):
		a = np.array([10.0, 50.0, 3.0, 80.0, 20.0, 7.0])
		b = a - 2.0
		est, lo, hi = pb.paired(a, b, pb.mean_diff)
		self.assertAlmostEqual(est, -2.0)
		self.assertAlmostEqual(lo, -2.0, places=10)
		self.assertAlmostEqual(hi, -2.0, places=10)
		# the same data treated as independent groups is far wider: pairing matters
		ind = pb.two_sample({"v": a}, {"v": b}, {"m": (pb.mean, ("v",))})["m"]
		self.assertLess(ind[0], -10)
		self.assertGreater(ind[1], 6)

	def test_proportional_energy_ratio_is_exact_under_pairing(self):
		a = np.array([1.0, 4.0, 9.0, 16.0, 100.0])
		est, lo, hi = pb.paired(a, 3 * a, pb.mean_ratio)
		self.assertAlmostEqual(est, 3.0)
		self.assertAlmostEqual(lo, 3.0, places=12)
		self.assertAlmostEqual(hi, 3.0, places=12)
		est, lo, hi = pb.paired(a, 0.8 * a, pb.mean_pct_change)
		self.assertAlmostEqual(est, -20.0)
		self.assertAlmostEqual(lo, -20.0, places=10)
		self.assertAlmostEqual(hi, -20.0, places=10)

	def test_ratio_of_means_not_mean_of_ratios(self):
		"""Unequal energy distribution: one cheap question doubles, one expensive one is unchanged."""
		a, b = np.array([1.0, 100.0]), np.array([2.0, 100.0])
		est, lo, hi = pb.paired(a, b, pb.mean_ratio)
		self.assertAlmostEqual(est, 102 / 101)  # mean of per-question ratios would be 1.5
		draws = pb.paired_draws(a, b, pb.mean_ratio)
		# each replicate is a ratio of resampled means: only these three values are possible
		possible = np.array([2.0, 1.0, (2.0 + 100.0) / (1.0 + 100.0)])
		self.assertTrue(np.all(np.isclose(draws[:, None], possible[None, :]).any(1)))
		self.assertFalse(np.isclose(draws, 1.5).any())
		self.assertEqual((lo, hi), (1.0, 2.0))

	def test_pct_change_is_ratio_minus_one(self):
		rng = np.random.default_rng(3)
		a, b = rng.gamma(2, 1, 80), rng.gamma(2, 1.3, 80)
		r = pb.paired(a, b, pb.mean_ratio)
		p = pb.paired(a, b, pb.mean_pct_change)
		np.testing.assert_allclose(p, [(x - 1) * 100 for x in r], rtol=1e-12)

	def test_negative_difference_interval_below_zero(self):
		rng = np.random.default_rng(7)
		a = rng.uniform(0, 1, 300)
		b = np.clip(a - 0.2 + rng.normal(0, 0.05, 300), 0, 1)
		est, lo, hi = pb.paired(a, b, pb.mean_diff)
		self.assertTrue(lo < est < hi < 0)
		self.assertLess(lo, -0.15)

	def test_shared_index_per_replicate(self):
		"""b is a per-question relabelling of a: paired draws track a[idx] exactly."""
		a = np.arange(1.0, 21.0)
		b = a * 10 + 1
		d = pb.paired_draws(a, b, lambda x, y: np.mean(y, -1) - 10 * np.mean(x, -1), reps=5000)
		np.testing.assert_allclose(d, 1.0)

	def test_direction_is_b_over_a(self):
		a, b = np.array([1.0, 1.0, 1.0]), np.array([2.0, 2.0, 2.0])
		self.assertEqual(pb.paired(a, b, pb.mean_ratio)[0], 2.0)
		self.assertEqual(pb.paired(a, b, pb.mean_diff)[0], 1.0)

	def test_rejects_unpaired_shapes(self):
		with self.assertRaises(ValueError):
			pb.paired(np.ones(3), np.ones(4), pb.mean_diff)
		with self.assertRaises(ValueError):
			pb.paired(np.ones((2, 2)), np.ones((2, 2)), pb.mean_diff)


class OneAndTwoSampleTest(unittest.TestCase):
	def test_one_sample_constant(self):
		self.assertEqual(pb.one_sample(np.full(9, 4.2), pb.mean), (4.2, 4.2, 4.2))

	def test_one_sample_joint_columns_stay_aligned(self):
		x = np.arange(1.0, 31.0)
		d = pb.one_sample_draws((x, 2 * x), lambda u, v: np.mean(v, -1) / np.mean(u, -1), reps=2000)
		np.testing.assert_allclose(d, 2.0)

	def test_two_sample_unequal_sizes_and_direction(self):
		rng = np.random.default_rng(11)
		a, b = rng.normal(10, 1, 40), rng.normal(13, 3, 170)
		out = pb.two_sample({"v": a}, {"v": b}, {"m": (pb.mean, ("v",))})["m"]
		dlo, dhi, rlo, rhi = out
		self.assertTrue(0 < dlo < b.mean() - a.mean() < dhi)
		self.assertTrue(1 < rlo < b.mean() / a.mean() < rhi)

	def test_two_sample_zero_difference_brackets_zero(self):
		a = np.arange(50.0)
		dlo, dhi, rlo, rhi = pb.two_sample({"v": a}, {"v": a.copy()}, {"m": (pb.mean, ("v",))})["m"]
		self.assertTrue(dlo < 0 < dhi)
		self.assertTrue(rlo < 1 < rhi)

	def test_two_sample_undefined_ratio_is_none(self):
		out = pb.two_sample({"v": np.zeros(25)}, {"v": np.ones(25)}, {"m": (pb.mean, ("v",))})["m"]
		self.assertEqual(out, (1.0, 1.0, None, None))

	def test_two_sample_ratio_of_totals(self):
		a = {"j": np.array([10.0, 30.0] * 15), "t": np.array([10.0, 10.0] * 15)}
		b = {"j": np.array([20.0, 60.0] * 15), "t": np.array([10.0, 10.0] * 15)}
		_, _, rlo, rhi = pb.two_sample(a, b, {"r": (pb.ratio_of_totals, ("j", "t"))})["r"]
		# per-group J/token is 1..3 depending on the mix; the b/a ratio stays near 2
		self.assertLess(rlo, 2.0)
		self.assertGreater(rhi, 2.0)


class CallerTest(unittest.TestCase):
	"""The paper scripts route through the canonical implementation."""

	def test_thesis_figures_bootstrap_ci(self):
		import thesis_figures as tf
		vals = [1.0, 5.0, 2.0, 8.0, 3.0, 13.0]
		self.assertEqual(tf.bootstrap_ci(vals, statistics.mean), pb.one_sample(vals, pb.mean)[1:])
		self.assertEqual(tf.BOOTSTRAP_REPS, 100_000)
		self.assertEqual(tf.SEED, 42)
		with self.assertRaises(TypeError):
			tf.bootstrap_ci(vals, statistics.median)

	def test_c2_paper_analysis_wrappers(self):
		import c2_paper_analysis as c2
		rng = np.random.default_rng(5)
		a, b = rng.gamma(2, 1, 50), rng.gamma(2, 1.1, 50)
		self.assertEqual(c2.paired_ratio_bootstrap(a, b), pb.paired(a, b, pb.mean_pct_change))
		self.assertEqual(c2.paired_bootstrap(a, b, c2.mean_ratio), pb.paired(a, b, pb.mean_ratio))
		est, lo, hi = c2.paired_bootstrap(a, b, c2.mean_diff_pts)
		self.assertAlmostEqual(est, 100 * (b.mean() - a.mean()))
		self.assertEqual(c2.bootstrap_mean(b - a), pb.one_sample(b - a, pb.mean))
		self.assertEqual((c2.BOOTSTRAP_REPS, c2.BOOTSTRAP_SEED), (100_000, 42))

	def test_correctness_coverage_wrappers(self):
		import correctness_coverage_analysis as cc
		rng = np.random.default_rng(6)
		a, b = rng.normal(10, 1, 70), rng.normal(11, 2, 50)
		self.assertEqual(cc.bootstrap_two_sample(a, b, cc.mean_stat),
		                 pb.two_sample({"v": a}, {"v": b}, {"m": (pb.mean, ("v",))})["m"])
		self.assertEqual((cc.REPS, cc.SEED), (100_000, 42))


class PairedReductionTestTest(unittest.TestCase):
	"""One-sided null-imposed studentized paired bootstrap (paired_reduction_test)."""

	REPS = 999

	def test_rejection_rate_at_null_boundary_is_near_alpha(self):
		# Population means equal (H0 boundary: both arms have mean 4). Arms are
		# right-skewed with unequal shapes (gamma(2) vs gamma(0.5) noise) and
		# correlated through a shared skewed per-question factor. Like any test of
		# a mean, size depends on skewness at finite n: for much heavier tails
		# (e.g. lognormal sigma=1.5 at n=60) the test is anti-conservative.
		rng = np.random.default_rng(11)
		rejections, sims = 0, 300
		for k in range(sims):
			shared = rng.gamma(2.0, 1.0, 200)
			a = shared + rng.gamma(2.0, 1.0, 200)
			b = shared + rng.gamma(0.5, 4.0, 200)
			_, p = pb.paired_reduction_test(a, b, reps=self.REPS, seed=k)
			rejections += p <= 0.05
		self.assertGreaterEqual(rejections / sims, 0.02)
		self.assertLessEqual(rejections / sims, 0.09)

	def test_rejection_rate_symmetric_null(self):
		rng = np.random.default_rng(12)
		rejections, sims = 0, 300
		for k in range(sims):
			a = rng.gamma(2.0, 1.0, 80)
			b = a + rng.normal(0, 1, 80)
			_, p = pb.paired_reduction_test(a, b, reps=self.REPS, seed=k)
			rejections += p <= 0.05
		self.assertGreaterEqual(rejections / sims, 0.02)
		self.assertLessEqual(rejections / sims, 0.09)

	def test_reduction_is_detected(self):
		rng = np.random.default_rng(13)
		a = rng.gamma(2.0, 1.0, 200)
		b = 0.85 * a * rng.lognormal(0, 0.1, 200)
		t, p = pb.paired_reduction_test(a, b, reps=self.REPS)
		self.assertLess(t, 0)
		self.assertLess(p, 0.01)
		self.assertGreaterEqual(p, 1 / (self.REPS + 1))  # p is never 0

	def test_increase_is_not_rejected(self):
		rng = np.random.default_rng(14)
		a = rng.gamma(2.0, 1.0, 200)
		b = 1.15 * a * rng.lognormal(0, 0.1, 200)
		t, p = pb.paired_reduction_test(a, b, reps=self.REPS)
		self.assertGreater(t, 0)
		self.assertGreater(p, 0.95)

	def test_sign_of_t_matches_percentage_change(self):
		rng = np.random.default_rng(15)
		for _ in range(20):
			a, b = rng.gamma(2, 1, 40), rng.gamma(2, 1, 40)
			t, _ = pb.paired_reduction_test(a, b, reps=9)
			self.assertEqual(np.sign(t), np.sign(pb.mean_pct_change(a, b)))

	def test_pairing_is_used(self):
		# Large per-question heterogeneity, consistent 3% within-question reduction.
		rng = np.random.default_rng(16)
		q = rng.lognormal(0, 1.5, 150)
		a = q * rng.lognormal(0, 0.02, 150)
		b = 0.97 * q * rng.lognormal(0, 0.02, 150)
		_, p_paired = pb.paired_reduction_test(a, b, reps=self.REPS)
		_, p_broken = pb.paired_reduction_test(a, rng.permutation(b), reps=self.REPS)
		self.assertLess(p_paired, 0.01)
		self.assertGreater(p_broken, 0.05)

	def test_common_per_question_shift_cancels(self):
		rng = np.random.default_rng(17)
		a, b = rng.gamma(2, 1, 100), rng.gamma(2, 1, 100)
		shift = rng.uniform(0, 50, 100)
		t1, p1 = pb.paired_reduction_test(a, b, reps=self.REPS)
		t2, p2 = pb.paired_reduction_test(a + shift, b + shift, reps=self.REPS)
		self.assertAlmostEqual(t1, t2, places=9)
		self.assertAlmostEqual(p1, p2, delta=3 / (self.REPS + 1))

	def test_deterministic_and_uses_canonical_defaults(self):
		rng = np.random.default_rng(18)
		a, b = rng.gamma(2, 1, 30), rng.gamma(2, 1, 30)
		self.assertEqual(pb.paired_reduction_test(a, b, reps=self.REPS, seed=5),
		                 pb.paired_reduction_test(a, b, reps=self.REPS, seed=5))
		t, p = pb.paired_reduction_test(a, b)
		self.assertEqual(round(p * (pb.N_RESAMPLES + 1)), p * (pb.N_RESAMPLES + 1))  # (1+count)/(B+1)

	def test_rejects_bad_input(self):
		with self.assertRaises(ValueError):
			pb.paired_reduction_test([1.0, 2.0, 3.0], [1.0, 2.0])
		with self.assertRaises(ValueError):
			pb.paired_reduction_test([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])  # constant differences
		with self.assertRaises(ValueError):
			pb.paired_reduction_test([1.0], [2.0])


class EnergyTestsCommandTest(unittest.TestCase):
	"""c2_paper_analysis energy-tests wiring, on synthetic run data."""

	N = {"webqsp": 40, "cwq": 50}

	def setUp(self):
		import c2_paper_analysis as c2
		self.c2 = c2
		rng = np.random.default_rng(20)
		self.energy = {}
		for _, dataset, run, _ in c2.RUNS:
			# scrambled file order: matching must be by question ID, not position
			ids = rng.permutation([f"{dataset}-{i:03d}" for i in range(self.N[dataset])])
			self.energy[run] = {str(i): (float(rng.gamma(2, 100)), float("nan")) for i in ids}
		for name, value in (("load_energy", lambda run: self.energy[run]), ("BOOTSTRAP_REPS", 199),
		                    ("EXPECTED_N", self.N)):
			self.addCleanup(setattr, c2, name, getattr(c2, name))
			setattr(c2, name, value)

	def run_command(self):
		with tempfile.TemporaryDirectory() as out:
			self.c2.cmd_energy_tests(types.SimpleNamespace(out=out))
			with open(os.path.join(out, "energy_reduction_tests.csv")) as f:
				return list(csv.DictReader(f))

	def test_writes_six_rows_with_decisions(self):
		rows = self.run_command()
		self.assertEqual(len(rows), 6)
		self.assertEqual({(r["baseline"], r["intervention"]) for r in rows},
		                 {("PoG", "PoG-Rank-Score-Stop"), ("PoG", "PoG-Rank-Cache"), ("CoR", "CoR-Rank-Compact")})
		for r in rows:
			self.assertEqual(r["reject_h0"], str(float(r["p_one_sided"]) <= 0.05))

	def test_matches_questions_by_id(self):
		base = self.energy[self.c2.run_entry("PoG", "webqsp")[2]]
		var = self.energy[self.c2.run_entry("PoG-Rank-Score-Stop", "webqsp")[2]]
		ids = sorted(base)
		a = np.array([base[i][0] for i in ids])
		b = np.array([var[i][0] for i in ids])
		row = next(r for r in self.run_command()
		           if r["intervention"] == "PoG-Rank-Score-Stop" and r["dataset"] == "webqsp")
		_, p = pb.paired_reduction_test(a, b, reps=199, seed=pb.SEED)
		self.assertAlmostEqual(float(row["p_one_sided"]), p, places=5)
		# ΔE is intervention minus baseline mean in Wh/question (inputs are J); % change is separate.
		self.assertAlmostEqual(float(row["delta_e_wh_per_q"]), (b.mean() - a.mean()) / 3600, places=6)
		self.assertLessEqual(float(row["delta_e_ci95_low"]), float(row["delta_e_wh_per_q"]))
		self.assertGreaterEqual(float(row["delta_e_ci95_high"]), float(row["delta_e_wh_per_q"]))
		self.assertAlmostEqual(float(row["energy_pct_change"]), float(pb.mean_pct_change(a, b)), places=3)
		self.assertNotIn("delta_e_pct", row)

	def test_stops_on_mismatched_questions(self):
		run = self.energy[self.c2.run_entry("CoR-Rank-Compact", "cwq")[2]]
		run.pop(next(iter(run)))
		with tempfile.TemporaryDirectory() as out:
			with self.assertRaises(SystemExit):
				self.c2.cmd_energy_tests(types.SimpleNamespace(out=out))
			self.assertFalse(os.path.exists(os.path.join(out, "energy_reduction_tests.csv")))


class TwoSidedMeanTests(unittest.TestCase):
	def setUp(self):
		rng = np.random.default_rng(0)
		self.a = rng.normal(1.0, 0.5, 80)
		self.b = self.a + rng.normal(0.4, 0.5, 80)

	def test_paired_two_sided_is_symmetric_and_matches_one_sided_tail(self):
		t, p = pb.paired_mean_test(self.a, self.b, reps=5000)
		t_rev, p_rev = pb.paired_mean_test(self.b, self.a, reps=5000)
		self.assertAlmostEqual(t, -t_rev)
		self.assertAlmostEqual(p, p_rev)
		self.assertLess(p, 0.01)
		# b > a: the one-sided "reduction" test of (a -> b) has p near 1, of (b -> a) near 0
		_, p_low = pb.paired_reduction_test(self.b, self.a, reps=5000)
		self.assertLessEqual(p_low, p)

	def test_paired_null_data_is_not_rejected(self):
		_, p = pb.paired_mean_test(self.a, self.a + np.random.default_rng(1).normal(0, 0.5, 80), reps=5000)
		self.assertGreater(p, 0.05)

	def test_two_sample_detects_shift_and_is_deterministic(self):
		x, y = self.a, self.a[:60] + 0.8
		r1 = pb.two_sample_mean_test(x, y, reps=5000)
		self.assertEqual(r1, pb.two_sample_mean_test(x, y, reps=5000))
		self.assertGreater(r1[0], 0)
		self.assertLess(r1[1], 0.01)
		self.assertGreater(pb.two_sample_mean_test(x, x[::-1].copy(), reps=5000)[1], 0.9)

	def test_degenerate_inputs_raise(self):
		with self.assertRaises(ValueError):
			pb.paired_mean_test([1.0, 2.0], [2.0, 3.0])
		with self.assertRaises(ValueError):
			pb.two_sample_mean_test([1.0, 1.0], [0.0, 0.0])


if __name__ == "__main__":
	unittest.main()
