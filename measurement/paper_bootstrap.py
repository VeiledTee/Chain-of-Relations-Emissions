"""Canonical percentile bootstrap for every confidence interval in the paper.

One implementation, one convention, used by c2_paper_analysis.py,
thesis_figures.bootstrap_ci (Table 1 / Figure 1 marginal intervals) and
correctness_coverage_analysis.py (correctness-energy figure and three-way
tables).

Convention
----------
Resamples   N_RESAMPLES = 100,000 bootstrap replicates.
RNG         numpy.random.default_rng(SEED), SEED = 42. Every public function
            builds a fresh generator from its `seed` argument, so an interval
            does not depend on how many other intervals were computed before
            it. Indices are drawn in blocks of CHUNK replicates (memory bound
            only; the block size is part of the convention and fixed).
Interval    95% percentile interval: numpy.percentile of the replicate
            statistics at 2.5 and 97.5 (default linear interpolation).
Unit        questions. Each replicate recomputes the *reported* statistic
            from the resampled questions (e.g. ratio of resampled means),
            never a mean of per-question ratios.

Designs
-------
paired      baseline vs variant, or system vs system, on the same questions:
            one index vector per replicate is applied to both arrays, so a
            question's two observations always stay together.
one_sample  one group's statistic (marginal per-system intervals, stratum
            means). Several aligned arrays (e.g. F1 and energy for a
            correlation) are resampled jointly with the same indices.
two_sample  two disjoint groups of questions (e.g. fully vs not fully
            correct): each group is resampled independently with its own
            size, and the difference and ratio of the group statistics are
            taken per replicate.

Statistics passed in must be vectorised: they receive arrays of shape
(k, n) and reduce the last axis to k values (helpers below).

Hypothesis tests
----------------
paired_reduction_test
            one-sided paired test of H0: mean(b) >= mean(a) against
            H1: mean(b) < mean(a). With mean(a) > 0 this is exactly
            H0: (mean(b)/mean(a) - 1) x 100 >= 0, so the reported percentage
            change keeps its definition. Null-imposed studentized bootstrap
            on the per-question differences d = b - a (Hall & Wilson 1991):
            observed t = mean(d) / (sd(d)/sqrt(n)); the differences are
            recentred, d0 = d - mean(d), so they satisfy the null at its
            boundary mean = 0 (the least favourable point of the composite
            null); each replicate resamples d0 with the same index blocks as
            the CIs and computes t*; p = (1 + #{t* <= t}) / (reps + 1). The
            p-value is not read off the percentile CI replicates.
paired_mean_test
            two-sided paired test of H0: mean(b) = mean(a). Same studentized,
            recentred construction as paired_reduction_test on d = b - a;
            p = (1 + #{|t*| >= |t|}) / (reps + 1). For positive means this is
            also the test of H0: mean(b)/mean(a) = 1.
two_sample_mean_test
            two-sided test of H0: mean(b) = mean(a) for two disjoint groups.
            Welch-type studentized statistic t = (mean(b) - mean(a)) /
            sqrt(var(a)/na + var(b)/nb) (ddof=1); each group is recentred on
            its own mean and resampled independently, with the same index
            draws as two_sample (a before b from one generator); p as above.
"""

import numpy as np

N_RESAMPLES = 100_000
SEED = 42
CI_LEVEL = 0.95
CHUNK = 1_000


# ------------------------------------------------------------------ statistics

def mean(x):
	return np.mean(x, axis=-1)


def median(x):
	return np.median(x, axis=-1)


def mean_diff(a, b):
	"""mean(b) - mean(a)."""
	return np.mean(b, axis=-1) - np.mean(a, axis=-1)


def mean_ratio(a, b):
	"""mean(b) / mean(a): ratio of means, not mean of per-question ratios."""
	return np.mean(b, axis=-1) / np.mean(a, axis=-1)


def mean_pct_change(a, b):
	"""Percentage change of mean(b) over mean(a): (mean(b) / mean(a) - 1) x 100."""
	return (mean_ratio(a, b) - 1.0) * 100.0


def ratio_of_totals(num, den):
	return np.sum(num, axis=-1) / np.sum(den, axis=-1)


# ------------------------------------------------------------------ core

def percentile_ci(draws, level=CI_LEVEL):
	"""Two-sided percentile interval of bootstrap replicate statistics."""
	draws = np.asarray(draws, float)
	if draws.size == 0:
		raise ValueError("no bootstrap replicates")
	if not np.isfinite(draws).all():
		raise ValueError("non-finite bootstrap replicate statistic")
	tail = 100.0 * (1.0 - level) / 2.0
	lo, hi = np.percentile(draws, [tail, 100.0 - tail])
	return float(lo), float(hi)


def index_blocks(n, reps=N_RESAMPLES, seed=SEED, chunk=CHUNK):
	"""Yield (k, n) arrays of resampled indices, reps rows in total."""
	if n < 1:
		raise ValueError("cannot resample an empty sample")
	if reps < 1:
		raise ValueError("reps must be positive")
	rng = np.random.default_rng(seed)
	done = 0
	while done < reps:
		k = min(chunk, reps - done)
		yield rng.integers(0, n, size=(k, n))
		done += k


def _as_arrays(x):
	cols = x if isinstance(x, tuple) else (x,)
	cols = tuple(np.asarray(c, float) for c in cols)
	n = len(cols[0])
	for c in cols:
		if c.ndim != 1 or len(c) != n:
			raise ValueError("resampled columns must be 1-D and aligned (same length)")
	return cols, n


def one_sample_draws(x, stat, reps=N_RESAMPLES, seed=SEED):
	"""Replicate statistics stat(*x[idx]) for one group.

	x: a 1-D array, or a tuple of aligned 1-D arrays resampled jointly.
	"""
	cols, n = _as_arrays(x)
	return np.concatenate([np.asarray(stat(*(c[i] for c in cols)), float)
	                       for i in index_blocks(n, reps, seed)])


def one_sample(x, stat, reps=N_RESAMPLES, seed=SEED, level=CI_LEVEL):
	"""(estimate, ci_low, ci_high) of stat over one group of questions."""
	cols, _ = _as_arrays(x)
	est = float(np.asarray(stat(*(c[None, :] for c in cols)), float)[0])
	return (est,) + percentile_ci(one_sample_draws(x, stat, reps, seed), level)


def paired_draws(a, b, stat, reps=N_RESAMPLES, seed=SEED):
	"""Replicate statistics stat(a[idx], b[idx]) with one shared index per replicate."""
	a, b = np.asarray(a, float), np.asarray(b, float)
	if a.ndim != 1 or a.shape != b.shape:
		raise ValueError(f"paired arrays must be 1-D with equal length, got {a.shape} and {b.shape}")
	return np.concatenate([np.asarray(stat(a[i], b[i]), float) for i in index_blocks(len(a), reps, seed)])


def paired(a, b, stat, reps=N_RESAMPLES, seed=SEED, level=CI_LEVEL):
	"""(estimate, ci_low, ci_high) of stat(a, b); a[i] and b[i] are the same question."""
	a, b = np.asarray(a, float), np.asarray(b, float)
	draws = paired_draws(a, b, stat, reps, seed)
	est = float(np.asarray(stat(a[None, :], b[None, :]), float)[0])
	return (est,) + percentile_ci(draws, level)


def _studentized_mean(d):
	"""mean / (sd / sqrt(n)) over the last axis, sd with ddof=1."""
	n = d.shape[-1]
	return np.mean(d, axis=-1) / (np.std(d, axis=-1, ddof=1) / np.sqrt(n))


def paired_reduction_test(a, b, reps=N_RESAMPLES, seed=SEED):
	"""One-sided paired test of H0: mean(b) >= mean(a) vs H1: mean(b) < mean(a).

	a[i] and b[i] are the same question (baseline, intervention). Returns
	(t_observed, p_value). See "Hypothesis tests" in the module docstring.
	"""
	a, b = np.asarray(a, float), np.asarray(b, float)
	if a.ndim != 1 or a.shape != b.shape:
		raise ValueError(f"paired arrays must be 1-D with equal length, got {a.shape} and {b.shape}")
	if len(a) < 2:
		raise ValueError("need at least two pairs")
	d = b - a
	if np.std(d, ddof=1) == 0:
		raise ValueError("paired differences are constant; the studentized statistic is undefined")
	t_obs = float(_studentized_mean(d[None, :])[0])
	d0 = d - d.mean()
	count = 0
	for idx in index_blocks(len(d), reps, seed):
		with np.errstate(divide="ignore", invalid="ignore"):
			t_star = _studentized_mean(d0[idx])
		if not np.isfinite(t_star).all():
			raise ValueError("non-finite bootstrap replicate statistic (resample with constant differences)")
		count += int(np.count_nonzero(t_star <= t_obs))
	return t_obs, (1 + count) / (reps + 1)


def paired_mean_test(a, b, reps=N_RESAMPLES, seed=SEED):
	"""Two-sided paired test of H0: mean(b) = mean(a). Returns (t_observed, p_value)."""
	a, b = np.asarray(a, float), np.asarray(b, float)
	if a.ndim != 1 or a.shape != b.shape:
		raise ValueError(f"paired arrays must be 1-D with equal length, got {a.shape} and {b.shape}")
	if len(a) < 2:
		raise ValueError("need at least two pairs")
	d = b - a
	if np.std(d, ddof=1) == 0:
		raise ValueError("paired differences are constant; the studentized statistic is undefined")
	t_obs = float(_studentized_mean(d[None, :])[0])
	d0 = d - d.mean()
	count = 0
	for idx in index_blocks(len(d), reps, seed):
		with np.errstate(divide="ignore", invalid="ignore"):
			t_star = _studentized_mean(d0[idx])
		if not np.isfinite(t_star).all():
			raise ValueError("non-finite bootstrap replicate statistic (resample with constant differences)")
		count += int(np.count_nonzero(np.abs(t_star) >= abs(t_obs)))
	return t_obs, (1 + count) / (reps + 1)


def _welch_t(ma, va, na, mb, vb, nb):
	return (mb - ma) / np.sqrt(va / na + vb / nb)


def two_sample_mean_test(a, b, reps=N_RESAMPLES, seed=SEED):
	"""Two-sided Welch-studentized test of H0: mean(b) = mean(a), independent groups.

	a, b: 1-D arrays (one entry per question of that group). Returns
	(t_observed, p_value). See "Hypothesis tests" in the module docstring.
	"""
	a, b = np.asarray(a, float), np.asarray(b, float)
	if a.ndim != 1 or b.ndim != 1:
		raise ValueError("two_sample_mean_test groups must be 1-D")
	na, nb = len(a), len(b)
	if na < 2 or nb < 2:
		raise ValueError("need at least two questions per group")
	if a.var(ddof=1) == 0 and b.var(ddof=1) == 0:
		raise ValueError("both groups are constant; the studentized statistic is undefined")
	t_obs = float(_welch_t(a.mean(), a.var(ddof=1), na, b.mean(), b.var(ddof=1), nb))
	a0, b0 = a - a.mean(), b - b.mean()
	rng = np.random.default_rng(seed)
	count = done = 0
	while done < reps:
		k = min(CHUNK, reps - done)
		ia = rng.integers(0, na, size=(k, na))
		ib = rng.integers(0, nb, size=(k, nb))
		A, B = a0[ia], b0[ib]
		with np.errstate(divide="ignore", invalid="ignore"):
			t_star = _welch_t(A.mean(axis=1), A.var(axis=1, ddof=1), na, B.mean(axis=1), B.var(axis=1, ddof=1), nb)
		done += k
		if not np.isfinite(t_star).all():
			raise ValueError("non-finite bootstrap replicate statistic (resample with constant groups)")
		count += int(np.count_nonzero(np.abs(t_star) >= abs(t_obs)))
	return t_obs, (1 + count) / (reps + 1)


def two_sample(a, b, stats, reps=N_RESAMPLES, seed=SEED, level=CI_LEVEL):
	"""Independent two-group bootstrap of several statistics on shared resamples.

	a, b: dict column -> 1-D array (one entry per question of that group).
	stats: dict name -> (fn, columns); fn maps the resampled columns
	(shape k x n) to k values.
	Returns name -> (diff_lo, diff_hi, ratio_lo, ratio_hi) for
	stat(b) - stat(a) and stat(b) / stat(a). A ratio interval is None when any
	replicate denominator is 0 (ratio undefined). Per replicate, group a's
	indices are drawn before group b's from one generator.
	"""
	na, nb = len(next(iter(a.values()))), len(next(iter(b.values())))
	for col in list(a.values()) + list(b.values()):
		if np.ndim(col) != 1:
			raise ValueError("two_sample columns must be 1-D")
	if any(len(c) != na for c in a.values()) or any(len(c) != nb for c in b.values()):
		raise ValueError("columns within a group must be aligned")
	if na < 1 or nb < 1:
		raise ValueError("cannot resample an empty group")
	rng = np.random.default_rng(seed)
	acc = {k: ([], []) for k in stats}
	done = 0
	while done < reps:
		k = min(CHUNK, reps - done)
		ia = rng.integers(0, na, size=(k, na))
		ib = rng.integers(0, nb, size=(k, nb))
		for name, (fn, cols) in stats.items():
			sa = np.asarray(fn(*(np.asarray(a[c], float)[ia] for c in cols)), float)
			sb = np.asarray(fn(*(np.asarray(b[c], float)[ib] for c in cols)), float)
			acc[name][0].append(sb - sa)
			with np.errstate(divide="ignore", invalid="ignore"):
				acc[name][1].append(sb / sa)
		done += k
	out = {}
	for name, (d, r) in acc.items():
		d, r = np.concatenate(d), np.concatenate(r)
		rlo, rhi = percentile_ci(r, level) if np.isfinite(r).all() else (None, None)
		out[name] = percentile_ci(d, level) + (rlo, rhi)
	return out
