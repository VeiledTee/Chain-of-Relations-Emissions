"""Structural tests for measurement/thesis_figures.py: correlation-table loading
and the heatmap drawer. They do not render pixels or touch real run data."""

import csv
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "measurement"))

import thesis_figures as tf  # noqa: E402

CORR_FIELDS = ("run", "paradigm", "x_variable", "y_variable", "energy_basis", "scale",
              "category_column", "category", "n_pairs", "pearson_r", "spearman_rho", "status")


def _write_correlation_csv(path, rho_by_variable):
	with open(path, "w", newline="") as f:
		w = csv.DictWriter(f, fieldnames=CORR_FIELDS, lineterminator="\n")
		w.writeheader()
		for variable, rho in rho_by_variable.items():
			w.writerow({"run": "T", "paradigm": "t", "x_variable": variable,
			           "y_variable": "gpu_energy_j", "energy_basis": "trajectory",
			           "scale": "raw values", "category_column": "outcome",
			           "category": "(drawn)", "n_pairs": 10, "pearson_r": rho + 0.01,
			           "spearman_rho": rho, "status": "ok"})


class LoadTrajectoryCorrelationsTest(unittest.TestCase):
	def test_loads_all_expected_cells(self):
		fake_rho = {"output_tokens": 0.9, "input_tokens": 0.8,
		           "llm_calls": 0.95, "max_traversal_depth": 0.6}
		with tempfile.TemporaryDirectory() as tmp:
			with mock.patch.object(tf, "ROOT", tmp):
				for ds in tf.DATASET_ORDER:
					for sys_name in tf.SYSTEM_ORDER:
						d = os.path.join(tmp, "results", "tables", ds, sys_name.lower())
						os.makedirs(d, exist_ok=True)
						_write_correlation_csv(
							os.path.join(d, f"fig3_{sys_name.lower()}_trajectory_properties_correlations.csv"),
							fake_rho)
				rho_by_key = tf.load_trajectory_correlations(tf.DATASET_ORDER, tf.SYSTEM_ORDER)
		self.assertEqual(len(rho_by_key), len(tf.DATASET_ORDER) * len(tf.SYSTEM_ORDER))
		for key, row in rho_by_key.items():
			for variable in tf.HEATMAP_VARIABLES:
				self.assertAlmostEqual(row[variable], fake_rho[variable])

	def test_missing_file_raises(self):
		with tempfile.TemporaryDirectory() as tmp:
			with mock.patch.object(tf, "ROOT", tmp):
				with self.assertRaises(SystemExit):
					tf.load_trajectory_correlations(tf.DATASET_ORDER, tf.SYSTEM_ORDER)

	def test_missing_variable_row_raises(self):
		with tempfile.TemporaryDirectory() as tmp:
			with mock.patch.object(tf, "ROOT", tmp):
				for ds in tf.DATASET_ORDER:
					for sys_name in tf.SYSTEM_ORDER:
						d = os.path.join(tmp, "results", "tables", ds, sys_name.lower())
						os.makedirs(d, exist_ok=True)
						incomplete = {"output_tokens": 0.9}  # missing the other 3 rows
						_write_correlation_csv(
							os.path.join(d, f"fig3_{sys_name.lower()}_trajectory_properties_correlations.csv"),
							incomplete)
				with self.assertRaises(SystemExit):
					tf.load_trajectory_correlations(tf.DATASET_ORDER, tf.SYSTEM_ORDER)


class DrawHeatmapTest(unittest.TestCase):
	def test_draws_without_error(self):
		plt = __import__("matplotlib.pyplot", fromlist=["pyplot"])
		rho_by_key = {(ds, sys_name): {v: 0.75 for v in tf.HEATMAP_VARIABLES}
		             for ds in tf.DATASET_ORDER for sys_name in tf.SYSTEM_ORDER}
		fig = tf.draw_trajectory_correlation_heatmap(plt, rho_by_key, tf.DATASET_ORDER,
		                                             tf.DATASET_LABELS, tf.SYSTEM_ORDER)
		self.assertEqual(len(fig.axes), len(tf.DATASET_ORDER) + 1)  # + colorbar axis
		plt.close(fig)


if __name__ == "__main__":
	unittest.main()
