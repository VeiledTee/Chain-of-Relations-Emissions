"""pog-depth-budget: baseline PoG with a lower fixed search depth per dataset.

Drives the real PoG control flow with the fakes of test_tog_pog_instrumentation.
The fake agent's "baseline" depth is 2 and its budget depth 1, which exercises
the same code path as 3 -> 1 and 4 -> 2: the depth loop ends earlier and the
depth_exhausted fallback follows.
"""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from test_pog_rank_score_stop import StopAwareStageCompletions  # noqa: E402
from test_tog_pog_instrumentation import EventsHarness, make_pog_agent  # noqa: E402

from chain_of_relations import energy_taxonomy  # noqa: E402
from chain_of_relations import run as run_module  # noqa: E402
from chain_of_relations.energy_taxonomy import OperationLabel  # noqa: E402
from chain_of_relations.methods.cor.agent import CoRAgent  # noqa: E402
from chain_of_relations.methods.pog.agent import PoGAgent  # noqa: E402
from chain_of_relations.methods.pog_depth_budget.agent import (  # noqa: E402
	BASELINE_DEPTH_BY_DATASET, DEPTH_BY_DATASET, METHOD_ID, PoGDepthBudgetAgent, depth_for)
from chain_of_relations.methods.pog_rank_cache.agent import PoGRankCacheAgent  # noqa: E402
from chain_of_relations.methods.pog_rank_score_stop.agent import PoGRankScoreStopAgent  # noqa: E402
from chain_of_relations.methods.tog.agent import ToGAgent  # noqa: E402
from chain_of_relations.schema import Entity  # noqa: E402

DIRECT = OperationLabel.LLM_DIRECT_ANSWER.value
REASON = OperationLabel.LLM_REASON.value
NEVER_SUFFICIENT = {REASON: ['{"A": {"Sufficient": "no", "Answer": "null"}, "R": "no"}']}
SUFFICIENT_AT_ONCE = {REASON: ['{"A": {"Sufficient": "yes", "Answer": "Alice"}, "R": "found"}']}
QUESTION = "who knows Alice?"
C2_FLAGS = ["--kb", "freebase", "--relation_width", "3", "--entity_width", "3",
            "--temperature_exploration", "0.01", "--temperature_reasoning", "0.01"]


def parse(*argv):
	args = run_module.build_parser().parse_args(list(argv))
	return args, run_module.apply_method_depth(args)


class Configuration(unittest.TestCase):
	"""Items 1-5, 10: selection by name, depth by dataset, nothing else moved."""

	def test_method_name_selects_only_the_variant(self):
		self.assertEqual(METHOD_ID, "pog-depth-budget")
		self.assertIs(run_module.load_agent_class("pog-depth-budget"), PoGDepthBudgetAgent)
		self.assertIs(run_module.load_agent_class("pog"), PoGAgent)
		self.assertIs(run_module.load_agent_class("pog-rank-cache"), PoGRankCacheAgent)
		self.assertIs(run_module.load_agent_class("pog-rank-score-stop"), PoGRankScoreStopAgent)
		self.assertIs(run_module.load_agent_class("tog"), ToGAgent)
		self.assertIs(run_module.load_agent_class("cor"), CoRAgent)
		self.assertTrue(issubclass(PoGDepthBudgetAgent, PoGAgent))

	def test_variant_overrides_nothing_in_baseline_pog(self):
		own = set(vars(PoGDepthBudgetAgent)) - {"__module__", "__doc__", "method_id",
		                                         "__firstlineno__", "__static_attributes__"}
		self.assertEqual(own, set())

	def test_effective_depth_is_fixed_by_dataset(self):
		self.assertEqual(DEPTH_BY_DATASET, {"webqsp": 1, "cwq": 2})
		self.assertEqual(BASELINE_DEPTH_BY_DATASET, {"webqsp": 3, "cwq": 4})
		self.assertEqual((depth_for("webqsp"), depth_for("cwq")), (1, 2))
		with self.assertRaises(ValueError):
			depth_for("qald10_en")

	def test_depth_is_inferred_without_or_despite_a_depth_argument(self):
		for dataset, effective, baseline in (("webqsp", 1, 3), ("cwq", 2, 4)):
			for extra in ([], ["--depth", "3"], ["--depth", "4"], ["--depth", "9"]):
				args, record = parse("--method", "pog-depth-budget", "--dataset", dataset, *extra)
				self.assertEqual(args.depth, effective)
				self.assertEqual((record["effective_depth"], record["baseline_depth"]),
				                 (effective, baseline))
				self.assertEqual(record["requested_depth"], int(extra[1]) if extra else 3)

	def test_other_methods_keep_their_depth_argument(self):
		for method in ("pog", "pog-rank-cache", "pog-rank-score-stop", "tog", "cor", "cor-rank-compact"):
			args, record = parse("--method", method, "--dataset", "cwq", "--depth", "4")
			self.assertEqual(args.depth, 4)
			self.assertIsNone(record)

	def test_only_method_and_depth_differ_from_the_c2_pog_configuration(self):
		for dataset, baseline_depth in (("webqsp", "3"), ("cwq", "4")):
			base, _ = parse("--method", "pog", "--dataset", dataset, "--depth", baseline_depth, *C2_FLAGS)
			variant, _ = parse("--method", "pog-depth-budget", "--dataset", dataset, *C2_FLAGS)
			differing = {k for k in vars(base) if vars(base)[k] != vars(variant)[k]}
			self.assertEqual(differing, {"method", "depth"})

	def test_param_payload_records_the_effective_depth(self):
		args, record = parse("--method", "pog-depth-budget", "--dataset", "cwq", "--depth", "4")
		payload = run_module.build_param_payload(args, {"git_commit": "abc", "git_dirty": False})
		self.assertEqual(payload["argparse"]["method"], "pog-depth-budget")
		self.assertEqual(payload["argparse"]["depth"], 2)
		self.assertEqual(record, {"requested_depth": 4, "effective_depth": 2, "baseline_depth": 4})


class Behaviour(EventsHarness):
	"""Items 6-9 and the deterministic prefix test."""

	def agent(self, cls, completions, depth):
		base = make_pog_agent(self.ee, completions, depth=depth)
		if cls is PoGAgent:
			return base
		agent = cls.__new__(cls)   # __init__ would load a model
		agent.__dict__.update(base.__dict__)
		return agent

	def run_one(self, cls, depth, overrides, qid):
		completions = StopAwareStageCompletions(self.ee, "pog", overrides)
		before = len(self.read_events())
		self.ee.set_question(qid)
		result = self.agent(cls, completions, depth).answer(QUESTION, [Entity(id="m.alice", name="Alice")])
		return result, completions, self.read_events()[before:]

	def test_prompts_are_baseline_prompts(self):
		completions = StopAwareStageCompletions(self.ee, "pog")
		variant = self.agent(PoGDepthBudgetAgent, completions, 1)
		self.assertEqual(variant.prompts, make_pog_agent(self.ee).prompts)
		self.assertEqual(variant.prompt_file, make_pog_agent(self.ee).prompt_file)

	def test_identical_up_to_the_cap_then_the_normal_fallback(self):
		self.ee.configure(paradigm="pog")
		base, base_llm, base_events = self.run_one(PoGAgent, 2, NEVER_SUFFICIENT, "q-base")
		self.ee.configure(paradigm=METHOD_ID)
		capped, cap_llm, cap_events = self.run_one(PoGDepthBudgetAgent, 1, NEVER_SUFFICIENT, "q-cap")

		# baseline really searched a second depth; the variant did not
		self.assertEqual(max(e["traversal_depth"] for e in base_events if e["traversal_depth"]), 2)
		self.assertEqual(max(e["traversal_depth"] for e in cap_events if e["traversal_depth"]), 1)

		# every model request up to the cap is the baseline request, in order
		prefix = len(cap_llm.requests) - 1
		self.assertGreater(prefix, 0)
		self.assertEqual(cap_llm.requests[:prefix], base_llm.requests[:prefix])
		self.assertGreater(len(base_llm.requests), len(cap_llm.requests))

		# every event up to the cap is the baseline event (LLM and KG alike)
		def shape(events):
			return [(e["operation_label"], e["traversal_depth"], e["iteration"], e["status"]) for e in events]
		base_prefix = [e for e in base_events
		               if e["operation_label"] != DIRECT
		               and (e["traversal_depth"] is None or e["traversal_depth"] <= 1)]
		self.assertEqual(shape(cap_events[:-1]), shape(base_prefix))

		# then the same depth_exhausted fallback, with the same question-only request
		for events, depth in ((base_events, 2), (cap_events, 1)):
			last = events[-1]
			self.assertEqual(last["operation_label"], DIRECT)
			self.assertEqual(last["meta"]["fallback_reason"], energy_taxonomy.FALLBACK_DEPTH_EXHAUSTED)
			self.assertEqual(last["traversal_depth"], depth)
		self.assertEqual(cap_llm.requests[-1], base_llm.requests[-1])
		self.assertEqual(cap_llm.requests[-1][1]["messages"][-1]["content"], f"Q: {QUESTION}\nAnswer:")
		self.assertEqual((capped["action"], capped["results"]), (base["action"], base["results"]))
		self.assertEqual(capped["action"], "generate_directly")

		# method identity on every event
		self.assertEqual({e["paradigm"] for e in cap_events}, {METHOD_ID})
		self.assertEqual({e["paradigm"] for e in base_events}, {"pog"})

	def test_an_answer_found_within_the_cap_is_baselines_answer(self):
		base, base_llm, base_events = self.run_one(PoGAgent, 2, SUFFICIENT_AT_ONCE, "q-base")
		capped, cap_llm, cap_events = self.run_one(PoGDepthBudgetAgent, 1, SUFFICIENT_AT_ONCE, "q-cap")
		self.assertEqual(base["action"], "stop")
		self.assertEqual((capped["action"], capped["results"], capped["reasoning_chains"]),
		                 (base["action"], base["results"], base["reasoning_chains"]))
		self.assertEqual(cap_llm.requests, base_llm.requests)
		self.assertEqual([e["operation_label"] for e in cap_events],
		                 [e["operation_label"] for e in base_events])
		self.assertNotIn(DIRECT, [e["operation_label"] for e in cap_events])


if __name__ == "__main__":
	unittest.main()
