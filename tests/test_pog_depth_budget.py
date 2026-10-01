"""PoG depth-budget reconstruction and the pog-depth-fallback replay method."""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "measurement"))

import pog_depth_budget as pdb_  # noqa: E402

from test_tog_pog_instrumentation import EventsHarness, make_pog_agent  # noqa: E402
from test_pog_rank_score_stop import StopAwareStageCompletions  # noqa: E402

from chain_of_relations import energy_taxonomy  # noqa: E402
from chain_of_relations import run as run_module  # noqa: E402
from chain_of_relations.energy_taxonomy import OperationLabel  # noqa: E402
from chain_of_relations.methods.pog.agent import PoGAgent  # noqa: E402
from chain_of_relations.methods.pog_depth_fallback.agent import METHOD_ID, PoGDepthFallbackAgent  # noqa: E402
from chain_of_relations.schema import Entity  # noqa: E402

DIRECT = OperationLabel.LLM_DIRECT_ANSWER.value
NEVER_SUFFICIENT = {OperationLabel.LLM_REASON.value: ['{"A": {"Sufficient": "no", "Answer": "null"}, "R": "no"}']}


def ev(question, label, depth, joules, step, fallback=False):
	meta = {"fallback": True, "fallback_reason": "depth_exhausted"} if fallback else {}
	return {"question_id": question, "operation_label": label, "traversal_depth": depth,
	        "gpu_energy_j": joules, "step_index": step, "meta": meta, "status": "ok"}


def frozen_events():
	"""q1 answers at depth 1, q2 at depth 2, q3 falls back at depth 2, q4 at depth 1."""
	return [
		ev("q1", "llm:subquestion_decompose", None, 10, 0), ev("q1", "llm:relation_rank", 1, 100, 1),
		ev("q1", "llm:reason", 1, 50, 2),
		ev("q2", "llm:subquestion_decompose", None, 10, 0), ev("q2", "llm:relation_rank", 1, 100, 1),
		ev("q2", "llm:reason", 1, 50, 2), ev("q2", "llm:relation_rank", 2, 100, 3),
		ev("q2", "llm:reason", 2, 50, 4),
		ev("q3", "llm:subquestion_decompose", None, 10, 0), ev("q3", "llm:relation_rank", 1, 100, 1),
		ev("q3", "llm:reason", 1, 50, 2), ev("q3", "llm:relation_rank", 2, 100, 3),
		ev("q3", "llm:reason", 2, 50, 4), ev("q3", DIRECT, 2, 40, 5, fallback=True),
		ev("q4", "llm:subquestion_decompose", None, 10, 0), ev("q4", "llm:relation_rank", 1, 100, 1),
		ev("q4", DIRECT, 1, 40, 2, fallback=True),
	]


def score(hit, f1=None):
	f1 = hit if f1 is None else f1
	return {"hit1": hit, "precision": f1, "recall": f1, "f1": f1}


SCORES = {"q1": score(1), "q2": score(1), "q3": score(0), "q4": score(1)}


class Reconstruction(unittest.TestCase):

	def setUp(self):
		self.profiles = pdb_.profile(frozen_events())

	def test_profile_reads_fallback_and_answer_depth(self):
		self.assertEqual({q: p["fallback"] for q, p in self.profiles.items()},
		                 {"q1": False, "q2": False, "q3": True, "q4": True})
		self.assertEqual(self.profiles["q2"]["answer_depth"], 2)
		self.assertEqual(self.profiles["q4"]["max_depth"], 1)

	def test_only_graph_answers_beyond_the_cap_are_replaced(self):
		self.assertEqual(pdb_.replaced_questions(self.profiles, 1), ["q2"])
		self.assertEqual(pdb_.replaced_questions(self.profiles, 2), [])

	def test_baseline_cap_reproduces_the_frozen_run(self):
		rows = pdb_.reconstruct(self.profiles, SCORES, 2)
		self.assertEqual({q: r["gpu_energy_j"] for q, r in rows.items()},
		                 {"q1": 160, "q2": 310, "q3": 350, "q4": 150})
		summary = pdb_.summarize(rows)
		self.assertEqual(summary["hit1"], 75.0)
		self.assertEqual(summary["kgr"], 50.0)
		self.assertEqual(summary["replaced_questions"], 0)

	def test_cap_keeps_the_prefix_and_each_fallback_call(self):
		new_call = ev("q2", DIRECT, 1, 30, 0, fallback=True)
		rows = pdb_.reconstruct(self.profiles, SCORES, 1, {"q2": new_call}, {"q2": score(0)})
		# q2: prefix (10+100+50) + the new closed-book call; its answer is the new one
		self.assertEqual(rows["q2"]["gpu_energy_j"], 190)
		self.assertEqual((rows["q2"]["hit1"], rows["q2"]["fallback"], rows["q2"]["replaced"]), (0.0, True, True))
		# q3 fell back beyond the cap: prefix + its OWN closed-book call, frozen answer
		self.assertEqual(rows["q3"]["gpu_energy_j"], 200)
		self.assertEqual((rows["q3"]["replaced"], rows["q3"]["stopped_by_cap"]), (False, True))
		# q1 and q4 never went past the cap
		self.assertEqual((rows["q1"]["gpu_energy_j"], rows["q4"]["gpu_energy_j"]), (160, 150))
		summary = pdb_.summarize(rows)
		self.assertEqual((summary["hit1"], summary["kgr"], summary["stopped_by_cap_rate"]), (50.0, 25.0, 50.0))
		ops = pdb_.operation_table(rows)
		self.assertEqual(ops[DIRECT][0], 0.75)
		self.assertEqual(ops["llm:relation_rank"][0], 1.0)

	def test_missing_fallback_measurement_is_an_error_not_a_guess(self):
		with self.assertRaises(KeyError):
			pdb_.reconstruct(self.profiles, SCORES, 1)
		with self.assertRaises(KeyError):
			pdb_.reconstruct(self.profiles, SCORES, 1, {"q2": ev("q2", DIRECT, 1, 30, 0, True)}, {})

	def test_event_without_energy_is_refused(self):
		events = frozen_events()
		events[1]["gpu_energy_j"] = None
		with self.assertRaises(ValueError):
			pdb_.reconstruct(pdb_.profile(events), SCORES, 2)


class FallbackReplayMethod(EventsHarness):

	def make_fallback_agent(self, completions, **overrides):
		base = make_pog_agent(self.ee, completions, **overrides)
		agent = PoGDepthFallbackAgent.__new__(PoGDepthFallbackAgent)
		agent.__dict__.update(base.__dict__)
		return agent

	def test_registration_and_question_list_option(self):
		self.assertEqual(METHOD_ID, "pog-depth-fallback")
		self.assertIs(run_module.load_agent_class("pog-depth-fallback"), PoGDepthFallbackAgent)
		self.assertIs(run_module.load_agent_class("pog"), PoGAgent)
		args = run_module.build_parser().parse_args(
			["--method", "pog-depth-fallback", "--question_ids_file", "ids.txt"])
		self.assertEqual(args.question_ids_file, "ids.txt")
		self.assertEqual(run_module.build_parser().parse_args([]).question_ids_file, "")
		self.assertIn("question_ids_file", run_module.NON_BEHAVIOURAL_ARGS)

	def test_one_closed_book_call_labelled_like_baseline_depth_exhaustion(self):
		completions = StopAwareStageCompletions(self.ee, "pog")
		agent = self.make_fallback_agent(completions, depth=1)
		self.ee.set_question("q-fb")
		result = agent.answer("who knows Alice?", [Entity(id="m.alice", name="Alice")])
		events = self.read_events()
		self.assertEqual([e["operation_label"] for e in events], [DIRECT])
		self.assertEqual(events[0]["meta"]["fallback_reason"], energy_taxonomy.FALLBACK_DEPTH_EXHAUSTED)
		self.assertTrue(events[0]["meta"]["fallback"])
		self.assertEqual(events[0]["traversal_depth"], 1)
		self.assertEqual(result["action"], "generate_directly")
		self.assertEqual([r["type"] for r in result["prompt_history"]], ["generate_directly"])

	def test_request_equals_the_one_baseline_sends_when_depth_runs_out(self):
		base_llm = StopAwareStageCompletions(self.ee, "pog", NEVER_SUFFICIENT)
		self.ee.set_question("q-base")
		base = make_pog_agent(self.ee, base_llm, depth=1).answer(
			"who knows Alice?", [Entity(id="m.alice", name="Alice")])
		base_events = self.read_events()
		self.assertEqual(base["action"], "generate_directly")
		self.assertEqual(base_events[-1]["meta"]["fallback_reason"],
		                 energy_taxonomy.FALLBACK_DEPTH_EXHAUSTED)
		base_requests = [kw for label, kw in base_llm.requests if label == DIRECT]

		replay_llm = StopAwareStageCompletions(self.ee, "pog")
		self.ee.set_question("q-replay")
		replay = self.make_fallback_agent(replay_llm, depth=1).answer(
			"who knows Alice?", [Entity(id="m.alice", name="Alice")])
		self.assertEqual([kw for _, kw in replay_llm.requests], base_requests)
		self.assertEqual(replay["results"], base["results"])


if __name__ == "__main__":
	unittest.main()
