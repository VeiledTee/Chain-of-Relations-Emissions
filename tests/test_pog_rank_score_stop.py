"""pog-rank-score-stop: PoG relation_rank stopped before the unused scores.

Drives the real, unchanged shared tool (tools/relation_prune.py) and the real
PoG control flow with the fakes of test_tog_pog_instrumentation. The fake
client honours `stop` the way the server does: the reply is cut at the first
stop string, and that string is not returned.
"""

import inspect
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "measurement"))

from test_pog_rank_cache import make_rank_cache_agent, picked, rank  # noqa: E402
from test_tog_pog_instrumentation import (  # noqa: E402
	EventsHarness, FakeResponse, FakeUsage, StageAwareCompletions, make_llm_api,
	make_pog_agent, make_tog_agent)

from chain_of_relations import run as run_module  # noqa: E402
from chain_of_relations.energy_taxonomy import OperationLabel  # noqa: E402
from chain_of_relations.llm_api import LLMAPI  # noqa: E402
from chain_of_relations.methods.cor.agent import CoRAgent  # noqa: E402
from chain_of_relations.methods.pog.agent import PoGAgent  # noqa: E402
from chain_of_relations.methods.pog_rank_score_stop.agent import (  # noqa: E402
	METHOD_ID, RANK_STOP, SCORE_KEY, PoGRankScoreStopAgent, repair_score_stopped_reply)
from chain_of_relations.methods.tog.agent import ToGAgent  # noqa: E402
from chain_of_relations.schema import Entity  # noqa: E402

RELATION_LIST = '"relation_by_relevance": ["r.b", "t.x", "r.a"]'
FULL_REPLY = ('```json\n{\n  "rational": "Pick the direct edge first, then the constraint relation.",\n  '
              + RELATION_LIST + ',\n  "relevance_score": [0.9, 0.7, 0.5]\n}\n```')
STOPPED_REPLY = FULL_REPLY[: FULL_REPLY.index(SCORE_KEY)]
RANK = OperationLabel.LLM_RELATION_RANK.value


def cut_at_stop(content, stop_strings, include_stop=False):
	"""What a server returns for `content` when given these stop strings."""
	for stop in stop_strings or ():
		if content and stop in content:
			return content[: content.index(stop) + (len(stop) if include_stop else 0)]
	return content


class ScriptedCompletions:
	"""Scripted replies, every request recorded, `stop` honoured."""

	def __init__(self, replies, include_stop=False):
		self.replies = list(replies)
		self.requests = []
		self.include_stop = include_stop

	def create(self, **kwargs):
		self.requests.append(kwargs)
		item = self.replies[min(len(self.requests) - 1, len(self.replies) - 1)]
		if isinstance(item, Exception):
			raise item
		return FakeResponse(cut_at_stop(item, kwargs.get("stop"), self.include_stop), FakeUsage(40, 12))


class StopAwareStageCompletions(StageAwareCompletions):
	"""StageAwareCompletions that records each request and honours `stop`."""

	def __init__(self, ee, paradigm, overrides=None):
		super().__init__(ee, paradigm, overrides)
		self.requests = []

	def create(self, **kwargs):
		self.requests.append((self.ee.current_operation(), dict(kwargs)))
		response = super().create(**kwargs)
		if response.choices:
			message = response.choices[0].message
			message.content = cut_at_stop(message.content, kwargs.get("stop"))
		return response


def make_score_stop_agent(ee, completions=None, **overrides):
	base = make_pog_agent(ee, completions, **overrides)
	agent = PoGRankScoreStopAgent.__new__(PoGRankScoreStopAgent)   # __init__ would load a model
	agent.__dict__.update(base.__dict__)
	return agent


def selection(out):
	return [(r.id, r.left) for r in out.selected_relations]


class SharedRequestUnchanged(EventsHarness):
	"""Items 1, 2, 8: without stop the request is what it always was."""

	def test_default_request_carries_no_stop_field(self):
		completions = ScriptedCompletions(["ok"])
		api = make_llm_api(completions)
		api.generate("u", temperature=0.3, max_tokens=64, system_prompt="s")
		self.assertEqual(completions.requests[0], {
			"model": "test-model",
			"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
			"temperature": 0.3, "max_tokens": 64, "frequency_penalty": 0, "presence_penalty": 0,
			"stream": False, "timeout": 1.0})
		self.assertIsNone(inspect.signature(LLMAPI.generate).parameters["stop"].default)

	def test_stop_adds_exactly_one_field(self):
		plain, stopped = ScriptedCompletions(["ok"]), ScriptedCompletions(["ok"])
		make_llm_api(plain).generate("u", temperature=0.3, max_tokens=64, system_prompt="s")
		make_llm_api(stopped).generate("u", temperature=0.3, max_tokens=64, system_prompt="s",
		                               stop=["X"])
		self.assertEqual(stopped.requests[0], dict(plain.requests[0], stop=["X"]))

	def test_baseline_agents_never_send_stop(self):
		for cls in (PoGAgent, ToGAgent, CoRAgent):
			completions = ScriptedCompletions(["ok"])
			agent = cls.__new__(cls)
			agent.llm_api = make_llm_api(completions)
			for label in OperationLabel:
				agent._llm_generate_for(label)("p", temperature=0.1, max_tokens=8)
			self.assertTrue(completions.requests)
			self.assertTrue(all("stop" not in r for r in completions.requests), cls.__name__)

	def test_baseline_pog_tog_and_rank_cache_runs_send_no_stop(self):
		for make, paradigm in ((make_pog_agent, "pog"), (make_tog_agent, "tog"),
		                       (make_rank_cache_agent, "pog")):
			completions = StopAwareStageCompletions(self.ee, paradigm)
			self.ee.set_question(f"q-{make.__name__}")
			make(self.ee, completions).answer("who knows Alice?", [Entity(id="m.alice", name="Alice")])
			self.assertTrue(completions.requests)
			self.assertTrue(all("stop" not in kw for _, kw in completions.requests), make.__name__)

	def test_tog_still_receives_and_uses_relation_scores(self):
		completions = StopAwareStageCompletions(self.ee, "tog")
		_, result = self.run_tog(make_tog_agent(self.ee, completions))
		ranks = [r for r in result["prompt_history"] if r["type"] == "relation_prune"]
		self.assertTrue(ranks)
		for record in ranks:
			self.assertIn("relevance_score", record["response"])
			self.assertEqual([rel["score"] for rel in record["parsed_result"]], [0.9])


class Registration(unittest.TestCase):
	"""Item 3: only the explicit method name selects the variant."""

	def test_method_name_and_classes(self):
		self.assertEqual(METHOD_ID, "pog-rank-score-stop")
		args = run_module.build_parser().parse_args(["--method", "pog-rank-score-stop"])
		self.assertEqual(args.method, "pog-rank-score-stop")
		self.assertIs(run_module.load_agent_class("pog-rank-score-stop"), PoGRankScoreStopAgent)
		self.assertIs(run_module.load_agent_class("pog"), PoGAgent)
		self.assertIs(run_module.load_agent_class("tog"), ToGAgent)
		self.assertIs(run_module.load_agent_class("cor"), CoRAgent)
		self.assertTrue(issubclass(PoGRankScoreStopAgent, PoGAgent))
		self.assertFalse(issubclass(PoGAgent, PoGRankScoreStopAgent))

	def test_step_history_keeps_audit_only_for_the_variant(self):
		base = {"type": "relation_prune", "prompt": "p", "trace_id": 3}
		self.assertNotIn("rank_score_stop", run_module.build_step_history([dict(base)], [])[0])
		steps = run_module.build_step_history([dict(base, rank_score_stop={"repaired": True})], [])
		self.assertEqual(steps[0]["rank_score_stop"], {"repaired": True})


class Repair(unittest.TestCase):
	"""A3: the repair closes the object and changes nothing else."""

	def test_stopped_reply_is_closed_without_touching_the_relation_list(self):
		repaired, changed = repair_score_stopped_reply(STOPPED_REPLY)
		self.assertTrue(changed)
		self.assertIn(RELATION_LIST, repaired)
		self.assertTrue(repaired.startswith(STOPPED_REPLY.rstrip().rstrip(",")))
		self.assertNotIn("relevance_score", repaired)
		self.assertFalse(repaired.rstrip().rstrip("}").rstrip().endswith(","))

	def test_server_that_returns_the_stop_string_gets_the_same_repair(self):
		self.assertEqual(repair_score_stopped_reply(STOPPED_REPLY + SCORE_KEY),
		                 repair_score_stopped_reply(STOPPED_REPLY))

	def test_complete_reply_is_left_alone(self):
		self.assertEqual(repair_score_stopped_reply(FULL_REPLY), (FULL_REPLY, False))
		no_scores = '{"rational": "r", "relation_by_relevance": ["r.a"]}'
		self.assertEqual(repair_score_stopped_reply(no_scores), (no_scores, False))

	def test_unrepairable_or_empty_reply_is_left_alone(self):
		cut_mid_rationale = '```json\n{\n  "rational": "the model ran out of tokens while expl'
		self.assertEqual(repair_score_stopped_reply(cut_mid_rationale), (cut_mid_rationale, False))
		self.assertEqual(repair_score_stopped_reply(None), (None, False))
		self.assertEqual(repair_score_stopped_reply(""), ("", False))


class RankCall(EventsHarness):
	"""Items 4-7, 9, 11 on single relation_rank calls."""

	HEAD, TAIL = ("r.a", "r.b"), ("t.x",)

	def setUp(self):
		super().setUp()
		self.history = []

	def call(self, make, replies, **kwargs):
		completions = ScriptedCompletions(replies, **kwargs)
		agent = make(self.ee, completions, relation_width=3)
		out = rank(agent, self.history, head=self.HEAD, tail=self.TAIL)
		return out, completions

	def rank_events(self):
		return [e for e in self.llm_events() if e["operation_label"] == RANK]

	def test_prompt_and_request_are_baseline_plus_stop(self):
		_, base = self.call(make_pog_agent, [FULL_REPLY])
		_, variant = self.call(make_score_stop_agent, [FULL_REPLY])
		self.assertEqual(variant.requests[0], dict(base.requests[0], stop=list(RANK_STOP)))
		agent = make_score_stop_agent(self.ee)
		self.assertEqual(agent.prompts, make_pog_agent(self.ee).prompts)

	def test_stopped_reply_selects_the_same_relations_in_the_same_order(self):
		base_out, _ = self.call(make_pog_agent, [FULL_REPLY])
		variant_out, _ = self.call(make_score_stop_agent, [FULL_REPLY])
		self.assertEqual(selection(base_out), [("r.b", True), ("t.x", False), ("r.a", True)])
		self.assertEqual(selection(variant_out), selection(base_out))
		self.assertEqual([s for _, _, s in picked(base_out)], [0.9, 0.7, 0.5])
		# no score was generated, and none is invented
		self.assertEqual([s for _, _, s in picked(variant_out)], [0.0, 0.0, 0.0])
		self.assertNotIn("relevance_score", variant_out.response)
		audit = self.history[-1]["rank_score_stop"]
		self.assertTrue(audit["repaired"])
		self.assertEqual(audit["raw_response"], STOPPED_REPLY)
		self.assertNotIn("rank_score_stop", self.history[0])

	def test_same_result_if_the_server_includes_the_stop_string(self):
		excluded, _ = self.call(make_score_stop_agent, [FULL_REPLY])
		included, _ = self.call(make_score_stop_agent, [FULL_REPLY], include_stop=True)
		self.assertEqual(picked(included), picked(excluded))

	def test_reply_that_never_reaches_the_score_key_is_parsed_as_is(self):
		reply = '{"rational": "r", "relation_by_relevance": ["r.a"]}'
		base_out, _ = self.call(make_pog_agent, [reply])
		variant_out, _ = self.call(make_score_stop_agent, [reply])
		self.assertEqual(picked(variant_out), picked(base_out))
		self.assertFalse(self.history[-1]["rank_score_stop"]["repaired"])

	def test_one_event_per_rank_call_with_the_reported_tokens(self):
		self.call(make_score_stop_agent, [FULL_REPLY])
		self.call(make_score_stop_agent, [FULL_REPLY])
		events = self.rank_events()
		self.assertEqual(len(events), len(self.history))
		for record, event in zip(self.history, events):
			self.assertEqual(event["status"], "ok")
			self.assertEqual((record["input_tokens"], record["output_tokens"]),
			                 (event["input_tokens"], event["output_tokens"]))

	def test_failures_match_baseline(self):
		for replies in ([None], [RuntimeError("boom")], ["not json at all"],
		                ['```json\n{\n  "rational": "cut before any relation']):
			before = len(self.rank_events())
			base_out, base = self.call(make_pog_agent, replies)
			base_events = len(self.rank_events()) - before
			variant_out, variant = self.call(make_score_stop_agent, replies)
			variant_events = len(self.rank_events()) - before - base_events
			self.assertFalse(base_out.success)
			self.assertEqual((variant_out.success, picked(variant_out), variant_out.warnings),
			                 (base_out.success, picked(base_out), base_out.warnings))
			self.assertEqual(len(variant.requests), len(base.requests))
			# the tool's own retries each emit an event, exactly as in baseline
			self.assertEqual(variant_events, base_events)
			self.assertFalse(self.history[-1]["rank_score_stop"]["repaired"])


class DeterministicEquivalence(EventsHarness):
	"""Items 7, 9, 10: same replies -> same PoG trajectory and answer."""

	QUESTIONS = (("q1", "who knows Alice?"), ("q2", "who knows Bob?"))

	def run_questions(self, agent):
		outs = []
		for qid, question in self.QUESTIONS:
			self.ee.set_question(qid)
			outs.append(agent.answer(question, [Entity(id="m.alice", name="Alice")]))
		return outs

	@staticmethod
	def behaviour(result):
		steps = []
		for r in result["prompt_history"]:
			if r["type"] == "relation_prune":   # scores are the only field allowed to differ
				steps.append((r["type"], r["prompt"], [(x["id"], x["left"]) for x in r["parsed_result"]]))
			else:
				steps.append((r["type"], r["prompt"], r["response"], r["parsed_result"]))
		return (result["action"], result["results"], result["reasoning_chains"], steps)

	def test_same_trajectory_and_answers(self):
		base_llm = StopAwareStageCompletions(self.ee, "pog")
		base = self.run_questions(make_pog_agent(self.ee, base_llm))
		base_events = self.read_events()
		variant_llm = StopAwareStageCompletions(self.ee, "pog")
		variant = self.run_questions(make_score_stop_agent(self.ee, variant_llm))
		variant_events = self.read_events()[len(base_events):]

		for b, v in zip(base, variant):
			self.assertEqual(self.behaviour(b), self.behaviour(v))
		self.assertEqual(variant_llm.calls_by_label, base_llm.calls_by_label)
		self.assertEqual([e["operation_label"] for e in variant_events],
		                 [e["operation_label"] for e in base_events])

		# stop reaches relation_rank requests and nothing else
		for label, kwargs in variant_llm.requests:
			self.assertEqual("stop" in kwargs, label == RANK, label)
		ranks = [r for v in variant for r in v["prompt_history"] if r["type"] == "relation_prune"]
		self.assertTrue(ranks)
		for record in ranks:
			self.assertTrue(record["rank_score_stop"]["repaired"])
			self.assertNotIn("relevance_score", record["response"])
			self.assertTrue(all(rel["score"] == 0.0 for rel in record["parsed_result"]))
		self.assertEqual(len(ranks), sum(e["operation_label"] == RANK for e in variant_events))


if __name__ == "__main__":
	unittest.main()
