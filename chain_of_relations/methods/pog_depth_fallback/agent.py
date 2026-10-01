"""pog-depth-fallback: PoG's depth-exhausted closed-book call, on its own.

This is NOT a KGQA method. It is the measurement half of the PoG depth-budget
analysis (measurement/pog_depth_budget.py), which asks what a frozen PoG
trajectory would have cost and scored under a lower --depth cap.

Baseline PoG's depth loop is `for current_depth in range(1, self.depth + 1)`
and nothing else reads self.depth, so a lower cap leaves every operation up to
the cap as it was and then runs the code after the loop: one closed-book
`generate_directly` call with fallback_reason=depth_exhausted, whose prompt is
built from the question alone. A question that fell back in the frozen run
already has that call in its trace. A question that the frozen run answered
from the graph at a depth beyond the cap does not, and that single call is
what this agent executes, through the same PoGAgent._generate_directly, prompt
block, temperature, max_tokens, event label and fallback metadata.

Run it on exactly those questions with --question_ids_file. The event's
traversal_depth is set to the cap (--depth), matching baseline, which keeps the
depth at which the search gave up.

One baseline detail cannot be replayed: when the closed-book reply is empty,
baseline answers with the names of the entities on its final frontier. No
frontier exists here, so an empty reply stays an empty answer; the analysis
reports how many there were.
"""

from typing import Any, Dict, List

from chain_of_relations import energy_events, energy_taxonomy
from chain_of_relations.methods.pog.agent import PoGAgent

#: User-facing method identifier (CLI --method, paradigm on its events).
METHOD_ID = "pog-depth-fallback"


class PoGDepthFallbackAgent(PoGAgent):
	method_id = METHOD_ID

	def answer(self, question: str, topic_entities: List[Any], **kwargs) -> Dict[str, Any]:
		prompt_history: List[Dict[str, Any]] = kwargs.get("prompt_history", [])
		sparql_history: List[Dict[str, Any]] = kwargs.get("sparql_history", [])
		step_history: List[Dict[str, Any]] = kwargs.get("step_history", [])
		self._reset_trace()

		energy_events.begin_iteration()
		energy_events.set_traversal_depth(self.depth)
		fallback_results = self._generate_directly(
			question, prompt_history, energy_taxonomy.FALLBACK_DEPTH_EXHAUSTED)
		return {
			"action": "generate_directly",
			"question": question,
			"results": fallback_results,
			"reasoning_chains": "",
			"prompt_history": prompt_history,
			"sparql_history": sparql_history,
			"step_history": step_history,
		}
