"""pog-rank-score-stop: baseline PoG that stops ranking before the unused scores.

C2 mechanism-validation experiment (not a C3 redesign). Frozen C2 baseline: tag
c2-analysis-complete-2026-09-29. Baseline PoG (chain_of_relations/methods/pog)
is inherited unchanged; this subclass alters exactly one thing:

    A relation_rank request carries one stop string, the JSON key
    "relevance_score", so generation ends once the model reaches the field
    PoG never reads.

Why this cannot change the relation choice
------------------------------------------
PoG's relation_rank reply is ordered rationale -> relation_by_relevance ->
relevance_score (15,234 of 15,235 frozen C2 replies; the other has no score
field). PoG records the parsed scores in its trace and uses them nowhere else:
after tools/relation_prune.py returns, methods/pog/agent.py reads only each
selected relation's id and direction. ToG does consume the scores
(tools/entity_prune.py), which is why this is a PoG-only subclass and the
shared tool and prompt are left alone.

The prompt, the candidates, top-k, temperature and max_tokens are exactly
baseline's, so everything generated before the stop string comes from the same
request distribution as baseline. Only text after the relation list is removed.

Reply repair
------------
A stopped reply ends inside the JSON object (`... "relation_by_relevance":
[...],`), which the shared parser rejects. The repair below runs only on a
reply that is not already a complete JSON object: it drops the trailing comma
and closes the object. It keeps the generated relation list byte for byte,
adds no relation and no score, and leaves any reply it cannot turn into a JSON
object untouched, so that reply fails in the shared parser exactly as it would
for baseline. The parser then reports score 0.0 for every relation (its
existing behaviour when no score is given), which PoG never reads.

Audit metadata (namespaced "rank_score_stop") on each relation_prune record:
whether the reply was repaired and the raw reply as the model returned it.
"""

import json
from typing import Any, Dict, List, Optional, Tuple

from chain_of_relations.energy_taxonomy import OperationLabel
from chain_of_relations.methods.pog.agent import PoGAgent

#: User-facing method identifier (CLI --method, results/<method>/..., paradigm).
METHOD_ID = "pog-rank-score-stop"

#: The JSON key of the field PoG does not consume, quotes included so that the
#: words appearing inside a rationale cannot end generation early.
SCORE_KEY = '"relevance_score"'
RANK_STOP = (SCORE_KEY,)


def _json_object_at(text: str) -> Optional[Dict[str, Any]]:
	"""The JSON object spanning the first "{" to the last "}", if there is one."""
	start, end = text.find("{"), text.rfind("}")
	if start == -1 or end <= start:
		return None
	try:
		obj = json.loads(text[start : end + 1])
	except Exception:
		return None
	return obj if isinstance(obj, dict) else None


def repair_score_stopped_reply(reply: Optional[str]) -> Tuple[Optional[str], bool]:
	"""(reply the shared parser can read, whether it was repaired).

	A reply that already holds a complete JSON object is returned unchanged.
	Otherwise the text is cut at the score key if the server left it in, the
	trailing comma is removed and the object is closed. If that still is not a
	JSON object the original reply is returned unchanged.
	"""
	if not reply:
		return reply, False
	if _json_object_at(reply) is not None:
		return reply, False
	body = reply
	key_at = body.find(SCORE_KEY)
	if key_at != -1:
		body = body[:key_at]
	body = body.rstrip()
	if body.endswith(","):
		body = body[:-1].rstrip()
	candidate = body + "\n}"
	if _json_object_at(candidate) is None:
		return reply, False
	return candidate, True


class PoGRankScoreStopAgent(PoGAgent):
	method_id = METHOD_ID

	def _llm_generate(
		self,
		user_prompt: str,
		temperature: float,
		max_tokens: int,
		system_prompt: Optional[str] = None,
	):
		stop = getattr(self, "_rank_stop_active", None)
		if stop is None:  # every stage except relation_rank: exactly baseline
			return super()._llm_generate(
				user_prompt=user_prompt,
				temperature=temperature,
				max_tokens=max_tokens,
				system_prompt=system_prompt,
			)
		return self.llm_api.generate(
			user_prompt=user_prompt,
			temperature=temperature,
			max_tokens=max_tokens,
			system_prompt=system_prompt,
			stop=list(stop),
		)

	# ------------------------------------------------- the one intervention
	def _llm_generate_for(self, operation_label, **extra_meta):
		inner = super()._llm_generate_for(operation_label, **extra_meta)
		if operation_label != OperationLabel.LLM_RELATION_RANK:
			return inner

		def generate(user_prompt, temperature, max_tokens, system_prompt=None):
			# inner is baseline's wrapper, so the event label, tool_attempt and
			# frontier_index are attached exactly as baseline attaches them.
			self._rank_stop_active = RANK_STOP
			try:
				raw, usage = inner(user_prompt, temperature=temperature, max_tokens=max_tokens,
				                   system_prompt=system_prompt)
			finally:
				self._rank_stop_active = None
			response, repaired = repair_score_stopped_reply(raw)
			self._rank_stop_call = {"repaired": repaired, "raw_response": raw}
			return response, usage

		return generate

	def _record_prompt_history(
		self,
		prompt_history: List[Dict[str, Any]],
		type_name: str,
		prompt: str,
		response: Optional[str],
		parsed_result: Any,
		usage: Dict[str, Any],
		candidate_size: int = -1,
		filtered_candidate_size: int = -1,
		warnings: Optional[List[str]] = None,
	) -> None:
		super()._record_prompt_history(
			prompt_history=prompt_history, type_name=type_name, prompt=prompt,
			response=response, parsed_result=parsed_result, usage=usage,
			candidate_size=candidate_size, filtered_candidate_size=filtered_candidate_size,
			warnings=warnings)
		if type_name != "relation_prune":
			return
		call = getattr(self, "_rank_stop_call", None)
		self._rank_stop_call = None
		if call is None:
			return
		prompt_history[-1]["rank_score_stop"] = {
			"method": METHOD_ID, "stop": list(RANK_STOP),
			"repaired": call["repaired"], "raw_response": call["raw_response"]}
