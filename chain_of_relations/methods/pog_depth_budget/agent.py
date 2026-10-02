"""pog-depth-budget: baseline PoG with a lower fixed search depth per dataset.

C2 mechanism-validation experiment (not a C3 redesign). Frozen C2 baseline: tag
c2-analysis-complete-2026-09-29. Baseline PoG (chain_of_relations/methods/pog)
is inherited unchanged; the only difference is the maximum search depth:

    dataset   baseline PoG   pog-depth-budget
    webqsp    3              1
    cwq       4              2

The question it answers: how much effectiveness does each additional PoG search
depth buy for the GPU energy it consumes? The caps come from the frozen
trajectories (measurement/pog_depth_budget.py): the depths removed here cost
17% (WebQSP) and 28% (CWQ) of PoG's GPU energy and produced 6 and 22
Hit@1-correct graph answers.

Why nothing else changes
------------------------
PoG's depth loop is `for current_depth in range(1, self.depth + 1)` and
self.depth is read nowhere else. With a lower depth every operation up to the
cap is issued exactly as baseline issues it, and the run then takes baseline's
own exit after the loop: the closed-book depth_exhausted fallback, whose prompt
is the question alone. Prompts, widths, temperatures, max_tokens, the fallback
and the event labels are all baseline's.

The depth is fixed by the dataset, not by --depth: chain_of_relations/run.py
replaces the requested depth with depth_for(dataset) for this method and
records both in param.json, so `--method pog-depth-budget` is the whole
experiment and a stray --depth cannot silently turn it into something else.
This is a fixed budget. An adaptive stopping policy would be a different
(C3) experiment.
"""

from chain_of_relations.methods.pog.agent import PoGAgent

#: User-facing method identifier (CLI --method, results/<method>/..., paradigm).
METHOD_ID = "pog-depth-budget"

#: Experimental depth per dataset, and the frozen C2 baseline depth it replaces.
DEPTH_BY_DATASET = {"webqsp": 1, "cwq": 2}
BASELINE_DEPTH_BY_DATASET = {"webqsp": 3, "cwq": 4}


def depth_for(dataset: str) -> int:
	"""The experiment's search depth for a dataset; unknown datasets are refused."""
	key = str(dataset or "").strip().lower()
	if key not in DEPTH_BY_DATASET:
		raise ValueError(
			f"pog-depth-budget defines no depth for dataset {dataset!r}; "
			f"supported: {sorted(DEPTH_BY_DATASET)}")
	return DEPTH_BY_DATASET[key]


class PoGDepthBudgetAgent(PoGAgent):
	method_id = METHOD_ID
