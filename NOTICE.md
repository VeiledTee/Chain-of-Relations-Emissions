# Notice

This repository is a fork of [Chain-of-Relations (CoR)](https://github.com/Chenhui7au/Chain-of-Relations)
(C. Liu, J. Zhou, J. Wang, *Findings of ACL 2026*) and builds on third-party code
and datasets. Only the original contributions below are covered by the MIT
[`LICENSE`](LICENSE).

## Original contributions (MIT)

Copyright (c) 2026 Ethan Heavey: `agent_energy_profiler/`, `measurement/`, `tests/`,
`docs/`, `results/`, `MEASUREMENT_SPEC.md`, `audit_steps.py`, `scripts/build_*.py`,
`scripts/run_experiments.sh`, `chain_of_relations/energy_events.py`,
`chain_of_relations/energy_taxonomy.py`, `chain_of_relations/eval/webqsp_canonical.py`,
the Python code of the intervention agents (`methods/pog_rank_cache/`,
`methods/pog_rank_score_stop/`, `methods/cor_rank_compact/agent.py`) and
`datasets/webqsp/webqsp_answerability_groups.csv`.

The MIT grant does not cover inherited code, prompt text copied or adapted from the
projects below (including `methods/cor_rank_compact/prompt.yml`, derived from the CoR
prompt), or third-party data and model outputs, even where they appear inside these
files.

## Upstream code

The harness, the CoR, ToG and PoG agents and the knowledge-graph backends are
inherited from CoR (commit `f925579`), which includes the ToG
([GasolSun36/ToG](https://github.com/GasolSun36/ToG)) and PoG
([liyichen-cly/PoG](https://github.com/liyichen-cly/PoG)) implementations. Our
modifications to these files are in the git history. At the time of writing the
upstream repositories contain no licence file (the PoG README states Apache 2.0), so
these files are not licensed by this repository; they remain under their authors'
terms. Please cite the upstream papers. The upstream `tests/run_*.py` scripts and the
GrailQA and QALD-10 question files are not carried into this release.

## Datasets and knowledge graph

- **WebQuestionsSP** (Yih et al., ACL 2016, Microsoft) and **ComplexWebQuestions**
  (Talmor and Berant, NAACL 2018) are used for evaluation. `datasets/{webqsp,cwq}/`
  and `datasets/webqsp/webqsp_official_gold.json` (a reduction of the official WebQSP
  test file) are their data, included for reproducibility; no explicit dataset licence
  was found, and the original distributors' terms apply. WebQSP builds on
  WebQuestions (Berant et al., EMNLP 2013, CC BY 4.0).
- **Freebase** (Google) identifiers, names and graph content are used under
  [CC BY](https://creativecommons.org/licenses/by/2.5/): entity names, identifiers
  and graph content derive from Freebase.

## Model outputs

The LLM replies in the run artifacts are outputs of `google/gemma-3-4b-it`, provided
under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).

## Raw-run archives

The raw-run archives (`docs/REPRODUCE.md` Section 4) contain benchmark question text
and Freebase content, so they are withheld from public release until the dataset
owners' permission is obtained.
