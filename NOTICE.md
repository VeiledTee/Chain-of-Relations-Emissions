# Notice: authorship, third-party material and licensing status

Audit date: 2026-12-20. Statements about upstream licences are what was found on that
date in the upstream repositories and the original dataset distributions; "no licence
found" means no `LICENSE` file and no licence text in the README or distribution, not
that permission was refused. Permission is being sought where noted
(see "Unresolved" at the end).

This repository is a fork of Chain-of-Relations (CoR) and mixes three kinds of
material. Only the first is covered by the MIT `LICENSE`.

## 1. Original contributions (MIT, see `LICENSE`)

Copyright (c) 2026 Ethan Heavey. The following paths are independently authored for
this study:

- `agent_energy_profiler/`, `measurement/`, `MEASUREMENT_SPEC.md`, `audit_steps.py`,
  `pyproject.toml`, `.gitattributes`;
- `chain_of_relations/energy_events.py`, `chain_of_relations/energy_taxonomy.py`,
  `chain_of_relations/eval/webqsp_canonical.py`;
- the Python code of the intervention agents `chain_of_relations/methods/pog_rank_cache/`,
  `chain_of_relations/methods/pog_rank_score_stop/` and
  `chain_of_relations/methods/cor_rank_compact/agent.py` (they subclass the inherited
  `PoGAgent` and `CoRAgent`, which are not covered; they share only boilerplate such as
  imports and method signatures with the inherited agents);
- `scripts/build_gold_entity_presence.py`, `scripts/build_webqsp_answerability_groups.py`,
  `scripts/build_webqsp_official_gold.py`, `scripts/run_experiments.sh`,
  `scripts/git-hooks/`;
- `tests/` (all test modules);
- `docs/`, `README.md` (apart from the quoted upstream description and credits);
- `results/` (derived statistics, tables and figures: question identifiers, counts and
  energy values, containing no third-party text);
- `datasets/webqsp/webqsp_answerability_groups.csv` (a per-question classification
  by question id).

**Exclusions that apply everywhere.** The MIT grant never covers (a) inherited code;
(b) prompt text, templates or examples copied or adapted from CoR, ToG or PoG; or
(c) third-party benchmark data, Freebase content or model outputs, even where these
appear inside a file listed above (for example prompt text in an agent, question text
in a test fixture or in documentation). If you reuse an original file, keep those parts
under their own terms.

**Modifications to inherited files.** We changed some inherited files (listed in
section 2). Our changes are offered under the MIT licence to the extent they can be
separated from the inherited text, but the files as a whole are not licensed by us
and are not covered by `LICENSE`.

## 2. Inherited code (no licence granted by this repository)

| Upstream | Where it is used here | Licence status found |
|---|---|---|
| **Chain-of-Relations** (C. Liu, J. Zhou, J. Wang; *Findings of ACL 2026*), <https://github.com/Chenhui7au/Chain-of-Relations>. This repository descends from its commits `0696eb0` and `f925579` (2026-04-21), which are still the upstream HEAD. | The harness and agents: `chain_of_relations/` (`run.py`, `llm_api.py`, `graph.py`, `schema.py`, `utils.py`, `methods/cor`, `methods/cot_prompt`, `methods/io_prompt`, `kg_backend/`, `tools/`, `eval/{accuracy,efficiency,eval,faithfulness}.py`), `scripts/run_cor.sh`, `scripts/eval_cor.sh`, `imgs/cor_method.png`, `.env.example` | **No licence found.** The README asks users to cite the paper; that is a citation request, not a licence. |
| **ToG** (J. Sun et al.), <https://github.com/GasolSun36/ToG>, distributed with CoR (also <https://github.com/DataArcTech/ToG>) | `chain_of_relations/methods/tog/` (the ToG implementation distributed with CoR); the README points to ToG for Freebase and Wikidata setup | **No licence found.** |
| **PoG** (Chen et al.), <https://github.com/liyichen-cly/PoG> | `chain_of_relations/methods/pog/` | The upstream README states "licensed under the Apache 2.0 license", but the repository has **no `LICENSE` file**, and PoG states that it is modified from ToG (no licence found). |

Derived from an inherited file and **not** covered by the MIT licence:
`chain_of_relations/methods/cor_rank_compact/prompt.yml`, which is the CoR
`methods/cor/prompt.yml` ranking prompt with our modifications (21 of its 31 longer
lines are identical to the CoR prompt). Our changes to it are offered under MIT only
to the extent they can be separated from the CoR text.

Inherited files that this fork modified: `README.md`, `.gitignore`, `requirements.txt`,
`scripts/eval_cor.sh`, `datasets/README.md`, `chain_of_relations/{run,llm_api,graph}.py`,
`chain_of_relations/eval/{accuracy,eval}.py`, `chain_of_relations/kg_backend/freebase_backend.py`,
`chain_of_relations/kg_backend/freebase/db_func.py`, `chain_of_relations/methods/{cor,pog,tog}/agent.py`,
`chain_of_relations/methods/pog/tools/entity_condition_prune.py` and
`chain_of_relations/tools/entity_prune.py`. Upstream files that were not carried into
this release: `tests/run_{freebase_sparql,llm_api,qlevel_sparql}.py` and the GrailQA and
QALD-10 question files.

Shared utilities (`tools/`, `kg_backend/`) come from CoR; their ancestry in ToG or PoG is not itemised upstream, so all inherited files are treated alike.

The ToG and PoG implementations here are the versions distributed with CoR, not the
original releases (see `docs/REPRODUCE.md` Section 6.3). Please cite the upstream
papers when using this code.

## 3. Benchmark data and knowledge graph (third-party)

| Material | Where | Terms found |
|---|---|---|
| **WebQuestionsSP** (Yih, Richardson, Meek, Chang, Suh; ACL 2016; Microsoft), <https://www.microsoft.com/en-us/download/details.aspx?id=52763> | `datasets/webqsp/webqsp.json`; `datasets/webqsp/webqsp_official_gold.json` (a reduction of the official `WebQSP.test.json`, SHA-256 `856f50eb...`); the question and gold text inside the raw-run answer files | **No dataset licence found** in the download page, `ReadMe.txt` or `WebQSP.pdf`. Microsoft's general Terms of Use restrict redistribution of site content to non-commercial personal use unless otherwise specified. Permission to be requested. |
| **WebQuestions** (Berant, Chou, Frostig, Liang; EMNLP 2013), basis of WebQSP | Questions underlying WebQSP | Released under **CC BY 4.0** (<https://nlp.stanford.edu/software/sempre/>). Attribution required. |
| **ComplexWebQuestions** (Talmor, Berant; NAACL 2018), <http://nlp.cs.tau.ac.il/compwebq> | `datasets/cwq/cwq.json`; question and gold text inside the raw-run answer files | **No licence found** on the dataset page or in the `WebAsKB` repository. (Some third-party mirrors label it Apache-2.0; that is not the authors' statement.) Permission to be requested. |
| **Freebase** (Google) | Entity identifiers, names and graph content in the datasets, the per-question KG results, and the Virtuoso dump the experiments queried | **CC BY** (<https://creativecommons.org/licenses/by/2.5/>; Freebase data dumps page). Attribution required: *"Entity names, identifiers and graph content derive from Freebase (Google), used under CC BY."* The Freebase/Wikidata mappings are CC0. |

The GrailQA and QALD-10 question files that came with CoR are not included in this
release. The `kg_backend/` Wikidata code is inherited and unused by the paper.

`datasets/webqsp/webqsp_official_gold.json` is built by
`scripts/build_webqsp_official_gold.py` (original code) from third-party data and is
**not** covered by the MIT licence.

## 4. Model outputs and models

- The LLM replies in the run artifacts are outputs of `google/gemma-3-4b-it`. Under the
  Gemma Terms of Use (<https://ai.google.dev/gemma/terms>) Google claims no rights in
  Outputs and Outputs are not Model Derivatives; using Outputs to train another model
  may make that model a Model Derivative. Gemma is provided under and subject to the
  Gemma Terms of Use. The model weights are not redistributed here.
- The PoG sentence encoder (`sentence-transformers/msmarco-distilbert-base-tas-b`) and
  all Python dependencies are installed from their own distributions and are not
  redistributed.

## 5. Raw-run archive

The 12 raw-run archives described in `docs/REPRODUCE.md` Section 4 contain WebQSP and
CWQ question and gold text and Freebase content (sections 3 and 4). **They are
withheld from public release pending the permissions above.** Their integrity manifest
(`docs/archive_manifest.tsv`) and checksums (`docs/release_assets.sha256`) are public.

## Unresolved

1. No licence found for CoR, ToG and the PoG code (PoG's Apache-2.0 statement has no
   licence file). The inherited code is publicly visible only because this repository is
   a GitHub fork of the upstream repository.
2. No dataset licence found for WebQSP and CWQ, so redistribution of their text (in
   `datasets/` and in the raw-run archives) is unconfirmed.
3. `cor_rank_compact/prompt.yml` is derived from the CoR prompt and has no licence
   until the CoR authors respond.
4. The copyright holder named in `LICENSE` should be confirmed against any employer or
   university intellectual-property policy.
