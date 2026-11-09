# Reproducing the paper's results

This document maps every reported result to the run, code and analysis step that
produced it. It also records what provenance is **missing**. Nothing below was
reconstructed by guesswork: where a fact was not recorded at run time, it says so.

Two levels of reproduction are possible:

1. **Re-derive every number, table and figure from the archived raw runs** (no GPU,
   no knowledge graph needed). This is fully supported; see Section 3.
2. **Re-run the agents** (needs the GPU, vLLM server and Freebase/Virtuoso backend).
   Possible in principle, but the outputs will not be bit-identical: Gemma decoding at
   temperature 0.01 is not deterministic across runs (on byte-identical ranking prompts
   only ~70–77% of selections match between two runs). Section 5 gives the setup,
   reconstructed launch commands for all 12 runs, and how to analyse new runs.

All energy is NVML GPU counter energy. CPU package and DRAM energy were not measured
(WSL2 exposes no RAPL). The runs therefore do not satisfy the full-system measurement
protocol (`measurement_complete == false`). They are **GPU-only measurements** as
defined in `MEASUREMENT_SPEC.md` §12 ("Full-system and GPU-only measurements"), and
support no CPU, DRAM, full-system or emissions claims.

---

## 1. The 12 runs

Raw run directory: `measurement/runs/<run>/` (`events.jsonl`, `events_attributed.jsonl`,
`power.csv`, `trajectory_summary.{csv,json}`, `energy_summary.csv`, `run.log`,
`codecarbon/emissions.csv`, and `run_provenance.json` where present).
Answer directory: `predict.jsonl`, `param.json` and one `<question_id>.json` step history
per question.

| System | Dataset | Run directory | Answer directory | Git commit (from `run.log` / events) | Clean tree recorded? | `run_provenance.json` |
|---|---|---|---|---|---|---|
| PoG | WebQSP | `pog_webqsp_gemma4b_0905_0856` | `results/pog/webqsp/gemma-3-4b-it` | `1a10771` | **not recorded** | absent |
| ToG | WebQSP | `tog_webqsp_gemma4b_0905_0856` | `results/tog/webqsp/gemma-3-4b-it` | `1a10771` | **not recorded** | absent |
| CoR | WebQSP | `cor_webqsp_gemma4b_0905_0856` | `results/cor/webqsp/gemma-3-4b-it` | `1a10771` | **not recorded** | absent |
| PoG | CWQ | `gemma4b_full_pog_cwq_0919_1646` | `results/pog/cwq/gemma-3-4b-it` | `21d2916` | **not recorded** | absent |
| ToG | CWQ | `gemma4b_full_tog_cwq_0918_2049` | `results/tog/cwq/gemma-3-4b-it` | `21d2916` | **not recorded** | absent |
| CoR | CWQ | `gemma4b_full_cor_cwq_0917_0031` | `results/cor/cwq/gemma-3-4b-it` | `21d2916` | **not recorded** | absent |
| PoG-Rank-Cache | WebQSP | `full_pog-rank-cache_webqsp` | `results/pog-rank-cache/webqsp` | `ee4ae95` | clean (`git_dirty=False`) | present |
| PoG-Rank-Cache | CWQ | `full_pog-rank-cache_cwq` | `results/pog-rank-cache/cwq` | `ee4ae95` | clean | present |
| CoR-Rank-Compact | WebQSP | `full_cor-rank-compact_webqsp` | `results/cor-rank-compact/webqsp` | `ee4ae95` | clean | present |
| CoR-Rank-Compact | CWQ | `full_cor-rank-compact_cwq` | `results/cor-rank-compact/cwq` | `ee4ae95` | clean | present |
| PoG-Rank-Score-Stop | WebQSP | `full_pog-rank-score-stop_webqsp` | `results/pog-rank-score-stop/webqsp` | `08bbc96` | clean | present |
| PoG-Rank-Score-Stop | CWQ | `full_pog-rank-score-stop_cwq` | `results/pog-rank-score-stop/cwq` | `08bbc96` | clean | present |

Full commit hashes: `1a1077132560a34a704609c27af3323287ca479e`,
`21d29168f1a9232bb1dcd70c188c54567b6e411d`, `ee4ae95f282464bb7472d946f0523a2195b4ae9f`,
`08bbc96dad39b9d059e6e0797d87ec9955830934`.

There is **no separate unchanged-rerun control run**. The run-to-run reference used in
the paper (root ordered selection agreement 67.5% / 67.6%) is the PoG-Rank-Cache vs PoG
comparison at the root ranking call, where the cache cannot hit (`variant_deltas.csv`,
column `root_same_ordered_reference_pct`).

### Configuration (agent arguments identical across all 12 runs, from each `param.json`)

`--kb freebase --run_size -1 --relation_width 3 --entity_width 3
--temperature_exploration 0.01 --temperature_reasoning 0.01 --max_token 512
--remove_unnecessary_rel true --sample_relation_threshold 1000
--sample_entity_threshold 500`, with `--depth 3` (WebQSP) or `--depth 4` (CWQ), and
`--method` one of `pog`, `tog`, `cor`, `pog-rank-cache`, `cor-rank-compact`,
`pog-rank-score-stop`.

Model: `google/gemma-3-4b-it`, revision `093f9f388b31de276ce2de164bdc2081324b9767`
(recorded in every run's events). The six intervention runs were served by vLLM with
`--dtype bfloat16 --max-model-len 32768 --max-num-seqs 1 --gpu-memory-utilization 0.90`
(recorded in their `run_provenance.json`, `serving.command_line`). The six baselines'
serving configuration was **not recorded**. Hardware: AMD Ryzen 7 7800X3D, NVIDIA
RTX 4090, WSL2.

### How the runs were launched

- **Intervention runs (6):** `run_provenance.json` records the arguments passed to
  `chain_of_relations.run` (`run_args`), the wrapper tag and `sampler_hz=10.0`. The runs
  were launched through `measurement/measure_run.py` with those arguments after `--`.
  The full wrapper command line was not recorded.
- **Baseline runs (6):** only the effective arguments in `param.json` (above) and the
  run context in `run.log` were recorded. The exact launch command was **not recorded**.

Section 5.2 gives reconstructed equivalent commands for all 12 runs.

### Unmet MEASUREMENT_SPEC §12 requirements

The 12 runs are historical GPU-only runs. **They do not meet all of the
publishable-run metadata requirements of `MEASUREMENT_SPEC.md` §12**, and they do not
satisfy the full-system measurement protocol. The requirements are unchanged; this
section only records which of them these runs fail.

| Requirement (§12) | Baselines (6) | Interventions (6) |
|---|---|---|
| Model serving configuration recorded | **Not recorded** | Recorded (`serving.command_line`, `serving.config`) |
| FlashInfer version-check bypass removed, and the resolution recorded | **Unknown**: whether `FLASHINFER_DISABLE_VERSION_CHECK=1` was set was not recorded | **Unknown**: not recorded |
| `--gpu-memory-utilization` re-derived for the host, and the resolution recorded | **Not recorded** | Recorded as `0.90`; how the value was chosen was not recorded |
| Software versions (driver, CUDA, Python, torch/vLLM, SPARQL endpoint build) recorded with the artifacts | **Not recorded** per run | **Not recorded** per run |
| `validate_hardware.py` report retained before the run | The only retained report (`measurement/hardware_report.json`, driver 591.86) is dated 2026-09-14: **after** the three WebQSP baselines (2026-09-05), before the three CWQ baselines (2026-09-17 to 09-19) | Retained report predates these runs (2026-09-29 to 10-02) |

Other recorded items: `model_revision` and `git_commit` are in every run's events, and
the decoding configuration is in every `param.json` (no seed is set). The NVIDIA driver,
host Python version and Virtuoso server build are known only from the 2026-09-14
hardware report and later observation (Section 2), not from the run artifacts. CUDA and
torch versions were not recorded anywhere.

Under §12, runs missing serving configuration are "validation runs, not citable
measurements"; the six baselines are missing it. The intervention runs'
`run_provenance.json` records `"citable": true`. That flag is set by
`measurement/measure_run.py`'s full-mode preflight checks (clean tree, `MODEL_REVISION`
set and matching the server, idle GPU, listed under `policy.full_mode_requires`). It
does not evaluate §12, and it does not mean the run meets §12.

---

## 2. External dependencies

| Dependency | What is known | What is missing |
|---|---|---|
| Freebase / Virtuoso | Prebuilt `virtuoso_db.zip` (56,324,228,100 bytes) from the link in `docs/SETUP.md`; loaded from `freebase-rdf-latest-literal_fixed` into graph `http://freebase.com` (2017-12-24/25, per `DB.DBA.load_list`); 3,124,791,155 triples; served by `openlink/virtuoso-opensource-7` (observed server `07.20.3243`, image tag 7.2.17) | No checksum for the zip; image pulled as `:latest`; no build log. Not verifiable as byte-identical to `freebase-rdf-2015-08-09-00-01.gz`. |
| vLLM | Server flags (above) | vLLM version not recorded in any run artifact |
| NVIDIA driver | `591.86` in `measurement/hardware_report.json` (2026-09-14) | Not recorded per run |
| PoG sentence encoder | `sentence-transformers/msmarco-distilbert-base-tas-b` (`run.log`) | Model revision not pinned |
| Python analysis env | `requirements.txt` (includes `numpy`, `scipy`, `matplotlib`, `nvidia-ml-py`). The committed analysis outputs were regenerated byte-identically with `scipy==1.18.0`, `numpy==2.5.1`, `matplotlib==3.9.2` on 2026-11-09 (PDFs differ only in their embedded creation date) | Package versions used during the original experiments and analyses were not recorded; `nvidia-ml-py` is given as a lower bound only |

Re-executing stored WebQSP gold SPARQL on this Virtuoso build returns a different
entity for 11 superlative (`ORDER BY … LIMIT 1`) queries; this is a query-engine
behaviour, not missing graph content. Scoring uses the official stored gold answers and
never re-executes SPARQL, so no reported number depends on it.

---

## 3. Re-deriving every reported number from the raw runs

Prerequisites: extract the archive (Section 4) so that `measurement/runs/<run>/` and the
answer directories exist at the paths above. Install the full `requirements.txt`
(Section 5.1, step 1): besides `numpy`, `scipy` and `matplotlib`, the correctness
analysis imports agent tool code that needs `PyYAML` and `SPARQLWrapper`. No GPU or
knowledge graph is needed. This workflow was checked on a fresh clone containing only
the repository and the 24 archived directories, with an empty `HOME`: every output
listed below regenerated byte-identically (PDFs apart from their creation date).

```bash
PY=.venv/bin/python
$PY measurement/c2_paper_analysis.py per-question      # per_question.csv, run_summary.json
$PY measurement/c2_paper_analysis.py rank-repeats      # rank_repeats.csv (+ stdout)
$PY measurement/c2_paper_analysis.py paper-numbers     # baseline_systems, cross_system_comparisons, trajectory_growth*
$PY measurement/c2_paper_analysis.py variant-deltas    # variant_deltas.csv
$PY measurement/c2_paper_analysis.py compact-mediation # compact_mediation*.csv
$PY measurement/make_c2_paper_figures.py               # Figures 1-3, Tables 1-2 (+ unused fig4_intervention_response, figA1)
$PY measurement/correctness_coverage_analysis.py all   # correctness / coverage tables, Figure 4, appendix three-way figure
```

Outputs go to `results/analysis/c2_paper/`, `results/tables/{c2_paper,correctness_coverage}/`
and `results/figures/{c2_paper,correctness_coverage}/`. These committed outputs are the
versions cited in the paper.

`results/tables/correctness_coverage/gold_entity_presence{,_summary}.csv` are **inputs**
to `correctness_coverage_analysis.py`. They were built by
`scripts/build_gold_entity_presence.py`, which queries the live Virtuoso endpoint
(`FREEBASE_SPARQL_ENDPOINT`, default `http://127.0.0.1:8890/sparql`), and are committed
so that the rest of the pipeline does not need the graph.

### Result → source

The manuscript is not part of this repository; results are named by content and by
the figure file the paper includes.

| Result | Command | File |
|---|---|---|
| F1 vs GPU energy per question, energy ratios, Pareto frontier | `paper-numbers`, `make_c2_paper_figures.py` | `results/analysis/c2_paper/{baseline_systems,cross_system_comparisons}.csv`; `results/figures/c2_paper/fig1_f1_vs_gpu_energy.pdf`; `results/tables/c2_paper/table1_baselines.*` |
| Operation-level GPU-energy shares, attribution coverage (99.7–99.8%), tokens and energy per call | `per-question` | `run_summary.json`; `fig2_operation_gpu_energy.pdf` |
| Trajectory energy vs search progress: slopes, medians, calls per question, call-position effect | `paper-numbers` | `trajectory_growth.csv`, `trajectory_growth_models.json`; `fig3_trajectory_growth.pdf` |
| Stopping behaviour (first-hop stops, depth-limit share and its energy) | `correctness_coverage_analysis.py mechanisms` | `search_depth_outcome.csv` |
| Not-fully-correct vs fully-correct energy ratios, energy per output token | `correctness_coverage_analysis.py core` / `forest` | `correctness_energy_summary.csv`; `results/figures/c2_paper/fig4_correctness_energy.pdf` |
| Fully / partially / zero-F1 split; share of energy spent before closed-book fallback (86–98%) | `correctness_coverage_analysis.py three-way` / `core` | `correctness_energy_threeway*.csv`, `fallback_energy.csv`, `correctness_energy_by_fallback.csv`; `results/figures/correctness_coverage/fig_threeway_correctness_energy.pdf` |
| Gold answer MIDs present in the local graph (13,820 MIDs / 5,098 questions) | `scripts/build_gold_entity_presence.py` (needs Virtuoso) | `gold_entity_presence_summary.csv` |
| Root relation availability and selection | `correctness_coverage_analysis.py core` | `root_candidate_availability.csv` |
| PoG exact-repeat ranking calls | `correctness_coverage_analysis.py mechanisms`; `rank-repeats` | `pog_repeat_rank_calls.csv`; `rank_repeats.csv` |
| Score-Stop / Rank-Compact / Rank-Cache: per-call and trajectory energy, F1 deltas, root selection agreement | `variant-deltas` | `variant_deltas.csv`; `results/tables/c2_paper/table2_interventions.*` |
| Rank-Cache hit rate and avoided ranking energy | `rank-repeats` | `rank_repeats.csv` |
| NVML counter-read caveat | — | `measurement/hardware_report.json` (undisturbed counter ÷ integrated power = 1.015); per-run counter ÷ integrated ratios in `run_summary.json`. The per-read loss estimate comes from a validation study in the separate `agent-energy-profiler` repository (`docs/NVML_COUNTER_VALIDATION.md`), not included here. |

`fig4_intervention_response.pdf`, `figA1_compact_behavioural_chain.pdf` and
`fig_correctness_vs_energy.pdf` are also generated and tracked but are not used in the
current paper.

Bootstrap seeds and resample counts are fixed in the scripts (`BOOTSTRAP_SEED`,
`BOOTSTRAP_REPS` in `c2_paper_analysis.py`; the marginal per-system intervals in
`thesis_figures.bootstrap_ci`; the two-sample group bootstrap in
`correctness_coverage_analysis.py`), so re-running the commands above reproduces the
committed intervals exactly.

---

## 4. Raw-data archive

The 24 raw directories in Section 1 (12 run directories plus 12 answer directories:
31,080 files, 5,020,799,727 bytes uncompressed) exceed GitHub's file-size limit (largest file 258 MB) and are
archived externally. `docs/archive_manifest.tsv` lists every archived file with its size
in bytes and SHA-256. After extraction, verify with:

```bash
tail -n +2 docs/archive_manifest.tsv | awk -F'\t' '{print $3"  "$1}' | sha256sum -c --quiet
```

Archive location: **not yet published** (to be added).

Not archived (not used by the paper): smoke, dry-run and aborted runs
(`smoke*`, `cwqdry_*`, `aborted_*`, `cor_webqsp_gemma4b_0905_085{4,5}`), the PoG
depth-fallback runs, the rejected CoR decision-first replay, and the CoT/IO prompt
baselines.

---

## 5. Re-running the experiments

Requires Linux with an NVIDIA GPU (NVML energy counter), a vLLM server and the
Freebase/Virtuoso backend. Expect run-to-run variation from non-deterministic decoding:
reruns will not reproduce the archived numbers exactly. The paper compares each
intervention against the frozen baseline runs, and its question-level bootstrap
intervals do not capture run-to-run decoding variance.

**Which commit.** Clone the release branch `c2-preliminary-interventions`:

```bash
git clone -b c2-preliminary-interventions https://github.com/VeiledTee/Chain-of-Relations-Emissions.git
```

Run all 12 experiments from this release commit, not from the historical commits in
Section 1: the historical baseline commits predate the intervention methods. Between the historical commits and this release, the baseline
agents (`methods/{pog,tog,cor}`, `tools/`, `kg_backend/`) differ only in whitespace and
in an optional `stop` argument to `llm_api.generate` that is not sent unless a caller
passes it (only Score-Stop does). The Rank-Cache and Rank-Compact agents are unchanged
since `ee4ae95`, and Score-Stop was run at `08bbc96`. This equivalence was checked by
reading the code differences, not by re-running the historical commits.

### 5.1 Setup

1. **Python environment** (repository root):

   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt     # full file: agents, measurement and analysis
   pip install -e ".[gpu]"             # NVML binding for GPU energy
   pip install -e ".[dev]"             # pytest (optional)
   ```

   `sentence-transformers` installs PyTorch. The package versions used for the paper's
   experiments were not recorded (Section 2).

2. **Gemma 3 access.** `google/gemma-3-4b-it` is a gated Hugging Face model. Accept its
   licence on the model page (<https://huggingface.co/google/gemma-3-4b-it>) with your
   Hugging Face account, create an access token, and export it in the shell that starts
   vLLM so the weights can be downloaded:

   ```bash
   export HF_TOKEN=<your token>
   ```

3. **vLLM server.** Install vLLM in its own environment as described in
   `docs/SETUP.md` ("vLLM server"). `docs/SETUP.md` pins `vllm==0.11.1`; the vLLM
   version actually used for the paper's runs was not recorded. The intervention runs
   recorded this server command line (`run_provenance.json`, `serving.command_line`);
   the baselines did not record theirs:

   ```bash
   vllm serve google/gemma-3-4b-it \
     --revision 093f9f388b31de276ce2de164bdc2081324b9767 \
     --served-model-name google/gemma-3-4b-it \
     --host 0.0.0.0 --port 8000 --dtype bfloat16 \
     --max-model-len 32768 --max-num-seqs 1 --gpu-memory-utilization 0.90
   ```

   `--max-num-seqs 1` serialises requests, so each measured operation has the GPU to
   itself. See `docs/SETUP.md` for the FlashInfer version workaround and for checking
   that the server completes a generation.

4. **Freebase / Virtuoso.** Download and serve the prebuilt database as described in
   `docs/SETUP.md` ("Freebase"). The agents query `FREEBASE_SPARQL_ENDPOINT`
   (`http://127.0.0.1:8890/sparql` in all paper runs); the data is in the named graph
   `http://freebase.com` and queries use Virtuoso's default graph. Check the triple
   count with `EXPECTED_TRIPLES=3124791155 scripts/run_experiments.sh --check`. The
   database zip has no published checksum and the image tag is unpinned (Section 2).

5. **PoG sentence encoder.** PoG, PoG-Rank-Cache and PoG-Rank-Score-Stop load a
   SentenceTransformer for entity pruning. Resolution order
   (`chain_of_relations/methods/pog/tools/entity_condition_prune.py`):
   `POG_SENTENCE_MODEL` if set (a local directory or a Hugging Face id); otherwise
   `models/sentence-transformers/msmarco-distilbert-base-tas-b` under the repository
   root if it exists; otherwise `sentence-transformers/msmarco-distilbert-base-tas-b`,
   downloaded from Hugging Face on first use. The paper runs used the Hugging Face id
   (`run.log`); its revision was not pinned. To pin one, download a specific revision
   and point `POG_SENTENCE_MODEL` at that directory.

6. **Harness environment** (the shell that runs the experiments):

   ```bash
   export OPENAI_BASE_URL="http://localhost:8000/v1"
   export OPENAI_API_KEY="dummy"                    # non-empty; ignored by vLLM
   export MODEL_NAME="google/gemma-3-4b-it"         # must match --served-model-name
   export MODEL_REVISION="093f9f388b31de276ce2de164bdc2081324b9767"
   export FREEBASE_SPARQL_ENDPOINT="http://127.0.0.1:8890/sparql"
   ```

   `measure_run.py` runs a preflight in its default `full` mode. It aborts if the
   working tree is dirty, if `MODEL_REVISION` is missing or does not match the
   running vLLM server, or if the GPU looks busy (median utilisation above 30%).

   Do not run `measurement/validate_hardware.py --json measurement/hardware_report.json`
   as written in `README.md`: that path holds the committed hardware report of the
   paper's host. Write the new report outside the repository, e.g.
   `--json ~/hardware_report.json`. An untracked file inside the repository counts as
   a dirty tree and makes `full`-mode runs abort. `measurement/runs/` and `results/`
   are gitignored, so run outputs do not.

### 5.2 Launch commands (reconstructed equivalents)

These commands are **reconstructed**, not the historical command lines.

- **Interventions:** the agent arguments are copied from each run's recorded
  `run_provenance.json` (`run_args`), and `--hz 10` from its `sampler_hz`.
- **Baselines:** the arguments are rebuilt from each `param.json`. Every
  behaviour-relevant argument either equals the recorded value or is a default that
  equals it (`--max_token 512`, `--sample_relation_threshold 1000`,
  `--sample_entity_threshold 500`, `--remove_unnecessary_rel true`).

Two things deliberately differ from the originals: the wrapper `--tag` and the
`--output_dir`. The original baselines wrote to the default directory
`results/<method>/<dataset>/gemma-3-4b-it`, and the interventions to
`results/<variant>/<dataset>`. `chain_of_relations.run` resumes by question id and
refuses an output directory whose `param.json` disagrees, so reusing the archived
paths would skip already-answered questions. Each command below therefore writes to a
new `measurement/runs/rerun_<method>_<dataset>/` and `results/rerun/<method>/<dataset>/`.

Run from the repository root, with the environment from Section 5.1 and nothing else
using the GPU:

```bash
COMMON="--kb freebase --run_size -1 --relation_width 3 --entity_width 3 \
  --temperature_exploration 0.01 --temperature_reasoning 0.01 --save_detail true"

# Baselines (WebQSP: depth 3; CWQ: depth 4)
python measurement/measure_run.py --tag rerun_pog_webqsp --hz 10 -- --method pog --dataset webqsp --depth 3 $COMMON --output_dir results/rerun/pog/webqsp
python measurement/measure_run.py --tag rerun_tog_webqsp --hz 10 -- --method tog --dataset webqsp --depth 3 $COMMON --output_dir results/rerun/tog/webqsp
python measurement/measure_run.py --tag rerun_cor_webqsp --hz 10 -- --method cor --dataset webqsp --depth 3 $COMMON --output_dir results/rerun/cor/webqsp
python measurement/measure_run.py --tag rerun_pog_cwq    --hz 10 -- --method pog --dataset cwq    --depth 4 $COMMON --output_dir results/rerun/pog/cwq
python measurement/measure_run.py --tag rerun_tog_cwq    --hz 10 -- --method tog --dataset cwq    --depth 4 $COMMON --output_dir results/rerun/tog/cwq
python measurement/measure_run.py --tag rerun_cor_cwq    --hz 10 -- --method cor --dataset cwq    --depth 4 $COMMON --output_dir results/rerun/cor/cwq

# Interventions
python measurement/measure_run.py --tag rerun_pog-rank-cache_webqsp      --hz 10 -- --method pog-rank-cache      --dataset webqsp --depth 3 $COMMON --output_dir results/rerun/pog-rank-cache/webqsp
python measurement/measure_run.py --tag rerun_pog-rank-cache_cwq         --hz 10 -- --method pog-rank-cache      --dataset cwq    --depth 4 $COMMON --output_dir results/rerun/pog-rank-cache/cwq
python measurement/measure_run.py --tag rerun_cor-rank-compact_webqsp    --hz 10 -- --method cor-rank-compact    --dataset webqsp --depth 3 $COMMON --output_dir results/rerun/cor-rank-compact/webqsp
python measurement/measure_run.py --tag rerun_cor-rank-compact_cwq       --hz 10 -- --method cor-rank-compact    --dataset cwq    --depth 4 $COMMON --output_dir results/rerun/cor-rank-compact/cwq
python measurement/measure_run.py --tag rerun_pog-rank-score-stop_webqsp --hz 10 -- --method pog-rank-score-stop --dataset webqsp --depth 3 $COMMON --output_dir results/rerun/pog-rank-score-stop/webqsp
python measurement/measure_run.py --tag rerun_pog-rank-score-stop_cwq    --hz 10 -- --method pog-rank-score-stop --dataset cwq    --depth 4 $COMMON --output_dir results/rerun/pog-rank-score-stop/cwq
```

Each command writes `events.jsonl`, `power.csv`, `events_attributed.jsonl`,
`energy_summary.csv`, `trajectory_summary.{csv,json}`, `run_provenance.json` and
`run.log` to `measurement/runs/<tag>/`, and `predict.jsonl`, `param.json` and the
per-question step histories to `--output_dir`. These are the files the analysis reads.
For a quick end-to-end check before a full run, replace `--run_size -1` with
`--run_size 3`, use `--mode smoke` and a different `--tag` and `--output_dir`.

| Original run directory | Original answer directory | Rerun tag | Rerun `--output_dir` |
|---|---|---|---|
| `pog_webqsp_gemma4b_0905_0856` | `results/pog/webqsp/gemma-3-4b-it` | `rerun_pog_webqsp` | `results/rerun/pog/webqsp` |
| `tog_webqsp_gemma4b_0905_0856` | `results/tog/webqsp/gemma-3-4b-it` | `rerun_tog_webqsp` | `results/rerun/tog/webqsp` |
| `cor_webqsp_gemma4b_0905_0856` | `results/cor/webqsp/gemma-3-4b-it` | `rerun_cor_webqsp` | `results/rerun/cor/webqsp` |
| `gemma4b_full_pog_cwq_0919_1646` | `results/pog/cwq/gemma-3-4b-it` | `rerun_pog_cwq` | `results/rerun/pog/cwq` |
| `gemma4b_full_tog_cwq_0918_2049` | `results/tog/cwq/gemma-3-4b-it` | `rerun_tog_cwq` | `results/rerun/tog/cwq` |
| `gemma4b_full_cor_cwq_0917_0031` | `results/cor/cwq/gemma-3-4b-it` | `rerun_cor_cwq` | `results/rerun/cor/cwq` |
| `full_pog-rank-cache_webqsp` | `results/pog-rank-cache/webqsp` | `rerun_pog-rank-cache_webqsp` | `results/rerun/pog-rank-cache/webqsp` |
| `full_pog-rank-cache_cwq` | `results/pog-rank-cache/cwq` | `rerun_pog-rank-cache_cwq` | `results/rerun/pog-rank-cache/cwq` |
| `full_cor-rank-compact_webqsp` | `results/cor-rank-compact/webqsp` | `rerun_cor-rank-compact_webqsp` | `results/rerun/cor-rank-compact/webqsp` |
| `full_cor-rank-compact_cwq` | `results/cor-rank-compact/cwq` | `rerun_cor-rank-compact_cwq` | `results/rerun/cor-rank-compact/cwq` |
| `full_pog-rank-score-stop_webqsp` | `results/pog-rank-score-stop/webqsp` | `rerun_pog-rank-score-stop_webqsp` | `results/rerun/pog-rank-score-stop/webqsp` |
| `full_pog-rank-score-stop_cwq` | `results/pog-rank-score-stop/cwq` | `rerun_pog-rank-score-stop_cwq` | `results/rerun/pog-rank-score-stop/cwq` |

### 5.3 Analysing newly generated runs

The analysis scripts locate runs through fixed `RUNS` lists
(`measurement/c2_paper_analysis.py`, 12 runs; `measurement/correctness_coverage_analysis.py`,
the 6 baselines). Those lists name the **original paper runs** in the two left-hand
columns of the table above. No analysis code needs to change for new runs. Instead,
analyse them in a separate clone in which the original names are symbolic links to the
new directories:

```bash
NEW=/path/to/the/clone/that/ran/the/experiments
git clone <this repository> analysis-rerun && cd analysis-rerun   # same release commit
link() { mkdir -p "$(dirname "$2")"; ln -s "$NEW/$1" "$2"; }

link measurement/runs/rerun_pog_webqsp          measurement/runs/pog_webqsp_gemma4b_0905_0856
link measurement/runs/rerun_tog_webqsp          measurement/runs/tog_webqsp_gemma4b_0905_0856
link measurement/runs/rerun_cor_webqsp          measurement/runs/cor_webqsp_gemma4b_0905_0856
link measurement/runs/rerun_pog_cwq             measurement/runs/gemma4b_full_pog_cwq_0919_1646
link measurement/runs/rerun_tog_cwq             measurement/runs/gemma4b_full_tog_cwq_0918_2049
link measurement/runs/rerun_cor_cwq             measurement/runs/gemma4b_full_cor_cwq_0917_0031
link measurement/runs/rerun_pog-rank-cache_webqsp      measurement/runs/full_pog-rank-cache_webqsp
link measurement/runs/rerun_pog-rank-cache_cwq         measurement/runs/full_pog-rank-cache_cwq
link measurement/runs/rerun_cor-rank-compact_webqsp    measurement/runs/full_cor-rank-compact_webqsp
link measurement/runs/rerun_cor-rank-compact_cwq       measurement/runs/full_cor-rank-compact_cwq
link measurement/runs/rerun_pog-rank-score-stop_webqsp measurement/runs/full_pog-rank-score-stop_webqsp
link measurement/runs/rerun_pog-rank-score-stop_cwq    measurement/runs/full_pog-rank-score-stop_cwq

link results/rerun/pog/webqsp  results/pog/webqsp/gemma-3-4b-it
link results/rerun/tog/webqsp  results/tog/webqsp/gemma-3-4b-it
link results/rerun/cor/webqsp  results/cor/webqsp/gemma-3-4b-it
link results/rerun/pog/cwq     results/pog/cwq/gemma-3-4b-it
link results/rerun/tog/cwq     results/tog/cwq/gemma-3-4b-it
link results/rerun/cor/cwq     results/cor/cwq/gemma-3-4b-it
link results/rerun/pog-rank-cache/webqsp      results/pog-rank-cache/webqsp
link results/rerun/pog-rank-cache/cwq         results/pog-rank-cache/cwq
link results/rerun/cor-rank-compact/webqsp    results/cor-rank-compact/webqsp
link results/rerun/cor-rank-compact/cwq       results/cor-rank-compact/cwq
link results/rerun/pog-rank-score-stop/webqsp results/pog-rank-score-stop/webqsp
link results/rerun/pog-rank-score-stop/cwq    results/pog-rank-score-stop/cwq
```

Then run the Section 3 commands in that clone. They overwrite the clone's committed
outputs, so `git diff --stat` shows which results changed. Notes:

- To compare new interventions against the archived baselines (or the reverse), link
  only the new runs and extract the archive for the rest.
- Output files still label each run with its original name.
- `gold_entity_presence*.csv` depends only on the graph and the benchmark answers, not
  on the runs, and is reused as committed. Rebuild it with
  `scripts/build_gold_entity_presence.py` against your own Virtuoso endpoint if needed.
- Outputs from a partial run (`--run_size` other than `-1`) are not comparable to the
  paper: the analyses assume the full question sets.
