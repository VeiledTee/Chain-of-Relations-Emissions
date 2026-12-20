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
column `root_same_ordered_reference_pct`). See Section 6.1 for what this reference does
and does not cover.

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
| FlashInfer version-check bypass removed, and the resolution recorded | **Not met**: whether `FLASHINFER_DISABLE_VERSION_CHECK=1` was set was not recorded; very likely set (Serving-provenance audit below) | **Not met**: not recorded; very likely set |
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

### Serving-provenance audit

What can and cannot be said about how the 12 runs were served. Checked against the
measurement host after the runs; nothing here comes from the run artifacts unless
stated.

| Item | Evidence | Status |
|---|---|---|
| vLLM version | The server environment on the measurement host (`~/.venv-vllm`) contains `vllm 0.11.1`, `torch 2.9.0`, `flashinfer-python 0.5.2` and `transformers 4.57.6`. Four server logs kept on the host (2026-07-25, 2026-08-29, 2026-09-14 twice) each print `vLLM API server version 0.11.1`. Sanitized extract: `docs/serving_provenance_extract.txt`; the full logs are kept privately. `docs/SETUP.md` pins the same version. | **Inferred, not recorded.** No log or artifact falls inside a run window (WebQSP baselines 2026-09-05; CWQ baselines 2026-09-17 to 09-19; interventions 2026-09-29 to 10-02), so a change of version in between cannot be excluded from the logs alone. |
| Intervention serving flags | `run_provenance.json`, `serving.command_line`: `--dtype bfloat16 --max-model-len 32768 --max-num-seqs 1 --gpu-memory-utilization 0.90` | Recorded. |
| Baseline serving flags | The 2026-09-14 18:02 launch (a second attempt; the 17:52 launch failed at engine start, see the next row) served `google/gemma-3-4b-it` for about 2.4 hours with `--dtype bfloat16 --max-model-len 32768 --max-num-seqs 1` and the default `--gpu-memory-utilization` (0.9), the same effective settings as the interventions. An earlier 2026-08-29 launch used 0.78, so the flag has varied between sessions. | **Not recorded for the baselines.** The 09-14 logs are consistent with, but do not prove, the settings the baselines ran under. |
| FlashInfer version-check bypass | `flashinfer-cubin 0.6.13` is installed next to `flashinfer-python 0.5.2`. Two launches on the host (2026-07-25 and 2026-09-14 17:52) **failed at engine start** with `flashinfer-cubin version (0.6.13) does not match flashinfer version (0.5.2) ... Set FLASHINFER_DISABLE_VERSION_CHECK=1 to bypass this check`. The 2026-09-14 18:02 launch, on the same packages, started. | **Very likely set** (`FLASHINFER_DISABLE_VERSION_CHECK=1`) for the launches that served the paper runs, since the packages are mismatched and the check otherwise aborts startup; **not recorded** in any run artifact or log line, and not verified for the earlier 08-29 launch. This is the bypass `MEASUREMENT_SPEC.md` §12 requires to be removed and its resolution recorded. |
| CUDA, driver, Python per run | Driver 591.86 from the 2026-09-14 hardware report only. | **Not recorded** per run. |

Consequence for the paper: the limitation "serving configuration not recorded for the
baselines, and no run records software versions" stands, but it can be narrowed to
"the vLLM version (0.11.1) is inferred from the host environment and server logs, not
recorded with the runs". The full server logs are preserved privately (they contain host paths
and process ids); `docs/serving_provenance_extract.txt` is the sanitized evidence and
records each log's SHA-256. Include it in the raw-data archive (Section 4).

---

## 2. External dependencies

| Dependency | What is known | What is missing |
|---|---|---|
| Freebase / Virtuoso | Prebuilt `virtuoso_db.zip` (56,324,228,100 bytes) from the link in `docs/SETUP.md`; loaded from `freebase-rdf-latest-literal_fixed` into graph `http://freebase.com` (2017-12-24/25, per `DB.DBA.load_list`); 3,124,791,155 triples; served by `openlink/virtuoso-opensource-7` (observed server `07.20.3243`, image tag 7.2.17) | No checksum for the zip; image pulled as `:latest`; no build log. Not verifiable as byte-identical to `freebase-rdf-2015-08-09-00-01.gz`. |
| vLLM | Server flags (above). Version **0.11.1, inferred** (see "Serving-provenance audit" in Section 1) | The version is not recorded in any run artifact; the inference rests on the host's environment and on server logs from outside the run windows |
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
$PY measurement/c2_paper_analysis.py energy-tests      # energy_reduction_tests.csv (one-sided paired tests)
$PY measurement/c2_paper_analysis.py compact-mediation # compact_mediation*.csv
$PY measurement/c2_paper_analysis.py hypothesis-tests   # hypothesis_tests.csv (two-sided p-values, Sections 4.1, 4.3 and 4.4)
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
| Fully / partially / zero-F1 split; share of energy spent before closed-book fallback (`fallback_energy.csv`, `pct_before_fallback_attributed`: 85.9–97.5% over all fallback questions per run, up to 98.6% in the `depth_exhausted` subgroups) | `correctness_coverage_analysis.py three-way` / `core` | `correctness_energy_threeway*.csv`, `fallback_energy.csv`, `correctness_energy_by_fallback.csv`; `results/figures/correctness_coverage/fig_threeway_correctness_energy.pdf` |
| Gold answer MIDs present in the local graph (13,820 MIDs / 5,098 questions) | `scripts/build_gold_entity_presence.py` (needs Virtuoso) | `gold_entity_presence_summary.csv`. The distinct-MID count is printed by the script, not stored in a CSV: `n_gold_entities` in `gold_entity_presence.csv` is per question (sums to 23,415). The count can be checked without Virtuoso from the script's `webqsp_gold()` / `cwq_gold()` loaders (union of all parses' MIDs: 13,820, in 5,098 questions with at least one MID) |
| Root relation availability and selection | `correctness_coverage_analysis.py core` | `root_candidate_availability.csv` |
| PoG exact-repeat ranking calls | `correctness_coverage_analysis.py mechanisms`; `rank-repeats` | `pog_repeat_rank_calls.csv`; `rank_repeats.csv` |
| Score-Stop / Rank-Compact / Rank-Cache: per-call and trajectory energy, F1 deltas, root selection agreement | `variant-deltas` | `variant_deltas.csv`; `results/tables/c2_paper/table2_interventions.*` |
| One-sided paired energy-reduction tests (H0: ΔE ≥ 0), one-sided p-values for the six intervention comparisons (no multiple-testing adjustment) | `energy-tests` | `energy_reduction_tests.csv` |
| Two-sided unadjusted p-values (`hypothesis_tests.csv`, `section` column): §4.1 pairwise baseline comparisons on mean trajectory GPU energy and mean F1 per dataset (paired); §4.3 WebQSP deepest-depth vs shallower fully-correct rate per system (two-sample); §4.4 not-fully-correct vs fully-correct mean-energy comparisons behind Figure 4 (the six system × dataset pairs); null-centred studentized bootstrap, 100,000 resamples, seed 42 (`paper_bootstrap.paired_mean_test`, `two_sample_mean_test`). Estimates and CIs are the existing percentile intervals; the command stops if the baseline rows differ from `cross_system_comparisons.csv`. Needs `per_question.csv` and the frozen run directories | `hypothesis-tests` | `hypothesis_tests.csv` |
| Rank-Cache hit rate (3.5% / 8.5%) | `rank-repeats` | `rank_repeats.csv`, `cache_hit_rate_pct` |
| Rank-Cache avoided energy as a share of baseline trajectory energy (1.9% / 5.3%) | `rank-repeats` | `rank_repeats.csv`, `avoided_source_call_pct_of_baseline_trajectory` = `avoided_source_call_gpu_wh` (GPU energy of the original ranking calls that the cache hits replaced, summed from the Rank-Cache run's own events via each hit's `source_trace_id`) ÷ the frozen PoG baseline's total trajectory GPU energy (`trajectory_gpu_wh_total` of the PoG row of the same dataset). Values: 8.260 Wh ÷ 443.769 Wh = 1.861%; 113.512 Wh ÷ 2160.07 Wh = 5.255%. The other two columns in that file use different denominators (the Rank-Cache run total, or run total plus avoided energy) and give 1.88% / 5.38% and 1.75% / 5.22%. |
| Rank-Compact visited DFS states (+31% WebQSP, +32% CWQ) and +48% reasoning calls | `variant-deltas` | `variant_deltas.csv`, `iterations_per_q_pct` (DFS states = 0-based `max_iteration` + 1, ratio of per-question means): +31.10% (4.375 → 5.735) and +32.48% (6.290 → 8.333); `reason_calls_per_q_pct` for the reasoning calls. Per-question counts: `compact_mediation.csv` (`base_states`, `compact_states`). |
| Score-Stop WebQSP: five questions account for 171 additional ranking calls | `variant-deltas` | `variant_deltas.csv`, `rank_calls_added_top5_questions` (sum of the five largest per-question increases in relation_rank calls, paired by question) = 171; `rank_calls_added_net` is the net change over all questions (+152). |
| NVML counter-read caveat | — | `measurement/hardware_report.json` (undisturbed counter ÷ integrated power = 1.015); per-run counter ÷ integrated ratios in `run_summary.json`. The per-read loss estimate comes from a validation study in the separate `agent-energy-profiler` repository (`docs/NVML_COUNTER_VALIDATION.md`), not included here. See Section 6.4. |

`fig4_intervention_response.pdf`, `figA1_compact_behavioural_chain.pdf` and
`fig_correctness_vs_energy.pdf` are also generated by the commands above and tracked,
but are not used in the current paper.

All bootstrap intervals and p-values in the outputs use one convention: 100,000
resamples, seed 42 (`measurement/paper_bootstrap.py`; tests in
`tests/test_paper_bootstrap.py`).

Bootstrap seeds and resample counts are fixed in the scripts (`BOOTSTRAP_SEED`,
`BOOTSTRAP_REPS` in `c2_paper_analysis.py`; the marginal per-system intervals in
`thesis_figures.bootstrap_ci`; the two-sample group bootstrap in
`correctness_coverage_analysis.py`), so re-running the commands above reproduces the
committed intervals exactly.

---

## 4. Raw-data archive

The 24 raw directories in Section 1 (12 run directories plus 12 answer directories:
31,080 files, 5,020,799,727 bytes uncompressed) exceed GitHub's per-file limit for
repositories (largest file 258 MB), so they are packaged as compressed assets for the
GitHub Release `c2-paper-v1.0` (https://github.com/VeiledTee/Chain-of-Relations-Emissions/releases/tag/c2-paper-v1.0).
**Status: built and verified, but withheld and not yet published.** The archives
contain WebQSP and CWQ question and gold text and Freebase content, so they are held
privately until the dataset owners' permission is obtained (`NOTICE.md`). Sections 4.1
and 4.2 describe the release as it will be once published.
`docs/archive_manifest.tsv` lists every archived file with its size in bytes and
SHA-256, and `docs/release_assets.sha256` lists the SHA-256 of each release asset.

### 4.1 Release assets

One `.tar.gz` per run (the run directory under `measurement/runs/` plus its answer
directory under `results/`), 12 assets, 452 MB in total, each far below GitHub's
2 GiB asset limit. Paths inside each archive are relative to the repository root.

| Asset | Run | Directories | Files | Size (MiB) |
|---|---|---|---|---|
| `c2-raw-pog-webqsp.tar.gz` | PoG webqsp | `pog_webqsp_gemma4b_0905_0856` + `results/pog/webqsp/gemma-3-4b-it` | 1,649 | 10 |
| `c2-raw-tog-webqsp.tar.gz` | ToG webqsp | `tog_webqsp_gemma4b_0905_0856` + `results/tog/webqsp/gemma-3-4b-it` | 1,649 | 21 |
| `c2-raw-cor-webqsp.tar.gz` | CoR webqsp | `cor_webqsp_gemma4b_0905_0856` + `results/cor/webqsp/gemma-3-4b-it` | 1,649 | 18 |
| `c2-raw-pog-cwq.tar.gz` | PoG cwq | `gemma4b_full_pog_cwq_0919_1646` + `results/pog/cwq/gemma-3-4b-it` | 3,530 | 50 |
| `c2-raw-tog-cwq.tar.gz` | ToG cwq | `gemma4b_full_tog_cwq_0918_2049` + `results/tog/cwq/gemma-3-4b-it` | 3,530 | 71 |
| `c2-raw-cor-cwq.tar.gz` | CoR cwq | `gemma4b_full_cor_cwq_0917_0031` + `results/cor/cwq/gemma-3-4b-it` | 3,530 | 56 |
| `c2-raw-pog-rank-cache-webqsp.tar.gz` | PoG-Rank-Cache webqsp | `full_pog-rank-cache_webqsp` + `results/pog-rank-cache/webqsp` | 1,650 | 12 |
| `c2-raw-pog-rank-cache-cwq.tar.gz` | PoG-Rank-Cache cwq | `full_pog-rank-cache_cwq` + `results/pog-rank-cache/cwq` | 3,531 | 51 |
| `c2-raw-cor-rank-compact-webqsp.tar.gz` | CoR-Rank-Compact webqsp | `full_cor-rank-compact_webqsp` + `results/cor-rank-compact/webqsp` | 1,650 | 24 |
| `c2-raw-cor-rank-compact-cwq.tar.gz` | CoR-Rank-Compact cwq | `full_cor-rank-compact_cwq` + `results/cor-rank-compact/cwq` | 3,531 | 78 |
| `c2-raw-pog-rank-score-stop-webqsp.tar.gz` | PoG-Rank-Score-Stop webqsp | `full_pog-rank-score-stop_webqsp` + `results/pog-rank-score-stop/webqsp` | 1,650 | 11 |
| `c2-raw-pog-rank-score-stop-cwq.tar.gz` | PoG-Rank-Score-Stop cwq | `full_pog-rank-score-stop_cwq` + `results/pog-rank-score-stop/cwq` | 3,531 | 49 |

The release also carries `SHA256SUMS` (identical to `docs/release_assets.sha256`).

### 4.2 Download, extract, verify

Run from the root of a clone at the release commit:

```bash
git clone https://github.com/VeiledTee/Chain-of-Relations-Emissions.git && cd Chain-of-Relations-Emissions
git checkout c2-paper-v1.0

# 1. Download (gh CLI; or fetch each asset from the release page with curl -LO)
mkdir -p ../c2-release && gh release download c2-paper-v1.0 --dir ../c2-release \
    --pattern 'c2-raw-*.tar.gz' --pattern SHA256SUMS

# 2. Verify the downloads, and that the checksum list matches the one in the repository
(cd ../c2-release && sha256sum -c SHA256SUMS) && diff ../c2-release/SHA256SUMS docs/release_assets.sha256

# 3. Extract at the repository root (recreates measurement/runs/... and results/<method>/...)
for f in ../c2-release/c2-raw-*.tar.gz; do tar -xzf "$f"; done

# 4. Verify every extracted file against the manifest (expect no output and exit status 0)
tail -n +2 docs/archive_manifest.tsv | awk -F'\t' '{print $3"  "$1}' | sha256sum -c --quiet
```

The extracted paths are git-ignored, so `git status` stays clean. Then follow
Section 3 (set up the environment as in Section 5.1, step 1; no GPU or knowledge graph
is needed).

### 4.3 Contents, terms and privacy review

Reviewed on 2026-12-20 before release. Nothing was modified: the archived files are
the frozen runs, byte-for-byte as hashed in the manifest.

- **Credentials:** a scan of all 31,080 files found no Hugging Face, OpenAI, AWS,
  GitHub or Google keys, no bearer tokens and no password or secret assignments.
- **Host details:** every event records the host name and GPU
  (`hardware_id = The-First|NVIDIA GeForce RTX 4090`, also in the tracked
  `measurement/hardware_report.json`), and 24 files (12 `run.log`, 6 `param.json`, 6
  `run_provenance.json`) contain absolute paths under the Linux account's home
  directory (`/home/penguins/...`). No other personal data was found.
- **Email-like strings:** 14 files contain public email addresses from the Freebase
  knowledge graph (for example in SPARQL queries and returned entities), not data about
  the authors.
- **Dataset content:** the answer directories contain WebQSP and CWQ question text and
  gold answers (`predict.jsonl`, per-question JSON); the repository's `datasets/`
  directory holds the WebQSP and CWQ question files. No licence statement was found in
  the original WebQuestionsSP distribution or on the ComplexWebQuestions pages (only
  third-party mirrors state Apache-2.0), so redistribution is unconfirmed and the
  archives are withheld (`NOTICE.md`).
- **Knowledge graph:** entity names and identifiers come from Freebase (CC BY 2.5).
- **Model outputs:** the LLM replies are outputs of `google/gemma-3-4b-it`. Under the
  Gemma Terms of Use, Google claims no rights in Outputs and Outputs are not Model
  Derivatives, but using them to train another model can make that model one.
  See https://ai.google.dev/gemma/terms.
- **Repository licence:** `LICENSE` is MIT for this study's original contributions
  only. The upstream Chain-of-Relations, ToG and PoG repositories carry no licence
  file; see `NOTICE.md` for the full status and the outstanding permissions.

Server logs: the full vLLM logs are not published (they contain host paths and process
ids). Their sanitized extract is `docs/serving_provenance_extract.txt` (Section 1).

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
   `docs/SETUP.md` ("vLLM server"). `docs/SETUP.md` pins `vllm==0.11.1`, which is also the version installed on
   the measurement host and printed by its server logs; no run artifact records the
   version (Section 1, "Serving-provenance audit"). The intervention runs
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

   **Run vLLM on the same host as the harness, as a host process** (not in a container
   or on another machine). Energy is read from the local GPU through NVML, so the
   server must run on the measured GPU. The full-mode preflight
   (`measurement/run_preflight.py`) also finds the server by reading process command
   lines from `/proc`, verifies `--revision` against `MODEL_REVISION`, and records the
   serving configuration from that command line. If no `vllm serve` process is
   visible, the run is not aborted, but the revision is recorded only as
   `declared_not_verifiable` and the serving configuration as `null`. The six
   intervention runs recorded a verified revision and their command line this way.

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
   export OPENAI_TIMEOUT=300                        # LLM request timeout, seconds
   ```

   **Verified vs. reconstructed settings.** `OPENAI_TIMEOUT=300` is a verified
   historical setting: every one of the 12 runs logged `timeout: 300.0s` when it
   initialised the LLM client (`run.log`). Without it the code default is 30 s
   (`chain_of_relations/llm_api.py`), which changes when requests are retried. The
   endpoint, model name and revision are also recorded in the runs. Other settings
   in this section that are marked as not recorded (vLLM version, package versions,
   the FlashInfer bypass, the baselines' serving flags, `SPARQL_TIMEOUT`, left at its
   code default here) are recommended reconstruction settings, not verified history.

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

---

## 6. Interpretation limits of the committed outputs

Each item below was checked against the code and the committed outputs. None of them
changes a committed number. They limit what the numbers can be used to show.

### 6.1 Root-selection agreement reference (`variant_deltas.csv`)

- `root_same_ordered_pct` compares **only the first `relation_rank` call of each
  question** (the root state), not selections later in the trajectory. It counts only
  questions where baseline and variant rendered a byte-identical user prompt at that
  call (`root_identical_prompt`), and compares relation ids without direction
  (`first_rank_state` in `measurement/c2_paper_analysis.py`).
- `root_same_ordered_reference_pct` is the same statistic for **PoG-Rank-Cache vs PoG**,
  copied into every row of the same dataset (`root_reference_source`). It is a **PoG**
  reference. It is not a CoR measurement: no CoR rerun with the unchanged ranking prompt
  exists. CoR's ranking prompt and model differ from PoG's, so the PoG figure only
  stands in for CoR's run-to-run agreement.
- The Rank-Cache cache is scoped to one question and starts empty
  (`chain_of_relations/methods/pog_rank_cache/agent.py`), so it cannot hit at the root
  call. At the root it behaves as a second run of baseline PoG.
- Denominators differ. Between the two PoG runs only 1,450 / 1,639 (WebQSP) and
  2,814 / 3,520 (CWQ) root user prompts were byte-identical. Rank-Compact changes only
  the `relation_pruning` system prompt (`methods/cor_rank_compact/prompt.yml`), so its
  root user prompts match the CoR baseline in all 1,639 / 3,520 questions.

### 6.2 Cross-session drift (intervention vs frozen baseline)

The baselines and the interventions ran in separate sessions (dates in Section 1). The
paired bootstrap intervals in `variant_deltas.csv` cover question sampling only. They do
not cover drift between sessions or run-to-run decoding variance.
`untouched_reason_wh_per_call_pct` shows drift: it is the change in mean GPU energy per
`llm:reason` call, an operation whose prompt template the variant does not modify.

| Variant | WebQSP | CWQ |
|---|---|---|
| PoG-Rank-Score-Stop | +2.2% | +5.1% |
| PoG-Rank-Cache | +0.3% | −0.8% |
| CoR-Rank-Compact | −1.3% | −1.4% |

Score-Stop changes only the `relation_rank` request (one stop string,
`methods/pog_rank_score_stop/agent.py`). Its reasoning calls still cost 2–5% more per
call in its run. That drift has the same size as its whole-trajectory change
(`wh_per_q_pct` −1.8% / −4.8%) and works against the expected saving
(`local_counterfactual_saving_pct` 7.5% / 7.2%). The Score-Stop trajectory delta is
therefore **inconclusive**. It is not evidence that the per-call saving was absent at
trajectory level. Rank-Compact's drift (about −1.4%) is small next to its +15%
trajectory change.

### 6.3 ToG is the CoR-distributed implementation, not the original release

All ToG numbers come from `chain_of_relations/methods/tog` with the shared
`chain_of_relations/tools/entity_prune.py`. Its defaults (`sample_entity_threshold=500`,
`max_token=512`) are unchanged from the upstream Chain-of-Relations initial commit
(`0696eb0`) and were used in both ToG runs (`param.json`). The original ToG release
(GasolSun36/ToG, commit `934064c`, `ToG/main_freebase.py`) behaves differently:

| | Original ToG | CoR-distributed ToG (these runs) |
|---|---|---|
| Entity candidates sent to the entity-scoring call | random sample of `num_retain_entity=5` when ≥ 20 candidates | all candidates up to 499; random sample of 500 when ≥ 500 |
| Max generated tokens | `max_length=256` | `max_token=512` |
| Temperatures (exploration / reasoning) | 0.4 / 0 | 0.01 / 0.01 |
| Score-count mismatch | uniform scores (`clean_scores`) | uniform scores (same behaviour) |

`results/tables/correctness_coverage/tog_entity_prune_discards.csv` shows the effect.
Entity-pruning calls with ≥ 20 candidates are 42.6% (WebQSP) / 42.6% (CWQ) of ToG's
pruning calls. Their replies are mostly discarded (94.8% / 93.4% in the 20–499 bin,
100% at 500+). They account for 30.0% / 28.1% of ToG's trajectory GPU energy. With 2–19
candidates the discard rate is 5.9% / 6.9%. The original ToG would have scored 5
sampled entities in the ≥ 20 cases. ToG's operation profile and total energy here
therefore describe this implementation and configuration, not the original ToG release.

### 6.4 NVML counter vs integrated power

Across the 12 runs, counter energy ÷ integrated sampled power
(`run_summary.json`, `nvml.counter_over_integrated`) is 0.853–0.876. The undisturbed
10-second check in `measurement/hardware_report.json` gives 1.015. The committed
outputs do not show that frequent counter reads cause this gap. Per run, the ratio does
not track the in-band read rate (`nvml.inband_reads_per_s`, 6.5–16.5 reads/s). For
example, ToG CWQ reads 6.5 /s with ratio 0.876, CoR-Rank-Compact WebQSP 16.5 /s with
0.866, and CoR-Rank-Compact CWQ 8.2 /s with 0.853. The read-rate explanation rests on
the external validation study cited in Section 3, which is not in this repository.
Relative comparisons are less affected than absolute Wh. `variant_deltas.csv` reports
each trajectory delta from both sources (`wh_per_q_pct`, counter;
`wh_per_q_integrated_pct`, integrated power). The two agree in sign but can differ in
size, for example CoR-Rank-Compact CWQ +15.2% vs +19.4%.


---

## 7. Operating the measurement harness

Operational procedures (formerly `docs/RUNBOOK.md`). The measurement protocol itself
(boundary, schema v1, taxonomy, missing-domain policy, trajectory accounting, host
capability gate) is `MEASUREMENT_SPEC.md`; this section is how to operate the harness.
Host installation is `docs/SETUP.md`.

### 7.1 Capability check before any citable run

```bash
python measurement/validate_hardware.py --json ~/hardware_report.json
```

Write the report outside the repository: `measurement/hardware_report.json` is the
committed report of the paper's host, and an untracked file makes `full`-mode runs abort
as a dirty tree. All three additive domains (`gpu`, `cpu_package`, `dram`) must be
`SUPPORTED` for full-system measurement. Otherwise the host's runs are validation runs
unless they meet the GPU-only conditions in `MEASUREMENT_SPEC.md` §12, and
`measured_energy_j` is `null`. To characterise the instrument on the host:

```bash
python measurement/validate_measurement.py --mode idle --seconds 60
python measurement/validate_measurement.py --mode cpu  --reps 15
python measurement/validate_measurement.py --mode gpu  --seconds 20
python measurement/validate_measurement.py --mode repeated --reps 15
```

### 7.2 Measured runs and checking their answer files

A run is a citable energy experiment only if it goes through `measure_run.py` and
produces `events.jsonl`, `power.csv`, `events_attributed.jsonl`, `energy_summary.csv`,
`trajectory_summary.csv` and complete provenance (`run_id`, `dataset`, `paradigm`,
`model_name`, `model_revision`, `git_commit`, `hardware_id`). Set `MODEL_REVISION`
next to `MODEL_NAME`. Section 5.2 has the launch commands. Ordinary
`python -m chain_of_relations.run ...` runs are fine for debugging and for answer
quality only.

```bash
python audit_steps.py results            # step histories in the detail JSONs
python measurement/audit_runs.py measurement/runs   # internal consistency of runs
python -m chain_of_relations.eval.eval --dataset webqsp --output_dir results/<method>/webqsp/<model>
```

Completeness is counted by unique question ids in `predict.jsonl` (WebQSP 1,639, CWQ
3,520), never by line count or by grepping logs. The official WebQSP release has 11
questions with empty gold lists (`"Answers": []` in `WebQSP.test.json`); the common
1,628-question convention is the official set minus those 11 ids. ToG and PoG, and the
paper's headline WebQSP numbers, keep all 1,639 and score those 11 as errors. See
`chain_of_relations/eval/webqsp_canonical.py`.

### 7.3 Operational rules

1. After any stop, check that no `chain_of_relations.run` process is left
   (`ps aux | grep "[c]hain_of_relations.run"`). Two concurrent writers once produced
   1,909 duplicate lines.
2. One writer and one configuration per results directory.
3. Account by unique ids in structured artifacts, not by line counts or console logs.
4. Session exports (`OPENAI_TIMEOUT`, `FLASHINFER_*`) die with the shell; put them in
   `~/.bashrc` and verify through the logged initialisation line.
5. Todo-id files need a trailing newline, or read them with
   `while read Q || [ -n "$Q" ]`.
6. Record the environment fingerprint with every run (vLLM version, model revision,
   engine flags, Virtuoso triple count, git commit, `param.json`). The paper's runs
   recorded only part of it (Section 1).
7. Watch for `maximum context length`, `Retrying request`, `Connection error` and
   `"status": "timeout"` in the logs.

### 7.4 Run directory tags

`measurement/runs/<tag>/` holds every measured run produced on the host; the tag is the
only thing separating them.

| Tag pattern | Tier | Used for study findings? |
|---|---|---|
| `{pog,tog,cor}_webqsp_gemma4b_0905_0856`, `gemma4b_full_{pog_cwq_0919_1646,tog_cwq_0918_2049,cor_cwq_0917_0031}` | **Paper baselines**: full-dataset, GPU-only, `measurement_complete == false` | Yes, as GPU energy only; serving configuration not recorded (Section 1) |
| `full_{pog-rank-cache,cor-rank-compact,pog-rank-score-stop}_{webqsp,cwq}` | **Paper interventions**, same host and boundary | Yes, as GPU energy only |
| `cor_{webqsp,cwq}_qwen7b`, `cot_*`, `io_*` | Qwen2.5-7B rehearsal, pre-schema-v1, no RAPL | No |
| `gemma4b_val_*`, `gemma4b_v{2,3,4}_*` | Profiler/integration validation, `run_size 3` | No |
| other `*_gemma4b_*`, `cwqdry_*`, `full_pog-depth-fallback_*`, `smoke*`, `aborted_*` | Partial, dry-run, aborted or exploratory | No |

Only the 12 paper runs are archived (Section 4). Runs whose `hardware_id` names the
development host have no CPU-package or DRAM energy by construction and can at most be
reported as GPU-only.

### 7.5 Figures from any run

`measurement/visualize.py` (implementation in `agent_energy_profiler/visualize.py`)
draws standard figures from any run directory with an `events_attributed.jsonl`.
`--list` shows what applies; `--help` lists the options.

```bash
python measurement/visualize.py --list --run measurement/runs/<run>
python measurement/visualize.py --plot operation-energy --run measurement/runs/<run> --out <dir>
python measurement/visualize.py --plot question-energy --run CoR=<run> --run ToG=<run> --run PoG=<run> --out <dir>
```

Each figure is written as PNG, PDF and a CSV of the plotted values. `--out` must lie
outside every run directory. `--domain` selects the energy domain (default
`gpu_energy_j`); an unmeasured domain is refused, never drawn as zero. Outcome colouring
takes an annotation CSV from `measurement/export_outcomes.py`. The per-system comparable
package is `measurement/make_comparable_figures.py` (README, "Creating CSVs and
figures"). These are exploratory tools; the paper's figures come from Section 3.

### 7.6 Profiler validation protocol

Run before the first citable measurement on a new host and after any change to the
profiler or a paradigm's instrumentation. It validates the instrument, and produces no
study findings. Use a fixed 25-question WebQSP subset and a fixed 25-question CWQ
subset, the same questions for CoR, ToG and PoG, and a standard warm-up. Then check:

1. every event is schema v1 with the required fields;
2. every event has a canonical taxonomy label (no `llm:generate`, none inferred from
   prompt text);
3. provenance fields are present on every event;
4. the capability probe's domain classification matches the attributed events;
5. no overlapping measured spans within a trajectory;
6. per-question operation energy reconciles against the counter window;
7. `unattributed_energy_j` and `attribution_coverage` are reported, never forced to 1.0;
8. rollups reproduce the per-event totals;
9. `measurement_complete` and `available_energy_domains` agree with the host.

Finally rerun a small fixed subset to characterise run-to-run variability.

### 7.7 Research-integrity checklist

- Record vLLM, model revision, driver, CUDA, engine flags and the Virtuoso triple
  count with every run (`MEASUREMENT_SPEC.md` §12). Nothing records all of them
  automatically; the paper's gaps are listed in Section 1.
- A run missing `model_revision` or serving configuration is a validation run, not a
  citable measurement.
- Missing is not zero: an unavailable hardware domain is `null`.
- Never add RAPL `package` and `core`; `core` is diagnostic only.
- Pair cross-paradigm comparisons by `question_id`.
- Report operations below a domain's measured resolution as unresolved, not as a
  number.
