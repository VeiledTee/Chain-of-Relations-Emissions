# Setup — From-Scratch Local Environment

Environment build for this repository: Virtuoso (Freebase), vLLM (inference)
and the CoR harness. Target: fresh Ubuntu 24.04 (system Python 3.12), NVIDIA GPU
(24GB+), 200GB+ disk, 64GB+ RAM.

**Python 3.12 or newer is required.** The pinned `numpy==2.5.1` and `scipy==1.18.0`
in `requirements.txt` do not install on older Pythons. Ubuntu 22.04 ships Python
3.10: on 22.04, install Python 3.12 separately (e.g. from the deadsnakes PPA) and
create every virtual environment below with `python3.12 -m venv` instead of
`python3 -m venv`. (`pyproject.toml`'s `>=3.9` covers only the dependency-free
`agent_energy_profiler` package, not `requirements.txt`.)

For the exact commands behind the paper's 12 runs (Gemma 3 4B, revision-pinned
server, measured launches), use [REPRODUCE.md](REPRODUCE.md) §5. This document
builds the host they run on.

This document builds a **working** host. It does not make a host **eligible for
citable measurements** — that gate is the hardware capability probe, covered
in [RUNBOOK.md](RUNBOOK.md) and specified in
[../MEASUREMENT_SPEC.md](../MEASUREMENT_SPEC.md) §12. A host that fails
the probe can still run everything below. Its runs are never full-system
measurements; they are validation runs unless they meet the GPU-only measurement
conditions in that section.

Related: [../README.md](../README.md) (overview) ·
[RUNBOOK.md](RUNBOOK.md) (running experiments) ·
[REPRODUCE.md](REPRODUCE.md) (reproducing the paper).

---

## System prep (once per machine)

```bash
sudo apt update && sudo apt install -y git curl tmux unzip python3-venv python3-pip
python3 --version                             # must be 3.12 or newer (see above)
nvidia-smi                                    # NVIDIA driver must already be installed
curl -fsSL https://get.docker.com | sudo sh   # Docker Engine (runs Virtuoso)
sudo usermod -aG docker $USER && newgrp docker
docker run --rm hello-world
```

Record for provenance: `nvidia-smi --query-gpu=name,driver_version --format=csv`,
`lsb_release -a`, `nproc`, `free -g`, `df -h`.

## Freebase (Virtuoso) — one-time ~1h + 53GB download

```bash
mkdir -p ~/freebase && cd ~/freebase
wget -O virtuoso_db.zip "https://www.dropbox.com/s/q38g0fwx1a3lz8q/virtuoso_db.zip?dl=1"
# Final size ~52.5GB

unzip virtuoso_db.zip                          # do NOT use sudo (ownership lesson)
sudo chown -R $USER:$USER ~/freebase           # zip carries UID 65532; reclaim everything
chmod -R u+rw virtuoso_db
rm -f virtuoso_db/virtuoso.lck
```

Write the config (paths are the container's `/database`, buffers sized for ~64GB host —
scale NumberOfBuffers at ~8KB/buffer if RAM differs):

```bash
cat > ~/freebase/virtuoso_db/virtuoso.ini << 'EOF'
[Database]
DatabaseFile = /database/virtuoso.db
ErrorLogFile = /database/virtuoso.log
LockFile = /database/virtuoso.lck
TransactionFile = /database/virtuoso.trx
xa_persistent_file = /database/virtuoso.pxa
ErrorLogLevel = 7
FileExtend = 200
MaxCheckpointRemap = 2000
Striping = 0
TempStorage = TempDatabase

[TempDatabase]
DatabaseFile = /database/virtuoso-temp.db
TransactionFile = /database/virtuoso-temp.trx
MaxCheckpointRemap = 2000
Striping = 0

[Parameters]
ServerPort = 1111
LiteMode = 0
DisableUnixSocket = 1
DisableTcpSocket = 0
ServerThreads = 100
CheckpointInterval = 60
O_DIRECT = 1
CaseMode = 2
MaxStaticCursorRows = 100000
CheckpointAuditTrail = 0
AllowOSCalls = 0
SchedulerInterval = 10
DirsAllowed = ., /database
ThreadThreshold = 10
ResourcesCleanupInterval = 0
FreeTextBatchSize = 100000
NumberOfBuffers = 4000000
MaxDirtyBuffers = 3000000

[HTTPServer]
ServerPort = 8890
ServerThreads = 20
MaxKeepAlives = 10
DavRoot = DAV

[SPARQL]
ResultSetMaxRows = 100000
MaxQueryExecutionTime = 6000
MaxQueryCostEstimationTime = 6000
EOF
```

Launch (no `--user` flag — container entrypoint needs its own user; files were chmod'd):

```bash
docker run --name freebase-virtuoso -d \
  --publish 8890:8890 --publish 1111:1111 \
  --volume ~/freebase/virtuoso_db:/database \
  --env DBA_PASSWORD=dba \
  openlink/virtuoso-opensource-7:latest
docker update --restart unless-stopped freebase-virtuoso
docker logs -f freebase-virtuoso                           # wait for server online message
```
```bash
curl -s "http://localhost:8890/sparql" \
  --data-urlencode "query=SELECT (COUNT(*) AS ?c) WHERE { ?s ?p ?o }" \
  --data-urlencode "format=application/json" | grep -o '"value": "[0-9]*"'
# Expect ~3.12e9. Do NOT treat the exact total as a pass/fail invariant:
# it counts Virtuoso's own system graphs as well as the data. This deployment
# reported 3124793702 in 2026-07 and 3124793701 in 2026-09 with the dataset
# unchanged — the difference is one triple in a system graph, not in Freebase.
#
# The data graph is the number worth asserting (stable across both dates):
curl -s "http://localhost:8890/sparql" \
  --data-urlencode "query=SELECT (COUNT(*) AS ?c) WHERE { GRAPH <http://freebase.com> { ?s ?p ?o } }" \
  --data-urlencode "format=application/json" | grep -o '"value": "[0-9]*"'
# Expect: "value": "3124791155"  — the loaded Freebase dump.
```

The image tag above is unpinned (`openlink/virtuoso-opensource-7:latest`), so
system-graph contents can differ between pulls. `scripts/run_experiments.sh`
therefore checks that the endpoint answers, and asserts a triple count only when
you set `EXPECTED_TRIPLES` (counted against `FREEBASE_GRAPH`, default
`http://freebase.com`).

## vLLM server (Terminal 1 / tmux session `vllm`)

```bash
tmux new -s vllm
python3 -m venv ~/.venv-vllm && source ~/.venv-vllm/bin/activate
pip install --upgrade pip && pip install "vllm==0.11.1"     # pinned: ML.ENERGY lineage
pip install "flashinfer-cubin==0.5.2" || export FLASHINFER_DISABLE_VERSION_CHECK=1

# REQUIRED on this host, in the shell that starts vLLM. vllm==0.11.1 pins
# flashinfer 0.5.2 while flashinfer-cubin resolves to 0.6.13, and FlashInfer
# refuses the mismatched pair:
#   RuntimeError: flashinfer-cubin version (0.6.13) does not match
#                 flashinfer version (0.5.2).
# The engine then aborts with "Engine core initialization failed" and vLLM
# never binds the port. Only the version assertion fails; the kernels work.
# Pinning flashinfer-cubin==0.5.2 (the line above) removes the need for it.
export FLASHINFER_DISABLE_VERSION_CHECK=1

# google/gemma-3-4b-it is gated: accept its licence on Hugging Face first and
# export HF_TOKEN in this shell (REPRODUCE.md §5.1 step 2).
export HF_TOKEN=<your token>

# The paper's server command (as recorded by the intervention runs; REPRODUCE.md §5.1 step 3):
vllm serve google/gemma-3-4b-it \
  --revision 093f9f388b31de276ce2de164bdc2081324b9767 \
  --served-model-name google/gemma-3-4b-it \
  --host 0.0.0.0 --port 8000 --dtype bfloat16 \
  --max-model-len 32768 --max-num-seqs 1 --gpu-memory-utilization 0.90
# --max-model-len 32768 is REQUIRED (8192 caused silent agentic degradation).
# Run vLLM as a process on this host (not in a container or on another machine):
# the measured-run preflight reads its command line from /proc to verify
# --revision and record the serving configuration (REPRODUCE.md §5.1 step 3).
# Wait for "Application startup complete." then detach: Ctrl-B D
```

```bash
curl -s http://localhost:8000/v1/models | grep -o '"id":"[^"]*"'   # exact model name
curl -s http://localhost:8000/v1/models | grep -o '"max_model_len":[0-9]*'  # 32768

# The model list is NOT proof the server works. A wedged engine kept serving
# /v1/models while every completion hung (5 tokens, 120s timeout, GPU at 100%).
# Require a completed generation:
curl -s --max-time 60 http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"google/gemma-3-4b-it","messages":[{"role":"user","content":"Say OK"}],"max_tokens":5}' \
  | grep -o '"content":"[^"]*"'
```

## Harness (Terminal 2 / tmux session `run`)

```bash
tmux new -s run
cd ~ && git clone -b c2-preliminary-interventions https://github.com/VeiledTee/Chain-of-Relations-Emissions.git
cd Chain-of-Relations-Emissions
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Environment — put these in ~/.bashrc as well:
export OPENAI_BASE_URL="http://localhost:8000/v1"
export OPENAI_API_KEY="dummy"                    # non-empty; value ignored
export MODEL_NAME="google/gemma-3-4b-it"         # must match served name EXACTLY
export MODEL_REVISION="093f9f388b31de276ce2de164bdc2081324b9767"  # required by measured runs
export FREEBASE_SPARQL_ENDPOINT="http://127.0.0.1:8890/sparql"
export OPENAI_TIMEOUT=300                        # 30s default causes double-billed retries
export FLASHINFER_DISABLE_VERSION_CHECK=1
```

```bash
grep -q 'done_ids' chain_of_relations/run.py && echo "resume patch: OK" || echo "resume patch: MISSING - STOP"
grep -q 'startswith("http' chain_of_relations/kg_backend/freebase_backend.py && echo "URI guard: OK" || echo "URI guard: MISSING - STOP"
```

```bash
curl -s http://localhost:8000/v1/models | grep -o '"id":"[^"]*"'
curl -s "http://localhost:8890/sparql" --data-urlencode "query=SELECT (COUNT(*) AS ?c) WHERE {?s ?p ?o}" --data-urlencode "format=application/json" | grep -o '"value": "[0-9]*"'
python3 -c "import chain_of_relations; print('harness OK')"
```

```bash
python -m chain_of_relations.run --method io_prompt --dataset webqsp --run_size 3 --save_detail true
python -m chain_of_relations.run --method cor --dataset webqsp \
  --relation_width 3 --entity_width 3 --depth 3 \
  --temperature_exploration 0.01 --temperature_reasoning 0.01 \
  --run_size 3 --save_detail true
# First lines MUST show "timeout: 300.0s". Detail JSONs must show non-(-1) tokens
# and interleaved sparql/llm steps with status "ok".
```

---

## Profiler install

The measurement instrument is the standalone `agent_energy_profiler` package.
It has no required runtime dependencies; GPU energy needs the optional extra.

```bash
pip install -e ".[gpu]"     # installs pynvml; without it GPU energy is
                            # reported unavailable, never estimated
```

Console entry points installed alongside it:

| Command | Equivalent module |
|---|---|
| `aep-validate` | `python -m agent_energy_profiler.validation` |
| `aep-sample` | `python -m agent_energy_profiler.sampling` |
| `aep-attribute` | `python -m agent_energy_profiler.attribution` |
| `aep-aggregate` | `python -m agent_energy_profiler.aggregate` |

The `measurement/*.py` paths documented elsewhere are thin compatibility
shims over these modules, not separate implementations.

Next: [RUNBOOK.md](RUNBOOK.md).
