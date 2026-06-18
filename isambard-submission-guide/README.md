# Submitting large-scale jobs on Isambard AI (Phase 2)

A practical, **project-agnostic** guide to running many GPU jobs on Isambard AI
Phase 2 (AIP2) with Slurm + `uv`. Written from the BayesClaw `modular-jim-ce`
catalogue pipeline, but the patterns and templates here are meant to be copied
into any project on the cluster.

> **The one thing to change per project:** the paths. Everywhere this guide
> writes `$PROJECTDIR`, substitute your own project space (e.g.
> `/projects/u6hi` for `u6hi`). Several existing scripts in the wild hardcode
> *another* project's path (`/lus/lfs1aip2/projects/u6bn/dy297/...`) — copying
> those verbatim silently writes your cache and temp files into the wrong
> project. See [Gotchas](#gotchas).

---

## 1. The machine, in one screen

| Fact | Value | Why it matters |
|------|-------|----------------|
| Scheduler | Slurm 24.11 | `sbatch` / `srun` / `squeue` / `sacct` / `scancel` |
| Partition | `workq` (the only one, and the **default**) | You normally don't pass `--partition` at all |
| QoS | `workq_qos` | Applied automatically |
| Nodes | 1320 × `nid[010000-011319]` | — |
| Node hardware | 4 × **NVIDIA GH200** superchips | `aarch64` (ARM), feature `NVIDIA_GH200` |
| Cores / node | 288 (4 sockets × 72 Grace cores, 1 thread/core) | — |
| GPUs / node | 4 (`gpu:4`) | Up to 4 single-GPU jobs share one node |
| Memory / node | ~460 GB | — |
| **Default time** | **4 h** (`DefaultTime=04:00:00`) | If you omit `--time` you get 4 h |
| Max time | unlimited | But shorter requests schedule sooner |
| **Per-GPU defaults** | **`DefCpuPerGPU=72`, `DefMemPerGPU=115 GB`** | **`--gpus=1` ⇒ a whole superchip: 72 cores + 115 GB. You rarely need `--cpus-per-task`/`--mem`.** |
| Default account | `brics.u6hi` (for project `u6hi`) | `--account` is optional; the default applies |
| Job-array limit | `MaxArraySize=1001` | One array can hold **0–1000** tasks |
| Job-count limit | `MaxJobCount=20000` | Plenty of headroom for fan-out |
| Node-local scratch | **`TmpDisk=0`** | There is effectively no `/tmp` — **you must redirect `TMPDIR`** (see below) |

Architecture note: everything is **`aarch64`**. All wheels/binaries must be ARM
builds. The shared `uv` environment already handles this (CUDA ships inside the
JAX `aarch64` wheels — no system CUDA toolkit needed, just the driver on the GPU
node).

---

## 2. The mental model: one job per unit of work

The catalogue workflow is **embarrassingly parallel**:

```
generate N config files  →  submit N independent GPU jobs  →  collect & analyse results
   (one .json per event)      (one job per .json)               (one results dir per event)
```

Each job:
- requests **1 GPU** (= 1 full GH200 superchip),
- activates the project environment with `uv run`,
- runs one Python entry point on one config,
- writes into its own `results/<event>/` directory (logs + outputs).

Jobs don't talk to each other. Scaling up = submitting more of them. The only
questions are *how you launch the batch* (§4) and *what every job must set up*
(§3).

---

## 3. What every GPU job MUST set (and why)

These four are non-negotiable on this cluster. Get them wrong and jobs either
fail immediately or — worse at scale — silently thrash the filesystem.

### 3.1 Resources
```
--gpus=1 --ntasks=1 --time=HH:MM:SS
```
`--gpus=1` pulls in 72 cores + 115 GB automatically (§1). `--ntasks=1` because
the Python process is launched once via `srun`. Set `--time` to a realistic
upper bound for *that job type* — shorter requests are scheduled sooner (§5).

### 3.2 Carry your environment in
```
--export=ALL
```
The submitting shell has the project env active (`uv` on `PATH`, the right
`UV_*` vars — see the shared `env.sh` your project provides). `--export=ALL`
passes that environment to the job so `uv run` resolves the same venv. You can
also export specific vars: `--export=ALL,UV_CACHE_DIR=...,TMPDIR=...`.

### 3.3 A shared `uv` cache — `UV_CACHE_DIR`
```
export UV_CACHE_DIR=$PROJECTDIR/uv/cache      # BayesClaw/u6hi: /projects/u6hi/uv/cache
```
`uv run` re-validates the environment at the start of **every** job. If the
cache is missing/per-user/empty, each of your 1000 jobs may re-resolve and
re-download multi-GB CUDA wheels — hammering the network and your home quota,
and possibly failing mid-extract. Point all jobs at **one shared, pre-populated
cache** on the project filesystem. (BayesClaw already has this: `source
/projects/u6hi/uv/env.sh`.)

### 3.4 A real `TMPDIR` on Lustre
```
export TMPDIR=$PROJECTDIR/.tmp/$USER
mkdir -p "$TMPDIR"
```
The compute nodes report **`TmpDisk=0`** — there is no usable node-local
`/tmp`. JAX/XLA writes a persistent compilation cache and assorted temp files;
left at the default this fails or spills into a tiny tmpfs. Redirect `TMPDIR`
to roomy project space (Lustre, `/lus/lfs1aip2/...` = `/projects/<proj>`).

### 3.5 The job body
```
srun uv run python <entrypoint>.py <config> --outdir <out>
```
`srun` places the task on the allocated GPU node; `uv run` activates the pinned
venv; then your script runs. (`srun` inside an `sbatch` allocation is the Slurm
idiom for launching the actual work step.)

---

## 4. Three ways to launch a batch

### Pattern A — single job (`#SBATCH` directive script)
Good for one event, debugging, or as the unit a launcher submits. See
[`templates/single_job.sbatch`](templates/single_job.sbatch). Submit with:
```bash
sbatch templates/single_job.sbatch path/to/config.json
```

### Pattern B — bash fan-out loop (the current catalogue approach)
A shell script loops over config files and fires one `sbatch --wrap=...` per
file. This is what `catalogue.sh` / `injection_catalogue.sh` do today. It's
simple and flexible (per-file walltime, easy `--dry-run`), but it issues N
separate `sbatch` calls and gives you N unrelated job IDs to manage. See
[`templates/submit_loop.sh`](templates/submit_loop.sh).

```bash
bash templates/submit_loop.sh --config-dir catalogue/configs --time 01:00:00 --dry-run
bash templates/submit_loop.sh --config-dir catalogue/configs --time 01:00:00
```

### Pattern C — Slurm job array (recommended for 100s–1000s) ⭐
**One** `sbatch` call submits the whole batch as a single array; each array task
picks its config by `$SLURM_ARRAY_TASK_ID`. This is the idiomatic large-scale
tool on Slurm and the current bash-loop scripts don't yet use it.

Why prefer it at scale:
- **One job ID** (`12345`) manages the whole campaign: `scancel 12345` kills all,
  `squeue -j 12345` shows all, `12345_7` addresses task 7.
- **Built-in throttling**: `--array=0-999%50` runs at most 50 at once — polite to
  the scheduler and to a shared cache warming up.
- **Less scheduler load** than 1000 independent `sbatch` submissions.
- Easy **resubmission of failures** (re-run just the indices that failed).

Constraint here: `MaxArraySize=1001`, so an array spans **0–1000** (≤ 1001
tasks). For >1000 configs, submit in chunks (see the template's `--offset`).

See [`templates/submit_array.sbatch`](templates/submit_array.sbatch) and its
launcher [`templates/submit_array.sh`](templates/submit_array.sh):
```bash
# Build a manifest (one config path per line), then submit as an array
ls catalogue/configs/*.json > /tmp/manifest.txt    # or any roomy path
bash templates/submit_array.sh \
    --manifest /tmp/manifest.txt \
    --entrypoint catalogue/run_event.py \
    --outbase results/catalogue \
    --time 01:00:00 \
    --throttle 50 \
    --dry-run
```

> **Pattern B vs C — when to use which.** Use **B** when wall time differs
> per-config in ways that are awkward to express as one `--time` (e.g. BNS 2 h
> vs BBH 20 min — though you can also just split into two arrays). Use **C** for
> everything else, especially large uniform sweeps; it's less to babysit.

---

## 5. Walltime & scheduling strategy

- **Right-size `--time`.** The 4 h default is usually far too generous; shorter
  jobs backfill into gaps and start sooner. From the BNS catalogue: heterodyned
  fits finish in ~1.5 min, full-resolution ~10 min — so a 1 h request is already
  very safe. Pad ~2–3× over the observed median, not 50×.
- **Different work, different walltime.** The injection launcher gives BBH
  20 min and BNS 2 h. Encode this either by splitting into two arrays/loops or
  by per-file logic in a fan-out loop.
- **Throttle the array** (`%N`) the first time you run a campaign, so a cold
  cache / a bug doesn't detonate across 1000 jobs at once. Raise it once a few
  tasks succeed.
- One node holds 4 GPUs, so 4 of your single-GPU tasks can co-locate; you don't
  manage that — Slurm packs them.

---

## 6. Monitoring & control

```bash
squeue --me                          # your queued/running jobs
squeue -j 12345                      # all tasks of array job 12345
squeue --me --start                  # estimated start times for pending jobs
scancel 12345                        # cancel a job (or a whole array)
scancel 12345_7                      # cancel just array task 7
scancel --me                         # cancel everything you have queued

sacct -j 12345 --format=JobID,JobName%24,State,Elapsed,MaxRSS,ExitCode
seff 12345_7                         # efficiency summary (CPU/mem/GPU use) for one task
```

Per-job logs land where you pointed `--output` (convention:
`results/<event>/slurm_%j.out`, where `%j` is the job ID; arrays also have
`%A` = array job ID and `%a` = task index, e.g. `slurm_%A_%a.out`).

Find failed array tasks to resubmit:
```bash
sacct -j 12345 --format=JobID,State -n | awk '$2!="COMPLETED"{print $1}'
```

---

## 7. Gotchas (Isambard-specific, learned the hard way)

1. **Hardcoded foreign project paths.** Scripts copied between projects often
   still point `UV_CACHE_DIR`/`TMPDIR` at `/lus/lfs1aip2/projects/u6bn/dy297/...`
   (project `u6bn`, user dy297). **Always re-point these at your own
   `$PROJECTDIR`.** Prefer a `${PROJECT:-<default>}`-style variable or, better,
   `source` your project's shared `env.sh` so there's a single source of truth.
2. **No node-local `/tmp` (`TmpDisk=0`).** Always set `TMPDIR` to Lustre (§3.4),
   or XLA's compile cache has nowhere to go.
3. **Shared cache or bust.** A per-user / unpopulated `UV_CACHE_DIR` turns a
   1000-job sweep into 1000 multi-GB downloads. Populate the shared cache once
   (`uv sync` on a login node), then every job reuses it.
4. **`aarch64` everywhere.** Don't assume `x86_64` wheels. The shared env is
   already ARM + CUDA-in-wheel; don't `pip install` ad-hoc inside jobs.
5. **Login-node thread cap.** Login nodes have a low `ulimit -u` (~1900) and 144
   cores; JAX's CPU fallback can hit `pthread_create ... EAGAIN`. This is a
   *login-node* limitation — real work runs on GPU compute nodes via Slurm,
   where it doesn't bite. Don't "test" heavy JAX compute on the login node; use
   an interactive GPU session:
   ```bash
   srun --gpus=1 --time=00:30:00 --pty bash
   ```
6. **Don't run GPU validation/sampling on the login node.** No GPU there;
   `cuInit` fails and JAX silently falls back to a (capped) CPU path.

---

## 8. End-to-end example (BayesClaw `modular-jim-ce`)

```bash
# 0. one-time per login session: activate the shared uv env
source /projects/u6hi/uv/env.sh          # uv on PATH + shared UV_CACHE_DIR + umask 002

cd /projects/u6hi/bayesclaw/modular-jim-ce

# 1. generate configs (CPU-only is fine and fast for generation)
JAX_PLATFORMS=cpu uv run python catalogue/generate_injection_configs.py \
    --n-bns 100 --seed 2024 --min-snr 8

# 2a. submit as a job array (recommended)
ls catalogue/injection_configs/INJ_BNS_*.json > catalogue/_manifest_bns.txt
bash /projects/u6hi/bayesclaw/isambard-submission-guide/templates/submit_array.sh \
    --manifest catalogue/_manifest_bns.txt \
    --entrypoint catalogue/run_event.py \
    --outbase results/injection_bns \
    --time 02:00:00 --throttle 50

#     ...or 2b. the existing fan-out loop
bash catalogue/injection_catalogue.sh --dry-run     # inspect first
bash catalogue/injection_catalogue.sh

# 3. watch
squeue --me

# 4. analyse once complete
uv run python catalogue/analyze_injections.py results/injection_bns/ --exclude d_L t_c
```

---

## See also
- `setup-instructions/isambard.md` — login, shared conda/`uv`, GPU sessions,
  environment protection.
- `modular-jim-ce/catalogue/` — the real launchers this guide generalises
  (`catalogue.sh`, `injection_catalogue.sh`, `single.sh`) and the analysis step.
- `templates/` — copy-paste-ready, parameterised versions of all three patterns.
