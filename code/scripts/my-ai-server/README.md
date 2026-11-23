# bv-ai-server Launchers (Exxact workstation)

Non-SLURM Ubuntu GPU launchers for Spatial-KV, migrated from `scripts/newton/` on 2026-10-26 and modeled
on PediatricCardiac's `scripts/bv-ai-server/`. The benchmark scripts and their switches are the same as
on Newton; what differs:

- **No `module load`, no `sbatch`.** Run the scripts with `bash` (use `nohup … &` for long runs). Each one
  sends its output to `logs/<name>_<RUN_ID>.{out,err}` and prints those paths first.
- **No fixed paths.** `code/` is the one this folder is in (override with `SKV_CODE_ROOT`). On
  bv-ai-server the repository is `/data/research/FinalProject`, so that is `/data/research/FinalProject/code`.
- **GPU indices** are whatever `nvidia-smi` lists here. Every launcher checks for a usable GPU before
  loading a model (`require_gpu`), because `--device auto` would otherwise fall back to CPU without a word.
- **The SLURM array becomes one process per GPU.** `sample_fid.sh` runs shard *k* on the *k*-th GPU in
  `GPUS`, waits for all of them, then packs the `.npz`.
- **Results are not mixed across machines.** Latency goes to `results/latency_bv-ai-server.jsonl`
  (tag `bv-ai-server-bs…`), so this machine's numbers are never averaged with the M4's or Newton's.

| Newton | bv-ai-server |
|---|---|
| `envs/setup_newton.sh` | `install_conda.sh` once; then the first launcher run installs deps (`INSTALL_DEPS=1`, the default) |
| `sbatch scripts/newton/latency.slurm` | `bash scripts/my-ai-server/latency.sh` |
| `sbatch scripts/newton/sample_fid.slurm` (array 0–3) + manual `--pack-npz` | `GPUS="0 1 2 3" bash scripts/my-ai-server/sample_fid.sh` (packs at the end) |
| `NPZ=… sbatch scripts/newton/fid_eval.slurm` | `NPZ=…` or `SETS="…" bash scripts/my-ai-server/fid_eval.sh` |
| (M4 only before) `bench/kv_fidelity.py` | `DECODERS="…" KV=… bash scripts/my-ai-server/kv_fidelity.sh` |

## First-time setup

```bash
# 1. the code lives at /data/research/FinalProject; to update it from the laptop
#    (no samples, logs, weights, or caches):
rsync -a --exclude __pycache__ --exclude samples --exclude logs --exclude pretrained_models \
  --exclude fid_ref /path/to/FinalProject/code/ <bv-ai-server>:/data/research/FinalProject/code/
cd /data/research/FinalProject/code                     # every command runs from here

# 2. conda and the environment (no sudo): reuses an existing conda (e.g. ~/miniconda3),
#    installs Miniforge only if there is none, then creates the spatialkv env
bash scripts/my-ai-server/install_conda.sh
eval "$(conda shell.bash hook)" && conda activate spatialkv

# 3. GPUs: note the indices
nvidia-smi --query-gpu=index,name,memory.total --format=csv

# 4. weights (~4.8 GB) and the FID reference batch
pip install -U huggingface_hub
bash scripts/download_weights.sh
FID_REF=1 bash scripts/download_weights.sh
```

The first launcher run installs torch 2.9.1 / torchvision 0.24.1 from the cu128 index (Ampere through
Blackwell). That is the same version as on the M4 and Newton. Later runs: `INSTALL_DEPS=0`.
`fid_eval.sh` builds its own TensorFlow env (`spatialkv-eval`) on first use.

## Runs

```bash
# smoke test: one method, one model, 1 timed run
CUDA_VISIBLE_DEVICES=0 MODELS=GPT-XL METHODS=vanilla,zipar16 N_RUNS=1 bash scripts/my-ai-server/latency.sh

# headline latency (ZipAR Table 1 setting) and the throughput sweep
CUDA_VISIBLE_DEVICES=0 INSTALL_DEPS=0 nohup bash scripts/my-ai-server/latency.sh > /dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=0 INSTALL_DEPS=0 METHODS=vanilla,zipar16 BS=1,8,16,32,64 \
  nohup bash scripts/my-ai-server/latency.sh > /dev/null 2>&1 &

# KV-policy cost: {official, full, streaming128, h2o128, spatial128fa16, spatial256fa16} x {vanilla, zipar16},
# at batch 1, 64 and the largest batch whose generation fits MEM_CAP_GB (default 24). Long: the max-batch
# runs dominate, several hours for XL.
CUDA_VISIBLE_DEVICES=1 INSTALL_DEPS=0 nohup bash scripts/my-ai-server/latency_kv.sh > /dev/null 2>&1 &

# FID-10k, one command: sample then score each method in turn (skips sets already scored)
R=$(date +%Y%m%d_%H%M%S)                    # fixed up front, so the log name is known (don't export it)
RUN_ID=$R GPUS="0 1" METHODS="sjd16 vanilla@streaming128 vanilla@h2o128" INSTALL_DEPS=0 \
  nohup bash scripts/my-ai-server/fid_pipeline.sh > /dev/null 2>&1 &
tail -F logs/fid_pipeline_${R}.log            # -F waits for the file to appear

# KV-eviction fidelity: KL vs the no-eviction cache, replayed in each decoder's own order
# -> results/kv_fidelity_<MODEL>_<decoder>_bv.jsonl (+ .npz maps). Quality proxy, so a shared GPU is fine.
CUDA_VISIBLE_DEVICES=0 DECODERS="vanilla zipar16 zipar8" \
  KV=streaming128,h2o128,spatial128f,spatial64fa1,spatial128fa1,spatial128fa2,spatial256fa1 \
  INSTALL_DEPS=0 nohup bash scripts/my-ai-server/kv_fidelity.sh > /dev/null 2>&1 &

# the same, step by step: sample on 2 GPUs, then score
for M in sjd16 vanilla@streaming128 vanilla@h2o128; do
  GPUS="0 1" METHOD=$M INSTALL_DEPS=0 bash scripts/my-ai-server/sample_fid.sh
done
SETS="GPT-XL_sjd16_cfg2.0_n10000 GPT-XL_vanilla@streaming128_cfg2.0_n10000" \
  CUDA_VISIBLE_DEVICES=0 bash scripts/my-ai-server/fid_eval.sh
```

Latency is only valid on a GPU nothing else is using. Newton's `--exclusive` has no equivalent here,
so `latency.sh` refuses to start if another compute process is on its GPU, or if another latency
run holds that GPU (`ALLOW_BUSY=1` overrides; label such results contended). Run FID sampling on other
GPUs, or after it. Run a batch-1 job and a sweep one after the other, not side by side:

```bash
( CUDA_VISIBLE_DEVICES=1 INSTALL_DEPS=0 bash scripts/my-ai-server/latency.sh && \
  CUDA_VISIBLE_DEVICES=1 INSTALL_DEPS=0 METHODS=vanilla,zipar16 BS=1,8,16,32,64 \
    bash scripts/my-ai-server/latency.sh ) > /dev/null 2>&1 &
```

## RQ3: parallel decoding x KV budget (ImageNet)

```bash
# grid: zipar{16,12,8} x {masked, spatial256fa1000, spatial128fa1000, streaming128} + baselines
GPUS="0" PHASE=fid INSTALL_DEPS=0 nohup bash scripts/my-ai-server/rq3.sh > /dev/null 2>&1 &                       # FID-10k
CUDA_VISIBLE_DEVICES=1 PHASE=latency INSTALL_DEPS=0 nohup bash scripts/my-ai-server/rq3.sh > /dev/null 2>&1 &     # max batch under 24 GB
PHASE=report bash scripts/my-ai-server/rq3.sh                     # table + results/rq3_pareto_cap24.png
```
Controls: `WINDOWS`, `CACHES`, `BASELINES`, `MEM_CAP_GB`.

All remaining ImageNet work in one command (`week5_queue.sh`): GPU 1 runs `latency_kv.sh` then the RQ3 latency
phase; GPU 0 runs third seeds (`vanilla@spatial64fa1000+s2 vanilla@streaming64+s2`) then the RQ3 FID phase; the
report runs when both finish. Progress: `logs/week5_queue_<RUN_ID>.log`.
```bash
INSTALL_DEPS=0 nohup bash scripts/my-ai-server/week5_queue.sh > /dev/null 2>&1 &   # LAT_GPU, FID_GPU, SEED_METHODS
```

## Text-to-image: LlamaGen T2I-XL vs FLUX.1 [schnell] on COCO-2017 val (5k)

```bash
INSTALL_DEPS=1 bash scripts/my-ai-server/download_t2i.sh          # once: T2I-XL, flan-t5-xl, FLUX (~33 GB), COCO val2017
GPUS="0 1" INSTALL_DEPS=0 METHODS="vanilla zipar16@masked zipar8@masked sjd16 vanilla@spatial376fa1000 flux4" \
  nohup bash scripts/my-ai-server/coco_pipeline.sh > /dev/null 2>&1 &      # FID (clean-fid) + CLIP score
CUDA_VISIBLE_DEVICES=1 INSTALL_DEPS=0 nohup bash scripts/my-ai-server/latency_t2i.sh > /dev/null 2>&1 &
```
- Results: `results/coco_<method>_n5000.json`, `results/latency_t2i_bv-ai-server.jsonl` (+ summary CSV).
- KV budgets count the 120 caption tokens: `spatial376` = 120 + 256 image tokens (25% of 1024).
- FLUX runs at 512 px, 4 steps, no guidance; LlamaGen at 512 px, cfg 7.5, top-k 1000. Both are scored at 256 px.

## Common controls

- `SKV_CODE_ROOT`: the `code/` directory; defaults to the one this folder is in
  (`/data/research/FinalProject/code` on bv-ai-server).
- `CONDA_ENV` (default `spatialkv`), `EVAL_ENV` (default `spatialkv-eval`); `USE_CONDA=0` uses the
  current Python.
- `INSTALL_DEPS=0`: skip `pip install` (use after the first successful run).
- `TORCH_INDEX_URL`: defaults to `https://download.pytorch.org/whl/cu128`; Linux only.
- `ALLOW_CPU=1`: skip the GPU check (deliberate CPU smoke test only).
- `SKV_TORCH` / `SKV_TORCHVISION` (default `2.9.1+cu128` / `0.24.1+cu128`): every GPU launcher refuses any
  other build (exit 5) and prints the restore command; `ALLOW_TORCH_MISMATCH=1` overrides.
- `RUN_ID`: names the log files; defaults to a timestamp.
- latency: `MODELS`, `METHODS`, `BS` (numbers and/or `max`), `N_WARMUP`, `N_RUNS`, `TAG`, `OUT`,
  `MEM_CAP_GB` (cap this process's GPU memory; `max` fills up to it), `MAX_BATCH_LIMIT`.
  Memory columns: `ar_peak_gb` is generation only (weights + KV + activations); `peak_gb` also includes
  the VQ decode (chunked at 64 images), as did every record before Oct 28.
- latency_kv: `DECODERS`, `KV_POLICIES` (space-separated), plus everything latency.sh takes.
- sample_fid: `GPUS`, `MODEL`, `METHOD`, `N`, `CFG`, `BATCH`, `OUT`.
- fid_eval: `SETS` or `NPZ`, `REF`.
- kv_fidelity: `MODEL`, `DECODERS` (vanilla / zipar<w>), `KV` (comma list, e.g. `spatial128fa1`),
  `N_IMAGES`, `BATCH`, `CFG`, `SEED`, `OUT_DIR`. Results stay in `*_bv.jsonl`: bf16 kernels differ
  across devices, so compare policies within one machine.
