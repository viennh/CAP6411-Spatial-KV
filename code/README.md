# Spatial-KV code

Benchmark harness and working codebase for the CAP6411 project (LlamaGen + ZipAR, then Spatial-KV).

```
code/
  LlamaGen-ZipAR/      working copy of the official ZipAR LlamaGen code (references/zipar/ stays pristine)
    autoregressive/models/generate_sjd.py   Speculative Jacobi Decoding (new)
    autoregressive/models/kv_cache.py       budgeted KV cache + eviction policies (new)
    autoregressive/models/gpt.py            two small hooks for kv_cache.py; official path unchanged
  bench/
    common.py          device sync, model loading, forward-pass counter, memory, env metadata
    latency.py         latency / throughput / memory per (method, batch size) -> results/*.jsonl
    sample_fid.py      class-balanced, sharded, resumable sampling for FID/IS -> PNGs + .npz
    summarize.py       jsonl -> markdown/CSV table with speedups and ZipAR paper reference
    kv_fidelity.py     KV-eviction quality proxy: KL(full || budget) on teacher-forced sequences, 24x24 maps
  tests/test_decoding.py  CPU correctness tests (tiny random LlamaGen, fp32)
  envs/                requirements + setup scripts (M4 / Newton)
  scripts/             weight download, Newton SLURM jobs
  pretrained_models/   LlamaGen checkpoints (git-ignored)
  results/             benchmark outputs (jsonl is tracked; sample images are not)
```

## Setup

M4 (MPS):
```bash
bash envs/setup_m4.sh            # conda env "spatialkv": Python 3.11, torch 2.9.1
bash scripts/download_weights.sh # c2i_XL_384, c2i_L_384, vq_ds16_c2i (~4.8 GB)
PY=/opt/anaconda3/envs/spatialkv/bin/python   # call by path; pyenv shims shadow conda's python
```

Newton (CUDA, SLURM):
```bash
bash envs/setup_newton.sh                     # same torch 2.9.1, cu126 wheels
EVAL=1 bash envs/setup_newton.sh              # + TensorFlow env for the ADM FID evaluator
bash scripts/download_weights.sh
FID_REF=1 bash scripts/download_weights.sh    # + VIRTUAL_imagenet256_labeled.npz
```
Before the first Newton run, fix the two `TODO(Newton)` items: the conda module name, and the
GPU-type constraint in `scripts/newton/latency.slurm`. Every headline number must come from one GPU model.

## Methods

A method is `<decoder>[@<kv>]`, the same string for `latency.py` and `sample_fid.py`:

| decoder | meaning |
|---|---|
| `vanilla` | raster next-token decoding (official LlamaGen loop) |
| `zipar<w>` | official ZipAR, window w (e.g. `zipar16`) |
| `sjd<L>` | Speculative Jacobi Decoding, L tokens per forward (default 16) |

| kv | meaning (B = tokens kept per layer, incl. the class token) |
|---|---|
| (none) | official full cache |
| `window<B>` | class token + B−1 most recent tokens |
| `streaming<B>[s<k>]` | StreamingLLM: class token + k sink tokens (default 4) + most recent |
| `h2o<B>[r<R>]` | H2O: class token + R most recent (default (B−1)/2) + heavy hitters by accumulated attention |

The budgeted cache is physically smaller (`[B, H, budget, D]`), so memory savings are real. Each
slot is tagged with its global position, and a query at position t sees the slots with
0 ≤ pos ≤ t. Any decoding order works, so `zipar16@window128` and `sjd16@h2o128` run too. H2O
needs attention probabilities, so it computes attention explicitly instead of with SDPA. It also
makes one eviction decision per layer, with scores summed over heads, instead of the paper's
per-head eviction. Spatial-KV becomes one more `Policy` subclass in `kv_cache.py`.

SJD follows the official implementation
([tyshiwo1/Accelerating-T2I-AR-with-SJD](https://github.com/tyshiwo1/Accelerating-T2I-AR-with-SJD)):
random drafts are initialized uniformly, each draft d is accepted with probability min(1, p/q),
and the first rejected token is resampled from norm(max(0, p−q)). In a batch, the accepted length
is the minimum over the batch.

Tests: `python tests/test_decoding.py` (about 20 s on CPU). It checks that:
- with a budget of at least the sequence length, the budgeted cache matches the official one
- window and StreamingLLM match the official model with the evicted positions masked out (max |Δlogit| < 1e-5)
- greedy SJD equals greedy vanilla
- SJD samples the same distribution as vanilla (TV distance at the noise floor)

## Latency benchmark

```bash
python bench/latency.py --gpt-model GPT-XL --methods vanilla,zipar16,zipar14,zipar12 \
    --batch-sizes 1 --n-warmup 1 --n-runs 5 --save-samples results/samples_m4
python bench/summarize.py results/latency_*.jsonl
sbatch scripts/newton/latency.slurm                                   # Newton, batch 1
METHODS=vanilla,zipar16 BS=1,8,16,32,64 sbatch scripts/newton/latency.slurm   # throughput sweep
```

Defaults match ZipAR Table 1: 384×384 generation (24×24 tokens), cfg 2.0, temperature 1.0,
no top-k/top-p, bf16, eager mode (no `torch.compile`), and math SDPA, which the official
generate loops force on CUDA. Each record stores:

- `ar_latency_s`: token generation only (GPT forwards plus sampling), with device sync before and after
- `decode_latency_s`: VQ decoder; `total_latency_s` = AR + decode; `images_per_s` uses the total
- `forward_passes`: counted with a forward hook on the GPT (prefill + every decode step), so the
  number is measured, not derived from the schedule
- `peak_mem_gb`: true allocator peak on CUDA. MPS has no peak counter, so it is the max of
  `current_allocated_memory()` sampled after every forward. Report M4 and Newton memory separately.
- `kv_cache_gb`: size of the allocated K/V buffers (2 × B for CFG × layers × heads × padded seq × head_dim)
- the full environment: GPU name, driver, torch, CUDA, host, SLURM job id

Labels are drawn with a fixed seed, so every method at a given batch size sees the same classes.
OOM at large batch is recorded as `status: oom` and the sweep continues.

## Results so far

M4 Max (MPS, torch 2.9.1, bf16, batch 1, 1 warmup + 5 runs; AR latency only). Full table:
`results/latency_summary_m4.md`. Paper numbers are A100.

| model | method | steps (paper) | AR latency s | speedup (paper) | ms/step |
|---|---|---|---|---|---|
| XL | vanilla | 576 (576) | 11.89 ± 0.18 | 1.00 (1.00) | 20.6 |
| XL | ZipAR-16 | 400 (423) | 10.21 ± 0.20 | 1.16 (1.38) | 25.5 |
| XL | ZipAR-14 | 356 (378) | 9.21 ± 0.25 | 1.29 (1.52) | 25.9 |
| XL | ZipAR-12 | 312 (331) | 8.35 ± 0.48 | 1.42 (1.72) | 26.8 |
| XL | ZipAR-8 | 224 (–) | 7.19 ± 0.44 | 1.65 (–) | 32.1 |
| L | vanilla | 576 (576) | 8.13 ± 0.15 | 1.00 (1.00) | 14.1 |
| L | ZipAR-16 | 400 (422) | 6.97 ± 0.09 | 1.17 (1.34) | 17.4 |
| L | ZipAR-12 | 312 (338) | 5.80 ± 0.02 | 1.40 (1.63) | 18.6 |

On the M4, the speedup is smaller than the step reduction because each ZipAR step costs more
(20.6 → 25.5 ms for XL). On the paper's A100, latency fell almost exactly in proportion to steps. ZipAR
handles each step's tokens in a Python loop: per-token sampling, `torch.cat` inserts, and indexing
with CPU tensors, so per-step overhead is a likely cause. This is not profiled yet. Newton numbers
will show whether the gap is specific to MPS.

## KV-eviction quality proxy

```bash
python bench/kv_fidelity.py --gpt-model GPT-XL --kv window64,window128,streaming128,h2o128 --n-images 32
```
The script samples reference sequences with the full cache, then teacher-forces them through
every budgeted cache in lockstep. It reports KL(p_full ‖ p_budget) per token, top-1 agreement and
ΔNLL, and saves 24×24 maps to `results/kv_fidelity_<model>.npz`. It ranks policies and budgets in
minutes; FID remains the final quality metric.

## FID sampling (week 2)

```bash
python bench/sample_fid.py --gpt-model GPT-XL --method zipar16 --num-samples 10000 --out-dir samples/xl_zipar16
METHOD=zipar16 sbatch scripts/newton/sample_fid.slurm   # 4-way SLURM array, resumable
python bench/sample_fid.py --out-dir samples/GPT-XL_zipar16_cfg2.0_n10000 --num-samples 10000 --pack-npz
NPZ=samples/GPT-XL_zipar16_cfg2.0_n10000.npz sbatch scripts/newton/fid_eval.slurm
```
On the M4 (Newton is not reachable from the dev laptop), use the resumable driver and the
`spatialkv-eval` TensorFlow env:
```bash
METHODS="vanilla zipar16" nohup bash scripts/m4/fid_samples.sh > logs/m4_fid.log 2>&1 &
cd fid_ref && /opt/anaconda3/envs/spatialkv-eval/bin/python ../LlamaGen-ZipAR/evaluations/c2i/evaluator.py \
    VIRTUAL_imagenet256_labeled.npz ../samples/GPT-XL_vanilla_cfg2.0_n10000.npz
```
Image k has class k % 1000 (10 per class at 10k). Each batch is seeded by its index, so the
output does not depend on how the work is sharded. Images are resized 384 → 256 with bicubic
interpolation and scored against the ADM ImageNet-256 reference, as in ZipAR. FID-10k is biased
upward compared with the papers' FID-50k, so compare our methods with each other only, never with
paper FID values.

## Notes on the official ZipAR code (relevant for Spatial-KV)

1. **Step counts differ from the paper.** The released `generate_zipar.py` uses 400 forward passes for
   ZipAR-16 at 24×24, against 422 (L) and 423 (XL) in the paper's Table 1. Simulating the paper's
   readiness rule (x(i,j) waits for x(i-1, j+s)) gives 415. The paper also reports different counts
   for L and XL at the same window, although this schedule does not depend on the model. We
   reproduce the released code and report measured step counts next to the paper's.
2. **Ungenerated positions are not masked.** The mask is a plain causal (tril) mask over global
   raster positions, and the KV cache starts at zeros. A token in row i+1 therefore attends to
   not-yet-generated positions of row i whose K and V are zero (logit 0 and value 0). These
   positions still take softmax mass. `need_clear_last_kvcache` is set but never read. Any cache
   eviction or masking we add changes this behavior, so ablations must compare against this exact
   baseline.
3. ZipAR keeps per-image row state on the model (`ongoing_row_list`, `row_token_num`).
   `bench.common.generate_tokens` resets it before and after every call. Do the same in any new
   sampler.
4. `generate()` reallocates the KV cache on every call. The harness frees it between configs so
   memory numbers don't carry over.
