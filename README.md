# Spatial-KV: Fast Autoregressive Image Generation via Parallel Decoding × Locality-Aware KV-Cache Compression

PyTorch implementation of **Spatial-KV**, the CAP 6411 (Computer Vision Systems, UCF, Fall 2026) final
project, built on [LlamaGen](https://github.com/FoundationVision/LlamaGen) and the official
[ZipAR](https://arxiv.org/abs/2412.04062) code.

> Nguyen & Cortina. *Spatial-KV: Fast Autoregressive Image Generation via Parallel Decoding × Locality-Aware
> KV-Cache Compression.* CAP 6411 Final Project Report, University of Central Florida, 2026.
> **Paper:** [Spatial_KV_Paper.pdf](assets/Spatial_KV_Paper.pdf)

Autoregressive (AR) image models such as LlamaGen generate one token per forward pass, and every layer's
key-value (KV) cache grows with every token. Spatial-KV attacks both costs at inference time, with no
retraining:

![Spatial-KV framework overview](assets/overview.png)

*(a) The frozen LlamaGen transformer generates several rows per pass with masked ZipAR, and every layer reads from
a budgeted KV cache managed by Spatial-KV. (b) Each layer keeps `B` slots; apart from the protected prefix and
sinks, a new token replaces the token with the lowest score `S_k`. (c) One ZipAR pass on an 8×8 grid: unwritten
slots (hatched) are masked, and tokens far from the front are evicted first.*

| component | what it does | effect |
|---|---|---|
| **masked ZipAR** | decodes several rows per pass (ZipAR) and masks cache slots that are not written yet | ZipAR-8: 2.46× faster, FID 12.6 → 5.17 (vanilla 5.02–5.09) |
| **budgeted KV cache** | each layer keeps a fixed budget of `B` tokens; works with any decoding order | 128 tokens = 22% of the cache, 5× larger batch in the same memory |
| **Spatial-KV score** | evicts the token with the lowest `S_k = α·Â_k + β/(1+d_k) + γ·R_k` (mean attention per query, 2D distance to the generation front, recency) | best KL to the full cache at 22% of the cache |

Combined, they give **4.6× the throughput** of a fused-attention LlamaGen-XL baseline on ImageNet under a
24 GB memory cap at the same FID-10k (5.04), and **3.6× the throughput of FLUX.1 [schnell]** for
text-to-image on COCO at batch 128. All methods are training-free and use the released weights.

---

## Install

Python 3.11 and PyTorch 2.9.1. Install PyTorch for your CUDA version first
([other builds](https://pytorch.org/get-started/locally/)), then the rest:

```bash
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r code/envs/requirements.txt
pip install -r code/envs/requirements_t2i.txt     # only for the text-to-image comparison
```

Or use the setup scripts, which create the `spatialkv` conda environment:

```bash
bash code/envs/setup_m4.sh          # Apple Silicon (MPS), for development
bash code/envs/setup_newton.sh      # CUDA cluster (SLURM); EVAL=1 adds the TensorFlow FID evaluator env
```

All commands below run from `code/`; there is no package to install. All timings in the report come from one
NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB) with torch 2.9.1+cu128, bf16 and eager execution; the server
launchers refuse to run on any other torch build (`ALLOW_TORCH_MISMATCH=1` overrides).

### Pretrained weights

```bash
cd code
bash scripts/download_weights.sh                       # LlamaGen c2i XL / L (384 px) + VQ-16 tokenizer, ~4.8 GB
FID_REF=1 bash scripts/download_weights.sh             # + ImageNet 256 reference batch for the ADM evaluator
INSTALL_DEPS=1 bash scripts/my-ai-server/download_t2i.sh   # text-to-image: T2I-XL, flan-t5-xl, FLUX.1 [schnell], COCO val2017
```

| file | size | purpose |
|---|---|---|
| `c2i_XL_384.pt` | 2.9 GB | LlamaGen-XL, class-conditional, 384×384 (main model) |
| `c2i_L_384.pt` | 1.3 GB | LlamaGen-L, class-conditional (latency cross-check) |
| `vq_ds16_c2i.pt` | 275 MB | VQ-16 tokenizer, 24×24 tokens at 384 px |
| `VIRTUAL_imagenet256_labeled.npz` | 2.0 GB | ADM reference statistics for FID / IS / sFID |
| `t2i_XL_stage2_512.pt`, `vq_ds16_t2i.pt` | – | LlamaGen T2I-XL, 512×512 |
| `flan-t5-xl` | – | caption encoder for LlamaGen T2I |
| `FLUX.1-schnell` | ~33 GB | 4-step diffusion baseline (Hugging Face cache) |

---

## Methods

A method is one string, `<decoder>[@<kv>]`, used by every benchmark script:

| decoder | meaning |
|---|---|
| `vanilla` | raster next-token decoding (official LlamaGen loop) |
| `zipar<w>` | ZipAR with window `w` (row `i+1` starts once `w` tokens of row `i` exist), e.g. `zipar12` |
| `sjd<L>` | Speculative Jacobi Decoding, `L` draft tokens per pass, e.g. `sjd16` |

| kv | meaning (`B` = tokens kept per layer, including the class or caption prefix) |
|---|---|
| (none) | official full cache (ZipAR reads unwritten slots) |
| `masked` | full cache with unwritten slots masked out (**the ZipAR fix**) |
| `window<B>` | prefix + most recent tokens |
| `streaming<B>[s<n>]` | StreamingLLM: prefix + `n` sink tokens (default 4) + most recent |
| `h2o<B>[s<n>][r<R>][m]` | H2O: prefix + `R` most recent (default half) + heavy hitters; `s` adds sinks, `m` scores by mean instead of summed attention |
| `spatial<B>[f][a<α>]` | **Spatial-KV**; `f` = distance to the nearest unwritten position (Eq. 3), `a<α>` = attention weight. The report uses `spatial128fa1000` |
| … `e<N>`, `x`, `d` | ablations: decide every `N` passes, share one decision across layers, collect attention only on decision passes |

Examples: `zipar12@spatial128fa1000` (the headline setting), `zipar16@masked`, `vanilla@h2o64s4m`.
Set `SKV_ATTN=fused` to use PyTorch's fused attention kernel for every method (all report timings); the default
`math` matches the released LlamaGen code. Both give identical outputs.

---

## Reproducing the report

Each step has a plain Python entry point and a launcher for the GPU server in `scripts/my-ai-server/`
(`nohup bash … &`; logs go to `logs/`, results to `results/`). See
[`code/scripts/my-ai-server/README.md`](code/scripts/my-ai-server/README.md) for every switch.

### 1. Correctness tests

```bash
python tests/test_decoding.py       # ~20 s on CPU, tiny random LlamaGen in fp32
```

Checks, among others: a budget ≥ the sequence length matches the full cache exactly in raster and ZipAR order;
StreamingLLM and window caches equal the full model with the evicted positions masked; greedy SJD equals greedy
vanilla; fused and math attention give identical log-probabilities; the H2O and Spatial-KV invariants (prefix,
sinks and recent window are never evicted).

### 2. Masked ZipAR and FID-10k (Tables 1 and 3)

```bash
# 10 images per class, class-balanced, sharded and resumable; packs <out-dir>.npz at the end
GPUS="0 1" METHODS="vanilla zipar16 zipar16@masked zipar8@masked" bash scripts/my-ai-server/fid_pipeline.sh

# or by hand
python bench/sample_fid.py --method zipar12@spatial128fa1000 --num-samples 10000 \
    --out-dir samples/GPT-XL_zipar12@spatial128fa1000_cfg2.0_n10000
python bench/sample_fid.py --out-dir samples/GPT-XL_zipar12@spatial128fa1000_cfg2.0_n10000 --pack-npz
cd fid_ref && python ../LlamaGen-ZipAR/evaluations/c2i/evaluator.py \
    VIRTUAL_imagenet256_labeled.npz ../samples/GPT-XL_zipar12@spatial128fa1000_cfg2.0_n10000.npz
```

Defaults follow ZipAR Table 1: 384×384, cfg 2.0, temperature 1.0, no top-k / top-p, bf16; images are resized
to 256 for the ADM evaluator. A method may carry a seed, `<method>+s<seed>`, for extra FID seeds.

### 3. Fidelity of eviction policies (Table 2)

```bash
python bench/kv_fidelity.py --decoder zipar16 --n-images 32 \
    --kv streaming128,h2o128,h2o128m,spatial128fa1000,streaming64,h2o64,h2o64m,spatial64fa1000
DECODERS="vanilla zipar16" KV=... bash scripts/my-ai-server/kv_fidelity.sh
```

Records each decoder's real forward passes (`bench/replay.py`) and replays them through the full cache and every
budgeted cache in lockstep, so differences come only from the cache. Reports KL(full ‖ budget), top-1
agreement and ΔNLL per token, plus 24×24 maps.

### 4. Throughput under a memory budget (Table 4)

```bash
SKV_ATTN=fused python bench/latency.py --methods vanilla,zipar12@masked,zipar12@streaming128,zipar12@spatial128fa1000 \
    --batch-sizes max --mem-cap-gb 24 --n-warmup 1 --n-runs 3 --tag fused-cap24
python bench/summarize.py results/latency_*.jsonl
python bench/pareto.py --mem-cap 24         # speed / FID Pareto front, joins latency and FID results
```

`--batch-sizes max` fits memory per image from two probe batches and searches for the largest batch under the
cap, backing off on OOM. Each record stores AR and decode latency, forward passes (counted by a hook, not
derived), peak and reserved memory, KV size, and the full environment.

### 5. Text-to-image on COCO (Table 5)

```bash
python bench/coco_prep.py --coco data/coco --n 5000 --size 256     # captions + 256 px reference set
METHODS="vanilla zipar8@masked zipar8@spatial376fa1000 flux4" bash scripts/my-ai-server/coco_pipeline.sh
SKV_ATTN=fused python bench/latency_t2i.py --methods vanilla,zipar8@masked,zipar8@spatial376fa1000,flux4 \
    --batch-sizes 1,32,64,128
```

LlamaGen T2I-XL at 512 px (cfg 7.5, top-k 1000) and FLUX.1 [schnell] at 4 steps; clean-fid against the 5k
val2017 images and CLIP score with OpenCLIP ViT-L/14. The budget 376 is the 120 caption tokens plus 256 image
tokens.

### 6. Ablations (Table 6)

```bash
bash scripts/my-ai-server/h2o_ablation.sh      # H2O: summed vs mean attention, sinks, recent window (KL + FID)
bash scripts/my-ai-server/profile_kv.sh        # per-pass profile: kernel time, launches, host syncs
```

---

## Repository layout

```
code/
  LlamaGen-ZipAR/                 working copy of the official ZipAR LlamaGen code
    autoregressive/models/
      kv_cache.py                 budgeted KV cache, slot table, all eviction policies incl. Spatial-KV (new)
      gpt.py                      hooks: budgeted cache, unwritten-slot mask, fused/math attention switch
      generate.py                 vanilla decoding loop
      generate_zipar.py           ZipAR decoding loop (official, plus the masked-cache path)
      generate_sjd.py             Speculative Jacobi Decoding (new, follows the official SJD code)
  bench/
    common.py                     model loading, method-string parser, device sync, pass counter, environment
    sample_fid.py                 class-balanced, sharded, resumable ImageNet sampling -> PNGs + .npz
    kv_fidelity.py, replay.py     KL / top-1 / ΔNLL of each budgeted cache, recorded and replayed per decoder
    latency.py                    latency, throughput, memory, max batch under a memory cap
    profile_kv.py                 per-pass kernel profile
    t2i.py, sample_coco.py        LlamaGen T2I and FLUX.1 [schnell] sampling on COCO captions
    coco_prep.py, coco_eval.py    COCO reference set; FID (clean-fid) and CLIP score
    latency_t2i.py                text-to-image throughput
    summarize.py, pareto.py, plot_*.py   tables, Pareto fronts, figures
  tests/test_decoding.py          CPU correctness tests
  scripts/
    download_weights.sh           LlamaGen weights and the FID reference batch
    my-ai-server/                 GPU-server launchers (no SLURM), one per experiment
    newton/, m4/                  SLURM jobs and Apple Silicon drivers
  envs/                           requirements and setup scripts
  results/                        benchmark outputs (jsonl / txt tracked; images are not)
```

### How the report maps onto the code

| report | code |
|---|---|
| Masked ZipAR (Sec. 3.2) | `Transformer.mask_unwritten` in `gpt.py`; kv spec `masked` |
| Budgeted cache, any decoding order (Sec. 3.3) | `SlotTable`, `BudgetKVCache.attend` in `kv_cache.py` |
| Protected prefix, sinks, current pass (Sec. 3.3) | `Policy.protected`, `SlotTable.assign` |
| Spatial-KV score, Eq. 1 | `SpatialPolicy.priority` |
| Mean attention `Â_k`, Eq. 2 | `BudgetKVCache.attend` (accumulates `acc`, `cnt`), `SpatialPolicy.priority` |
| Distance to the generation front `d_k`, Eq. 3 | `SpatialPolicy.begin` (`future=True`, spec suffix `f`) |
| StreamingLLM / H2O baselines | `StreamingPolicy`, `H2OPolicy` (`h2o_mean`, `h2o_sink`, `recent`) |
| KL fidelity (Sec. 4.1, Table 2) | `bench/kv_fidelity.py`, `bench/replay.py` |
| Max batch under 24 GB (Table 4) | `bench/latency.py --batch-sizes max --mem-cap-gb 24` |
| Cheaper decisions (Sec. 4.6) | `KVConfig.every`, `share`, `stats_on_decide` |

### One slot table, any decoding order

Each layer's cache is a physically smaller `[batch, heads, B, head_dim]` buffer, and every slot records the
global position it holds. A query at position `t` may attend to slot `s` only if `0 ≤ pos[s] ≤ t`. The rule
depends on positions, not on the order they were written in, so the same cache serves raster decoding, ZipAR
rows and SJD drafts, and it can never expose an unwritten slot, which is the bug masked ZipAR fixes in the full
cache. Keys are stored after RoPE, so evicting a token never changes the encoding of the ones that stay, and slot
selection runs on the GPU without host synchronization.

---

## Citation

```bibtex
@techreport{nguyen2026spatialkv,
  title       = {Spatial-KV: Fast Autoregressive Image Generation via Parallel Decoding
                 $\times$ Locality-Aware KV-Cache Compression},
  author      = {Nguyen, Hai and Cortina, Daniel},
  institution = {University of Central Florida},
  type        = {CAP 6411 Final Project Report},
  year        = {2026}
}
```

This work builds on:

```bibtex
@article{sun2024llamagen,
  title   = {Autoregressive Model Beats Diffusion: Llama for Scalable Image Generation},
  author  = {Sun, Peize and Jiang, Yi and Chen, Shoufa and Zhang, Shilong and Peng, Bingyue and Luo, Ping and Yuan, Zehuan},
  journal = {arXiv preprint arXiv:2406.06525},
  year    = {2024}
}

@article{he2024zipar,
  title   = {ZipAR: Accelerating Auto-regressive Image Generation through Spatial Locality},
  author  = {He, Yefei and Chen, Feng and He, Yuanyu and He, Shaoxuan and Zhou, Hong and Zhang, Kaipeng and Zhuang, Bohan},
  journal = {arXiv preprint arXiv:2412.04062},
  year    = {2024}
}
```

## License

`code/LlamaGen-ZipAR/` is derived from [LlamaGen](https://github.com/FoundationVision/LlamaGen) and
[ZipAR](https://arxiv.org/abs/2412.04062) and remains under the **MIT License**
(`code/LlamaGen-ZipAR/LICENSE`, © 2024 FoundationVision). Model weights are subject to their providers' terms:
LlamaGen (FoundationVision), FLUX.1 [schnell] (Black Forest Labs, Apache 2.0), flan-t5-xl (Google). ImageNet and
COCO must be obtained from their original providers under their access terms.
