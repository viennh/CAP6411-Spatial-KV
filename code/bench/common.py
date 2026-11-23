"""Shared helpers for the Spatial-KV benchmark harness.

Everything device-specific (CUDA on Newton, MPS on the M4) lives here so the
benchmark scripts stay identical across machines.
"""
import os
import sys
import json
import time
import socket
import platform
import datetime
import subprocess
from pathlib import Path

import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
LLAMAGEN_ROOT = CODE_ROOT / "LlamaGen-ZipAR"
PRETRAINED = CODE_ROOT / "pretrained_models"
if str(LLAMAGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(LLAMAGEN_ROOT))

from tokenizer.tokenizer_image.vq_model import VQ_models  # noqa: E402
from autoregressive.models.gpt import GPT_models  # noqa: E402
from autoregressive.models import generate as gen_vanilla  # noqa: E402
from autoregressive.models import generate_zipar as gen_zipar  # noqa: E402
from autoregressive.models import generate_sjd as gen_sjd  # noqa: E402
from autoregressive.models.kv_cache import KVConfig  # noqa: E402

DEFAULT_CKPT = {
    "GPT-B": "c2i_B_384.pt",
    "GPT-L": "c2i_L_384.pt",
    "GPT-XL": "c2i_XL_384.pt",
    "GPT-XXL": "c2i_XXL_384.pt",
}

# ZipAR paper, Table 1 (A100, batch 1, cfg 2.0, 384px generation). Steps = forward passes.
PAPER_REF = {
    ("GPT-L", "vanilla"): {"steps": 576, "latency_s": 15.20},
    ("GPT-L", "zipar16"): {"steps": 422, "latency_s": 11.31},
    ("GPT-L", "zipar14"): {"steps": 378, "latency_s": 10.16},
    ("GPT-L", "zipar12"): {"steps": 338, "latency_s": 9.31},
    ("GPT-XL", "vanilla"): {"steps": 576, "latency_s": 22.65},
    ("GPT-XL", "zipar16"): {"steps": 423, "latency_s": 16.46},
    ("GPT-XL", "zipar14"): {"steps": 378, "latency_s": 14.89},
    ("GPT-XL", "zipar12"): {"steps": 331, "latency_s": 13.17},
    # SJD rows: window not stated in the paper (16 = official default). XL SJD and XL ZipAR-12 report
    # the same latency (13.17 s, -41.8%); ZipAR-12's -41.8% also fits 335 steps, not its own 331,
    # so one of the two XL rows is probably a copy error. Treat both latencies with suspicion.
    ("GPT-L", "sjd16"): {"steps": 367, "latency_s": 10.83},
    ("GPT-XL", "sjd16"): {"steps": 335, "latency_s": 13.17},
}


# --------------------------------------------------------------------------- device
def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def empty_cache(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def reset_peak_memory(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def allocated_memory(device):
    if device.type == "cuda":
        return torch.cuda.memory_allocated(device)
    if device.type == "mps":
        return torch.mps.current_allocated_memory()
    return 0


def peak_memory(device, tracker=None):
    """Peak allocated bytes since the last reset.

    CUDA has a true allocator peak. MPS does not, so we use the max of
    current_allocated_memory() sampled after every model forward (StepTracker).
    """
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device)
    if tracker is not None:
        return tracker.mem_peak
    return allocated_memory(device)


def peak_reserved(device, tracker=None):
    """Peak bytes the caching allocator reserved since the last reset (CUDA): what a memory cap limits.
    Allocated peak plus fragmentation; other devices fall back to peak_memory()."""
    if device.type == "cuda":
        return torch.cuda.max_memory_reserved(device)
    return peak_memory(device, tracker)


def set_memory_cap(device, cap_gb):
    """Limit this process to cap_gb of device memory (allocations beyond it raise OOM). Returns the
    usable bytes: the cap, or the whole device without one."""
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        total = torch.cuda.get_device_properties(idx).total_memory
        if cap_gb:
            torch.cuda.set_per_process_memory_fraction(min(1.0, cap_gb * 2**30 / total), idx)
        return int(cap_gb * 2**30) if cap_gb else total
    if device.type == "mps":
        total = torch.mps.recommended_max_memory()
        if cap_gb:
            torch.mps.set_per_process_memory_fraction(min(2.0, cap_gb * 2**30 / total))
        return int(cap_gb * 2**30) if cap_gb else total
    if cap_gb:
        raise ValueError("--mem-cap-gb needs a CUDA or MPS device")
    return 0


def is_oom(err):
    msg = str(err).lower()
    return isinstance(err, torch.OutOfMemoryError) or "out of memory" in msg or "mps backend out of memory" in msg


# --------------------------------------------------------------------------- environment
def env_info(device):
    info = {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": device.type,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "alloc_conf": os.environ.get("PYTORCH_ALLOC_CONF") or os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "attn_impl": os.environ.get("SKV_ATTN", "math"),   # decode attention kernel (gpt.ATTN_IMPL)
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info.update(
            device_name=props.name,
            device_mem_gb=round(props.total_memory / 2**30, 1),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
        )
        try:
            info["driver"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
            ).split("\n")[0].strip()
        except Exception:
            pass
    elif device.type == "mps":
        try:
            chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            mem = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))
            info.update(device_name=chip, device_mem_gb=round(mem / 2**30, 1))
        except Exception:
            info["device_name"] = "Apple MPS"
    else:
        info["device_name"] = platform.processor()
    return info


# --------------------------------------------------------------------------- models
def _load_state(path):
    # LlamaGen checkpoints are plain dicts; weights_only=False is needed on torch>=2.6.
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model", "module", "state_dict"):
        if key in ckpt:
            return ckpt[key]
    return ckpt


def load_vq(device, vq_ckpt=None, vq_model="VQ-16", codebook_size=16384, codebook_embed_dim=8):
    vq = VQ_models[vq_model](codebook_size=codebook_size, codebook_embed_dim=codebook_embed_dim)
    vq.load_state_dict(_load_state(vq_ckpt or PRETRAINED / "vq_ds16_c2i.pt"))
    return vq.to(device).eval()


def load_gpt(device, gpt_model="GPT-XL", gpt_ckpt=None, image_size=384, downsample=16,
             precision="bf16", codebook_size=16384, num_classes=1000, model_type="c2i", cls_token_num=1):
    dtype = {"none": torch.float32, "fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    latent = image_size // downsample
    model = GPT_models[gpt_model](
        vocab_size=codebook_size, block_size=latent ** 2, num_classes=num_classes,
        cls_token_num=cls_token_num, model_type=model_type,
    )
    state = _load_state(gpt_ckpt or PRETRAINED / DEFAULT_CKPT[gpt_model])
    state.pop("freqs_cis", None)
    if model_type == "c2i":
        model.load_state_dict(state)
    else:
        # the T2I checkpoints carry extra keys (the official sampler loads with strict=False); a missing key
        # would silently leave random weights, so only unexpected ones are tolerated
        missing, _ = model.load_state_dict(state, strict=False)
        assert not missing, f"T2I checkpoint is missing {len(missing)} keys, e.g. {missing[:3]}"
    return model.to(device=device, dtype=dtype).eval()


# --------------------------------------------------------------------------- generation
def parse_kv(spec):
    """'window128' / 'streaming128' / 'h2o128' / 'h2o128r32' / 'spatial128' / 'spatial128s0f' / 'spatial128fa1'
    -> KVConfig; '' -> None (official cache); 'masked' = official cache with unwritten positions masked. Spatial suffixes: s<n> sinks (default 4), f = distance to the
    future front, a<alpha> = weight of the attention term (default 0, geometry only), x = one decision per pass
    shared by all layers (A_k summed over layers). Then e<N> = decide every N passes (window / streaming / spatial)
    and d = collect A_k only on decision passes (fused attention otherwise; needs e<N>), e.g. spatial128fa1000xe4d."""
    if not spec:
        return None
    import re
    m = re.fullmatch(r"(window|streaming|h2o|spatial|full|masked)(\d*)(?:s(\d+))?(?:r(\d+))?(m)?(f)?(?:a(\d+(?:\.\d+)?))?"
                     r"(x)?(?:e(\d+))?(d)?", spec)
    if not m:
        raise ValueError(f"bad kv spec {spec!r}")
    policy, budget, sink, recent, mean, fut, alpha, share, every, sod = m.groups()
    if mean and policy != "h2o":
        raise ValueError(f"suffix 'm' (mean attention) applies to h2o: {spec!r}")
    if sink and policy not in ("streaming", "spatial", "h2o"):
        raise ValueError(f"suffix 's<n>' (sinks) applies to streaming / spatial / h2o: {spec!r}")
    if recent and policy != "h2o":
        raise ValueError(f"suffix 'r<n>' (recent window) applies to h2o: {spec!r}")
    h2o = policy == "h2o"
    if (share or sod) and not (policy == "spatial" and alpha and float(alpha) > 0):
        raise ValueError(f"suffixes 'x' (share across layers) and 'd' (A_k on decision passes) need spatial with "
                         f"a<alpha> > 0: {spec!r}")
    if sod and not every:
        raise ValueError(f"suffix 'd' needs e<N> (N > 1): {spec!r}")
    if every and policy not in ("window", "streaming", "spatial"):
        raise ValueError(f"suffix 'e<N>' (decide every N passes) applies to window / streaming / spatial: {spec!r}")
    if (fut or alpha) and policy != "spatial":
        raise ValueError(f"suffixes 'f' and 'a<alpha>' only apply to spatial: {spec!r}")
    return KVConfig(policy=policy, budget=int(budget or 0), n_sink=int(sink) if sink and not h2o else 4,
                    h2o_sink=int(sink) if sink and h2o else 0, h2o_mean=bool(mean),
                    recent=int(recent) if recent else -1, future=bool(fut), alpha=float(alpha or 0),
                    every=int(every) if every else 1, share=bool(share), stats_on_decide=bool(sod))


def parse_method(m):
    """'<decoder>[@<kv>]' -> (kind, window, KVConfig|None).

    decoder: vanilla | zipar<w> (ZipAR window) | sjd<L> (SJD window, default 16)
    kv:      window<B> | streaming<B>[s<sinks>] | h2o<B>[r<recent>] | spatial<B>[s<sinks>][f][a<alpha>]
             (B = tokens kept per layer)
    """
    m = m.strip().lower().replace(":", "").replace("-", "")
    dec, _, kv = m.partition("@")
    kv = parse_kv(kv)
    if dec in ("vanilla", "ntp"):
        return "vanilla", 0, kv
    for kind in ("zipar", "sjd"):
        if dec.startswith(kind):
            w = dec[len(kind):]
            if kind == "sjd" and kv is not None and kv.every > 1:
                raise ValueError(f"{m!r}: SJD rewrites draft positions; 'e<N>' needs each position written once")
            return kind, int(w) if w else (16 if kind == "sjd" else 8), kv
    raise ValueError(f"unknown method {m!r}")


def method_name(kind, window, kv=None):
    name = "vanilla" if kind == "vanilla" else f"{kind}{window}"
    return name if kv is None else f"{name}@{kv.describe()}"


@torch.no_grad()
def generate_tokens(model, labels, kind, window, cfg_scale=2.0, cfg_interval=-1,
                    temperature=1.0, top_k=0, top_p=1.0, kv=None, stats=None, emb_masks=None):
    """Returns [B, H*W] VQ indices in raster order. kv: KVConfig for a budgeted cache (None = official).
    labels: class ids (c2i) or caption embeddings [B, T, D] with their padding masks emb_masks (t2i)."""
    model.reset_zipar()  # ZipAR keeps per-image row state on the model; always clear it.
    model.kv_config = kv
    n_tokens = model.block_size
    sampling = dict(temperature=temperature, top_k=top_k, top_p=top_p, sample_logits=True)
    try:
        if kind == "vanilla":
            out = gen_vanilla.generate(model, labels, n_tokens, emb_masks=emb_masks, cfg_scale=cfg_scale,
                                       cfg_interval=cfg_interval, **sampling)
        elif kind == "zipar":
            model.zipar_window_size = window
            out = gen_zipar.generate(model, labels, n_tokens, emb_masks=emb_masks, cfg_scale=cfg_scale,
                                     cfg_interval=cfg_interval, **sampling)
        elif kind == "sjd":
            out = gen_sjd.generate(model, labels, n_tokens, emb_masks=emb_masks, cfg_scale=cfg_scale,
                                   cfg_interval=cfg_interval, sjd_window=window, stats=stats, **sampling)
        else:
            raise ValueError(kind)
    finally:
        model.reset_zipar()
        model.kv_config = None
    assert out.shape[1] == n_tokens, f"expected {n_tokens} tokens, got {out.shape[1]}"
    return out


@torch.no_grad()
def decode_tokens(vq, tokens, image_size=384, downsample=16, codebook_embed_dim=8):
    latent = image_size // downsample
    qzshape = [tokens.shape[0], codebook_embed_dim, latent, latent]
    return vq.decode_code(tokens, qzshape)  # [-1, 1]


def to_uint8(images):
    return torch.clamp(127.5 * images + 128.0, 0, 255).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()


class StepTracker:
    """Counts GPT forward passes (= decoding steps) and query tokens per pass.

    On MPS it also samples allocated memory after each forward to approximate the peak.
    """

    def __init__(self, model, device):
        self.device = device
        self.reset()
        self._h = model.register_forward_hook(self._hook)

    def reset(self):
        self.steps = 0
        self.query_tokens = 0
        self.mem_peak = 0

    def _hook(self, module, args, output):
        self.steps += 1
        logits = output[0]
        self.query_tokens += logits.shape[1]
        if self.device.type == "mps":
            self.mem_peak = max(self.mem_peak, torch.mps.current_allocated_memory())

    def remove(self):
        self._h.remove()


def kv_cache_bytes(model):
    total = 0
    for layer in model.layers:
        kv = layer.attention.kv_cache
        if kv is not None:
            total += kv.k_cache.numel() * kv.k_cache.element_size()
            total += kv.v_cache.numel() * kv.v_cache.element_size()
    return total


def free_kv_cache(model):
    for layer in model.layers:
        layer.attention.kv_cache = None
    model.causal_mask = None
    model.kv_manager = None


def append_jsonl(path, record):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


class Timer:
    def __init__(self, device):
        self.device = device

    def __enter__(self):
        sync(self.device)
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        sync(self.device)
        self.elapsed = time.perf_counter() - self.t0
