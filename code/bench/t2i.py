"""Text-to-image helpers shared by sample_coco.py and latency_t2i.py.

AR side: LlamaGen T2I-XL (stage 2, 512 px = 32x32 VQ tokens, 120 caption tokens from flan-t5-xl), decoded
by any method common.parse_method understands (vanilla, zipar<w>, sjd<L>, @<kv>). Settings follow LlamaGen's
COCO sampler: cfg 7.5, top-k 1000, temperature 1, captions left-padded.

Diffusion side: FLUX.1 [schnell] through diffusers, method 'flux<steps>' (default 4 steps, no guidance, as
distilled). Its text encoders run outside the timed region, like T5 for LlamaGen.
"""
import json
from pathlib import Path

import torch

import common as C

T2I_CKPT = "t2i_XL_stage2_512.pt"
T2I_VQ = "vq_ds16_t2i.pt"
T5_DIR = C.PRETRAINED / "t5-ckpt"           # holds flan-t5-xl/ (language/README.md)
CAPTION_TOKENS = 120
FLUX_REPO = "black-forest-labs/FLUX.1-schnell"
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def is_flux(method):
    return method.strip().lower().startswith("flux")


def flux_steps(method):
    w = method.strip().lower()[len("flux"):]
    return int(w) if w else 4


def load_captions(path, n=None):
    """captions json from coco_prep.py: [{"image_id", "file", "caption"}, ...] in a fixed order."""
    items = json.loads(Path(path).read_text())
    return items[:n] if n else items


# --------------------------------------------------------------------------- LlamaGen T2I
def load_llamagen(device, precision="bf16", gpt_ckpt=None, vq_ckpt=None, image_size=512):
    vq = C.load_vq(device, vq_ckpt or C.PRETRAINED / T2I_VQ)
    gpt = C.load_gpt(device, "GPT-XL", gpt_ckpt or C.PRETRAINED / T2I_CKPT, image_size, precision=precision,
                     model_type="t2i", cls_token_num=CAPTION_TOKENS)
    return gpt, vq


def load_t5(device, precision="bf16"):
    from language.t5 import T5Embedder   # needs transformers, sentencepiece, ftfy, bs4 (envs/requirements_t2i.txt)
    assert (T5_DIR / "flan-t5-xl").exists(), f"flan-t5-xl not found in {T5_DIR} (scripts/download_t2i.sh)"
    return T5Embedder(device=device, local_cache=True, cache_dir=str(T5_DIR), dir_or_name="flan-t5-xl",
                      torch_dtype=DTYPES[precision], model_max_length=CAPTION_TOKENS)


@torch.no_grad()
def encode_captions(t5, prompts):
    """Caption embeddings [B, 120, 2048] and masks [B, 120], left-padded as in LlamaGen's samplers."""
    embs, masks = t5.get_text_embeddings(prompts)
    new_masks = torch.flip(masks, dims=[-1])
    new_embs = []
    for emb, mask in zip(embs, masks):
        n = int(mask.sum().item())
        new_embs.append(torch.cat([emb[n:], emb[:n]]))
    new_embs = torch.stack(new_embs)
    return new_embs * new_masks[:, :, None], new_masks


# --------------------------------------------------------------------------- FLUX.1 [schnell]
class Flux:
    def __init__(self, device, precision="bf16", repo=FLUX_REPO):
        from diffusers import FluxPipeline
        self.pipe = FluxPipeline.from_pretrained(repo, torch_dtype=DTYPES[precision]).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.device = device

    @torch.no_grad()
    def encode(self, prompts):
        embeds, pooled, _ = self.pipe.encode_prompt(prompt=prompts, prompt_2=None, device=self.device,
                                                    max_sequence_length=256)
        return embeds, pooled

    @torch.no_grad()
    def denoise(self, embeds, pooled, steps, size, seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        return self.pipe(prompt_embeds=embeds, pooled_prompt_embeds=pooled, height=size, width=size,
                         num_inference_steps=steps, guidance_scale=0.0, generator=g, output_type="latent").images

    @torch.no_grad()
    def decode(self, latents, size):
        """Packed latents -> images in [-1, 1], [B, 3, size, size]."""
        p = self.pipe
        lat = p._unpack_latents(latents, size, size, p.vae_scale_factor)
        lat = lat / p.vae.config.scaling_factor + p.vae.config.shift_factor
        return p.vae.decode(lat, return_dict=False)[0]


# --------------------------------------------------------------------------- one call for any method
class Generator:
    """generate(prompts, seed) -> images in [-1, 1] for an AR method or flux<steps>. Text encoding is done by
    encode() so callers can keep it outside a timed region."""

    def __init__(self, method, device, precision="bf16", image_size=512, cfg_scale=7.5, top_k=1000,
                 temperature=1.0, top_p=1.0):
        self.method, self.device, self.image_size = method, device, image_size
        self.flux = is_flux(method)
        if self.flux:
            self.steps = flux_steps(method)
            self.model = Flux(device, precision)
        else:
            self.kind, self.window, self.kv = C.parse_method(method)
            self.gpt, self.vq = load_llamagen(device, precision, image_size=image_size)
            self.t5 = load_t5(device, precision)
            self.sampling = dict(cfg_scale=cfg_scale, top_k=top_k, temperature=temperature, top_p=top_p)

    def encode(self, prompts):
        return self.model.encode(prompts) if self.flux else encode_captions(self.t5, prompts)

    def tokens(self, cond, seed):
        """The sequential part: AR token generation, or FLUX's denoising loop."""
        torch.manual_seed(seed)
        if self.flux:
            return self.model.denoise(*cond, self.steps, self.image_size, seed)
        embs, masks = cond
        return C.generate_tokens(self.gpt, embs, self.kind, self.window, kv=self.kv, emb_masks=masks,
                                 **self.sampling)

    def decode(self, out):
        if self.flux:
            return self.model.decode(out, self.image_size)
        return C.decode_tokens(self.vq, out, self.image_size)

    def generate(self, prompts, seed):
        return self.decode(self.tokens(self.encode(prompts), seed))
