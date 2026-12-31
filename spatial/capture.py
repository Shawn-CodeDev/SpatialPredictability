import math
import re
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F

from .data import PANEL, read

WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", re.UNICODE)
DIRECTIONS = {
    "left of": (-1.0, 0.0),
    "right of": (1.0, 0.0),
    "above": (0.0, -1.0),
    "below": (0.0, 1.0),
}


def spatial_coordinate(n_image, direction, device=None, binary=False):

    import torch

    if direction not in DIRECTIONS:
        raise ValueError("Unknown semantic direction")
    side = math.isqrt(n_image)
    if side * side != n_image or side < 2 or side % 2:
        raise ValueError("Need an even square query grid")
    x = torch.arange(side, device=device, dtype=torch.float32) - (side - 1) / 2
    y = x.clone()
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    ex, ey = DIRECTIONS[direction]
    projection = (ex * xx + ey * yy).flatten()
    return projection.sign() if binary else projection / projection.abs().mean()


def gaussian_smooth_1d_reflect(
    x: torch.Tensor, sigma: float = 1.0, radius: int = 2
) -> torch.Tensor:

    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel = kernel / kernel.sum()

    if x.numel() <= 1:
        return x.clone()
    pad = min(radius, x.numel() - 1)
    xp = F.pad(x.view(1, 1, -1), (pad, pad), mode="reflect")
    if pad < radius:
        xp = F.pad(xp, (radius - pad, radius - pad), mode="replicate")
    out = F.conv1d(xp, kernel.view(1, 1, -1))
    return out.view(-1)


def make_grid_xy(n_image: int, device) -> torch.Tensor:

    side = math.isqrt(n_image)
    coords = torch.linspace(-1.0, 1.0, side, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)


def extract_q_k_selected(
    attn, model, hidden_states, encoder_hidden_states, selected_idx, image_rotary_emb
):

    q = attn.to_q(hidden_states[-1:])
    k = attn.add_k_proj(encoder_hidden_states[-1:, selected_idx])
    if model == "sd35m":
        q = q.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        k = k.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        if attn.norm_q is not None:
            q = attn.norm_q(q)
        if attn.norm_added_k is not None:
            k = attn.norm_added_k(k)
    else:
        from diffusers.models.embeddings import apply_rotary_emb

        q = attn.norm_q(q.unflatten(-1, (attn.heads, -1)))
        k = attn.norm_added_k(k.unflatten(-1, (attn.heads, -1)))
        n_text = encoder_hidden_states.shape[1]
        n_image = hidden_states.shape[1]
        image_rope = tuple(v[n_text : n_text + n_image] for v in image_rotary_emb)
        sel_rope = tuple(v[selected_idx] for v in image_rotary_emb)
        q = apply_rotary_emb(q, image_rope, sequence_dim=1).transpose(1, 2)
        k = apply_rotary_emb(k, sel_rope, sequence_dim=1).transpose(1, 2)
    return q[0], k[0]


def extract_full_q_k_joint(attn, model, hidden_states, encoder_hidden_states, image_rotary_emb):

    q_img = attn.to_q(hidden_states[-1:])
    k_img = attn.to_k(hidden_states[-1:])
    k_txt = attn.add_k_proj(encoder_hidden_states[-1:])
    if model == "sd35m":
        q_img = q_img.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        k_img = k_img.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        k_txt = k_txt.unflatten(-1, (attn.heads, -1)).transpose(1, 2)
        if attn.norm_q is not None:
            q_img = attn.norm_q(q_img)
        if attn.norm_k is not None:
            k_img = attn.norm_k(k_img)
        if attn.norm_added_k is not None:
            k_txt = attn.norm_added_k(k_txt)
    else:
        from diffusers.models.embeddings import apply_rotary_emb

        q_img = attn.norm_q(q_img.unflatten(-1, (attn.heads, -1)))
        k_img = attn.norm_k(k_img.unflatten(-1, (attn.heads, -1)))
        k_txt = attn.norm_added_k(k_txt.unflatten(-1, (attn.heads, -1)))
        n_text = encoder_hidden_states.shape[1]
        n_image = hidden_states.shape[1]
        text_rope = tuple(v[:n_text] for v in image_rotary_emb)
        img_rope = tuple(v[n_text : n_text + n_image] for v in image_rotary_emb)
        q_img = apply_rotary_emb(q_img, img_rope, sequence_dim=1).transpose(1, 2)
        k_img = apply_rotary_emb(k_img, img_rope, sequence_dim=1).transpose(1, 2)
        k_txt = apply_rotary_emb(k_txt, text_rope, sequence_dim=1).transpose(1, 2)
    return q_img[0], k_img[0], k_txt[0]


def compute_joint_text_attention(
    q_img: torch.Tensor, k_img: torch.Tensor, k_txt: torch.Tensor, chunk: int = 512
):

    H, Q, d = q_img.shape
    L = k_txt.shape[1]
    scale = d**-0.5
    qf = q_img.float()
    kif = k_img.float()
    ktf = k_txt.float()
    A_txt = torch.empty((H, Q, L), device=q_img.device, dtype=torch.float32)
    L_txt = torch.empty((H, Q, L), device=q_img.device, dtype=torch.float32)
    for s in range(0, Q, chunk):
        e = min(Q, s + chunk)
        qc = qf[:, s:e, :]
        lt = torch.matmul(qc, ktf.transpose(-1, -2)) * scale
        li = torch.matmul(qc, kif.transpose(-1, -2)) * scale
        lse = torch.logaddexp(torch.logsumexp(lt, dim=-1), torch.logsumexp(li, dim=-1))
        L_txt[:, s:e, :] = lt
        A_txt[:, s:e, :] = torch.exp(lt - lse.unsqueeze(-1))
    return A_txt, L_txt


def options(model, entry, seed):
    import torch

    result = {
        "prompt": entry["prompt"],
        "height": 1024,
        "width": 1024,
        "num_inference_steps": 28,
        "generator": torch.Generator("cpu").manual_seed(seed),
        "output_type": "latent",
        "return_dict": True,
    }
    if model == "sd35m":
        result.update(negative_prompt="", guidance_scale=4.5, max_sequence_length=256)
    else:
        result.update(guidance_scale=3.5, true_cfg_scale=1.0, max_sequence_length=512)
    return result


def decode(pipe, model, latent):

    import torch

    if model == "fluxdev":
        latent = pipe._unpack_latents(latent, 1024, 1024, pipe.vae_scale_factor)
    latent = latent / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
    pixels = pipe.vae.decode(latent.to(pipe.vae.dtype), return_dict=False)[0]
    if not torch.isfinite(pixels).all():
        raise ValueError("Nonfinite native VAE pixels")
    return pipe.image_processor.postprocess(pixels, output_type="pil")[0]


def align(tokenizer, entry, model):
    prompt = entry["prompt"]
    if not tokenizer.is_fast:
        raise ValueError("A fast T5 tokenizer with offset mappings is required")
    maximum, prefix = (256, 77) if model == "sd35m" else (512, 0)
    tokens = tokenizer(
        prompt,
        padding="max_length",
        max_length=maximum,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_special_tokens_mask=True,
        return_offsets_mapping=True,
    )
    offsets = tokens["offset_mapping"]
    valid = [
        i
        for i, (l, r) in enumerate(offsets)
        if l < r
        and tokens["attention_mask"][i]
        and not tokens["special_tokens_mask"][i]
        and tokens["input_ids"][i] not in tokenizer.all_special_ids
    ]

    def indices(span):
        start, end = span
        ids = [i for i in valid if offsets[i][0] < end and offsets[i][1] > start]
        if any(
            not prompt[j].isspace() and not any(offsets[i][0] <= j < offsets[i][1] for i in ids)
            for j in range(start, end)
        ):
            raise ValueError("Incomplete T5 span")
        return [prefix + i for i in ids]

    roles = [indices(entry["position"][r + "_span"]) for r in ("target", "reference")]
    words = [indices(m.span()) for m in WORD.finditer(prompt)]
    selected = sorted({i for row in words + roles for i in row})
    spans = [[selected.index(i) for i in row] for row in roles]
    return selected, spans, roles


def head_scores(q, k, spans, u):
    logits = (q.float() @ k.float().transpose(-1, -2)) * q.shape[-1] ** -0.5

    def pool(ids):
        z = logits[:, :, ids]
        return z.mean(-1) if len(ids) == 1 else torch.logsumexp(z, dim=-1) - math.log(len(ids))

    contrast = pool(spans[0]) - pool(spans[1])
    return 2 * (u * (contrast - contrast.mean(-1, keepdim=True))).mean(-1)


def spatial_stats(attention, roles, direction):
    xy = make_grid_xy(attention.shape[1], attention.device)

    def center(ids):
        w = attention[:, :, ids].mean((0, 2))
        return (w.unsqueeze(-1) * xy).sum(0) / (w.sum() + 1.0e-12)

    difference = center(roles[0]) - center(roles[1])
    projected = difference @ xy.new_tensor(DIRECTIONS[direction])
    tokens = sorted(set(roles[0] + roles[1]))
    mass = gaussian_smooth_1d_reflect(attention.mean((0, 1)))[tokens].mean()
    return torch.stack([projected, torch.linalg.norm(difference), mass])


@torch.inference_mode()
def capture(model, uid, candidate, weights, out):
    from diffusers import FluxPipeline, StableDiffusion3Pipeline

    panel = read(PANEL)
    if uid not in {p["id"] for p in panel}:
        raise ValueError(uid)
    entry = next(p for p in panel if p["id"] == uid)
    seed = entry["seeds"][candidate]
    destination = out / model / uid / f"c{candidate}"
    if destination.exists():
        raise FileExistsError(destination)
    if not weights.is_dir():
        raise FileNotFoundError(weights)
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required for capture")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    pipeline = StableDiffusion3Pipeline if model == "sd35m" else FluxPipeline
    pipe = pipeline.from_pretrained(
        str(weights), torch_dtype=torch.bfloat16, use_safetensors=True, local_files_only=True
    ).to("cuda")
    pipe.transformer.eval()
    tokenizer = pipe.tokenizer_3 if model == "sd35m" else pipe.tokenizer_2
    selected, spans, roles = align(tokenizer, entry, model)
    direction = entry["position"]["direction"]
    u = spatial_coordinate(4096, direction, "cuda")
    u -= u.mean()
    chosen = 8 if model == "sd35m" else 12
    blocks = pipe.transformer.transformer_blocks
    observed = [[] for _ in blocks]
    stats = []

    def collect(i, attn, args, kwargs):
        img = args[0] if args else kwargs["hidden_states"]
        txt = kwargs["encoder_hidden_states"]
        rope = kwargs.get("image_rotary_emb")
        q, k = extract_q_k_selected(attn, model, img, txt, selected, rope)
        observed[i].append(head_scores(q, k, spans, u))
        if i == chosen:
            raw = extract_full_q_k_joint(attn, model, img, txt, rope)
            attention, _ = compute_joint_text_attention(*raw)
            stats.append(spatial_stats(attention, roles, direction))

    hooks = [
        b.attn.register_forward_pre_hook(partial(collect, i), with_kwargs=True)
        for i, b in enumerate(blocks)
    ]
    try:
        latent = pipe(**options(model, entry, seed)).images
    finally:
        for handle in hooks:
            handle.remove()
    heads = torch.stack([torch.stack(row) for row in observed], dim=1)
    layout = heads.mean(-1).cpu().numpy()
    if len(layout) != 28 or not torch.isfinite(heads).all():
        raise ValueError("Invalid trajectory")
    projected, distance, mass = torch.stack(stats).cpu().numpy().T
    image = decode(pipe, model, latent)
    destination.mkdir(parents=True)
    image.save(destination / "final.png")
    np.savez_compressed(
        destination / "trace.npz",
        uid=uid,
        model=model,
        seed=seed,
        block=chosen,
        heads=heads.cpu().numpy(),
        layout=layout,
        sigma=pipe.scheduler.sigmas.cpu().numpy(),
        projected=projected,
        distance=distance,
        mass=mass,
    )
    print("Saved generation and spatial trace to", destination)
