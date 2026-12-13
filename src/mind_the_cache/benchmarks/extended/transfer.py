"""RandAR reader transfer, paired image quality and native LPD scaling."""

import argparse
import contextlib
import itertools
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional

import numpy as np
import torch
from torch.nn import functional as F

from mind_the_cache.model import load_state

from mind_the_cache.benchmarks.model_studies import (
    RealLPDRunner,
    _effective_iters,
    _fid_gpu_factory,
    fid_from_features,
    get_peak_mem_mb,
    reset_peak_mem,
    sync_device,
)


RANDAR_ROOT = Path(os.environ.get("RANDAR_ROOT", "RandAR")).resolve()


def _can_use_transfer_kernel(
    x: torch.Tensor,
    n: int,
    head_dim: int,
    start: int,
    num_context: int,
    cap: int,
) -> bool:
    """Checks hardware/shape contracts enforced by randar_query and randar_fused."""
    if not x.is_cuda or torch.version.hip is not None:
        return False
    if torch.is_grad_enabled():
        return False
    if x.dtype not in (torch.float16, torch.bfloat16):
        return False
    if head_dim != 64 or not (0 < n <= 64):
        return False
    if not (0 < num_context <= n) or start < 0 or (start + n) > cap:
        return False
    return True


def _run_released_attn_forward(
    attn_mod,
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    input_pos: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
) -> torch.Tensor:
    """Exact replica of RandAR Attention.forward (`released` baseline)."""
    from RandAR.model.randar_gpt import batch_apply_rotary_emb

    bsz, seqlen, _ = x.shape
    kv_size = attn_mod.n_kv_head * attn_mod.head_dim
    xq, xk, xv = attn_mod.wqkv(x).split([attn_mod.dim, kv_size, kv_size], dim=-1)

    xq = xq.view(bsz, seqlen, attn_mod.n_head, attn_mod.head_dim)
    xk = xk.view(bsz, seqlen, attn_mod.n_kv_head, attn_mod.head_dim)
    xv = xv.view(bsz, seqlen, attn_mod.n_kv_head, attn_mod.head_dim)

    xq = batch_apply_rotary_emb(xq, freqs_cis)
    xk = batch_apply_rotary_emb(xk, freqs_cis)
    xq, xk, xv = map(lambda t: t.transpose(1, 2), (xq, xk, xv))

    if attn_mod.kv_cache is not None:
        keys, values = attn_mod.kv_cache.update(input_pos, xk, xv)
        max_pos = torch.max(input_pos) + 1
        keys = keys[:, :, :max_pos]
        values = values[:, :, :max_pos]
        if mask is not None:
            mask = mask[:, :, :, :max_pos]
    else:
        keys, values = xk, xv

    keys = keys.repeat_interleave(attn_mod.n_head // attn_mod.n_kv_head, dim=1)
    values = values.repeat_interleave(attn_mod.n_head // attn_mod.n_kv_head, dim=1)

    output = F.scaled_dot_product_attention(
        xq,
        keys,
        values,
        attn_mask=mask,
        is_causal=(True if mask is None else False),
        dropout_p=attn_mod.attn_dropout_p if attn_mod.training else 0,
    )
    output = output.transpose(1, 2).contiguous().view(bsz, seqlen, attn_mod.dim)
    return attn_mod.resid_dropout(attn_mod.wo(output))


def _make_transfer_attention_forward(attn_mod):
    """Wraps a RandAR Attention module to dispatch between `released`, `direct`, and `fused`."""
    from RandAR.model.randar_gpt import batch_apply_rotary_emb

    from mind_the_cache.benchmarks.extended import randar_fused as fused_kernel
    from mind_the_cache.benchmarks.extended import randar_query as direct_kernel

    def _forward(
        x: torch.Tensor,
        freqs_cis: torch.Tensor = None,
        input_pos: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        arm = getattr(attn_mod, "_reader_arm", "released")
        if arm == "released" or attn_mod.kv_cache is None or input_pos is None:
            return _run_released_attn_forward(attn_mod, x, freqs_cis, input_pos, mask)

        bsz, seqlen, _ = x.shape
        start = int(input_pos[0].item())
        num_context = int(getattr(attn_mod, "_reader_num_context", seqlen))
        cap = attn_mod.kv_cache.k_cache.shape[2]

        # Prepare 2D step mask (n, start + n) expected by transfer kernels
        step_mask = None
        if mask is not None:
            step_mask = mask[0, 0, :, : start + seqlen].contiguous()

        adapter = attn_mod._reader_adapter
        adapter.k_cache = attn_mod.kv_cache.k_cache
        adapter.v_cache = attn_mod.kv_cache.v_cache

        if not _can_use_transfer_kernel(x, seqlen, attn_mod.head_dim, start, num_context, cap):
            raise RuntimeError("Unsupported shape for the requested RandAR reader")

        if arm == "fused":
            # Fused projection + RoPE + KV-cache update + attention (randar_fused.py)
            x_in = x.contiguous()
            f_cis = freqs_cis.contiguous()
            out = fused_kernel.run_attention(
                adapter,
                x_in,
                start=start,
                num_context=num_context,
                mask=step_mask,
                qkv=None,
                freqs_cis=f_cis,
            )
            output = out.transpose(1, 2).contiguous().view(bsz, seqlen, attn_mod.dim)
            return attn_mod.resid_dropout(attn_mod.wo(output))

        if arm == "direct":
            # External QKV projection + RoPE + KV-cache update + direct attention (randar_query.py)
            kv_size = attn_mod.n_kv_head * attn_mod.head_dim
            xq, xk, xv = attn_mod.wqkv(x).split([attn_mod.dim, kv_size, kv_size], dim=-1)
            xq = xq.view(bsz, seqlen, attn_mod.n_head, attn_mod.head_dim)
            xk = xk.view(bsz, seqlen, attn_mod.n_kv_head, attn_mod.head_dim)
            xv = xv.view(bsz, seqlen, attn_mod.n_kv_head, attn_mod.head_dim)

            xq = batch_apply_rotary_emb(xq, freqs_cis)
            xk = batch_apply_rotary_emb(xk, freqs_cis)
            xq, xk, xv = map(lambda t: t.transpose(1, 2).contiguous(), (xq, xk, xv))

            # Commit only durable context tokens to the persistent KV cache
            ctx_pos = input_pos[:num_context]
            attn_mod.kv_cache.update(ctx_pos, xk[:, :, :num_context], xv[:, :, :num_context])

            out = direct_kernel.run_attention(
                adapter,
                x,
                start=start,
                num_context=num_context,
                mask=step_mask,
                qkv=(xq, xk, xv),
            )
            output = out.transpose(1, 2).contiguous().view(bsz, seqlen, attn_mod.dim)
            return attn_mod.resid_dropout(attn_mod.wo(output))

        raise ValueError(f"Unknown transfer arm: {arm}")

    return _forward


@contextlib.contextmanager
def install_transfer_readers(model, arm: str, collect_kernel_resources: bool = False):
    """Temporarily patches RandAR Attention layers to use `released`, `direct`, or `fused`."""
    layers = [m for m in model.modules() if hasattr(m, "wqkv") and hasattr(m, "kv_cache")]
    orig_forwards = {}
    for layer in layers:
        layer._reader_arm = arm
        layer._reader_num_context = 0
        if not hasattr(layer, "_reader_adapter"):
            layer._reader_adapter = SimpleNamespace(
                num_heads=layer.n_head,
                head_dim=layer.head_dim,
                qkv=layer.wqkv,
                collect_kernel_resources=collect_kernel_resources,
            )
        else:
            layer._reader_adapter.collect_kernel_resources = collect_kernel_resources
        orig_forwards[layer] = layer.forward
        layer.forward = _make_transfer_attention_forward(layer)
    try:
        yield layers
    finally:
        for layer, fn in orig_forwards.items():
            layer.forward = fn
            layer._reader_arm = "released"


@torch.no_grad()
def randar_generate_transfer(
    model,
    cond: torch.Tensor,
    token_order: torch.Tensor,
    arm: str = "released",
    cfg_scales=(1.0, 3.4),
    num_inference_steps: int = 88,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    forced_tokens: Optional[torch.Tensor] = None,
    step_hook: Optional[Callable] = None,
    cache_hook: Optional[Callable] = None,
) -> torch.Tensor:
    """Runs RandAR generation with the direct and fused readers (`released`, `direct`, `fused`),
    supporting exact `num_context` tracking and optional step/KV-cache audit hooks.
    """
    from RandAR.model.generate import sample
    from RandAR.model.utils import calculate_num_query_tokens_for_parallel_decoding

    bs = cond.shape[0]
    if token_order is None:
        token_order = torch.arange(model.block_size, device=cond.device).unsqueeze(0).repeat(bs, 1)
        if model.position_order == "random":
            for i in range(bs):
                token_order[i] = token_order[i][torch.randperm(model.block_size, device=cond.device)]
        token_order = token_order.contiguous()
    else:
        assert token_order.shape == (bs, model.block_size)

    # `forced_tokens` is returned in raster order; gather it into generation (`token_order`) order
    forced_gen = torch.gather(forced_tokens, 1, token_order) if forced_tokens is not None else None

    result_indices = torch.zeros((bs, model.block_size), dtype=torch.long, device=cond.device)
    position_instruction_tokens = model.get_position_instruction_tokens(token_order)
    img_token_freq_cis = model.freqs_cis[model.cls_token_num :].clone().to(token_order.device)[token_order]

    use_cfg = cfg_scales[-1] > 1.0
    if use_cfg:
        cond_null = torch.ones_like(cond) * model.num_classes
        cond_combined = torch.cat([cond, cond_null])
        img_token_freq_cis = torch.cat([img_token_freq_cis, img_token_freq_cis])
        position_instruction_tokens = torch.cat([position_instruction_tokens, position_instruction_tokens])
        bs_cfg = bs * 2
    else:
        cond_combined = cond
        bs_cfg = bs
    cond_combined_tokens = model.cls_embedding(cond_combined, train=False)

    max_seq_len = cond_combined_tokens.shape[1] + model.block_size * 2
    with torch.device(cond.device):
        model.setup_caches(
            max_batch_size=bs_cfg,
            max_seq_length=max_seq_len,
            dtype=model.tok_embeddings.weight.dtype,
        )

    if num_inference_steps == -1:
        num_inference_steps = model.block_size

    cur_inference_step = 0
    num_query_token_cur_step = 1
    query_token_idx_cur_step = 0

    # Step 0 input: [cls_token, query_token_0]
    x = torch.cat(
        [
            cond_combined_tokens,
            position_instruction_tokens[
                :, query_token_idx_cur_step : query_token_idx_cur_step + num_query_token_cur_step
            ],
        ],
        dim=1,
    )
    cur_freqs_cis = torch.cat(
        [
            model.freqs_cis[: model.cls_token_num].unsqueeze(0).repeat(bs_cfg, 1, 1, 1),
            img_token_freq_cis[:, query_token_idx_cur_step : query_token_idx_cur_step + num_query_token_cur_step],
        ],
        dim=1,
    )
    input_pos = torch.arange(0, x.shape[1], device=cond.device)
    # RandAR retains all step tokens (both image and query instruction tokens) in KV cache
    num_context = x.shape[1]

    with install_transfer_readers(model, arm=arm) as layers:
        while (
            query_token_idx_cur_step <= model.block_size - num_query_token_cur_step
            and query_token_idx_cur_step <= model.block_size - 1
        ):
            for layer in layers:
                layer._reader_num_context = num_context

            raw_logits = model.forward_inference(x, cur_freqs_cis, input_pos)
            logits = raw_logits

            if use_cfg:
                cur_cfg_scale = (
                    cfg_scales[0] + (cfg_scales[-1] - cfg_scales[0]) * query_token_idx_cur_step / model.block_size
                )
                cond_logits, uncond_logits = torch.chunk(logits, 2, dim=0)
                logits = uncond_logits + cur_cfg_scale * (cond_logits - uncond_logits)

            logits = logits[:, -num_query_token_cur_step:]
            if step_hook is not None:
                step_hook(cur_inference_step, logits, raw_logits[:, -num_query_token_cur_step:])

            if forced_gen is not None:
                indices = forced_gen[:, query_token_idx_cur_step : query_token_idx_cur_step + num_query_token_cur_step]
            else:
                indices = torch.zeros(
                    result_indices.shape[0], num_query_token_cur_step, dtype=torch.long, device=cond.device
                )
                for i in range(num_query_token_cur_step):
                    indices[:, i : i + 1] = sample(
                        logits[:, i : i + 1], temperature=temperature, top_k=top_k, top_p=top_p
                    )[0]

            result_indices[:, query_token_idx_cur_step : query_token_idx_cur_step + num_query_token_cur_step] = (
                indices.clone()
            )

            img_tokens = model.tok_embeddings(indices)
            if use_cfg:
                img_tokens = torch.cat([img_tokens, img_tokens], dim=0)

            cur_inference_step += 1
            num_query_token_next_step = calculate_num_query_tokens_for_parallel_decoding(
                cur_inference_step,
                num_inference_steps,
                model.block_size,
                query_token_idx_cur_step,
                num_query_token_cur_step,
            )

            # Next step token layout:
            # [cur_img_0, cur_query_1, cur_img_1, ..., cur_query_n, cur_img_n, next_query_0, ..., next_query_m]
            n_committed_next = 2 * num_query_token_cur_step - 1
            total_next = n_committed_next + num_query_token_next_step
            x = torch.zeros(bs_cfg, total_next, model.dim, dtype=x.dtype, device=cond.device)
            x[:, :1] = img_tokens[:, :1]

            cur_query_pos_tokens = position_instruction_tokens[
                :, query_token_idx_cur_step + 1 : query_token_idx_cur_step + num_query_token_cur_step
            ]
            x[:, 1:n_committed_next][:, ::2] = cur_query_pos_tokens
            x[:, 1:n_committed_next][:, 1::2] = img_tokens[:, 1:num_query_token_cur_step]

            query_token_idx_next_step = query_token_idx_cur_step + num_query_token_cur_step
            next_pos_tokens = position_instruction_tokens[
                :, query_token_idx_next_step : query_token_idx_next_step + num_query_token_next_step
            ]
            x[:, n_committed_next:] = next_pos_tokens

            cur_freqs_cis = torch.zeros(
                (bs_cfg, total_next, *model.freqs_cis.shape[-2:]),
                dtype=cur_freqs_cis.dtype,
                device=cond.device,
            )
            cur_freqs_cis[:, :1] = img_token_freq_cis[:, query_token_idx_cur_step : query_token_idx_cur_step + 1]
            cur_query_freq_cis = img_token_freq_cis[
                :, query_token_idx_cur_step + 1 : query_token_idx_cur_step + num_query_token_cur_step
            ]
            cur_freqs_cis[:, 1:n_committed_next][:, ::2] = cur_query_freq_cis
            cur_freqs_cis[:, 1:n_committed_next][:, 1::2] = cur_query_freq_cis
            next_freq_cis = img_token_freq_cis[
                :, query_token_idx_next_step : query_token_idx_next_step + num_query_token_next_step
            ]
            cur_freqs_cis[:, n_committed_next:] = next_freq_cis

            query_token_idx_cur_step = query_token_idx_next_step
            if query_token_idx_cur_step > model.block_size:
                break

            last_input_pos = input_pos[input_pos.shape[0] - num_query_token_cur_step]
            input_pos = torch.arange(total_next, device=cond.device, dtype=torch.long) + last_input_pos + 1
            num_query_token_cur_step = num_query_token_next_step
            num_context = total_next

    if cache_hook is not None:
        committed_end = int(input_pos[-1].item()) + 1
        cache_hook(model, committed_end)

    reverse_permutation = torch.argsort(token_order, dim=-1).long().unsqueeze(-1).expand(-1, -1, 1)
    result_indices = torch.gather(result_indices.unsqueeze(-1), 1, reverse_permutation).squeeze(-1)
    return result_indices


def dispatch_randar_generate(
    model,
    cond: torch.Tensor,
    token_order: torch.Tensor,
    mode: str,
    cfg_scales=(1.0, 3.4),
    num_inference_steps: int = 88,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    forced_tokens: Optional[torch.Tensor] = None,
    step_hook: Optional[Callable] = None,
    cache_hook: Optional[Callable] = None,
) -> torch.Tensor:
    """Run one reader on the same positions, with optional forced tokens."""
    if mode in ("released", "direct", "fused"):
        return randar_generate_transfer(
            model,
            cond,
            token_order,
            arm=mode,
            cfg_scales=cfg_scales,
            num_inference_steps=num_inference_steps,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            forced_tokens=forced_tokens,
            step_hook=step_hook,
            cache_hook=cache_hook,
        )

    from mind_the_cache.benchmarks.extended.randar_selective import randar_generate_with_hooks

    hook_mode = "fused" if mode == "hook_fused" else mode
    return randar_generate_with_hooks(
        model,
        cond,
        token_order,
        mode=hook_mode,
        cfg_scales=cfg_scales,
        num_inference_steps=num_inference_steps,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        forced_tokens=forced_tokens,
        step_hook=step_hook,
        cache_hook=cache_hook,
    )


QUANTILE_CAP = 2**24


def _safe_quantile(flat_tensor: torch.Tensor, q: float) -> float:
    """Subsamples tensors exceeding PyTorch's 2^24-element quantile() limit."""
    if flat_tensor.numel() > QUANTILE_CAP:
        g = torch.Generator(device=flat_tensor.device).manual_seed(0)
        idx = torch.randperm(flat_tensor.numel(), device=flat_tensor.device, generator=g)[:QUANTILE_CAP]
        flat_tensor = flat_tensor[idx]
    return float(torch.quantile(flat_tensor, q).item())


class InceptionPoolExtractor:
    """Lazy wrapper around torch-fidelity's inception-v3-compat 2048-d pool extractor."""

    def __init__(self, device: torch.device):
        self.device = device
        self._fe = None

    def _ensure_loaded(self):
        if self._fe is None:
            from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

            self._fe = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).to(self.device).eval()

    @torch.inference_mode()
    def extract_batch(self, imgs_uint8_nhwc: np.ndarray) -> np.ndarray:
        self._ensure_loaded()
        x = torch.from_numpy(imgs_uint8_nhwc).permute(0, 3, 1, 2).contiguous().to(self.device)
        return self._fe(x)[0].double().cpu().numpy()


def _safe_fid_from_features(feats: np.ndarray, mu_ref: np.ndarray, sigma_ref: np.ndarray) -> float:
    """Computes FID safely even if fewer than 2 samples are passed."""
    if feats.shape[0] < 2:
        from mind_the_cache.benchmarks.model_studies import frechet_distance

        mu = np.mean(feats, axis=0)
        sigma = np.zeros((feats.shape[1], feats.shape[1]), dtype=np.float64)
        return frechet_distance(mu, sigma, mu_ref, sigma_ref)
    return fid_from_features(feats, mu_ref, sigma_ref)


def compute_paired_fid_stats(
    feats_ref_run: np.ndarray,
    feats_cand_run: np.ndarray,
    mu_adm: np.ndarray,
    sigma_adm: np.ndarray,
    n_boot: int,
    seed: int,
    ref_label: str = "released",
) -> dict:
    """Computes FID_ref, FID_cand, paired ΔFID = FID_cand - FID_ref, SE, 95% CI, and p-value."""
    assert feats_ref_run.shape == feats_cand_run.shape
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        fid_fn = _fid_gpu_factory(mu_adm, sigma_adm, dev)
        ta = torch.as_tensor(feats_ref_run, dtype=torch.float64, device=dev)
        tb = torch.as_tensor(feats_cand_run, dtype=torch.float64, device=dev)
        take = lambda t, idx: t[torch.as_tensor(idx, device=dev)]
    else:
        fid_fn = lambda f: fid_from_features(f, mu_adm, sigma_adm)
        ta, tb = feats_ref_run, feats_cand_run
        take = lambda t, idx: t[idx]

    fid_a = fid_fn(ta)
    fid_b = fid_fn(tb)
    obs_delta = fid_b - fid_a

    rng = np.random.default_rng(seed)
    n = feats_ref_run.shape[0]
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        deltas[b] = fid_fn(take(tb, idx)) - fid_fn(take(ta, idx))
        if b == 0 or (b + 1) % 100 == 0 or b + 1 == n_boot:
            print(f"FID bootstrap reference={ref_label} iteration={b + 1}/{n_boot}", flush=True)

    se = float(np.std(deltas, ddof=1)) if n_boot > 1 else 0.0
    ci_low, ci_high = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    p_val = min(1.0, float(2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0))))
    return {
        "reference_arm": ref_label,
        "n_paired_samples": int(n),
        "n_bootstrap": int(n_boot),
        f"fid_{ref_label}": fid_a,
        "fid_candidate": fid_b,
        "delta_fid": obs_delta,
        "bootstrap_se": se,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "two_sided_p_value": p_val,
    }


def _try_load_state_dict(path: Path) -> Optional[dict]:
    """Loads a checkpoint file and extracts a state_dict mapping if present."""
    from RandAR.util import load_safetensors

    ckpt = load_safetensors(str(path)) if path.suffix == ".safetensors" else load_state(path)
    if isinstance(ckpt, dict):
        for key in ("model", "ema", "state_dict"):
            if isinstance(ckpt.get(key), dict):
                return ckpt[key]
        if all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            return ckpt
    return None


def load_randar_and_tokenizer(args, device: torch.device, dtype: torch.dtype):
    from omegaconf import OmegaConf
    from RandAR.util import instantiate_from_config

    cfg_path = Path(args.randar_config)
    if not cfg_path.exists() and (RANDAR_ROOT / cfg_path).exists():
        cfg_path = RANDAR_ROOT / cfg_path
    config = OmegaConf.load(str(cfg_path))

    tokenizer = instantiate_from_config(config.tokenizer).to(device).eval()
    gpt_model = instantiate_from_config(config.ar_model).to(device=device, dtype=dtype).eval()
    for module, filename in [(tokenizer, args.randar_vq_ckpt), (gpt_model, args.randar_ckpt)]:
        path = Path(filename)
        if not path.is_file():
            raise FileNotFoundError(path)
        state = _try_load_state_dict(path)
        if not state:
            raise ValueError(f"Missing model weights in {path}")
        module.load_state_dict(state, strict=True)

    for p in gpt_model.parameters():
        p.requires_grad = False
    for p in tokenizer.parameters():
        p.requires_grad = False
    return gpt_model, tokenizer


@torch.no_grad()
def _randar_fixed_token_replay(
    model,
    modes: list[str],
    bsz: int,
    steps: int,
    cfg_scales,
    device: torch.device,
    dtype: torch.dtype,
):
    """Numerical audit comparing logit & committed KV-cache errors of each reader vs `released`."""
    rng = np.random.default_rng(123)
    torch.manual_seed(123)
    cond = torch.as_tensor(rng.integers(0, model.num_classes, bsz), device=device)
    token_order = torch.as_tensor(
        np.stack([rng.permutation(model.block_size) for _ in range(bsz)]), device=device
    ).long()

    def _run_capture(m, forced=None, ref=None):
        step_errs = []
        cache_errs = []
        cap = {"steps": [], "cache": {}}
        generated_rows = 0
        common_cache_end = 0

        def s_hook(step_idx, guided, raw):
            nonlocal generated_rows, common_cache_end
            # The class prefix, all earlier image/query pairs and the first
            # query of the last group share persistent cache addresses.
            common_cache_end = model.cls_token_num + 2 * generated_rows + 1
            generated_rows += guided.shape[1]
            g = guided.float()
            if ref is None:
                cap["steps"].append(g.clone())
            else:
                r = ref["steps"][step_idx]
                diff = (g - r).abs().flatten()
                step_errs.append(
                    {
                        "mean": float(diff.mean().item()),
                        "p999": _safe_quantile(diff, 0.999),
                        "max": float(diff.max().item()),
                        "argmax_agree": float((g.argmax(-1) == r.argmax(-1)).float().mean().item()),
                    }
                )

        def c_hook(mdl, committed_end):
            committed_end = min(committed_end, common_cache_end)
            for li, layer in enumerate(mdl.layers):
                for kv_name in ("k_cache", "v_cache"):
                    cur = getattr(layer.attention.kv_cache, kv_name)[:, :, :committed_end].float()
                    if ref is None:
                        cap["cache"][(li, kv_name)] = cur.clone()
                    else:
                        ref_t = ref["cache"][(li, kv_name)]
                        end = min(cur.shape[2], ref_t.shape[2])
                        diff = (cur[:, :, :end] - ref_t[:, :, :end]).abs().flatten()
                        cache_errs.append(
                            {
                                "mean": float(diff.mean().item()),
                                "p999": _safe_quantile(diff, 0.999),
                                "max": float(diff.max().item()),
                            }
                        )

        use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_amp):
            toks = dispatch_randar_generate(
                model,
                cond,
                token_order,
                mode=m,
                cfg_scales=cfg_scales,
                num_inference_steps=steps,
                forced_tokens=forced,
                step_hook=s_hook,
                cache_hook=c_hook,
            )
        if ref is None:
            return toks, cap
        return toks, {
            "logit_mean_err": float(np.mean([e["mean"] for e in step_errs])),
            "logit_p999_err": float(np.mean([e["p999"] for e in step_errs])),
            "logit_max_err": max(e["max"] for e in step_errs),
            "min_argmax_agree": min(e["argmax_agree"] for e in step_errs),
            "cache_rows_compared": common_cache_end,
            "cache_mean_err": float(np.mean([c["mean"] for c in cache_errs])),
            "cache_p999_err": max(c["p999"] for c in cache_errs),
            "cache_max_err": max(c["max"] for c in cache_errs),
        }

    forced_toks, cold_reference = _run_capture("released")
    del cold_reference
    reference_tokens, ref_cap = _run_capture("released", forced=forced_toks)
    if not torch.equal(reference_tokens, forced_toks):
        raise ValueError("Released forced replay changed the raster-order token IDs")
    replay_summary = {}
    for m in modes:
        tokens, stats = _run_capture(m, forced=forced_toks, ref=ref_cap)
        if not torch.equal(tokens, forced_toks):
            raise ValueError(f"{m} forced replay changed the raster-order token IDs")
        replay_summary[m] = stats
        print(
            f"    [Replay B={bsz:2d}] {m:<16} | logit_mean={stats['logit_mean_err']:.2e} "
            f"p99.9={stats['logit_p999_err']:.2e} | cache_mean={stats['cache_mean_err']:.2e} "
            f"cache_max={stats['cache_max_err']:.2e} | argmax>={stats['min_argmax_agree']:.3f}"
        )
    return replay_summary


def _run_permutation_blocked_timing(
    model,
    tokenizer,
    modes: list[str],
    bsz: int,
    steps: int,
    cfg_scales,
    args,
    device: torch.device,
    dtype: torch.dtype,
) -> dict:
    """RandAR randomized permutation-block timing:
    balanced cyclic warmups followed by randomized reader permutations per block.
    """
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
    n_modes = len(modes)
    perms = list(itertools.permutations(modes))
    n_cycles = 1 if args.pilot else 3
    if (args.pilot) and len(perms) > 4:
        perms = perms[:4]

    def _time_single_arm(block_id: int, arm: str) -> tuple[float, float]:
        rng = torch.Generator(device=device).manual_seed(17000 + block_id)
        labels = torch.randint(model.num_classes, (bsz,), generator=rng, device=device)
        order = torch.stack([torch.randperm(model.block_size, generator=rng, device=device) for _ in range(bsz)])

        torch.manual_seed(27000 + block_id)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(27000 + block_id)
        sync_device(device)

        t0 = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_amp):
            indices = dispatch_randar_generate(
                model,
                labels,
                order,
                mode=arm,
                cfg_scales=cfg_scales,
                num_inference_steps=steps,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
            )
        sync_device(device)
        t_gen = (time.perf_counter() - t0) * 1000.0

        images = tokenizer.decode_codes_to_img(indices, args.img_size)
        sync_device(device)
        t_e2e = (time.perf_counter() - t0) * 1000.0
        if indices.shape != (bsz, model.block_size) or len(images) != bsz:
            raise RuntimeError("Incomplete request during permutation-block benchmark")
        return t_gen, t_e2e

    # Balanced cyclic warmup (the transfer study)
    n_warm = 1 if args.pilot else 3
    for w_blk in range(n_warm):
        rotated = modes[w_blk % n_modes :] + modes[: w_blk % n_modes]
        for arm in rotated:
            _time_single_arm(100 + w_blk, arm)

    rng = random.Random(91000 + bsz)
    gen_samples = {m: [] for m in modes}
    e2e_samples = {m: [] for m in modes}
    block_rows = []

    for _ in range(n_cycles):
        cycle_orders = perms.copy()
        rng.shuffle(cycle_orders)
        for order in cycle_orders:
            blk_idx = len(block_rows)
            row = {"block": blk_idx, "order": list(order)}
            for arm in order:
                g_ms, e_ms = _time_single_arm(blk_idx, arm)
                gen_samples[arm].append(g_ms / bsz)
                e2e_samples[arm].append(e_ms / bsz)
                row[f"{arm}_gen_ms"] = g_ms
                row[f"{arm}_e2e_ms"] = e_ms
            block_rows.append(row)

    rel_med = float(np.median(gen_samples["released"]))
    summary = {}
    for arm in modes:
        arr_g = np.asarray(gen_samples[arm], dtype=np.float64)
        arr_e = np.asarray(e2e_samples[arm], dtype=np.float64)
        med_g = float(np.median(arr_g))
        summary[arm] = {
            "n_blocks": len(arr_g),
            "gen_ms_per_img_median": med_g,
            "gen_ms_per_img_mean": float(np.mean(arr_g)),
            "gen_ms_per_img_iqr": float(np.percentile(arr_g, 75) - np.percentile(arr_g, 25)),
            "e2e_ms_per_img_median": float(np.median(arr_e)),
            "speedup_vs_released_median": rel_med / max(med_g, 1e-9),
        }
    return {"summary": summary, "blocks": block_rows}


def run_randar(args, device: torch.device, dtype: torch.dtype) -> dict:
    print("\n=== RandAR: Paired FID (reader variants) & Selective Fusion ===")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    gpt_model, tokenizer = load_randar_and_tokenizer(args, device, dtype)
    extractor = InceptionPoolExtractor(device)

    cfg_scales = tuple(float(x) for x in args.randar_cfg_scales.split(","))
    steps = args.randar_steps
    modes = ["released", "direct", "fused", "selective_fused"]
    if args.include_hook_full_fusion:
        modes.append("hook_fused")
    batch_sizes = [1] if args.pilot else [16, 24]
    if args.batch:
        batch_sizes = [args.batch]
    n_fid_images = _effective_iters(args.randar_fid_samples, args.pilot)
    if args.pilot:
        n_fid_images = 2
    n_boot = _effective_iters(args.fid_bootstrap_samples, args.pilot)
    if args.fid_stats_file and os.path.exists(args.fid_stats_file):
        ref_stats = np.load(args.fid_stats_file)
        mu_adm, sigma_adm = ref_stats["mu"], ref_stats["sigma"]
    else:
        raise FileNotFoundError(args.fid_stats_file)

    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
    results = {
        "steps": steps,
        "requested_fid_images": n_fid_images,
        "cfg_scales": list(cfg_scales),
        "by_batch_size": {},
    }

    for bsz in batch_sizes:
        print(f"\n--- RandAR Batch Size B={bsz} ---")
        replay_stats = _randar_fixed_token_replay(gpt_model, modes, bsz, steps, cfg_scales, device, dtype)

        perm_timing = _run_permutation_blocked_timing(
            gpt_model, tokenizer, modes, bsz, steps, cfg_scales, args, device, dtype
        )

        out_dir = Path(args.output_dir)
        (out_dir / f"diagnostics-b{bsz}.json").write_text(
            json.dumps({"replay": replay_stats, "timing": perm_timing}, indent=2) + "\n"
        )
        # Pre-generate paired classes, spatial orders, and per-batch RNG seeds
        n_batches = max(1, (n_fid_images + bsz - 1) // bsz)
        total_paired = n_batches * bsz
        plan_rng = np.random.default_rng(args.seed + bsz)
        batch_plans = []
        for bi in range(n_batches):
            classes = torch.as_tensor(
                [(bi * bsz + j) % gpt_model.num_classes for j in range(bsz)],
                device=device,
                dtype=torch.long,
            )
            orders = torch.as_tensor(
                np.stack([plan_rng.permutation(gpt_model.block_size) for _ in range(bsz)]),
                device=device,
                dtype=torch.long,
            )
            batch_plans.append((classes, orders, args.seed + 10_000 * bsz + bi))

        feats_by_mode = {}
        stream_timing_by_mode = {}
        first_batch_imgs = {}

        for mode in modes:
            c0, o0, s0 = batch_plans[0]
            torch.manual_seed(s0)
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_amp):
                _ = dispatch_randar_generate(
                    gpt_model,
                    c0,
                    o0,
                    mode=mode,
                    cfg_scales=cfg_scales,
                    num_inference_steps=steps,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                )
            sync_device(device)
            reset_peak_mem(device)

            gen_ms_total = 0.0
            mode_feats = np.empty((total_paired, 2048), dtype=np.float64)
            stream_started = time.monotonic()
            print(f"FID stream B={bsz} mode={mode} planned={n_fid_images}", flush=True)
            for bi, (classes, orders, b_seed) in enumerate(batch_plans):
                torch.manual_seed(b_seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(b_seed)
                t0 = time.perf_counter()
                with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_amp):
                    indices = dispatch_randar_generate(
                        gpt_model,
                        classes,
                        orders,
                        mode=mode,
                        cfg_scales=cfg_scales,
                        num_inference_steps=steps,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        top_p=args.top_p,
                    )
                sync_device(device)
                gen_ms_total += (time.perf_counter() - t0) * 1000.0

                imgs_np = tokenizer.decode_codes_to_img(indices, args.img_size)
                if bi == 0:
                    first_batch_imgs[mode] = imgs_np.astype(np.float32)
                mode_feats[bi * bsz : (bi + 1) * bsz] = extractor.extract_batch(imgs_np)
                if bi == 0 or (bi + 1) % 100 == 0 or bi + 1 == n_batches:
                    count = min(n_fid_images, (bi + 1) * bsz)
                    print(
                        f"FID stream B={bsz} mode={mode} images={count}/{n_fid_images} "
                        f"wall_s={time.monotonic() - stream_started:.2f}",
                        flush=True,
                    )

            feats_by_mode[mode] = mode_feats[:n_fid_images]
            stream_timing_by_mode[mode] = {
                "gen_ms_per_img": gen_ms_total / total_paired,
                "imgs_per_sec": (total_paired * 1000.0) / max(gen_ms_total, 1e-9),
                "peak_mem_mb": get_peak_mem_mb(device),
            }

        rel_ms = stream_timing_by_mode["released"]["gen_ms_per_img"]
        fid_comparisons = {}
        for mode in modes:
            t_info = stream_timing_by_mode[mode]
            t_info["speedup_vs_released"] = rel_ms / max(t_info["gen_ms_per_img"], 1e-9)
            p_info = perm_timing["summary"][mode]
            pix_diff = float(np.abs(first_batch_imgs[mode] - first_batch_imgs["released"]).max())
            if mode == "released":
                fid_val = _safe_fid_from_features(feats_by_mode["released"], mu_adm, sigma_adm)
                fid_comparisons[mode] = {
                    "fid": fid_val,
                    "delta_fid": 0.0,
                    "first_batch_max_pixel_diff": 0.0,
                }
                print(
                    f"  B={bsz:2d} | {mode:<16} | perm_med={p_info['gen_ms_per_img_median']:7.2f} ms/img (1.00x) | "
                    f"FID={fid_val:.4f}"
                )
            else:
                print(f"FID bootstrap B={bsz} pair=released/{mode}", flush=True)
                fstat = compute_paired_fid_stats(
                    feats_by_mode["released"],
                    feats_by_mode[mode],
                    mu_adm,
                    sigma_adm,
                    n_boot,
                    args.seed + bsz,
                    ref_label="released",
                )
                fstat["first_batch_max_pixel_diff"] = pix_diff
                fid_comparisons[mode] = fstat
                print(
                    f"  B={bsz:2d} | {mode:<16} | perm_med={p_info['gen_ms_per_img_median']:7.2f} ms/img "
                    f"({p_info['speedup_vs_released_median']:.2f}x) | FID={fstat['fid_candidate']:.4f} | "
                    f"ΔFID={fstat['delta_fid']:+.4f} (95% CI [{fstat['ci95_low']:+.4f}, {fstat['ci95_high']:+.4f}], "
                    f"p={fstat['two_sided_p_value']:.4f}) | pix_diff={pix_diff:.1f}"
                )

        # Direct paired ΔFID between `selective_fused` and full-fusion baselines (`fused` and optional `hook_fused`)
        selective_vs_full_fusion = {}
        for full_arm in ("fused", "hook_fused"):
            if full_arm in feats_by_mode:
                print(f"FID bootstrap B={bsz} pair={full_arm}/selective_fused", flush=True)
                sf_stat = compute_paired_fid_stats(
                    feats_by_mode[full_arm],
                    feats_by_mode["selective_fused"],
                    mu_adm,
                    sigma_adm,
                    n_boot,
                    args.seed + bsz + 77,
                    ref_label=full_arm,
                )
                sf_stat["first_batch_max_pixel_diff"] = float(
                    np.abs(first_batch_imgs["selective_fused"] - first_batch_imgs[full_arm]).max()
                )
                selective_vs_full_fusion[f"selective_fused_vs_{full_arm}"] = sf_stat

        results["by_batch_size"][f"batch_{bsz}"] = {
            "replay_vs_released": replay_stats,
            "permutation_blocked_timing": perm_timing["summary"],
            "stream_timing": stream_timing_by_mode,
            "paired_fid_vs_released": fid_comparisons,
            "selective_vs_full_fusion": selective_vs_full_fusion,
        }

    return results


def _verify_native_checkpoint_shape(ckpt_path: str, model_name: str, img_size: int, vqgan_stride: int = 16):
    """Ensures checkpoint pos_embed matches native (img_size // vqgan_stride)^2 with no interpolation."""
    if not ckpt_path or not os.path.exists(ckpt_path):
        return
    ckpt = load_state(ckpt_path)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if "pos_embed" in sd:
        expected_tokens = (img_size // vqgan_stride) ** 2 + 1
        actual_tokens = sd["pos_embed"].shape[1]
        if actual_tokens != expected_tokens:
            raise ValueError(
                f"Refusing to interpolate pos_embed for {model_name} @ {img_size}x{img_size}: "
                f"checkpoint '{ckpt_path}' has {actual_tokens} pos_embed tokens, expected {expected_tokens}."
            )


def _build_lpd_runner(
    model_name: str,
    img_size: int,
    ckpt_path: str,
    vqgan_path: str,
    device: torch.device,
    dtype: torch.dtype,
):
    _verify_native_checkpoint_shape(ckpt_path, model_name, img_size, vqgan_stride=16)
    ns = argparse.Namespace(
        random_weights=False,
        trust_checkpoints=False,
        model=model_name,
        img_size=img_size,
        vqgan_stride=16,
        vqgan_vocab_size=16384,
        vqgan_path=vqgan_path,
        pretrained_ckpt=ckpt_path,
        class_num=1000,
        cfg=4.8 if img_size == 256 else 6.0,
        cfg_schedule="linear",
        temperature=1.0,
        top_k=0,
        top_p=1.0,
    )
    return RealLPDRunner(ns, device, dtype)


def _benchmark_lpd_configuration(
    runner: RealLPDRunner,
    label: str,
    steps: int,
    batch_sizes,
    kernels,
    iters: int,
    device: torch.device,
) -> dict:
    print(
        f"\n--- LPD Scaling Config: {label} (model={runner.args.model}, res={runner.args.img_size}, steps={steps}) ---"
    )
    out = {"model": runner.args.model, "img_size": runner.args.img_size, "steps": steps, "batches": {}}

    for bsz in batch_sizes:
        rows = []
        baseline_ms = None
        for kname in kernels:
            layout = (
                "consecutive"
                if kname == "cached_triton"
                else (
                    "direct_query" if kname in ("query_buffer_triton", "fused_query", "projection_fused") else "indexed"
                )
            )
            try:
                runner.sample_and_decode(bsz, steps, attn_impl=kname, cache_layout=layout, seed=42)
                sync_device(device)
                reset_peak_mem(device)

                t0 = time.perf_counter()
                for i in range(iters):
                    runner.sample_and_decode(bsz, steps, attn_impl=kname, cache_layout=layout, seed=100 + i)
                sync_device(device)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                ms_per_img = elapsed_ms / (bsz * iters)
                if kname == "baseline":
                    baseline_ms = ms_per_img
                speedup = (baseline_ms / ms_per_img) if baseline_ms else 1.0
                rec = {
                    "kernel": kname,
                    "ms_per_img": ms_per_img,
                    "imgs_per_sec": (bsz * iters * 1000.0) / max(elapsed_ms, 1e-9),
                    "speedup_vs_baseline": speedup,
                    "peak_mem_mb": get_peak_mem_mb(device),
                }
                rows.append(rec)
                print(
                    f"  B={bsz:2d} | {kname:<26} | {ms_per_img:8.3f} ms/img | "
                    f"{speedup:5.2f}x | peak={rec['peak_mem_mb']:.1f} MB"
                )
            except Exception as exc:
                rows.append({"kernel": kname, "error": f"{type(exc).__name__}: {exc}"})
                print(f"  B={bsz:2d} | {kname:<26} | SKIPPED ({type(exc).__name__}: {exc})")

        out["batches"][f"batch_{bsz}"] = rows
    return out


def run_lpd_scaling(args, device: torch.device, dtype: torch.dtype) -> dict:
    print("\nLPD scaling with native checkpoints")
    kernels = [
        "baseline",
        "split_cq_qq_unified_fixed",
        "split_cq_qq_triton",
        "query_buffer_triton",
        "fused_query",
        "projection_fused",
    ]
    batch_sizes = [1] if args.pilot else [1, 16]
    iters = _effective_iters(5, args.pilot)

    candidates = [
        ("lpd_l_256", "lpd_l", 256, 20, args.lpd_l_256_ckpt),
        ("lpd_xl_256", "lpd_xl", 256, 20, args.lpd_xl_256_ckpt),
        ("lpd_l_512", "lpd_l", 512, 48, args.lpd_l_512_ckpt),
        ("lpd_xl_512", "lpd_xl", 512, 48, args.lpd_xl_512_ckpt),
    ]

    native_runs = {}
    for key, model_name, img_size, steps, ckpt_path in candidates:
        has_ckpt = bool(ckpt_path) and os.path.exists(ckpt_path)
        if not has_ckpt:
            raise FileNotFoundError(ckpt_path)
        runner = _build_lpd_runner(model_name, img_size, ckpt_path, args.vqgan_path, device, dtype)
        native_runs[key] = _benchmark_lpd_configuration(
            runner, f"{key}_native", steps, batch_sizes, kernels, iters, device
        )
        native_runs[key]["ckpt_path"] = ckpt_path
        del runner

    comparisons = {}
    if "lpd_l_256" in native_runs and "lpd_xl_256" in native_runs:
        comparisons["model_size_at_256"] = {
            "lpd_l_256": native_runs["lpd_l_256"],
            "lpd_xl_256": native_runs["lpd_xl_256"],
        }
    if "lpd_l_512" in native_runs and "lpd_xl_512" in native_runs:
        comparisons["model_size_at_512"] = {
            "lpd_l_512": native_runs["lpd_l_512"],
            "lpd_xl_512": native_runs["lpd_xl_512"],
        }
    if "lpd_l_256" in native_runs and "lpd_l_512" in native_runs:
        comparisons["resolution_on_lpd_l"] = {
            "lpd_l_256": native_runs["lpd_l_256"],
            "lpd_l_512": native_runs["lpd_l_512"],
        }
    if "lpd_xl_256" in native_runs and "lpd_xl_512" in native_runs:
        comparisons["resolution_on_lpd_xl"] = {
            "lpd_xl_256": native_runs["lpd_xl_256"],
            "lpd_xl_512": native_runs["lpd_xl_512"],
        }

    return {
        "pos_embed_interpolation": False,
        "native_runs": native_runs,
        "comparisons": comparisons,
    }


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=int, choices=[16, 24])
    p.add_argument(
        "--pilot", action="store_true", help="Cap sample/iteration counts and use B=1 for quick local checks"
    )
    p.add_argument(
        "--tasks",
        nargs="+",
        default=["randar_fid_and_selective", "lpd_scale"],
        choices=["randar_fid_and_selective", "lpd_scale"],
        help="Subset of experiment groups to execute",
    )
    p.add_argument("--output_dir", type=str, default="./transfer_runs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)

    # RandAR arguments (aligned with the transfer study defaults)
    p.add_argument("--randar_config", type=str, default="configs/randar/randar_l_0.3b_llamagen.yaml")
    p.add_argument(
        "--randar_ckpt", type=str, default="RandAR/RandAR/model/randar_0.3b_llamagen_360k_bs_1024_lr_0.0004.safetensors"
    )
    p.add_argument("--randar_vq_ckpt", type=str, default="tokenizers/vq_ds16_c2i.pt")
    p.add_argument("--randar_steps", type=int, default=88)
    p.add_argument("--randar_cfg_scales", type=str, default="1.0,4.0")
    p.add_argument("--randar_fid_samples", type=int, default=50000)
    p.add_argument("--fid_stats_file", type=str, default="fid_stats/adm_in256_stats.npz")
    p.add_argument("--fid_bootstrap_samples", type=int, default=1000)
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument(
        "--include_hook_full_fusion",
        action="store_true",
        help="Also time the hook-based variant of the fused reader",
    )

    # LPD scaling arguments (native checkpoints only)
    p.add_argument("--vqgan_path", type=str, default="tokenizers/vq_ds16_c2i.pt")
    p.add_argument("--lpd_l_256_ckpt", type=str, default="models/lpd_l_256.pth")
    p.add_argument("--lpd_xl_256_ckpt", type=str, default="models/lpd_xl_256.pth")
    p.add_argument("--lpd_l_512_ckpt", type=str, default="models/lpd_l_512.pth")
    p.add_argument("--lpd_xl_512_ckpt", type=str, default="models/lpd_xl_512.pth")
    return p.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose a BF16-capable CUDA GPU")
    if "randar_fid_and_selective" in args.tasks:
        if not (RANDAR_ROOT / "RandAR/model/randar_gpt.py").is_file():
            raise FileNotFoundError("Set RANDAR_ROOT to the RandAR checkout")
        sys.path.insert(0, str(RANDAR_ROOT))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "transfer_summary.json"
    if out_path.exists():
        raise FileExistsError(f"{out_path} already exists. Choose a new output directory.")

    device = torch.device("cuda")
    if args.bf16:
        dtype = torch.bfloat16
    else:
        dtype = torch.float32

    print(f"Device={device} | Dtype={dtype} | Pilot={args.pilot} | Tasks={args.tasks}")
    summary = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0),
        "dtype": str(dtype),
        "pilot": args.pilot,
        "results": {},
    }

    if "randar_fid_and_selective" in args.tasks:
        summary["results"]["randar_fid_and_selective"] = run_randar(args, device, dtype)

    if "lpd_scale" in args.tasks:
        summary["results"]["lpd_scale"] = run_lpd_scaling(args, device, dtype)

    with out_path.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
