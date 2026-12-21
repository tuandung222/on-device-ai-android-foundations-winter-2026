"""Mini GQA attention decoder comparing naive, dynamic concat, and static ring KV-cache."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from edge_android.quantization import quantization_metrics, quantize_symmetric_int8
from edge_android.roofline import (
    MIB_BYTES,
    compute_embedding_share,
    compute_kv_cache_bytes,
    compute_weight_bytes,
)
from edge_android.specs import SMOL_MODEL_SPECS


@dataclass(frozen=True)
class MiniAttentionWeights:
    d_model: int
    n_q_heads: int
    n_kv_heads: int
    d_head: int
    w_q: np.ndarray
    w_k: np.ndarray
    w_v: np.ndarray
    w_o: np.ndarray


def init_mini_gqa_weights(
    d_model: int = 64,
    n_q_heads: int = 8,
    n_kv_heads: int = 2,
    seed: int = 42,
) -> MiniAttentionWeights:
    """Create deterministic GQA projection weights."""
    if d_model % n_q_heads != 0 or n_q_heads % n_kv_heads != 0:
        raise ValueError("Invalid GQA head configuration")
    d_head = d_model // n_q_heads
    kv_dim = n_kv_heads * d_head
    rng = np.random.default_rng(seed)
    scale = 1.0 / math.sqrt(d_model)
    return MiniAttentionWeights(
        d_model=d_model,
        n_q_heads=n_q_heads,
        n_kv_heads=n_kv_heads,
        d_head=d_head,
        w_q=rng.normal(0.0, scale, size=(d_model, d_model)).astype(np.float32),
        w_k=rng.normal(0.0, scale, size=(d_model, kv_dim)).astype(np.float32),
        w_v=rng.normal(0.0, scale, size=(d_model, kv_dim)).astype(np.float32),
        w_o=rng.normal(0.0, scale, size=(d_model, d_model)).astype(np.float32),
    )


def _causal_gqa_attention(
    q_step: np.ndarray,
    k_hist: np.ndarray,
    v_hist: np.ndarray,
    w: MiniAttentionWeights,
) -> np.ndarray:
    """Single-token causal GQA attention: ``q_step`` is ``[n_q, d_head]``."""
    group = w.n_q_heads // w.n_kv_heads
    k_rep = np.repeat(k_hist, repeats=group, axis=1)  # [t, n_q, d_head]
    v_rep = np.repeat(v_hist, repeats=group, axis=1)
    scores = np.einsum("hd,thd->ht", q_step, k_rep) / math.sqrt(float(w.d_head))
    scores -= np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    ctx = np.einsum("ht,thd->hd", probs, v_rep).reshape(w.d_model)
    return ctx @ w.w_o


def decode_naive_recompute(
    tokens_emb: np.ndarray,
    w: MiniAttentionWeights,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Baseline O(S^2) decode recomputing K/V projections over the entire prefix."""
    seq_len = tokens_emb.shape[0]
    outputs = np.empty((seq_len, w.d_model), dtype=np.float32)
    kv_proj_count = 0
    for step in range(seq_len):
        prefix = tokens_emb[: step + 1]
        k_hist = (prefix @ w.w_k).reshape(step + 1, w.n_kv_heads, w.d_head)
        v_hist = (prefix @ w.w_v).reshape(step + 1, w.n_kv_heads, w.d_head)
        kv_proj_count += step + 1
        q_step = (tokens_emb[step] @ w.w_q).reshape(w.n_q_heads, w.d_head)
        outputs[step] = _causal_gqa_attention(q_step, k_hist, v_hist, w)
    return outputs, {"kv_proj_count": kv_proj_count, "alloc_count": 2 * seq_len, "bytes_copied": 0}


def decode_dynamic_concat_kv(
    tokens_emb: np.ndarray,
    w: MiniAttentionWeights,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Decode using dynamic np.concatenate each step (causes repeated reallocations)."""
    seq_len = tokens_emb.shape[0]
    outputs = np.empty((seq_len, w.d_model), dtype=np.float32)
    k_cache: np.ndarray | None = None
    v_cache: np.ndarray | None = None
    alloc_count = 0
    bytes_copied = 0
    for step in range(seq_len):
        x = tokens_emb[step]
        q_step = (x @ w.w_q).reshape(w.n_q_heads, w.d_head)
        k_new = (x @ w.w_k).reshape(1, w.n_kv_heads, w.d_head)
        v_new = (x @ w.w_v).reshape(1, w.n_kv_heads, w.d_head)
        if k_cache is None:
            k_cache = k_new.copy()
            v_cache = v_new.copy()
            bytes_copied += int(k_new.nbytes + v_new.nbytes)
        else:
            bytes_copied += int(k_cache.nbytes + v_cache.nbytes + k_new.nbytes + v_new.nbytes)
            k_cache = np.concatenate([k_cache, k_new], axis=0)
            v_cache = np.concatenate([v_cache, v_new], axis=0)
        alloc_count += 2
        outputs[step] = _causal_gqa_attention(q_step, k_cache, v_cache, w)
    return outputs, {
        "kv_proj_count": seq_len,
        "alloc_count": alloc_count,
        "bytes_copied": bytes_copied,
    }


def decode_static_ring_kv(
    tokens_emb: np.ndarray,
    w: MiniAttentionWeights,
    max_seq_len: int,
    attention_sinks: int = 0,
    quantize_kv_int8: bool = False,
) -> tuple[np.ndarray, dict[str, object]]:
    """Pre-allocated static KV ring-buffer with chronological wrap-around & attention sinks.

    When ``step >= max_seq_len``, slots ``[0, attention_sinks)`` remain pinned for initial
    sink tokens (Xiao et al., ICLR 2024) while ``[attention_sinks, max_seq_len)`` rotates in
    strict FIFO chronological order.
    """
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive")
    if attention_sinks < 0 or attention_sinks >= max_seq_len:
        raise ValueError(f"attention_sinks ({attention_sinks}) must be in [0, {max_seq_len})")

    seq_len = tokens_emb.shape[0]
    outputs = np.empty((seq_len, w.d_model), dtype=np.float32)
    dtype = np.int8 if quantize_kv_int8 else np.float32
    k_buf = np.zeros((max_seq_len, w.n_kv_heads, w.d_head), dtype=dtype)
    v_buf = np.zeros((max_seq_len, w.n_kv_heads, w.d_head), dtype=dtype)
    k_scales: np.ndarray | None = None
    v_scales: np.ndarray | None = None
    if quantize_kv_int8:
        k_scales = np.ones((max_seq_len, w.n_kv_heads), dtype=np.float16)
        v_scales = np.ones((max_seq_len, w.n_kv_heads), dtype=np.float16)
    alloc_count = 4 if quantize_kv_int8 else 2

    ring_len = max_seq_len - attention_sinks
    ring_write = 0
    retained_positions: list[int] = []
    evictions = 0

    for step in range(seq_len):
        if step < max_seq_len:
            slot = step
            retained_positions.append(step)
        else:
            slot = attention_sinks + ring_write
            ring_write = (ring_write + 1) % ring_len
            retained_positions.pop(attention_sinks)
            retained_positions.append(step)
            evictions += 1

        x = tokens_emb[step]
        q_step = (x @ w.w_q).reshape(w.n_q_heads, w.d_head)
        k_new = (x @ w.w_k).reshape(w.n_kv_heads, w.d_head)
        v_new = (x @ w.w_v).reshape(w.n_kv_heads, w.d_head)

        if quantize_kv_int8 and k_scales is not None and v_scales is not None:
            kq, ks, _ = quantize_symmetric_int8(k_new, per_channel_axis=0, eps=1e-4)
            vq, vs, _ = quantize_symmetric_int8(v_new, per_channel_axis=0, eps=1e-4)
            k_buf[slot] = kq
            v_buf[slot] = vq
            k_scales[slot] = ks.reshape(w.n_kv_heads).astype(np.float16)
            v_scales[slot] = vs.reshape(w.n_kv_heads).astype(np.float16)
        else:
            k_buf[slot] = k_new
            v_buf[slot] = v_new

        if step < max_seq_len:
            order = slice(0, step + 1)
        else:
            tail_start = attention_sinks + ring_write
            idx = (
                list(range(attention_sinks))
                + list(range(tail_start, max_seq_len))
                + list(range(attention_sinks, tail_start))
            )
            order = idx  # type: ignore[assignment]

        if quantize_kv_int8 and k_scales is not None and v_scales is not None:
            k_hist = (
                k_buf[order].astype(np.float32) * k_scales[order].astype(np.float32)[:, :, None]
            )
            v_hist = (
                v_buf[order].astype(np.float32) * v_scales[order].astype(np.float32)[:, :, None]
            )
        else:
            k_hist = k_buf[order]
            v_hist = v_buf[order]

        outputs[step] = _causal_gqa_attention(q_step, k_hist, v_hist, w)

    cache_bytes = int(k_buf.nbytes + v_buf.nbytes)
    if k_scales is not None and v_scales is not None:
        cache_bytes += int(k_scales.nbytes + v_scales.nbytes)
    return outputs, {
        "kv_proj_count": seq_len,
        "alloc_count": alloc_count,
        "bytes_copied": 0,
        "buffer_bytes": cache_bytes,
        "evictions": evictions,
        "retained_positions": retained_positions,
    }


def benchmark_kv_strategies(seq_len: int = 96, seed: int = 42) -> dict[str, object]:
    """Compare latency, allocations, copies, and numerical parity of 4 decode paths."""
    rng = np.random.default_rng(seed)
    w = init_mini_gqa_weights(d_model=64, n_q_heads=8, n_kv_heads=2, seed=seed)
    tokens_emb = rng.normal(0.0, 1.0, size=(seq_len, w.d_model)).astype(np.float32)

    t0 = time.perf_counter()
    out_naive, meta_naive = decode_naive_recompute(tokens_emb, w)
    ms_naive = (time.perf_counter() - t0) * 1e3

    t1 = time.perf_counter()
    out_dyn, meta_dyn = decode_dynamic_concat_kv(tokens_emb, w)
    ms_dyn = (time.perf_counter() - t1) * 1e3

    t2 = time.perf_counter()
    out_stat, meta_stat = decode_static_ring_kv(tokens_emb, w, max_seq_len=seq_len)
    ms_stat = (time.perf_counter() - t2) * 1e3

    t3 = time.perf_counter()
    out_int8, meta_int8 = decode_static_ring_kv(
        tokens_emb, w, max_seq_len=seq_len, quantize_kv_int8=True
    )
    ms_int8 = (time.perf_counter() - t3) * 1e3

    dyn_diff = float(np.max(np.abs(out_dyn - out_naive)))
    stat_diff = float(np.max(np.abs(out_stat - out_naive)))
    int8_metrics = quantization_metrics(out_naive, out_int8)
    fp32_buf_bytes = int(meta_stat["buffer_bytes"])
    fp16_equiv_bytes = fp32_buf_bytes // 2
    int8_buf_bytes = int(meta_int8["buffer_bytes"])

    return {
        "seq_len": seq_len,
        "naive": {"ms": round(ms_naive, 3), **meta_naive},
        "dynamic_concat": {
            "ms": round(ms_dyn, 3),
            "max_abs_diff": dyn_diff,
            **meta_dyn,
        },
        "static_fp32": {
            "ms": round(ms_stat, 3),
            "max_abs_diff": stat_diff,
            "speedup_vs_naive": round(ms_naive / ms_stat, 2) if ms_stat > 0 else 0.0,
            **meta_stat,
        },
        "static_int8": {
            "ms": round(ms_int8, 3),
            "memory_ratio_vs_fp32": round(int8_buf_bytes / fp32_buf_bytes, 4),
            "memory_ratio_vs_fp16": round(int8_buf_bytes / fp16_equiv_bytes, 4),
            **int8_metrics,
            **meta_int8,
        },
    }


def build_slm_kv_comparison_table(
    seq_lengths: tuple[int, ...] = (512, 2048, 4096),
) -> list[dict[str, float | str]]:
    """Compute weight MiB (INT4 g=64), embedding share %, and KV-cache MiB across models."""
    rows: list[dict[str, float | str]] = []
    for name, spec in SMOL_MODEL_SPECS.items():
        w_mib = compute_weight_bytes(spec, weight_bits=4, group_size=64) / MIB_BYTES
        _, embed_ratio = compute_embedding_share(spec)
        row: dict[str, float | str] = {
            "model": name,
            "vocab_size": float(spec.vocab_size),
            "embed_share_pct": round(embed_ratio * 100.0, 1),
            "weight_int4_g64_mib": round(w_mib, 1),
            "n_kv_heads": float(spec.num_key_value_heads),
            "sliding_window": float(spec.sliding_window or 0),
        }
        for s_len in seq_lengths:
            kv_fp16 = compute_kv_cache_bytes(spec, seq_len=s_len, kv_bits=16) / MIB_BYTES
            kv_int8 = compute_kv_cache_bytes(spec, seq_len=s_len, kv_bits=8) / MIB_BYTES
            row[f"kv_fp16_{s_len}_mib"] = round(kv_fp16, 1)
            row[f"kv_int8_{s_len}_mib"] = round(kv_int8, 1)
        rows.append(row)
    return rows
