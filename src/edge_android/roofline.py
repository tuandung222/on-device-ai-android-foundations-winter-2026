"""Consistent Roofline, weight footprint, and KV-cache modeling for mobile SoCs."""

from __future__ import annotations

from edge_android.specs import DeviceProfile, ModelSpec

MIB_BYTES = 1024.0**2


def effective_bits_per_weight(
    weight_bits: int,
    group_size: int | None = None,
    has_zero_point: bool = False,
) -> float:
    """Compute effective storage bits per weight including group-wise scale/zp overhead."""
    if weight_bits <= 0:
        raise ValueError("weight_bits must be positive")
    if group_size is not None:
        if group_size <= 0:
            raise ValueError("group_size must be positive")
        # Assume one FP16 (16-bit) scale factor per group; optional zero-point adds weight_bits.
        overhead_bits = 16.0 + (float(weight_bits) if has_zero_point else 0.0)
        return float(weight_bits) + (overhead_bits / float(group_size))
    return float(weight_bits)


def compute_weight_bytes(
    spec: ModelSpec,
    weight_bits: int = 4,
    group_size: int | None = 64,
    has_zero_point: bool = False,
) -> int:
    """Return total quantized weight storage size in bytes (uniform quantization estimate)."""
    bits = effective_bits_per_weight(
        weight_bits,
        group_size=group_size if weight_bits < 8 else None,
        has_zero_point=has_zero_point,
    )
    return int(round(spec.total_params * bits / 8.0))


def compute_embedding_share(spec: ModelSpec) -> tuple[int, float]:
    """Return ``(embedding_params, fraction_of_total)`` for token embeddings."""
    embed_params = spec.embedding_params
    ratio = embed_params / float(spec.total_params)
    return embed_params, ratio


def compute_kv_cache_bytes(
    spec: ModelSpec,
    seq_len: int,
    kv_bits: int = 16,
    use_sliding_window: bool = True,
) -> int:
    """Return KV-cache size in bytes for batch size B=1 at context length ``seq_len``."""
    if seq_len < 0:
        raise ValueError("seq_len must be non-negative")
    if kv_bits <= 0:
        raise ValueError("kv_bits must be positive")
    bytes_per_elem = kv_bits / 8.0
    per_token_per_layer = 2 * spec.num_key_value_heads * spec.head_dim * bytes_per_elem

    if use_sliding_window and spec.sliding_window is not None:
        global_len = seq_len
        local_len = min(seq_len, spec.sliding_window)
        total = (
            spec.global_attention_layers * global_len + spec.local_attention_layers * local_len
        ) * per_token_per_layer
    else:
        total = spec.num_hidden_layers * seq_len * per_token_per_layer

    return int(round(total))


def arithmetic_intensity_matmul(
    m: int,
    k: int,
    n: int,
    bytes_per_weight: float = 2.0,
    bytes_per_act: float = 2.0,
) -> float:
    """Compute theoretical arithmetic intensity (FLOPs/byte) for ``[M, K] @ [K, N]``."""
    if min(m, k, n) <= 0:
        raise ValueError("Matrix dimensions must be positive")
    flops = 2.0 * m * k * n
    bytes_moved = (m * k * bytes_per_act) + (k * n * bytes_per_weight) + (m * n * bytes_per_act)
    return flops / bytes_moved


def estimate_roofline_metrics(
    spec: ModelSpec,
    device: DeviceProfile,
    seq_len: int = 512,
    weight_bits: int = 4,
    kv_bits: int = 16,
    group_size: int | None = 64,
    has_zero_point: bool = False,
) -> dict[str, float | str]:
    """Estimate decode ceiling (tok/s) and prefill latency (ms) with self-consistent bounds."""
    if seq_len <= 0:
        raise ValueError("seq_len must be positive for Roofline estimation")

    weight_bytes = compute_weight_bytes(
        spec, weight_bits=weight_bits, group_size=group_size, has_zero_point=has_zero_point
    )
    kv_bytes = compute_kv_cache_bytes(spec, seq_len=seq_len, kv_bits=kv_bits)
    # Exclude duplicate input-embedding table traffic if untied (LM head only runs at decode).
    eff_weight_bytes = (
        weight_bytes
        if spec.tied_embeddings
        else int(
            round(
                weight_bytes
                * (
                    (spec.non_embedding_params + spec.vocab_size * spec.hidden_size)
                    / spec.total_params
                )
            )
        )
    )
    decode_bytes = eff_weight_bytes + kv_bytes

    peak_flops = device.peak_compute_tflops * 1e12
    peak_bw_bps = device.peak_bw_gbps * 1e9
    eff_bw_bps = device.effective_decode_bw_gbps * 1e9
    peak_ridge_point = peak_flops / peak_bw_bps
    effective_ridge_point = peak_flops / eff_bw_bps

    eff_bpw = effective_bits_per_weight(
        weight_bits,
        group_size=group_size if weight_bits < 8 else None,
        has_zero_point=has_zero_point,
    )
    # Input embedding is a 0-FLOP gather; LM head projects only the final token during prefill.
    lm_head_params = spec.vocab_size * spec.hidden_size
    decode_flops = 2.0 * (spec.non_embedding_params + lm_head_params)
    # Add quadratic QK^T + AV attention FLOPs across all layers (accounting for sliding window).
    q_dim = spec.num_attention_heads * spec.head_dim
    if spec.sliding_window is not None:
        attn_flops = (
            4.0
            * q_dim
            * (
                spec.global_attention_layers * (seq_len**2)
                + spec.local_attention_layers * seq_len * min(seq_len, spec.sliding_window)
            )
        )
    else:
        attn_flops = 4.0 * spec.num_hidden_layers * (seq_len**2) * q_dim
    prefill_flops = (
        (2.0 * spec.non_embedding_params * seq_len) + (2.0 * lm_head_params) + attn_flops
    )

    # Model-level arithmetic intensity consistent with compute_sec vs bw_sec on effective BW.
    decode_ai = decode_flops / float(decode_bytes)
    prefill_bytes = float(eff_weight_bytes + kv_bytes)
    prefill_ai = prefill_flops / prefill_bytes

    bw_tps = eff_bw_bps / float(decode_bytes)
    compute_tps = peak_flops / decode_flops
    decode_tps_ceiling = min(bw_tps, compute_tps)
    decode_bound_type = "compute-bound" if decode_ai >= effective_ridge_point else "memory-bound"

    prefill_bw_sec = prefill_bytes / eff_bw_bps
    prefill_compute_sec = prefill_flops / peak_flops
    prefill_ttft_ms = max(prefill_bw_sec, prefill_compute_sec) * 1e3
    prefill_bound_type = (
        "compute-bound" if prefill_compute_sec >= prefill_bw_sec else "memory-bound"
    )

    return {
        "model": spec.name,
        "device": device.id,
        "seq_len": float(seq_len),
        "weight_bits": float(weight_bits),
        "kv_bits": float(kv_bits),
        "effective_bpw": round(eff_bpw, 3),
        "weight_mib": round(weight_bytes / MIB_BYTES, 2),
        "kv_mib": round(kv_bytes / MIB_BYTES, 2),
        "ridge_point_flops_per_byte": round(peak_ridge_point, 2),
        "effective_ridge_point": round(effective_ridge_point, 2),
        "decode_ai": round(decode_ai, 2),
        "prefill_ai": round(prefill_ai, 2),
        "decode_bound_type": decode_bound_type,
        "prefill_bound_type": prefill_bound_type,
        "decode_tps_ceiling": round(decode_tps_ceiling, 2),
        "prefill_ttft_ms_est": round(prefill_ttft_ms, 2),
    }
