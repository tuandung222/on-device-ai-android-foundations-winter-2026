"""Benchmarking discipline: cold vs warm latency, thermal curves, and release gates."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from pydantic import BaseModel, Field


class ReleaseGateThresholds(BaseModel):
    """Thresholds enforced before approving a quantized artifact for Android rollout."""

    min_cosine_sim: float = Field(default=0.985, ge=0.0, le=1.0)
    max_kl_div: float = Field(default=0.05, ge=0.0)
    min_top1_agreement: float = Field(default=0.95, ge=0.0, le=1.0)
    max_size_mb: float = Field(default=50.0, gt=0.0)
    max_p95_latency_ms: float = Field(default=15.0, gt=0.0)


class ReleaseGateResult(BaseModel):
    passed: bool
    checks: dict[str, bool]
    metrics: dict[str, float]


def measure_cold_vs_warm_ort(
    onnx_path: Path,
    sample_input: np.ndarray,
    threads: int = 1,
    warmup: int = 5,
    runs: int = 30,
) -> dict[str, float]:
    """Separate cold session init + first call from warm steady-state p50/p95/p99 latency."""
    if runs <= 0 or threads <= 0:
        raise ValueError("runs and threads must be positive")
    t_cold0 = time.perf_counter()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    in_name = sess.get_inputs()[0].name
    sess.run(None, {in_name: sample_input})
    cold_init_first_ms = (time.perf_counter() - t_cold0) * 1e3

    for _ in range(warmup):
        sess.run(None, {in_name: sample_input})

    warm_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {in_name: sample_input})
        warm_ms.append((time.perf_counter() - t0) * 1e3)

    p50 = float(np.percentile(warm_ms, 50))
    p95 = float(np.percentile(warm_ms, 95))
    p99 = float(np.percentile(warm_ms, 99))
    return {
        "cold_init_plus_first_ms": round(cold_init_first_ms, 3),
        "warm_p50_ms": round(p50, 4),
        "warm_p95_ms": round(p95, 4),
        "warm_p99_ms": round(p99, 4),
        "cold_to_warm_ratio": round(cold_init_first_ms / p50, 1) if p50 > 0 else 0.0,
    }


def simulate_sustained_thermal_curve(
    burst_tps: float = 18.0,
    duration_sec: int = 300,
    throttle_onset_sec: int = 45,
    steady_ratio: float = 0.58,
    tau_sec: float = 40.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Reference thermal throttling curve contrasting burst vs sustained mobile throughput."""
    if burst_tps <= 0 or duration_sec <= 0 or tau_sec <= 0:
        raise ValueError("burst_tps, duration_sec, and tau_sec must be positive")
    if not (0.0 < steady_ratio <= 1.0):
        raise ValueError("steady_ratio must be in (0, 1]")

    times = np.arange(0, duration_sec + 1, dtype=np.float64)
    tps = np.full_like(times, fill_value=burst_tps)
    mask = times > throttle_onset_sec
    decay = np.exp(-(times[mask] - throttle_onset_sec) / tau_sec)
    tps[mask] = burst_tps * (steady_ratio + (1.0 - steady_ratio) * decay)

    burst_10s = float(np.mean(tps[times <= min(10, duration_sec)]))
    sustained_avg = float(np.mean(tps))
    sustained_p05 = float(np.percentile(tps, 5))
    drop_pct = ((burst_10s - sustained_p05) / burst_10s) * 100.0 if burst_10s > 0 else 0.0
    summary = {
        "duration_sec": float(duration_sec),
        "burst_10s_avg_tps": round(burst_10s, 2),
        "sustained_avg_tps": round(sustained_avg, 2),
        "sustained_p05_tps": round(sustained_p05, 2),
        "drop_burst_to_p05_pct": round(drop_pct, 1),
    }
    return times, tps, summary


def check_near_tie_margin_flip(
    fp32_logits: np.ndarray,
    quant_logits: np.ndarray,
) -> dict[str, float | int | bool]:
    """Detect whether quantization noise flipped a borderline top-1/top-2 decision."""
    r = np.asarray(fp32_logits, dtype=np.float64).ravel()
    q = np.asarray(quant_logits, dtype=np.float64).ravel()
    if r.size < 2 or r.shape != q.shape:
        raise ValueError(
            f"Expected matching logit vectors with at least 2 elements; got {r.shape} vs {q.shape}"
        )
    order_r = np.argsort(r)[::-1]
    top1_r, top2_r = int(order_r[0]), int(order_r[1])
    top1_q = int(np.argmax(q))
    margin_r = float(r[top1_r] - r[top2_r])
    norm_r = float(np.linalg.norm(r))
    norm_q = float(np.linalg.norm(q))
    if norm_r <= 1e-24 and norm_q <= 1e-24:
        cos = 1.0
    elif norm_r <= 1e-24 or norm_q <= 1e-24:
        cos = 0.0
    else:
        cos = float(np.dot(r, q) / (norm_r * norm_q))
    return {
        "fp32_top1": top1_r,
        "fp32_top2": top2_r,
        "fp32_margin": round(margin_r, 4),
        "quant_top1": top1_q,
        "flipped": top1_r != top1_q,
        "cosine_sim": round(cos, 6),
        "max_logit_err": round(float(np.max(np.abs(r - q))), 4),
    }


def evaluate_release_gate(
    cosine_sim: float,
    kl_div: float,
    top1_agreement: float,
    size_mb: float,
    p95_latency_ms: float,
    thresholds: ReleaseGateThresholds | None = None,
) -> ReleaseGateResult:
    """Evaluate a quantized candidate model against release gate thresholds."""
    th = thresholds or ReleaseGateThresholds()
    checks = {
        "cosine_sim": (math.isfinite(cosine_sim) and th.min_cosine_sim <= cosine_sim <= 1.0),
        "kl_div": math.isfinite(kl_div) and 0.0 <= kl_div <= th.max_kl_div,
        "top1_agreement": (
            math.isfinite(top1_agreement) and th.min_top1_agreement <= top1_agreement <= 1.0
        ),
        "size_mb": math.isfinite(size_mb) and 0.0 < size_mb <= th.max_size_mb,
        "p95_latency_ms": (
            math.isfinite(p95_latency_ms) and 0.0 < p95_latency_ms <= th.max_p95_latency_ms
        ),
    }
    metrics = {
        "cosine_sim": round(cosine_sim, 6) if math.isfinite(cosine_sim) else cosine_sim,
        "kl_div": round(kl_div, 6) if math.isfinite(kl_div) else kl_div,
        "top1_agreement": (
            round(top1_agreement, 4) if math.isfinite(top1_agreement) else top1_agreement
        ),
        "size_mb": round(size_mb, 4) if math.isfinite(size_mb) else size_mb,
        "p95_latency_ms": (
            round(p95_latency_ms, 4) if math.isfinite(p95_latency_ms) else p95_latency_ms
        ),
    }
    return ReleaseGateResult(passed=all(checks.values()), checks=checks, metrics=metrics)
