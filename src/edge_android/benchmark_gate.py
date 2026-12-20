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
    warmup: int = 5,
    runs: int = 30,
) -> dict[str, float]:
    """Separate cold session init + first call from warm steady-state p50/p95/p99 latency."""
    t_cold0 = time.perf_counter()
    opts = ort.SessionOptions()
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
    """Analytical thermal throttling curve contrasting burst vs sustained mobile throughput."""
    times = np.arange(0, duration_sec + 1, dtype=np.float64)
    tps = np.full_like(times, fill_value=burst_tps)
    mask = times > throttle_onset_sec
    decay = np.exp(-(times[mask] - throttle_onset_sec) / tau_sec)
    tps[mask] = burst_tps * (steady_ratio + (1.0 - steady_ratio) * decay)

    burst_10s = float(np.mean(tps[times <= 10]))
    sustained_avg = float(np.mean(tps))
    sustained_p05 = float(np.percentile(tps, 5))
    drop_pct = ((burst_10s - sustained_p05) / burst_10s) * 100.0 if burst_10s > 0 else 0.0
    summary = {
        "burst_10s_avg_tps": round(burst_10s, 2),
        "sustained_300s_avg_tps": round(sustained_avg, 2),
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
    order_r = np.argsort(r)[::-1]
    top1_r, top2_r = int(order_r[0]), int(order_r[1])
    top1_q = int(np.argmax(q))
    margin_r = float(r[top1_r] - r[top2_r])
    denom = float(np.linalg.norm(r) * np.linalg.norm(q))
    cos = float(np.dot(r, q) / denom) if denom > 1e-24 else 1.0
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
        "cosine_sim": cosine_sim >= th.min_cosine_sim and not math.isnan(cosine_sim),
        "kl_div": kl_div <= th.max_kl_div and not math.isnan(kl_div),
        "top1_agreement": top1_agreement >= th.min_top1_agreement,
        "size_mb": size_mb <= th.max_size_mb,
        "p95_latency_ms": p95_latency_ms <= th.max_p95_latency_ms,
    }
    metrics = {
        "cosine_sim": round(cosine_sim, 6),
        "kl_div": round(kl_div, 6),
        "top1_agreement": round(top1_agreement, 4),
        "size_mb": round(size_mb, 4),
        "p95_latency_ms": round(p95_latency_ms, 4),
    }
    return ReleaseGateResult(passed=all(checks.values()), checks=checks, metrics=metrics)
