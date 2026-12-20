"""From-scratch quantization primitives, SmoothQuant demo, and ORT PTQ helpers."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process


def quantize_symmetric_int8(
    x: np.ndarray,
    per_channel_axis: int | None = None,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric signed INT8 quantization in ``[-127, 127]``."""
    arr = np.asarray(x, dtype=np.float32)
    if per_channel_axis is None:
        max_abs = float(np.max(np.abs(arr)))
        scale = np.array(max(max_abs / 127.0, eps), dtype=np.float32)
    else:
        reduce_axes = tuple(i for i in range(arr.ndim) if i != per_channel_axis)
        max_abs = np.max(np.abs(arr), axis=reduce_axes, keepdims=True)
        scale = np.maximum(max_abs / 127.0, eps).astype(np.float32)

    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    deq = q.astype(np.float32) * scale
    return q, scale, deq


def quantize_asymmetric_uint8(
    x: np.ndarray,
    per_channel_axis: int | None = None,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Affine asymmetric UINT8 quantization in ``[0, 255]``."""
    arr = np.asarray(x, dtype=np.float32)
    if per_channel_axis is None:
        x_min = np.minimum(np.min(arr), 0.0)
        x_max = np.maximum(np.max(arr), 0.0)
    else:
        reduce_axes = tuple(i for i in range(arr.ndim) if i != per_channel_axis)
        x_min = np.minimum(np.min(arr, axis=reduce_axes, keepdims=True), 0.0)
        x_max = np.maximum(np.max(arr, axis=reduce_axes, keepdims=True), 0.0)

    scale = np.maximum((x_max - x_min) / 255.0, eps).astype(np.float32)
    zero_point = np.clip(np.round(-x_min / scale), 0, 255).astype(np.int32)
    q = np.clip(np.round(arr / scale) + zero_point, 0, 255).astype(np.uint8)
    deq = (q.astype(np.float32) - zero_point.astype(np.float32)) * scale
    return q, scale, zero_point, deq


def quantize_groupwise_int4(
    w: np.ndarray,
    group_size: int = 64,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Symmetric group-wise INT4 quantization ``[-7, 7]`` for 2D weight matrix ``[out, in]``."""
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("Expected 2D weight matrix [out_features, in_features]")
    out_dim, in_dim = arr.shape
    if group_size <= 0 or in_dim % group_size != 0:
        raise ValueError(f"in_dim ({in_dim}) must be divisible by group_size ({group_size})")

    grouped = arr.reshape(out_dim, in_dim // group_size, group_size)
    max_abs = np.max(np.abs(grouped), axis=-1, keepdims=True)
    scales_fp16 = np.maximum(max_abs / 7.0, eps).astype(np.float16)
    scales_fp32 = scales_fp16.astype(np.float32)
    q = np.clip(np.round(grouped / scales_fp32), -7, 7).astype(np.int8)
    deq = (q.astype(np.float32) * scales_fp32).reshape(out_dim, in_dim)
    eff_bpw = 4.0 + (16.0 / float(group_size))
    return q.reshape(out_dim, in_dim), scales_fp16.squeeze(-1), deq, eff_bpw


def integer_only_matmul_int8(a_fp32: np.ndarray, b_fp32: np.ndarray) -> dict[str, object]:
    """Compute ``A @ B`` using symmetric INT8 inputs and an explicit INT32 accumulator."""
    a_q, s_a, _ = quantize_symmetric_int8(a_fp32)
    b_q, s_b, _ = quantize_symmetric_int8(b_fp32)
    acc_int32 = a_q.astype(np.int32) @ b_q.astype(np.int32)
    multiplier = float(s_a) * float(s_b)
    y_int = acc_int32.astype(np.float32) * multiplier
    y_fp32 = np.asarray(a_fp32, dtype=np.float32) @ np.asarray(b_fp32, dtype=np.float32)
    metrics = quantization_metrics(y_fp32, y_int)
    return {
        "y_int": y_int,
        "y_fp32": y_fp32,
        "acc_dtype": str(acc_int32.dtype),
        "acc_max_abs": int(np.max(np.abs(acc_int32))),
        "multiplier": multiplier,
        **metrics,
    }


def apply_smoothquant_transform(
    x: np.ndarray,
    w: np.ndarray,
    alpha: float = 0.5,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Migrate activation quantization difficulty into weights via per-channel smoothing."""
    x_arr = np.asarray(x, dtype=np.float32)
    w_arr = np.asarray(w, dtype=np.float32)
    max_x = np.maximum(np.max(np.abs(x_arr), axis=0), eps)
    max_w = np.maximum(np.max(np.abs(w_arr), axis=0), eps)
    smooth = np.power(max_x, alpha) / np.power(max_w, 1.0 - alpha)
    smooth = np.maximum(smooth, eps).astype(np.float32)
    x_hat = x_arr / smooth[None, :]
    w_hat = w_arr * smooth[None, :]
    return x_hat, w_hat, smooth


def quantization_metrics(ref: np.ndarray, approx: np.ndarray) -> dict[str, float]:
    """Compute SQNR (dB), cosine similarity, MSE, and max absolute error."""
    r = np.asarray(ref, dtype=np.float64).ravel()
    a = np.asarray(approx, dtype=np.float64).ravel()
    err = r - a
    mse = float(np.mean(err**2))
    sig_pow = float(np.mean(r**2))
    if mse <= 1e-24:
        sqnr_db = 120.0
    elif sig_pow <= 1e-24:
        sqnr_db = 0.0
    else:
        sqnr_db = 10.0 * math.log10(sig_pow / mse)
    denom = float(np.linalg.norm(r) * np.linalg.norm(a))
    cosine = float(np.dot(r, a) / denom) if denom > 1e-24 else 1.0
    return {
        "sqnr_db": round(sqnr_db, 2),
        "cosine_sim": round(cosine, 6),
        "mse": round(mse, 8),
        "max_abs_err": round(float(np.max(np.abs(err))), 6),
    }


def logit_kl_divergence(ref_logits: np.ndarray, quant_logits: np.ndarray) -> float:
    """Numerically stable ``KL(softmax(ref) || softmax(quant))`` averaged over batch."""
    r = np.asarray(ref_logits, dtype=np.float64)
    q = np.asarray(quant_logits, dtype=np.float64)
    if r.ndim == 1:
        r = r[None, :]
        q = q[None, :]
    r_shift = r - np.max(r, axis=-1, keepdims=True)
    q_shift = q - np.max(q, axis=-1, keepdims=True)
    log_p = r_shift - np.log(np.sum(np.exp(r_shift), axis=-1, keepdims=True))
    log_q = q_shift - np.log(np.sum(np.exp(q_shift), axis=-1, keepdims=True))
    p = np.exp(log_p)
    kl = np.sum(p * (log_p - log_q), axis=-1)
    return float(np.mean(np.maximum(kl, 0.0)))


def benchmark_smoothquant_w8a8(
    seed: int = 42,
    alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> list[dict[str, float]]:
    """Sweep SmoothQuant alpha on a matrix with severe activation outlier channels."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(32, 64)).astype(np.float32)
    x[:, 3] *= 28.0
    x[:, 19] *= 24.0
    w = rng.normal(0.0, 0.12, size=(64, 64)).astype(np.float32)
    y_ref = x @ w.T

    rows: list[dict[str, float]] = []
    for alpha in alphas:
        x_hat, w_hat, _ = apply_smoothquant_transform(x, w, alpha=alpha)
        _, _, x_deq = quantize_symmetric_int8(x_hat, per_channel_axis=None)
        _, _, w_deq = quantize_symmetric_int8(w_hat, per_channel_axis=0)
        y_q = x_deq @ w_deq.T
        m = quantization_metrics(y_ref, y_q)
        rows.append({"alpha": alpha, **m})
    return rows


class _ArrayCalibrationReader(CalibrationDataReader):
    def __init__(self, input_name: str, samples: list[np.ndarray]) -> None:
        self._iter = iter([{input_name: s} for s in samples])

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)


def quantize_onnx_static_qdq(
    fp32_path: Path,
    qdq_path: Path,
    calib_inputs: list[np.ndarray],
) -> Path:
    """Pre-process and apply static INT8 QDQ post-training quantization."""
    pre_path = qdq_path.with_suffix(".pre.onnx")
    quant_pre_process(str(fp32_path), str(pre_path), skip_symbolic_shape=True)
    sess = ort.InferenceSession(str(pre_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    reader = _ArrayCalibrationReader(input_name, calib_inputs)
    quantize_static(
        model_input=str(pre_path),
        model_output=str(qdq_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    pre_path.unlink(missing_ok=True)
    return qdq_path


def quantize_onnx_dynamic_uint8(fp32_path: Path, dyn_path: Path) -> Path:
    """Apply dynamic UINT8 weight quantization (suited to MatMul/MLP models)."""
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(dyn_path),
        weight_type=QuantType.QUInt8,
    )
    return dyn_path


def evaluate_onnx_parity(
    fp32_path: Path,
    quant_path: Path,
    eval_inputs: list[np.ndarray],
    warmup: int = 3,
    runs: int = 20,
) -> dict[str, float]:
    """Compare size, output quality parity, and median CPU latency of quantized vs FP32."""
    fp32_sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    quant_sess = ort.InferenceSession(str(quant_path), providers=["CPUExecutionProvider"])
    in_name = fp32_sess.get_inputs()[0].name

    cosines: list[float] = []
    kls: list[float] = []
    agreements = 0
    for sample in eval_inputs:
        ref = fp32_sess.run(None, {in_name: sample})[0]
        qout = quant_sess.run(None, {in_name: sample})[0]
        cosines.append(quantization_metrics(ref, qout)["cosine_sim"])
        kls.append(logit_kl_divergence(ref, qout))
        if int(np.argmax(ref)) == int(np.argmax(qout)):
            agreements += 1

    probe = eval_inputs[0]
    for _ in range(warmup):
        fp32_sess.run(None, {in_name: probe})
        quant_sess.run(None, {in_name: probe})

    fp32_times: list[float] = []
    quant_times: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fp32_sess.run(None, {in_name: probe})
        fp32_times.append((time.perf_counter() - t0) * 1e3)
        t1 = time.perf_counter()
        quant_sess.run(None, {in_name: probe})
        quant_times.append((time.perf_counter() - t1) * 1e3)

    fp32_kb = fp32_path.stat().st_size / 1024.0
    quant_kb = quant_path.stat().st_size / 1024.0
    return {
        "fp32_kb": round(fp32_kb, 2),
        "quant_kb": round(quant_kb, 2),
        "compression_ratio": round(fp32_kb / quant_kb, 3) if quant_kb > 0 else 0.0,
        "mean_cosine_sim": round(float(np.mean(cosines)), 6),
        "mean_kl_div": round(float(np.mean(kls)), 6),
        "top1_agreement": round(agreements / float(len(eval_inputs)), 4),
        "fp32_median_ms": round(float(np.median(fp32_times)), 4),
        "quant_median_ms": round(float(np.median(quant_times)), 4),
    }
