"""From-scratch quantization primitives, asymmetric cross-terms, SmoothQuant & ORT PTQ."""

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


def _normalize_axis(axis: int, ndim: int) -> int:
    if axis < -ndim or axis >= ndim:
        raise ValueError(f"per_channel_axis {axis} out of range for ndim={ndim}")
    return axis % ndim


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
        axis = _normalize_axis(per_channel_axis, arr.ndim)
        reduce_axes = tuple(i for i in range(arr.ndim) if i != axis)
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
        axis = _normalize_axis(per_channel_axis, arr.ndim)
        reduce_axes = tuple(i for i in range(arr.ndim) if i != axis)
        x_min = np.minimum(np.min(arr, axis=reduce_axes, keepdims=True), 0.0)
        x_max = np.maximum(np.max(arr, axis=reduce_axes, keepdims=True), 0.0)

    scale = np.maximum((x_max - x_min) / 255.0, eps).astype(np.float32)
    zero_point = np.clip(np.round(-x_min / scale), 0, 255).astype(np.uint8)
    q = np.clip(np.round(arr / scale) + zero_point.astype(np.float32), 0, 255).astype(np.uint8)
    deq = (q.astype(np.float32) - zero_point.astype(np.float32)) * scale
    return q, scale, zero_point, deq


def quantize_groupwise_int4(
    w: np.ndarray,
    group_size: int = 64,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Symmetric group-wise INT4 quantization ``[-7, 7]`` for 2D weight matrix ``[out, in]``.

    Note: clamps FP16 scale floor to normal FP16 min (``~6.10e-5``) to avoid underflow to
    ``0.0`` and divide-by-zero / ``NaN`` casts on zero-valued groups. Returns unpacked ``int8``
    values representing bit-packed 4-bit storage at ``4 + 16/group_size`` effective bpw.
    """
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("Expected 2D weight matrix [out_features, in_features]")
    out_dim, in_dim = arr.shape
    if group_size <= 0 or in_dim % group_size != 0:
        raise ValueError(f"in_dim ({in_dim}) must be divisible by group_size ({group_size})")

    fp16_min = float(np.finfo(np.float16).tiny)
    scale_floor = max(float(eps), fp16_min)
    grouped = arr.reshape(out_dim, in_dim // group_size, group_size)
    max_abs = np.max(np.abs(grouped), axis=-1, keepdims=True)
    scales_fp16 = np.maximum(max_abs / 7.0, scale_floor).astype(np.float16)
    scales_fp32 = scales_fp16.astype(np.float32)
    scaled = np.divide(grouped, scales_fp32, out=np.zeros_like(grouped), where=scales_fp32 > 0.0)
    q = np.clip(np.round(scaled), -7, 7).astype(np.int8)
    deq = (q.astype(np.float32) * scales_fp32).reshape(out_dim, in_dim)
    eff_bpw = 4.0 + (16.0 / float(group_size))
    return q.reshape(out_dim, in_dim), scales_fp16.squeeze(-1), deq, eff_bpw


def int8_gemm_int32_accum(a_fp32: np.ndarray, b_fp32: np.ndarray) -> dict[str, object]:
    """Compute ``A @ B`` with symmetric INT8 operands, INT32 accumulator, and FP32 rescale."""
    a_q, s_a, _ = quantize_symmetric_int8(a_fp32)
    b_q, s_b, _ = quantize_symmetric_int8(b_fp32)
    acc_int32 = a_q.astype(np.int32) @ b_q.astype(np.int32)
    multiplier = float(s_a) * float(s_b)
    y_approx = acc_int32.astype(np.float32) * multiplier
    y_fp32 = np.asarray(a_fp32, dtype=np.float32) @ np.asarray(b_fp32, dtype=np.float32)
    metrics = quantization_metrics(y_fp32, y_approx)
    return {
        "y_int": y_approx,
        "y_fp32": y_fp32,
        "acc_dtype": str(acc_int32.dtype),
        "acc_max_abs": int(np.max(np.abs(acc_int32))),
        "multiplier": multiplier,
        **metrics,
    }


def integer_only_matmul_int8(a_fp32: np.ndarray, b_fp32: np.ndarray) -> dict[str, object]:
    """Backward-compatible alias for :func:`int8_gemm_int32_accum`."""
    return int8_gemm_int32_accum(a_fp32, b_fp32)


def asymmetric_int8_gemm_terms(a_fp32: np.ndarray, b_fp32: np.ndarray) -> dict[str, object]:
    """Decompose asymmetric UINT8 GEMM into its 4 exact integer cross-terms."""
    qa, sa, za, _ = quantize_asymmetric_uint8(a_fp32)
    qb, sb, zb, _ = quantize_asymmetric_uint8(b_fp32)
    k = qa.shape[-1]
    qa32, qb32 = qa.astype(np.int32), qb.astype(np.int32)
    za32, zb32 = int(za), int(zb)

    term_qq = qa32 @ qb32
    term_za_b = -za32 * np.sum(qb32, axis=0, keepdims=True)
    term_zb_a = -zb32 * np.sum(qa32, axis=1, keepdims=True)
    term_const = k * za32 * zb32
    expanded = (term_qq + term_za_b + term_zb_a + term_const).astype(np.float32) * (
        float(sa) * float(sb)
    )
    direct = ((qa32 - za32) @ (qb32 - zb32)).astype(np.float32) * (float(sa) * float(sb))
    return {
        "max_expansion_diff": float(np.max(np.abs(expanded - direct))),
        "z_a": za32,
        "z_b": zb32,
        "k": k,
        "runtime_act_sum_required": zb32 != 0,
    }


def apply_smoothquant_transform(
    x: np.ndarray,
    w: np.ndarray,
    alpha: float = 0.5,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth activation outliers for linear layer ``y = x @ w.T`` where ``w`` is ``[out, in]``."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    x_arr = np.asarray(x, dtype=np.float32)
    w_arr = np.asarray(w, dtype=np.float32)
    if x_arr.ndim != 2 or w_arr.ndim != 2 or x_arr.shape[1] != w_arr.shape[1]:
        raise ValueError(
            f"Expected x [batch, in] and w [out, in]; got x={x_arr.shape}, w={w_arr.shape}"
        )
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
    norm_r = float(np.linalg.norm(r))
    norm_a = float(np.linalg.norm(a))
    if norm_r <= 1e-24 and norm_a <= 1e-24:
        cosine = 1.0
    elif norm_r <= 1e-24 or norm_a <= 1e-24:
        cosine = 0.0
    else:
        cosine = float(np.dot(r, a) / (norm_r * norm_a))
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
    """Sweep SmoothQuant alpha on non-square ``[32, 64] @ [48, 64].T`` with outlier channels."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(32, 64)).astype(np.float32)
    x[:, 3] *= 28.0
    x[:, 19] *= 24.0
    w = rng.normal(0.0, 0.12, size=(48, 64)).astype(np.float32)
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
    if not calib_inputs:
        raise ValueError("calib_inputs must contain at least one representative sample")
    qdq_path.parent.mkdir(parents=True, exist_ok=True)
    pre_path = qdq_path.with_suffix(".pre.onnx")
    try:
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
    finally:
        pre_path.unlink(missing_ok=True)
    return qdq_path


def quantize_onnx_dynamic_uint8(fp32_path: Path, dyn_path: Path) -> Path:
    """Apply dynamic UINT8 weight quantization (suited to MatMul/MLP models)."""
    dyn_path.parent.mkdir(parents=True, exist_ok=True)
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
    if not eval_inputs:
        raise ValueError("eval_inputs must not be empty")
    if runs <= 0:
        raise ValueError("runs must be positive")
    fp32_sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    quant_sess = ort.InferenceSession(str(quant_path), providers=["CPUExecutionProvider"])
    in_name = fp32_sess.get_inputs()[0].name

    cosines: list[float] = []
    kls: list[float] = []
    agreements = 0
    total_preds = 0
    for sample in eval_inputs:
        ref = fp32_sess.run(None, {in_name: sample})[0]
        qout = quant_sess.run(None, {in_name: sample})[0]
        cosines.append(quantization_metrics(ref, qout)["cosine_sim"])
        kls.append(logit_kl_divergence(ref, qout))
        ref_top = np.atleast_1d(np.argmax(ref, axis=-1))
        q_top = np.atleast_1d(np.argmax(qout, axis=-1))
        agreements += int(np.sum(ref_top == q_top))
        total_preds += int(ref_top.size)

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
        "top1_agreement": round(agreements / float(total_preds), 4),
        "fp32_median_ms": round(float(np.median(fp32_times)), 4),
        "quant_median_ms": round(float(np.median(quant_times)), 4),
    }
