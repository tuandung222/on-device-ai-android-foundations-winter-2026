"""Lab 03: INT32 GEMM, Group-wise INT4, SmoothQuant W8A8, and ORT PTQ parity."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from edge_android.graph_export import build_mobile_conv_onnx, build_smol_mlp_onnx
from edge_android.quantization import (
    benchmark_smoothquant_w8a8,
    evaluate_onnx_parity,
    integer_only_matmul_int8,
    quantization_metrics,
    quantize_groupwise_int4,
    quantize_onnx_dynamic_uint8,
    quantize_onnx_static_qdq,
)


def main() -> None:
    rng = np.random.default_rng(7)
    a = rng.normal(0.0, 1.0, size=(16, 64)).astype(np.float32)
    b = rng.normal(0.0, 0.2, size=(64, 32)).astype(np.float32)
    mm = integer_only_matmul_int8(a, b)
    print(
        f"=== Integer-only INT8 MatMul ===\n  acc_dtype={mm['acc_dtype']}, "
        f"max|acc|={mm['acc_max_abs']}, SQNR={mm['sqnr_db']} dB, cos={mm['cosine_sim']}"
    )
    assert mm["acc_dtype"] == "int32" and float(mm["sqnr_db"]) > 30.0

    w = rng.normal(0.0, 0.1, size=(128, 256)).astype(np.float32)
    print("\n=== Group-wise INT4 ===")
    for g in (32, 64, 128):
        _, _, deq, bpw = quantize_groupwise_int4(w, group_size=g)
        m = quantization_metrics(w, deq)
        print(f"  g={g:<3} | {bpw:.3f} bpw | SQNR={m['sqnr_db']} dB")

    print("\n=== SmoothQuant W8A8 Alpha Sweep ===")
    sq = benchmark_smoothquant_w8a8(seed=42)
    for r in sq:
        print(f"  alpha={r['alpha']:<4} | SQNR={r['sqnr_db']:>5.2f} dB | MSE={r['mse']:.6f}")
    assert sq[2]["sqnr_db"] > sq[0]["sqnr_db"] + 5.0

    rng_eval = np.random.default_rng(123)
    conv_samples = [
        rng_eval.normal(0.0, 1.0, size=(1, 3, 32, 32)).astype(np.float32) for _ in range(32)
    ]
    mlp_samples = [rng_eval.normal(0.0, 1.0, size=(1, 64)).astype(np.float32) for _ in range(32)]
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        conv_fp32 = build_mobile_conv_onnx(td / "conv_fp32.onnx")
        conv_qdq = quantize_onnx_static_qdq(conv_fp32, td / "conv_qdq.onnx", conv_samples[:16])
        conv_res = evaluate_onnx_parity(conv_fp32, conv_qdq, conv_samples[16:])
        mlp_fp32 = build_smol_mlp_onnx(td / "mlp_fp32.onnx")
        mlp_dyn = quantize_onnx_dynamic_uint8(mlp_fp32, td / "mlp_dyn.onnx")
        mlp_res = evaluate_onnx_parity(mlp_fp32, mlp_dyn, mlp_samples[16:])
        print(f"\n=== ORT Static INT8 QDQ (Conv) ===\n  {conv_res}")
        print(f"=== ORT Dynamic UINT8 (MLP) ===\n  {mlp_res}")
        assert conv_res["mean_cosine_sim"] > 0.99 and mlp_res["mean_cosine_sim"] > 0.99

    print("\nLab 03 PASSED.")


if __name__ == "__main__":
    main()
