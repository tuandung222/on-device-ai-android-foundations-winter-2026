"""Lab 03: INT32 GEMM, Asymmetric cross-terms, Group-wise INT4, SmoothQuant & ORT PTQ."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from edge_android.graph_export import build_mobile_conv_onnx, build_smol_mlp_onnx
from edge_android.quantization import (
    asymmetric_int8_gemm_terms,
    benchmark_smoothquant_w8a8,
    evaluate_onnx_parity,
    int8_gemm_int32_accum,
    quantization_metrics,
    quantize_groupwise_int4,
    quantize_onnx_dynamic_uint8,
    quantize_onnx_static_qdq,
)


def main() -> None:
    rng = np.random.default_rng(7)
    a = rng.normal(0.0, 1.0, size=(16, 64)).astype(np.float32)
    b = rng.normal(0.0, 0.2, size=(64, 32)).astype(np.float32)
    mm = int8_gemm_int32_accum(a, b)
    print(
        f"=== INT8 GEMM (INT32 accumulator) ===\n  acc_dtype={mm['acc_dtype']}, "
        f"max|acc|={mm['acc_max_abs']}, SQNR={mm['sqnr_db']} dB, cos={mm['cosine_sim']}"
    )
    assert mm["acc_dtype"] == "int32" and float(mm["sqnr_db"]) > 30.0

    ct = asymmetric_int8_gemm_terms(rng.normal(1.2, 0.8, (8, 32)), rng.normal(-0.3, 0.5, (32, 16)))
    print(
        f"=== Asymmetric Cross-Terms ===\n  max_diff={ct['max_expansion_diff']:.1e} "
        f"| z_a={ct['z_a']}, z_b={ct['z_b']} | runtime_act_sum={ct['runtime_act_sum_required']}"
    )
    assert float(ct["max_expansion_diff"]) < 1e-4

    _, sc_zero, deq_zero, _ = quantize_groupwise_int4(np.zeros((4, 64), dtype=np.float32))
    assert bool(np.all(np.isfinite(deq_zero))) and float(sc_zero[0, 0]) > 0.0

    w = rng.normal(0.0, 0.1, size=(128, 256)).astype(np.float32)
    print("\n=== Group-wise INT4 ===")
    for g in (32, 64, 128):
        _, _, deq, bpw = quantize_groupwise_int4(w, group_size=g)
        m = quantization_metrics(w, deq)
        print(f"  g={g:<3} | {bpw:.3f} bpw | SQNR={m['sqnr_db']} dB")

    print("\n=== SmoothQuant W8A8 Alpha Sweep ([32,64]@[48,64].T) ===")
    sq = benchmark_smoothquant_w8a8(seed=42)
    sq_by_alpha = {r["alpha"]: r for r in sq}
    for r in sq:
        print(f"  alpha={r['alpha']:<4} | SQNR={r['sqnr_db']:>5.2f} dB | MSE={r['mse']:.6f}")
    assert sq_by_alpha[0.5]["sqnr_db"] > sq_by_alpha[0.0]["sqnr_db"] + 5.0

    rng_eval = np.random.default_rng(123)
    conv_samples = [
        rng_eval.normal(0.0, 1.0, size=(1, 3, 32, 32)).astype(np.float32) for _ in range(96)
    ]
    mlp_samples = [rng_eval.normal(0.0, 1.0, size=(1, 64)).astype(np.float32) for _ in range(96)]
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        conv_fp32 = build_mobile_conv_onnx(td / "conv_fp32.onnx", seed=42)
        conv_qdq = quantize_onnx_static_qdq(conv_fp32, td / "conv_qdq.onnx", conv_samples[:32])
        conv_res = evaluate_onnx_parity(conv_fp32, conv_qdq, conv_samples[32:])
        mlp_fp32 = build_smol_mlp_onnx(td / "mlp_fp32.onnx", seed=42)
        mlp_dyn = quantize_onnx_dynamic_uint8(mlp_fp32, td / "mlp_dyn.onnx")
        mlp_res = evaluate_onnx_parity(mlp_fp32, mlp_dyn, mlp_samples[32:])

        print("\n=== ORT Quantization Parity (64 held-out eval samples) ===")
        for label, r in [("Conv Static QDQ", conv_res), ("MLP Dynamic UINT8", mlp_res)]:
            print(
                f"  {label:<18} | {r['quant_kb']:>5.2f} KB ({r['compression_ratio']:.2f}x) "
                f"| cos={r['mean_cosine_sim']:.5f} | KL={r['mean_kl_div']:.5f} "
                f"| top1={r['top1_agreement'] * 100:.2f}%"
            )
        assert conv_res["top1_agreement"] >= 0.95 and mlp_res["top1_agreement"] >= 0.95

    print("\nLab 03 PASSED.")


if __name__ == "__main__":
    main()
