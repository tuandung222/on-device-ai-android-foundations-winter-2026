"""Lab 07: Cold/warm timing, thermal curve, top-1 flip, ELF check & 12-check Android audit."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from edge_android.android_guard import decide_thermal_action, validate_android_skeleton
from edge_android.benchmark_gate import (
    ReleaseGateThresholds,
    check_near_tie_margin_flip,
    evaluate_release_gate,
    measure_cold_vs_warm_ort,
    simulate_sustained_thermal_curve,
)
from edge_android.dev_workflow import check_elf_load_alignment_text
from edge_android.graph_export import build_smol_mlp_onnx
from edge_android.paths import get_android_dir
from edge_android.quantization import evaluate_onnx_parity, quantize_onnx_dynamic_uint8


def main() -> None:
    rng = np.random.default_rng(123)
    samples = [rng.normal(0.0, 1.0, size=(1, 64)).astype(np.float32) for _ in range(96)]
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        fp32 = build_smol_mlp_onnx(td / "mlp_fp32.onnx", seed=42)
        dyn = quantize_onnx_dynamic_uint8(fp32, td / "mlp_dyn.onnx")
        cw = measure_cold_vs_warm_ort(dyn, samples[32])
        parity = evaluate_onnx_parity(fp32, dyn, samples[32:])
        print(
            f"=== Cold vs Warm (host CPU) ===\n"
            f"  cold={cw['cold_init_plus_first_ms']:.3f} ms | "
            f"warm p50/p95={cw['warm_p50_ms']:.4f}/{cw['warm_p95_ms']:.4f} ms "
            f"| ratio={cw['cold_to_warm_ratio']:.1f}x"
        )
        gate = evaluate_release_gate(
            parity["mean_cosine_sim"],
            parity["mean_kl_div"],
            parity["top1_agreement"],
            parity["quant_kb"] / 1024.0,
            cw["warm_p95_ms"],
            ReleaseGateThresholds(min_top1_agreement=0.95),
        )
        print(
            f"=== Strict Release Gate (top1 >= 95%, 64 eval) ===\n"
            f"  passed={gate.passed} | top1={parity['top1_agreement'] * 100:.2f}% "
            f"| cos={parity['mean_cosine_sim']:.5f} | KL={parity['mean_kl_div']:.5f}"
        )
        assert gate.passed

    flip = check_near_tie_margin_flip(
        np.array([5.10, 5.04, 1.20, -0.80, 0.30], dtype=np.float32),
        np.array([5.02, 5.09, 1.21, -0.78, 0.31], dtype=np.float32),
    )
    print(
        f"\n=== Near-tie Top-1 Flip ===\n  FP32={flip['fp32_top1']} -> Quant={flip['quant_top1']} "
        f"| flipped={flip['flipped']} | cos={flip['cosine_sim']}"
    )
    assert flip["flipped"] is True

    _, _, ts = simulate_sustained_thermal_curve()
    print(
        f"\n=== Sustained Thermal Curve (300s) ===\n"
        f"  burst_10s={ts['burst_10s_avg_tps']} | avg={ts['sustained_avg_tps']} "
        f"| p05={ts['sustained_p05_tps']} tok/s (drop {ts['drop_burst_to_p05_pct']}%)"
    )
    act = decide_thermal_action(3)
    print(f"=== Thermal SEVERE (3) ===\n  threads={act['max_threads']} | route={act['route']}")

    elf_2l = (
        "LOAD 0x0000000000000000 0x0000000000000000 0x0000000000000000\n"
        "     0x000000000001a4c0 0x000000000001a4c0 R E 0x4000\n"
    )
    elf_res = check_elf_load_alignment_text(elf_2l)
    print(f"\n=== ELF 2-line GNU readelf ===\n  compliant={elf_res['compliant']}")
    assert elf_res["compliant"] is True

    audit = validate_android_skeleton(get_android_dir())
    print(f"\n=== Android Skeleton Audit ===\n  {audit['passed_count']}/{audit['total_checks']}")
    assert audit["all_passed"]
    print("\nLab 07 PASSED.")


if __name__ == "__main__":
    main()
