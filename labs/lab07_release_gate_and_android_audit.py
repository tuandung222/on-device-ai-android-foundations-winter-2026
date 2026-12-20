"""Lab 07: Cold/warm timing, sustained thermal curve, margin flip & Android skeleton audit."""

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
from edge_android.graph_export import build_smol_mlp_onnx
from edge_android.paths import get_android_dir
from edge_android.quantization import evaluate_onnx_parity, quantize_onnx_dynamic_uint8


def main() -> None:
    rng = np.random.default_rng(123)
    samples = [rng.normal(0.0, 1.0, size=(1, 64)).astype(np.float32) for _ in range(32)]
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        fp32 = build_smol_mlp_onnx(td / "mlp_fp32.onnx", seed=42)
        dyn = quantize_onnx_dynamic_uint8(fp32, td / "mlp_dyn.onnx")
        cw = measure_cold_vs_warm_ort(dyn, samples[16])
        parity = evaluate_onnx_parity(fp32, dyn, samples[16:])
        print(f"=== Cold vs Warm ===\n  {cw}")
        print(f"=== Parity ===\n  {parity}")

        gate = evaluate_release_gate(
            parity["mean_cosine_sim"],
            parity["mean_kl_div"],
            parity["top1_agreement"],
            parity["quant_kb"] / 1024.0,
            cw["warm_p95_ms"],
            ReleaseGateThresholds(min_top1_agreement=0.93),
        )
        print(f"=== Release Gate ===\n  passed={gate.passed}, checks={gate.checks}")
        assert gate.passed

    flip = check_near_tie_margin_flip(
        np.array([5.10, 5.04, 1.20, -0.80, 0.30], dtype=np.float32),
        np.array([5.02, 5.09, 1.21, -0.78, 0.31], dtype=np.float32),
    )
    print(f"\n=== Near-tie Margin Flip ===\n  {flip}")
    assert flip["flipped"] is True

    _, _, thermal_summary = simulate_sustained_thermal_curve()
    print(f"\n=== Sustained Thermal Curve ===\n  {thermal_summary}")
    print(f"=== Thermal Action SEVERE ===\n  {decide_thermal_action(3)}")

    audit = validate_android_skeleton(get_android_dir())
    print(f"\n=== Android Skeleton Audit ===\n  {audit['passed_count']}/{audit['total_checks']}")
    assert audit["all_passed"]
    print("\nLab 07 PASSED.")


if __name__ == "__main__":
    main()
