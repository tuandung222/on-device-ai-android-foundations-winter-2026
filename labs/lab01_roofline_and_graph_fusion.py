"""Lab 01: Roofline modeling for 6 SLMs + ORT Conv+BN graph fusion & partitioning."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from edge_android.graph_export import (
    build_mobile_conv_onnx,
    compute_mmap_page_alignment,
    optimize_and_compare_ort,
    simulate_partition_fragmentation,
)
from edge_android.roofline import compute_embedding_share, estimate_roofline_metrics
from edge_android.specs import DEVICE_PROFILES, SMOL_MODEL_SPECS


def main() -> None:
    print("=== Lab 01: Mobile Roofline (INT4 g=64, KV FP16, S=512) ===")
    print(f"  {'Model':<13} {'Emb%':>5} {'W(MiB)':>6} {'DecAI':>6} {'PreAI':>6} {'Mid tok/s':>10}")
    print("  " + "-" * 52)
    for name, spec in SMOL_MODEL_SPECS.items():
        _, emb_ratio = compute_embedding_share(spec)
        mid = estimate_roofline_metrics(
            spec,
            DEVICE_PROFILES["android_mid_6gb"],
            seq_len=512,
            weight_bits=4,
            kv_bits=16,
            group_size=64,
        )
        print(
            f"  {name:<13} {emb_ratio * 100:>4.1f}% {mid['weight_mib']:>6.1f} "
            f"{mid['decode_ai']:>6.2f} {mid['prefill_ai']:>6.0f} {mid['decode_tps_ceiling']:>10.1f}"
        )

    rng = np.random.default_rng(42)
    sample = rng.normal(0.0, 1.0, size=(1, 3, 32, 32)).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        fp32_path = build_mobile_conv_onnx(td / "mobile_conv.onnx", seed=42)
        rows = optimize_and_compare_ort(fp32_path, td / "opt", sample)
        print("\n=== ORT Graph Optimization Diff ===")
        for r in rows:
            print(
                f"  {r['level']:<12} | nodes={r['num_nodes']:>2} | {r['file_kb']:>5.2f} KB "
                f"| max_abs_diff={r['max_abs_diff']:.2e}"
            )
        assert int(rows[1]["num_nodes"]) < int(rows[0]["num_nodes"])

    frag = simulate_partition_fragmentation(24, list(range(1, 24, 2)), activation_bytes=1024 * 1024)
    all_cpu = simulate_partition_fragmentation(24, list(range(24)), activation_bytes=1024 * 1024)
    align_16k = compute_mmap_page_alignment(100_000, page_size=16384)
    print(
        f"\n=== Fragmentation ===\n"
        f"  12 alternating: NPU={frag['npu_offload_pct']}% | parts={frag['num_partitions']} "
        f"| overhead={frag['total_overhead_ms']:.4f} ms\n"
        f"  24 all CPU    : NPU={all_cpu['npu_offload_pct']}% | parts={all_cpu['num_partitions']} "
        f"| overhead={all_cpu['total_overhead_ms']:.4f} ms"
    )
    print(
        f"=== mmap 16 KB alignment (100,000 B) ===\n"
        f"  pages={align_16k['num_pages']} | aligned={align_16k['aligned_bytes']} B "
        f"| waste={align_16k['waste_bytes']} B ({align_16k['waste_pct']:.2f}%)"
    )
    print("\nLab 01 PASSED.")


if __name__ == "__main__":
    main()
