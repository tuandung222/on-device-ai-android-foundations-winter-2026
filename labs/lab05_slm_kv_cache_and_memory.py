"""Lab 05: Mini-GQA KV-cache strategy benchmark and Android mmap memory budgets."""

from __future__ import annotations

from edge_android.android_guard import evaluate_android_memory_budget
from edge_android.slm_kv import benchmark_kv_strategies, build_slm_kv_comparison_table
from edge_android.specs import DEVICE_PROFILES, SMOL_MODEL_SPECS


def main() -> None:
    res = benchmark_kv_strategies(seq_len=96, seed=42)
    print("=== Lab 05: Mini-GQA KV-Cache Strategies (seq_len=96) ===")
    for k in ("naive", "dynamic_concat", "static_fp32", "static_int8"):
        print(f"  {k:<15}: {res[k]}")

    assert res["static_fp32"]["max_abs_diff"] < 1e-5
    assert res["static_fp32"]["alloc_count"] == 2
    assert res["static_fp32"]["bytes_copied"] == 0
    assert res["static_int8"]["memory_ratio_vs_fp32"] < 0.4

    print("\n=== SLM Weight vs KV-Cache @ 4K ===")
    for row in build_slm_kv_comparison_table(seq_lengths=(512, 2048, 4096)):
        print(
            f"  {row['model']:<13} | embed={row['embed_share_pct']:>4.1f}% "
            f"| W4={row['weight_int4_g64_mib']:>5.1f} MiB "
            f"| KV16@4K={row['kv_fp16_4096_mib']:>5.1f} MiB"
        )

    print("\n=== mmap=True vs mmap=False (Qwen2.5-1.5B, Android Low 4 GiB) ===")
    for flag in (True, False):
        r = evaluate_android_memory_budget(
            SMOL_MODEL_SPECS["Qwen2.5-1.5B"],
            DEVICE_PROFILES["android_low_4gb"],
            seq_len=2048,
            use_mmap=flag,
        )
        print(f"  mmap={str(flag):<5} -> PSS={r['total_pss_mib']} MiB | risk={r['lmkd_risk']}")

    print("\nLab 05 PASSED.")


if __name__ == "__main__":
    main()
