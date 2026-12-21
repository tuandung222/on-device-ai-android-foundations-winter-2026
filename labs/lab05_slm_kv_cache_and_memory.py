"""Lab 05: Mini-GQA KV-cache benchmark, Attention Sinks wrap-around & mmap memory budgets."""

from __future__ import annotations

import numpy as np

from edge_android.android_guard import evaluate_android_memory_budget
from edge_android.slm_kv import (
    benchmark_kv_strategies,
    build_slm_kv_comparison_table,
    decode_static_ring_kv,
    init_mini_gqa_weights,
)
from edge_android.specs import DEVICE_PROFILES, SMOL_MODEL_SPECS


def main() -> None:
    res = benchmark_kv_strategies(seq_len=96, seed=42)
    print("=== Lab 05: Mini-GQA KV-Cache Strategies (seq_len=96) ===")
    print(f"  {'Strategy':<15} {'Time(ms)':>8} {'Allocs':>7} {'Copied(B)':>10} {'Buf(B)':>8}")
    print("  " + "-" * 52)
    for k in ("naive", "dynamic_concat", "static_fp32", "static_int8"):
        info = res[k]
        buf = str(info.get("buffer_bytes", "-"))
        print(
            f"  {k:<15} {info['ms']:>8.3f} {info['alloc_count']:>7} "
            f"{info['bytes_copied']:>10,} {buf:>8}"
        )

    assert res["static_fp32"]["max_abs_diff"] < 1e-5
    assert res["static_fp32"]["alloc_count"] == 2
    assert res["static_fp32"]["bytes_copied"] == 0
    assert res["static_int8"]["memory_ratio_vs_fp16"] < 0.7

    rng = np.random.default_rng(7)
    w_small = init_mini_gqa_weights(d_model=32, n_q_heads=4, n_kv_heads=2, seed=42)
    _, wrap = decode_static_ring_kv(
        rng.normal(0, 1, (12, 32)).astype(np.float32), w_small, max_seq_len=8, attention_sinks=2
    )
    print(
        f"\n=== Ring Wrap-Around (max=8, len=12, sinks=2) ===\n"
        f"  evictions={wrap['evictions']} | retained={wrap['retained_positions']}"
    )
    assert wrap["retained_positions"] == [0, 1, 6, 7, 8, 9, 10, 11]

    print("\n=== SLM Weight vs KV-Cache @ 4K ===")
    for row in build_slm_kv_comparison_table(seq_lengths=(512, 2048, 4096)):
        win = f"{int(row['sliding_window'])}" if row["sliding_window"] > 0 else "Full"
        print(
            f"  {row['model']:<13} | emb={row['embed_share_pct']:>4.1f}% "
            f"| win={win:<4} | W4={row['weight_int4_g64_mib']:>5.1f} MiB "
            f"| KV16@4K={row['kv_fp16_4096_mib']:>5.1f} MiB"
        )

    print("\n=== mmap=True vs mmap=False (Qwen2.5-1.5B, Android Low 4 GB, residency=0.85) ===")
    for flag in (True, False):
        r = evaluate_android_memory_budget(
            SMOL_MODEL_SPECS["Qwen2.5-1.5B"],
            DEVICE_PROFILES["android_low_4gb"],
            seq_len=2048,
            use_mmap=flag,
        )
        print(
            f"  mmap={str(flag):<5} -> anon={r['anon_rss_mib']:>6.1f} MiB "
            f"| PSS={r['total_pss_mib']:>6.1f} MiB | risk={r['lmkd_risk']}"
        )

    print("\nLab 05 PASSED.")


if __name__ == "__main__":
    main()
