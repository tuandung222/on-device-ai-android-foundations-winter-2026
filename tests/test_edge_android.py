"""Unit and integration tests for edge_android package (v2 hardened suite)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from edge_android.android_guard import (
    decide_thermal_action,
    evaluate_android_memory_budget,
    validate_android_skeleton,
)
from edge_android.benchmark_gate import (
    ReleaseGateThresholds,
    check_near_tie_margin_flip,
    evaluate_release_gate,
    measure_cold_vs_warm_ort,
    simulate_sustained_thermal_curve,
)
from edge_android.capstone import run_capstone, sha256_file
from edge_android.dev_workflow import (
    SIMULATOR_AND_FARM_CATALOG,
    build_adb_stress_commands,
    build_ndk_cmake_command,
    check_elf_load_alignment_text,
    recommend_dev_environment,
)
from edge_android.graph_export import (
    build_mobile_conv_onnx,
    build_smol_mlp_onnx,
    compute_mmap_page_alignment,
    inspect_onnx_graph,
    optimize_and_compare_ort,
    simulate_partition_fragmentation,
)
from edge_android.paths import get_android_dir
from edge_android.quantization import (
    asymmetric_int8_gemm_terms,
    benchmark_smoothquant_w8a8,
    evaluate_onnx_parity,
    int8_gemm_int32_accum,
    logit_kl_divergence,
    quantization_metrics,
    quantize_asymmetric_uint8,
    quantize_groupwise_int4,
    quantize_onnx_dynamic_uint8,
    quantize_onnx_static_qdq,
    quantize_symmetric_int8,
)
from edge_android.roofline import (
    arithmetic_intensity_matmul,
    compute_embedding_share,
    compute_kv_cache_bytes,
    compute_weight_bytes,
    effective_bits_per_weight,
    estimate_roofline_metrics,
)
from edge_android.runtimes import (
    DEPRECATED_RUNTIMES,
    RUNTIME_CATALOG,
    benchmark_ort_thread_scaling,
    recommend_runtime,
)
from edge_android.slm_kv import (
    benchmark_kv_strategies,
    build_slm_kv_comparison_table,
    decode_static_ring_kv,
    init_mini_gqa_weights,
)
from edge_android.specs import DEVICE_PROFILES, SMOL_MODEL_SPECS


def test_specs_and_gemma_sliding_window_layers() -> None:
    gemma = SMOL_MODEL_SPECS["Gemma-3-1B"]
    assert gemma.global_attention_layers == 4
    assert gemma.local_attention_layers == 22
    assert gemma.global_attention_layers + gemma.local_attention_layers == gemma.num_hidden_layers
    assert gemma.embedding_params + gemma.non_embedding_params == gemma.total_params

    smol135 = SMOL_MODEL_SPECS["SmolLM2-135M"]
    assert smol135.global_attention_layers == 30
    assert smol135.local_attention_layers == 0


def test_roofline_math_consistency_and_embedding_share() -> None:
    assert math.isclose(effective_bits_per_weight(4, 64), 4.25)
    assert math.isclose(effective_bits_per_weight(4, 64, has_zero_point=True), 4.3125)
    assert math.isclose(effective_bits_per_weight(4, 32), 4.5)
    assert math.isclose(effective_bits_per_weight(8, None), 8.0)

    gemma = SMOL_MODEL_SPECS["Gemma-3-1B"]
    _, emb_ratio = compute_embedding_share(gemma)
    assert 0.29 < emb_ratio < 0.32

    kv_sw = compute_kv_cache_bytes(gemma, seq_len=4096, kv_bits=16, use_sliding_window=True)
    kv_full = compute_kv_cache_bytes(gemma, seq_len=4096, kv_bits=16, use_sliding_window=False)
    assert kv_sw < kv_full / 3.0

    # Self-consistency: prefill_bound_type must match prefill_ai vs effective_ridge_point.
    for spec in SMOL_MODEL_SPECS.values():
        for dev in DEVICE_PROFILES.values():
            m = estimate_roofline_metrics(spec, dev, seq_len=512, weight_bits=4, kv_bits=16)
            expected_dec = (
                "compute-bound"
                if float(m["decode_ai"]) >= float(m["effective_ridge_point"])
                else "memory-bound"
            )
            expected_pre = (
                "compute-bound"
                if float(m["prefill_ai"]) >= float(m["effective_ridge_point"])
                else "memory-bound"
            )
            assert m["decode_bound_type"] == expected_dec
            assert m["prefill_bound_type"] == expected_pre

    ai_dec = arithmetic_intensity_matmul(1, 1024, 1024, bytes_per_weight=0.53125, bytes_per_act=2.0)
    ai_pre = arithmetic_intensity_matmul(
        512, 1024, 1024, bytes_per_weight=0.53125, bytes_per_act=2.0
    )
    assert ai_dec < 5.0 and ai_pre > 200.0
    assert compute_weight_bytes(SMOL_MODEL_SPECS["SmolLM2-135M"], 4, 64) > 60 * 1024**2

    with pytest.raises(ValueError):
        estimate_roofline_metrics(gemma, DEVICE_PROFILES["android_low_4gb"], seq_len=0)
    with pytest.raises(ValueError):
        compute_kv_cache_bytes(gemma, seq_len=128, kv_bits=0)


def test_graph_export_fusion_partition_and_alignment(tmp_path: Path) -> None:
    conv_path = build_mobile_conv_onnx(tmp_path / "conv.onnx")
    info = inspect_onnx_graph(conv_path)
    assert info["num_nodes"] == 12
    assert info["op_counts"]["BatchNormalization"] == 3  # type: ignore[index]

    sample = np.random.default_rng(0).normal(0.0, 1.0, size=(1, 3, 32, 32)).astype(np.float32)
    rows = optimize_and_compare_ort(conv_path, tmp_path / "opt", sample)
    assert int(rows[1]["num_nodes"]) < int(rows[0]["num_nodes"])
    assert "BatchNormalization" not in rows[1]["op_counts"]  # type: ignore[operator]
    assert float(rows[2]["max_abs_diff"]) < 1e-4

    all_npu = simulate_partition_fragmentation(24, [], 1024 * 1024)
    all_cpu = simulate_partition_fragmentation(24, list(range(24)), 1024 * 1024)
    contig_fb = simulate_partition_fragmentation(24, [10, 11, 12], 1024 * 1024)
    scattered_fb = simulate_partition_fragmentation(24, [4, 12, 20], 1024 * 1024)
    assert all_npu["npu_offload_pct"] == 100.0 and all_npu["num_transitions"] == 0
    assert all_cpu["npu_offload_pct"] == 0.0 and all_cpu["num_transitions"] == 0
    assert contig_fb["num_transitions"] == 2
    assert scattered_fb["num_transitions"] == 6

    with pytest.raises(ValueError):
        simulate_partition_fragmentation(24, [1], 1024, transfer_bw_gbps=0.0)

    al4 = compute_mmap_page_alignment(100_000, 4096)
    al16 = compute_mmap_page_alignment(100_000, 16384)
    assert al4["aligned_bytes"] % 4096 == 0 and al16["aligned_bytes"] % 16384 == 0
    assert al16["waste_bytes"] > al4["waste_bytes"]


def test_quantization_edge_cases_smoothquant_and_ort(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 1.0, size=(16, 32)).astype(np.float32)
    q_s, sc_neg, deq_s = quantize_symmetric_int8(x, per_channel_axis=-1)
    assert q_s.dtype == np.int8 and sc_neg.shape == (1, 32)
    assert quantization_metrics(x, deq_s)["sqnr_db"] > 35.0

    # All-zero approximation against non-zero ref must return cosine_sim = 0.0, not 1.0.
    assert quantization_metrics(x, np.zeros_like(x))["cosine_sim"] == 0.0
    assert quantization_metrics(np.zeros_like(x), np.zeros_like(x))["cosine_sim"] == 1.0

    q_u, _, zp, deq_u = quantize_asymmetric_uint8(np.maximum(x, 0.0), per_channel_axis=-1)
    assert q_u.dtype == np.uint8 and zp.dtype == np.uint8
    assert quantization_metrics(np.maximum(x, 0.0), deq_u)["sqnr_db"] > 35.0

    # Zero-valued weight group must never underflow FP16 scale to 0 or produce NaN.
    qw_zero, sc_zero, deq_zero, _ = quantize_groupwise_int4(np.zeros((4, 64), dtype=np.float32))
    assert np.all(np.isfinite(deq_zero)) and float(sc_zero[0, 0]) > 0.0 and np.all(qw_zero == 0)

    w = rng.normal(0.0, 0.1, size=(32, 128)).astype(np.float32)
    qw, scales, deqw, bpw = quantize_groupwise_int4(w, group_size=64)
    assert qw.dtype == np.int8 and scales.dtype == np.float16 and math.isclose(bpw, 4.25)
    assert int(np.min(qw)) >= -7 and int(np.max(qw)) <= 7
    assert quantization_metrics(w, deqw)["cosine_sim"] > 0.99

    mm = int8_gemm_int32_accum(x, rng.normal(0.0, 0.2, size=(32, 16)).astype(np.float32))
    assert mm["acc_dtype"] == "int32" and float(mm["sqnr_db"]) > 30.0

    ct = asymmetric_int8_gemm_terms(rng.normal(1.2, 0.8, (8, 32)), rng.normal(-0.3, 0.5, (32, 16)))
    assert float(ct["max_expansion_diff"]) < 1e-4

    sq = benchmark_smoothquant_w8a8(seed=42)
    sq_map = {r["alpha"]: r["sqnr_db"] for r in sq}
    assert sq_map[0.5] > sq_map[0.0] + 5.0

    logits = np.array([2.0, 1.0, 0.0], dtype=np.float32)
    assert logit_kl_divergence(logits, logits) < 1e-8

    samples = [rng.normal(0.0, 1.0, size=(1, 3, 32, 32)).astype(np.float32) for _ in range(32)]
    conv_fp32 = build_mobile_conv_onnx(tmp_path / "conv.onnx")
    conv_qdq = quantize_onnx_static_qdq(conv_fp32, tmp_path / "conv_qdq.onnx", samples[:16])
    conv_p = evaluate_onnx_parity(conv_fp32, conv_qdq, samples[16:])
    assert conv_p["compression_ratio"] > 1.5 and conv_p["mean_cosine_sim"] > 0.99
    assert not (tmp_path / "conv_qdq.pre.onnx").exists()

    mlp_samples = [rng.normal(0.0, 1.0, size=(1, 64)).astype(np.float32) for _ in range(32)]
    mlp_fp32 = build_smol_mlp_onnx(tmp_path / "mlp.onnx")
    mlp_dyn = quantize_onnx_dynamic_uint8(mlp_fp32, tmp_path / "mlp_dyn.onnx")
    mlp_p = evaluate_onnx_parity(mlp_fp32, mlp_dyn, mlp_samples[16:])
    assert mlp_p["compression_ratio"] > 2.0 and mlp_p["mean_cosine_sim"] > 0.99

    with pytest.raises(ValueError):
        quantize_symmetric_int8(x, per_channel_axis=5)


def test_runtimes_and_thread_scaling(tmp_path: Path) -> None:
    assert "NNAPI" in DEPRECATED_RUNTIMES
    assert len(RUNTIME_CATALOG) == 5
    assert recommend_runtime("slm", "mid", needs_constrained_json=True)["primary"] == "LiteRT-LM"
    assert (
        recommend_runtime("audio", "flagship", custom_pytorch_ops=True)["primary"]
        == "ExecuTorch 1.0"
    )
    assert (
        recommend_runtime("slm", "flagship", apk_size_strict=True)["primary"]
        == "Android AICore (Gemini Nano)"
    )
    with pytest.raises(ValueError):
        recommend_runtime("tabular", "mid")

    conv_fp32 = build_mobile_conv_onnx(tmp_path / "conv_t.onnx")
    sample = np.random.default_rng(3).normal(0.0, 1.0, size=(1, 3, 32, 32)).astype(np.float32)
    rows = benchmark_ort_thread_scaling(
        conv_fp32, sample, thread_counts=(1, 2, 4), warmup=2, runs=5
    )
    assert len(rows) == 3 and all(float(r["median_ms"]) > 0 for r in rows)


def test_slm_kv_cache_wrap_around_and_table() -> None:
    res = benchmark_kv_strategies(seq_len=64, seed=42)
    assert res["dynamic_concat"]["max_abs_diff"] < 1e-5  # type: ignore[index]
    assert res["static_fp32"]["max_abs_diff"] < 1e-5  # type: ignore[index]
    assert res["static_fp32"]["alloc_count"] == 2  # type: ignore[index]
    assert res["static_fp32"]["bytes_copied"] == 0  # type: ignore[index]
    assert res["static_int8"]["memory_ratio_vs_fp16"] < 0.7  # type: ignore[index]
    assert res["static_int8"]["cosine_sim"] > 0.999  # type: ignore[index]

    # Verify chronological ring wrap-around preserves attention sink tokens [0, 1].
    rng = np.random.default_rng(7)
    w_small = init_mini_gqa_weights(d_model=32, n_q_heads=4, n_kv_heads=2, seed=42)
    out_wrap, meta_wrap = decode_static_ring_kv(
        rng.normal(0, 1, (12, 32)).astype(np.float32),
        w_small,
        max_seq_len=8,
        attention_sinks=2,
    )
    assert np.all(np.isfinite(out_wrap))
    assert meta_wrap["evictions"] == 4
    assert meta_wrap["retained_positions"] == [0, 1, 6, 7, 8, 9, 10, 11]

    tbl = build_slm_kv_comparison_table(seq_lengths=(512, 4096))
    assert len(tbl) == 6
    by_name = {r["model"]: r for r in tbl}
    assert by_name["Gemma-3-1B"]["kv_fp16_4096_mib"] < by_name["SmolLM2-1.7B"]["kv_fp16_4096_mib"]


def test_android_guard_and_skeleton() -> None:
    low = DEVICE_PROFILES["android_low_4gb"]
    qwen = SMOL_MODEL_SPECS["Qwen2.5-1.5B"]
    m_on = evaluate_android_memory_budget(qwen, low, seq_len=2048, use_mmap=True)
    m_off = evaluate_android_memory_budget(qwen, low, seq_len=2048, use_mmap=False)
    assert m_on["total_pss_mib"] < m_off["total_pss_mib"]  # type: ignore[operator]
    assert m_off["lmkd_risk"] == "HIGH_OOM_RISK"

    assert decide_thermal_action(0)["route"] == "on_device_full"
    assert decide_thermal_action(5)["status_name"] == "EMERGENCY"
    assert decide_thermal_action(5)["thermal_status"] == 5
    assert decide_thermal_action(6)["status_name"] == "SHUTDOWN"

    audit = validate_android_skeleton(get_android_dir())
    assert audit["all_passed"] is True, f"Android audit failed: {audit}"
    assert audit["passed_count"] == 12


def test_benchmark_gate_and_capstone_e2e(tmp_path: Path) -> None:
    flip = check_near_tie_margin_flip(
        np.array([5.10, 5.04, 1.0], dtype=np.float32),
        np.array([5.02, 5.09, 1.0], dtype=np.float32),
    )
    assert flip["flipped"] is True

    _, _, summary = simulate_sustained_thermal_curve()
    assert summary["sustained_p05_tps"] < summary["burst_10s_avg_tps"]

    ok = evaluate_release_gate(0.999, 0.001, 0.99, 1.0, 2.0)
    bad_top1 = evaluate_release_gate(0.999, 0.001, 0.90, 1.0, 2.0, ReleaseGateThresholds())
    bad_neg = evaluate_release_gate(0.999, -0.01, 0.99, -1.0, 2.0)
    bad_nan = evaluate_release_gate(float("nan"), 0.001, 0.99, 1.0, 2.0)
    assert ok.passed is True
    assert bad_top1.passed is False and bad_neg.passed is False and bad_nan.passed is False

    conv_fp32 = build_mobile_conv_onnx(tmp_path / "cw.onnx")
    inp = np.random.default_rng(5).normal(0.0, 1.0, size=(1, 3, 32, 32)).astype(np.float32)
    cw = measure_cold_vs_warm_ort(conv_fp32, inp, warmup=2, runs=10)
    assert cw["cold_init_plus_first_ms"] > cw["warm_p50_ms"]

    out_dir = tmp_path / "cap"
    report_md = tmp_path / "report.qmd"
    manifest = run_capstone("2026-12-21", out_dir, report_md, force=True)
    assert manifest.gate_passed is True
    assert manifest.android_audit_passed is True
    assert manifest.page_size_bytes == 16384
    assert "LIGHT" in manifest.thermal_policy
    assert report_md.is_file()

    saved_manifest = json.loads((out_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    for art in saved_manifest["artifacts"]:
        art_path = out_dir / art["filename"]
        assert art_path.is_file()
        assert sha256_file(art_path) == art["sha256"]

    # Verify fail-closed CLI exits non-zero when manifest.gate_passed is False.
    rc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import edge_android.capstone as c; from pathlib import Path; "
                "m = c.run_capstone('2026-12-21', Path(r'"
                + str(tmp_path / "fail_cap")
                + "'), Path(r'"
                + str(tmp_path / "fail_rep.qmd")
                + "'), force=True); "
                "m.gate_passed = False; "
                "c.run_capstone = lambda *a, **kw: m; "
                "c.main()"
            ),
        ],
        check=False,
    )
    assert rc.returncode == 1

    with pytest.raises(ValueError):
        effective_bits_per_weight(0)


def test_dev_workflow_and_elf_alignment_parsers() -> None:
    assert len(SIMULATOR_AND_FARM_CATALOG) == 5
    rec_arm = recommend_dev_environment("jni_and_16kb", host_os="macos_m4")
    assert rec_arm["primary"] == "Android Emulator (AVD 16 KB Image)"
    assert "ARM 64" in str(rec_arm["emulator_system_image"])

    rec_x86 = recommend_dev_environment("ui_and_thermal_sim", host_os="linux_x86_64")
    assert "x86_64" in str(rec_x86["emulator_system_image"])

    rec_npu = recommend_dev_environment("npu_latency_profile", has_physical_phone=False)
    assert rec_npu["primary"] == "Qualcomm AI Hub (qai_hub SDK)"
    assert rec_npu["needs_real_device"] is True

    cmake_cmd = build_ndk_cmake_command(abi="arm64-v8a", api_level=26, page_size=16384)
    assert "max-page-size=16384" in cmake_cmd
    assert "ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON" in cmake_cmd

    adb_cmds = build_adb_stress_commands("dev.tuandung222.edgeai")
    assert "BACKGROUND" in adb_cmds["trim_background"]
    assert "UI_HIDDEN" in adb_cmds["trim_ui_hidden"]
    assert "thermalservice reset" in adb_cmds["thermal_reset"]

    # Format 1: single-line readelf -lW
    elf_1line_4k = (
        "LOAD 0x000000 0x000000 0x000000 0x1000 0x1000 R E 0x4000\n"
        "LOAD 0x002000 0x002000 0x002000 0x0800 0x0800 RW  0x1000\n"
    )
    res_4k = check_elf_load_alignment_text(elf_1line_4k)
    assert res_4k["compliant"] is False and res_4k["min_align"] == 4096

    # Format 2: wrapped 2-line GNU readelf -l (PhysAddr on line 1, Align on line 2!)
    elf_2line_16k = (
        "LOAD 0x0000000000000000 0x0000000000000000 0x0000000000000000\n"
        "     0x000000000001a4c0 0x000000000001a4c0 R E 0x4000\n"
        "LOAD 0x000000000001c000 0x0000000000020000 0x0000000000020000\n"
        "     0x0000000000000840 0x0000000000001020 RW  0x4000\n"
    )
    res_2l = check_elf_load_alignment_text(elf_2line_16k)
    assert res_2l["compliant"] is True and res_2l["min_align"] == 16384

    # Format 3: llvm-objdump -p (align 2**14 / 2**12)
    objdump_mixed = "LOAD off 0x0 vaddr 0x0 paddr 0x0 align 2**14\nLOAD off 0x4000 align 2**12"
    res_obj = check_elf_load_alignment_text(objdump_mixed)
    assert res_obj["compliant"] is False and res_obj["min_align"] == 4096

    assert check_elf_load_alignment_text("no load headers")["compliant"] is False

    with pytest.raises(ValueError):
        recommend_dev_environment("unknown_goal")
