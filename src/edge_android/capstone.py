"""End-to-end Android deployment bundle & fail-closed release gate pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from edge_android.android_guard import (
    decide_thermal_action,
    evaluate_android_memory_budget,
    validate_android_skeleton,
)
from edge_android.benchmark_gate import (
    ReleaseGateThresholds,
    evaluate_release_gate,
    measure_cold_vs_warm_ort,
)
from edge_android.graph_export import (
    build_mobile_conv_onnx,
    build_smol_mlp_onnx,
    optimize_and_compare_ort,
)
from edge_android.paths import get_android_dir
from edge_android.quantization import (
    evaluate_onnx_parity,
    quantize_onnx_dynamic_uint8,
    quantize_onnx_static_qdq,
)
from edge_android.specs import DEVICE_PROFILES, SMOL_MODEL_SPECS

SHA256_PATTERN = r"^[0-9a-f]{64}$"


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file in streaming 64 KB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_dir(directory: Path) -> None:
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        # Some virtual/network filesystems do not support directory fsync.
        pass


def atomic_write_bytes(target: Path, data: bytes) -> Path:
    """Atomically write bytes with 0644 permissions, file fsync, os.replace, and dir fsync."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target)
        _fsync_dir(target.parent)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_text(target: Path, text: str) -> Path:
    return atomic_write_bytes(target, text.encode("utf-8"))


class ArtifactEntry(BaseModel):
    name: str
    filename: str
    sha256: str = Field(pattern=SHA256_PATTERN)
    size_bytes: int = Field(gt=0)
    quantization: str
    gate_passed: bool


class BundleManifest(BaseModel):
    schema_version: str = "1.0.0"
    run_date: str
    runtime: str = "onnxruntime-android"
    page_size_bytes: Literal[16384] = 16384
    supported_abis: list[str] = Field(default_factory=lambda: ["arm64-v8a"])
    min_sdk: int = 26
    target_sdk: int = 35
    delivery_mode: str = "play_ai_pack_on_demand"
    android_audit_passed: bool
    gate_passed: bool
    artifacts: list[ArtifactEntry]
    thermal_policy: dict[str, dict[str, int | str]]


def _render_report_qmd(
    run_date: str,
    conv_opt_rows: list[dict[str, object]],
    conv_parity: dict[str, float],
    conv_latency: dict[str, float],
    mlp_parity: dict[str, float],
    mlp_latency: dict[str, float],
    feasibility_matrix: list[dict[str, object]],
    android_audit: dict[str, object],
    manifest: BundleManifest,
    thresholds: ReleaseGateThresholds,
) -> str:
    opt_lines = "\n".join(
        f"| `{r['level']}` | {r['num_nodes']} | {r['file_kb']:.2f} KB | {r['max_abs_diff']:.2e} |"
        for r in conv_opt_rows
    )
    feas_lines = "\n".join(
        f"| `{row['model']}` | {row['weight_mib']} MiB | {row['kv_mib']} MiB "
        f"| {row['low']} | {row['mid']} | {row['flagship']} |"
        for row in feasibility_matrix
    )
    audit_checks = android_audit["checks"]
    if not isinstance(audit_checks, dict):
        raise TypeError("android_audit['checks'] must be a dict")
    audit_lines = "\n".join(
        f"| `{k}` | {'PASS' if v else 'FAIL'} |" for k, v in audit_checks.items()
    )
    art_lines = "\n".join(
        f"| `{a.name}` | `{a.quantization}` | {a.size_bytes / 1024.0:.2f} KB "
        f"| `{a.sha256[:16]}...` | {'PASS' if a.gate_passed else 'FAIL'} |"
        for a in manifest.artifacts
    )

    def _parity_row(
        name: str, quant_label: str, parity: dict[str, float], lat: dict[str, float]
    ) -> str:
        return (
            f"| `{name}` | {quant_label} | {parity['quant_kb']:.2f} "
            f"| {parity['compression_ratio']:.2f}x | {parity['mean_cosine_sim']:.5f} "
            f"| {parity['mean_kl_div']:.5f} | {parity['top1_agreement'] * 100:.2f}% "
            f"| {lat['cold_init_plus_first_ms']:.2f} | {lat['warm_p95_ms']:.3f} |"
        )

    parity_table = "\n".join(
        [
            _parity_row("mobile_conv", "Static INT8 QDQ", conv_parity, conv_latency),
            _parity_row("smol_mlp", "Dynamic UINT8", mlp_parity, mlp_latency),
        ]
    )
    overall_badge = "PASS" if manifest.gate_passed else "FAIL"
    sdk_line = (
        f"- **Ngày chạy:** `{run_date}` · **Target SDK:** API `{manifest.target_sdk}` "
        f"· **Page alignment:** `{manifest.page_size_bytes}` bytes (`16 KB`)"
    )
    audit_line = (
        f"- **Android Skeleton Audit:** "
        f"`{android_audit['passed_count']}/{android_audit['total_checks']}` checks PASS"
    )
    th_line = (
        f"- **Ngưỡng Release Gate (64 eval samples):** "
        f"`cosine >= {thresholds.min_cosine_sim}`, `KL <= {thresholds.max_kl_div}`, "
        f"`top1 >= {thresholds.min_top1_agreement * 100:.0f}%`, "
        f"`size <= {thresholds.max_size_mb:.0f} MB`, "
        f"`p95 <= {thresholds.max_p95_latency_ms:.0f} ms`"
    )
    parity_header = (
        "| Artifact | Quantization | Size (KB) | Ratio | Cosine Sim "
        "| KL Div | Top-1 | Cold (ms) | Warm p95 (ms) |"
    )
    feas_header = (
        "| Model | Weights | KV-Cache | Phổ thông 4 GB (1,126 MiB) "
        "| Tầm trung 6 GB (1,843 MiB) | Flagship 12 GB (4,096 MiB) |"
    )
    feas_title = (
        "## 3. Ma trận đánh giá khả năng đáp ứng RAM trên Android "
        "(INT4 g=64, KV FP16, `seq_len=2048`, `mmap=True`)"
    )
    feas_note = (
        "Giả định tỷ lệ trọng số thường trú trong RAM (active weight residency) "
        "`residency = 0.85` (kiểm chứng trên máy thật bằng `dumpsys meminfo`)."
    )
    latency_note = (
        "*(Ghi chú: độ trễ `Cold` / `Warm p95` đo trên CPU runner Linux/macOS để phát hiện\n"
        "suy giảm hiệu năng tương đối (relative regression), không đại diện cho độ trễ\n"
        "thực tế (ms) trên điện thoại Android.)*"
    )
    return f"""---
title: "Báo cáo Release Gate tự động"
subtitle: "Capstone End-to-End Bundle & Android Readiness Audit - {run_date}"
---

::: {{.callout-note}}
## Kết luận tổng thể: **{overall_badge}**
{sdk_line}
- **ABI:** `{", ".join(manifest.supported_abis)}` · **Delivery:** `{manifest.delivery_mode}`
{th_line}
{audit_line}
:::

## 1. Tối ưu đồ thị ONNX (Mobile ConvNet)

| Mức tối ưu ORT | Số node | Kích thước | Sai số tuyệt đối tối đa (vs FP32) |
| --- | ---: | ---: | ---: |
{opt_lines}

## 2. Đối chiếu chất lượng lượng tử hóa & Release Gate (Cold/Warm)

{parity_header}
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{parity_table}

{latency_note}

{feas_title}

{feas_note}

{feas_header}
| --- | ---: | ---: | :---: | :---: | :---: |
{feas_lines}

## 4. Kiểm tra khung dự án Android Production (`android/`)

| Tiêu chí kiểm tra | Trạng thái |
| --- | --- |
{audit_lines}

## 5. Manifest Artifacts (`bundle_manifest.json`)

| Artifact | Quantization | Size | SHA-256 (prefix) | Gate |
| --- | --- | ---: | --- | --- |
{art_lines}

*(Báo cáo được sinh tự động bởi `python -m edge_android.capstone` trong CI.)*
"""


def run_capstone(
    run_date: str,
    output_dir: Path,
    report_md: Path,
    force: bool = False,
) -> BundleManifest:
    """Execute the full end-to-end Android deployment bundle and release gate pipeline."""
    if output_dir.exists():
        if force:
            shutil.rmtree(output_dir)
        elif any(output_dir.iterdir()):
            raise FileExistsError(
                f"Output directory '{output_dir}' is not empty. Pass --force to overwrite."
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    opt_dir = output_dir / "optimized"

    rng = np.random.default_rng(123)
    conv_fp32 = build_mobile_conv_onnx(output_dir / "mobile_conv_fp32.onnx", seed=42)
    mlp_fp32 = build_smol_mlp_onnx(output_dir / "smol_mlp_fp32.onnx", seed=42)

    # 32 calibration samples + 64 held-out evaluation samples (1.56% top-1 granularity).
    conv_samples = [rng.normal(0.0, 1.0, size=(1, 3, 32, 32)).astype(np.float32) for _ in range(96)]
    mlp_samples = [rng.normal(0.0, 1.0, size=(1, 64)).astype(np.float32) for _ in range(96)]

    conv_opt_rows = optimize_and_compare_ort(conv_fp32, opt_dir, conv_samples[0])
    conv_qdq = quantize_onnx_static_qdq(
        conv_fp32, output_dir / "mobile_conv_int8_qdq.onnx", conv_samples[:32]
    )
    mlp_dyn = quantize_onnx_dynamic_uint8(mlp_fp32, output_dir / "smol_mlp_dyn_uint8.onnx")

    conv_parity = evaluate_onnx_parity(conv_fp32, conv_qdq, conv_samples[32:])
    mlp_parity = evaluate_onnx_parity(mlp_fp32, mlp_dyn, mlp_samples[32:])

    conv_lat = measure_cold_vs_warm_ort(conv_qdq, conv_samples[32])
    mlp_lat = measure_cold_vs_warm_ort(mlp_dyn, mlp_samples[32])

    thresholds = ReleaseGateThresholds(
        min_cosine_sim=0.985,
        max_kl_div=0.05,
        min_top1_agreement=0.95,
        max_size_mb=50.0,
        max_p95_latency_ms=15.0,
    )
    conv_gate = evaluate_release_gate(
        cosine_sim=conv_parity["mean_cosine_sim"],
        kl_div=conv_parity["mean_kl_div"],
        top1_agreement=conv_parity["top1_agreement"],
        size_mb=conv_parity["quant_kb"] / 1024.0,
        p95_latency_ms=conv_lat["warm_p95_ms"],
        thresholds=thresholds,
    )
    mlp_gate = evaluate_release_gate(
        cosine_sim=mlp_parity["mean_cosine_sim"],
        kl_div=mlp_parity["mean_kl_div"],
        top1_agreement=mlp_parity["top1_agreement"],
        size_mb=mlp_parity["quant_kb"] / 1024.0,
        p95_latency_ms=mlp_lat["warm_p95_ms"],
        thresholds=thresholds,
    )

    feasibility_matrix: list[dict[str, object]] = []
    for model_name in (
        "SmolLM2-135M",
        "SmolLM2-360M",
        "Qwen2.5-0.5B",
        "Gemma-3-1B",
        "Qwen2.5-1.5B",
    ):
        spec = SMOL_MODEL_SPECS[model_name]
        low_r = evaluate_android_memory_budget(
            spec,
            DEVICE_PROFILES["android_low_4gb"],
            weight_bits=4,
            kv_bits=16,
            seq_len=2048,
            group_size=64,
            use_mmap=True,
        )
        mid_r = evaluate_android_memory_budget(
            spec,
            DEVICE_PROFILES["android_mid_6gb"],
            weight_bits=4,
            kv_bits=16,
            seq_len=2048,
            group_size=64,
            use_mmap=True,
        )
        flag_r = evaluate_android_memory_budget(
            spec,
            DEVICE_PROFILES["android_flagship_12gb"],
            weight_bits=4,
            kv_bits=16,
            seq_len=2048,
            group_size=64,
            use_mmap=True,
        )
        feasibility_matrix.append(
            {
                "model": model_name,
                "weight_mib": low_r["weight_mib"],
                "kv_mib": low_r["kv_mib"],
                "low": f"{low_r['total_pss_mib']} MiB (**{low_r['lmkd_risk']}**)",
                "mid": f"{mid_r['total_pss_mib']} MiB (**{mid_r['lmkd_risk']}**)",
                "flagship": f"{flag_r['total_pss_mib']} MiB (**{flag_r['lmkd_risk']}**)",
            }
        )

    thermal_policy: dict[str, dict[str, int | str]] = {}
    for code in range(5):
        action = decide_thermal_action(code)
        thermal_policy[str(action["status_name"])] = {
            "max_threads": int(action["max_threads"]),
            "max_new_tokens": int(action["max_new_tokens"]),
            "route": str(action["route"]),
        }

    android_audit = validate_android_skeleton(get_android_dir())
    manifest = BundleManifest(
        run_date=run_date,
        android_audit_passed=bool(android_audit["all_passed"]),
        gate_passed=bool(conv_gate.passed and mlp_gate.passed and android_audit["all_passed"]),
        artifacts=[
            ArtifactEntry(
                name="mobile_conv",
                filename=conv_qdq.name,
                sha256=sha256_file(conv_qdq),
                size_bytes=conv_qdq.stat().st_size,
                quantization="static_int8_qdq",
                gate_passed=conv_gate.passed,
            ),
            ArtifactEntry(
                name="smol_mlp",
                filename=mlp_dyn.name,
                sha256=sha256_file(mlp_dyn),
                size_bytes=mlp_dyn.stat().st_size,
                quantization="dynamic_uint8",
                gate_passed=mlp_gate.passed,
            ),
        ],
        thermal_policy=thermal_policy,
    )

    manifest_path = output_dir / "bundle_manifest.json"
    atomic_write_text(manifest_path, json.dumps(manifest.model_dump(), indent=2) + "\n")

    report_text = _render_report_qmd(
        run_date=run_date,
        conv_opt_rows=conv_opt_rows,
        conv_parity=conv_parity,
        conv_latency=conv_lat,
        mlp_parity=mlp_parity,
        mlp_latency=mlp_lat,
        feasibility_matrix=feasibility_matrix,
        android_audit=android_audit,
        manifest=manifest,
        thresholds=thresholds,
    )
    atomic_write_text(report_md, report_text)
    return manifest


def main() -> None:
    default_date = datetime.now(UTC).strftime("%Y-%m-%d")
    parser = argparse.ArgumentParser(description="Run end-to-end Android release gate capstone.")
    parser.add_argument("--run-date", default=default_date)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/capstone"))
    parser.add_argument("--report-md", type=Path, default=Path("reports/latest-release-gate.qmd"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest = run_capstone(
        run_date=args.run_date,
        output_dir=args.output_dir,
        report_md=args.report_md,
        force=args.force,
    )
    print(
        f"Capstone complete | gate_passed={manifest.gate_passed} "
        f"| android_audit={manifest.android_audit_passed} "
        f"| artifacts={len(manifest.artifacts)}"
    )
    for art in manifest.artifacts:
        print(
            f"  - {art.name}: {art.filename} ({art.size_bytes / 1024.0:.2f} KB, "
            f"sha256={art.sha256[:12]}..., gate={art.gate_passed})"
        )
    if not manifest.gate_passed:
        print("ERROR: Release gate failed (fail-closed).", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
