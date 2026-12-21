"""Android OS memory/lmkd budget simulator, thermal policy, and 12-check skeleton auditor."""

from __future__ import annotations

import re
from pathlib import Path

from edge_android.roofline import MIB_BYTES, compute_kv_cache_bytes, compute_weight_bytes
from edge_android.specs import DeviceProfile, ModelSpec

_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_NDK_VER_RE = re.compile(r'ndkVersion\s*=\s*"(?:2[7-9]|[3-9]\d)\.')
_ORT_16K_RE = re.compile(r"onnxruntime-android:1\.(?:2[2-9]|[3-9]\d)\.")


def _strip_comments(text: str) -> str:
    no_block = _BLOCK_COMMENT_RE.sub("", text)
    return "\n".join(ln for ln in no_block.splitlines() if not ln.strip().startswith("//"))


def evaluate_android_memory_budget(
    spec: ModelSpec,
    device: DeviceProfile,
    weight_bits: int = 4,
    kv_bits: int = 16,
    seq_len: int = 2048,
    group_size: int | None = 64,
    use_mmap: bool = True,
    app_baseline_mib: float = 180.0,
    activation_scratch_mib: float = 96.0,
    weight_residency_ratio: float = 0.85,
) -> dict[str, float | str | bool]:
    """Estimate Android PSS/RSS breakdown and lmkd OOM risk for a model/device pair.

    With ``mmap=True``, ``weight_residency_ratio`` represents the fraction of clean
    file-backed weight pages actively resident during autoregressive decode (typically
    80-95% because each token touches nearly every layer).
    """
    if not (0.0 < weight_residency_ratio <= 1.0):
        raise ValueError("weight_residency_ratio must be in (0, 1]")

    weight_mib = (
        compute_weight_bytes(spec, weight_bits=weight_bits, group_size=group_size) / MIB_BYTES
    )
    kv_mib = compute_kv_cache_bytes(spec, seq_len=seq_len, kv_bits=kv_bits) / MIB_BYTES

    if use_mmap:
        file_mmap_mib = weight_mib
        anon_rss_mib = app_baseline_mib + kv_mib + activation_scratch_mib
        total_pss_mib = anon_rss_mib + (weight_residency_ratio * weight_mib)
    else:
        file_mmap_mib = 0.0
        anon_rss_mib = app_baseline_mib + weight_mib + kv_mib + activation_scratch_mib
        total_pss_mib = anon_rss_mib

    budget_mib = device.app_safe_budget_mib
    headroom_mib = budget_mib - total_pss_mib
    util_ratio = total_pss_mib / budget_mib

    if util_ratio <= 0.70:
        risk = "SAFE"
    elif util_ratio <= 0.90:
        risk = "WARN"
    else:
        risk = "HIGH_OOM_RISK"

    return {
        "model": spec.name,
        "device": device.id,
        "use_mmap": use_mmap,
        "weight_residency_ratio": weight_residency_ratio,
        "weight_mib": round(weight_mib, 1),
        "kv_mib": round(kv_mib, 1),
        "file_mmap_mib": round(file_mmap_mib, 1),
        "anon_rss_mib": round(anon_rss_mib, 1),
        "total_pss_mib": round(total_pss_mib, 1),
        "budget_mib": round(budget_mib, 1),
        "headroom_mib": round(headroom_mib, 1),
        "utilization_pct": round(util_ratio * 100.0, 1),
        "lmkd_risk": risk,
    }


def decide_thermal_action(thermal_status: int) -> dict[str, int | str]:
    """Map Android PowerManager.THERMAL_STATUS_* (0..6) to graceful degradation policy."""
    raw_status = max(0, int(thermal_status))
    mapping: dict[int, tuple[str, int, int, str]] = {
        0: ("NONE", 4, 256, "on_device_full"),
        1: ("LIGHT", 4, 256, "on_device_full"),
        2: ("MODERATE", 2, 160, "on_device_throttled"),
        3: ("SEVERE", 1, 96, "on_device_minimal_or_cloud"),
        4: ("CRITICAL", 0, 0, "unload_and_cloud_fallback"),
        5: ("EMERGENCY", 0, 0, "unload_and_cloud_fallback"),
        6: ("SHUTDOWN", 0, 0, "unload_and_cloud_fallback"),
    }
    key = min(raw_status, 6)
    name, threads, max_tokens, route = mapping[key]
    return {
        "thermal_status": raw_status,
        "status_name": name,
        "max_threads": threads,
        "max_new_tokens": max_tokens,
        "route": route,
    }


def validate_android_skeleton(android_dir: Path) -> dict[str, object]:
    """Audit the reference Android skeleton for 2025/2026 production compliance."""
    gradle_app = android_dir / "app" / "build.gradle.kts"
    gradle_pack = android_dir / "ai-model-pack" / "build.gradle.kts"
    proguard_file = android_dir / "app" / "proguard-rules.pro"
    cmake_file = android_dir / "app" / "src" / "main" / "cpp" / "CMakeLists.txt"
    jni_file = android_dir / "app" / "src" / "main" / "cpp" / "jni_bridge.cpp"
    smoke_cpp = android_dir / "app" / "src" / "main" / "cpp" / "edge_cli_smoke.cpp"
    kt_base = android_dir / "app" / "src" / "main" / "java" / "dev" / "tuandung222" / "edgeai"
    engine_kt = kt_base / "EdgeInferenceEngine.kt"
    guard_kt = kt_base / "ThermalMemoryGuard.kt"
    delivery_kt = kt_base / "ModelDeliveryManager.kt"

    def _read(path: Path) -> str:
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    gradle_code = _strip_comments(_read(gradle_app))
    pack_code = _strip_comments(_read(gradle_pack))
    proguard_txt = _read(proguard_file)
    cmake_txt = _read(cmake_file)
    jni_code = _strip_comments(_read(jni_file))
    engine_code = _strip_comments(_read(engine_kt))
    guard_code = _strip_comments(_read(guard_kt))
    delivery_code = _strip_comments(_read(delivery_kt))

    checks: dict[str, bool] = {
        "page_size_16kb_linker_flag": (
            "max-page-size=16384" in cmake_txt
            and "ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON" in gradle_code
        ),
        "ndk_r27_or_newer": bool(_NDK_VER_RE.search(gradle_code)),
        "ort_16kb_compatible_version": bool(_ORT_16K_RE.search(gradle_code)),
        "arm64_release_and_x86_64_debug_abi": (
            '"arm64-v8a"' in gradle_code and '"x86_64"' in gradle_code and "release" in gradle_code
        ),
        "no_deprecated_nnapi_delegate": (
            "NnApiDelegate" not in gradle_code and "NnApiDelegate" not in engine_code
        ),
        "play_ai_pack_configured": (
            "com.android.ai-pack" in pack_code
            and "aiPack {" in pack_code
            and "com.google.android.play:ai-delivery" in gradle_code
        ),
        "jni_zero_copy_null_safe": (
            "GetDirectBufferAddress" in jni_code
            and "input_direct_buf == nullptr" in jni_code
            and "std::memmove" in jni_code
        ),
        "engine_off_main_thread_autocloseable": (
            "AutoCloseable" in engine_code
            and "newSingleThreadExecutor" in engine_code
            and "RejectedExecutionException" in engine_code
        ),
        "thermal_and_api34_trim_memory_guards": (
            "THERMAL_STATUS" in guard_code
            and "TRIM_MEMORY_BACKGROUND" in guard_code
            and "registerComponentCallbacks" in guard_code
            and "level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL" not in guard_code
        ),
        "sha256_and_atomic_delivery": (
            "SHA-256" in delivery_code
            and "ATOMIC_MOVE" in delivery_code
            and "AtomicMoveNotSupportedException" in delivery_code
        ),
        "proguard_jni_keep_rules": "native <methods>" in proguard_txt,
        "native_smoke_cli_target": (
            smoke_cpp.is_file() and "add_executable(edge_cli_smoke" in cmake_txt
        ),
    }

    return {
        "all_passed": all(checks.values()),
        "passed_count": sum(checks.values()),
        "total_checks": len(checks),
        "checks": checks,
    }
