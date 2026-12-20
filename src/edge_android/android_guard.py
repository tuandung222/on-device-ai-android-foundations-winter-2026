"""Android OS memory/lmkd budget simulator, thermal policy, and skeleton auditor."""

from __future__ import annotations

from pathlib import Path

from edge_android.roofline import MIB_BYTES, compute_kv_cache_bytes, compute_weight_bytes
from edge_android.specs import DeviceProfile, ModelSpec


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
) -> dict[str, float | str | bool]:
    """Estimate Android PSS/RSS breakdown and lmkd OOM risk for a model/device pair."""
    weight_mib = (
        compute_weight_bytes(spec, weight_bits=weight_bits, group_size=group_size) / MIB_BYTES
    )
    kv_mib = compute_kv_cache_bytes(spec, seq_len=seq_len, kv_bits=kv_bits) / MIB_BYTES

    if use_mmap:
        # mmap weights are clean file-backed pages reclaimable by the kernel under pressure,
        # though active pages still count toward working-set PSS during inference.
        file_mmap_mib = weight_mib
        anon_rss_mib = app_baseline_mib + kv_mib + activation_scratch_mib
        total_pss_mib = anon_rss_mib + (0.65 * weight_mib)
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
    """Map Android PowerManager.THERMAL_STATUS_* (0..4+) to graceful degradation policy."""
    mapping: dict[int, tuple[str, int, int, str]] = {
        0: ("NONE", 4, 256, "on_device_full"),
        1: ("LIGHT", 4, 256, "on_device_full"),
        2: ("MODERATE", 2, 160, "on_device_throttled"),
        3: ("SEVERE", 1, 96, "on_device_minimal_or_cloud"),
        4: ("CRITICAL", 0, 0, "unload_and_cloud_fallback"),
    }
    key = max(0, min(int(thermal_status), 4))
    name, threads, max_tokens, route = mapping[key]
    return {
        "thermal_status": key,
        "status_name": name,
        "max_threads": threads,
        "max_new_tokens": max_tokens,
        "route": route,
    }


def validate_android_skeleton(android_dir: Path) -> dict[str, object]:
    """Audit the reference Android skeleton for 2025/2026 production compliance."""
    gradle_app = android_dir / "app" / "build.gradle.kts"
    gradle_pack = android_dir / "ai-model-pack" / "build.gradle.kts"
    cmake_file = android_dir / "app" / "src" / "main" / "cpp" / "CMakeLists.txt"
    jni_file = android_dir / "app" / "src" / "main" / "cpp" / "jni_bridge.cpp"
    engine_kt = (
        android_dir
        / "app"
        / "src"
        / "main"
        / "java"
        / "dev"
        / "tuandung222"
        / "edgeai"
        / "EdgeInferenceEngine.kt"
    )
    guard_kt = (
        android_dir
        / "app"
        / "src"
        / "main"
        / "java"
        / "dev"
        / "tuandung222"
        / "edgeai"
        / "ThermalMemoryGuard.kt"
    )
    delivery_kt = (
        android_dir
        / "app"
        / "src"
        / "main"
        / "java"
        / "dev"
        / "tuandung222"
        / "edgeai"
        / "ModelDeliveryManager.kt"
    )

    def _read(path: Path) -> str:
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    gradle_txt = _read(gradle_app)
    pack_txt = _read(gradle_pack)
    cmake_txt = _read(cmake_file)
    jni_txt = _read(jni_file)
    engine_txt = _read(engine_kt)
    guard_txt = _read(guard_kt)
    delivery_txt = _read(delivery_kt)

    # Ensure no actual NnApiDelegate code usage (comments explaining avoidance are fine).
    code_lines_gradle = "\n".join(
        ln for ln in gradle_txt.splitlines() if not ln.strip().startswith("//")
    )
    code_lines_engine = "\n".join(
        ln for ln in engine_txt.splitlines() if not ln.strip().startswith("//")
    )

    checks: dict[str, bool] = {
        "page_size_16kb_linker_flag": "max-page-size=16384" in cmake_txt,
        "ndk_r27_or_newer": 'ndkVersion = "27.' in gradle_txt or 'ndkVersion = "28.' in gradle_txt,
        "arm64_only_abi_filter": '"arm64-v8a"' in gradle_txt,
        "no_deprecated_nnapi_delegate": (
            "NnApiDelegate" not in code_lines_gradle and "NnApiDelegate" not in code_lines_engine
        ),
        "play_ai_pack_configured": "com.android.asset-pack" in pack_txt
        and ":ai-model-pack" in gradle_txt,
        "jni_zero_copy_direct_buffer": "GetDirectBufferAddress" in jni_txt,
        "engine_off_main_thread_autocloseable": "AutoCloseable" in engine_txt
        and "newSingleThreadExecutor" in engine_txt,
        "thermal_and_trim_memory_guards": "THERMAL_STATUS" in guard_txt
        and "onTrimMemory" in guard_txt,
        "sha256_and_atomic_delivery": "SHA-256" in delivery_txt
        and ("ATOMIC_MOVE" in delivery_txt or "renameTo" in delivery_txt),
    }

    return {
        "all_passed": all(checks.values()),
        "passed_count": sum(checks.values()),
        "total_checks": len(checks),
        "checks": checks,
    }
