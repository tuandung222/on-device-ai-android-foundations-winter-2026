"""Zero-cost Android dev workflow helpers, emulator/device-farm catalog, and ELF parser."""

from __future__ import annotations

import re

SIMULATOR_AND_FARM_CATALOG: list[dict[str, object]] = [
    {
        "name": "Host CPU / Python CI",
        "cost": "$0 (local / GitHub Actions)",
        "location": "Local host",
        "real_npu": False,
        "tests_16kb_page": False,
        "tests_jni_ndk": False,
        "real_latency_valid": False,
        "tests_ui_lifecycle": False,
        "best_for": "Fast export, quantization, parity, and release-gate loops (~5s).",
    },
    {
        "name": "Android Emulator (AVD 16 KB Image)",
        "cost": "$0 (local)",
        "location": "Local AVD (Hypervisor / KVM / WHPX)",
        "real_npu": False,
        "tests_16kb_page": True,
        "tests_jni_ndk": True,
        "real_latency_valid": False,
        "tests_ui_lifecycle": True,
        "best_for": (
            "Kotlin/Compose UI, C++20 JNI, 16 KB page alignment, "
            "onTrimMemory & thermalservice simulation."
        ),
    },
    {
        "name": "Android Device Streaming (Firebase Spark)",
        "cost": "$0 (~30 free min/project/month)",
        "location": "Google / Partner Labs (ADB over SSL)",
        "real_npu": True,
        "tests_16kb_page": True,
        "tests_jni_ndk": True,
        "real_latency_valid": True,
        "tests_ui_lifecycle": True,
        "best_for": "Remote real Pixel/Samsung/Xiaomi/OPPO hardware inside Android Studio.",
    },
    {
        "name": "Qualcomm AI Hub (qai_hub SDK)",
        "cost": "$0 (developer tier)",
        "location": "Cloud-hosted Snapdragon phones",
        "real_npu": True,
        "tests_16kb_page": False,
        "tests_jni_ndk": False,
        "real_latency_valid": True,
        "tests_ui_lifecycle": False,
        "best_for": (
            "Model-level compile/profile/inference across Hexagon NPU, Adreno GPU, and CPU."
        ),
    },
    {
        "name": "Firebase Test Lab (Spark Plan)",
        "cost": "$0 (10 virtual + 5 physical runs/day)",
        "location": "Google Cloud physical & virtual fleet",
        "real_npu": True,
        "tests_16kb_page": True,
        "tests_jni_ndk": True,
        "real_latency_valid": True,
        "tests_ui_lifecycle": True,
        "best_for": "Automated Espresso/Instrumentation/Robo regression tests (resets 00:00 PST).",
    },
]

_APPLE_SILICON_RE = re.compile(r"\b(?:arm64|aarch64|apple|m[1-9])\b")
_TRAILING_HEX_RE = re.compile(r"\b(0x[0-9a-fA-F]+)\s*$")
_OBJDUMP_POW2_RE = re.compile(r"\balign\s+2\*\*(\d+)\b")


def _select_emulator_image(host_os: str) -> str:
    os_key = host_os.lower().replace("_", " ").replace("-", " ")
    if _APPLE_SILICON_RE.search(os_key):
        return "Google Play / Google APIs 16 KB Page Size ARM 64 v8a (Android 15+, API 35)"
    return "Google Play / Google APIs 16 KB Page Size x86_64 (Android 15+, API 35)"


def recommend_dev_environment(
    goal: str,
    host_os: str = "macos_arm64",
    has_physical_phone: bool = False,
) -> dict[str, str | bool]:
    """Recommend the best zero-cost dev/test environment for a concrete engineering task."""
    g = goal.lower().strip()
    emu_img = _select_emulator_image(host_os)

    if g == "quant_parity":
        return {
            "goal": g,
            "primary": "Host CPU / Python CI",
            "secondary": "Qualcomm AI Hub (verify target NPU numerics)",
            "emulator_system_image": emu_img,
            "needs_real_device": False,
            "warning": (
                "Desktop parity catches drift fast, but never infer phone ms from laptop ms."
            ),
        }
    if g == "jni_and_16kb":
        return {
            "goal": g,
            "primary": (
                "Physical USB Phone" if has_physical_phone else "Android Emulator (AVD 16 KB Image)"
            ),
            "secondary": "llvm-readelf -lW / llvm-objdump -p + Firebase Test Lab",
            "emulator_system_image": emu_img,
            "needs_real_device": False,
            "warning": (
                "Debug builds include x86_64 for PC emulators; release builds ship arm64-v8a only."
            ),
        }
    if g == "ui_and_thermal_sim":
        return {
            "goal": g,
            "primary": "Android Emulator (AVD 16 KB Image)",
            "secondary": "Android Device Streaming (Firebase Spark)",
            "emulator_system_image": emu_img,
            "needs_real_device": False,
            "warning": (
                "Run `adb shell cmd thermalservice reset` after testing throttling, "
                "and never publish Emulator tok/s as real hardware throughput."
            ),
        }
    if g == "npu_latency_profile":
        return {
            "goal": g,
            "primary": "Qualcomm AI Hub (qai_hub SDK)",
            "secondary": (
                "Physical USB Phone"
                if has_physical_phone
                else "Android Device Streaming (Firebase Spark)"
            ),
            "emulator_system_image": emu_img,
            "needs_real_device": True,
            "warning": (
                "Emulators have no real Hexagon/APU NPU; always profile latency/power on "
                "real cloud-hosted or physical silicon."
            ),
        }
    if g == "real_device_adb_debug":
        return {
            "goal": g,
            "primary": (
                "Physical USB Phone"
                if has_physical_phone
                else "Android Device Streaming (Firebase Spark)"
            ),
            "secondary": "Android Emulator (AVD 16 KB Image)",
            "emulator_system_image": emu_img,
            "needs_real_device": True,
            "warning": (
                "Device Streaming resets the remote phone after disconnect - "
                "save Perfetto traces and logs locally before ending the session."
            ),
        }
    if g == "ci_instrumentation":
        return {
            "goal": g,
            "primary": "Firebase Test Lab (Spark Plan)",
            "secondary": "Host CPU / Python CI",
            "emulator_system_image": emu_img,
            "needs_real_device": False,
            "warning": (
                "Spark quota is 10 virtual + 5 physical runs/day (15 total), resetting 00:00 PST."
            ),
        }
    raise ValueError(
        f"Unsupported goal '{goal}'. Expected one of: quant_parity, jni_and_16kb, "
        "ui_and_thermal_sim, npu_latency_profile, real_device_adb_debug, ci_instrumentation."
    )


def build_ndk_cmake_command(
    abi: str = "arm64-v8a",
    api_level: int = 26,
    page_size: int = 16384,
) -> str:
    """Return cross-compile CMake command for building native Android binaries without Gradle."""
    if api_level < 21:
        raise ValueError("api_level must be >= 21 for modern Android NDK builds")
    if page_size not in (4096, 16384):
        raise ValueError("page_size must be 4096 or 16384")
    flex_flag = "ON" if page_size == 16384 else "OFF"
    return (
        "cmake -B build-android -S android/app/src/main/cpp "
        '-DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" '
        f"-DANDROID_ABI={abi} "
        f"-DANDROID_PLATFORM=android-{api_level} "
        f"-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES={flex_flag} "
        "-DCMAKE_BUILD_TYPE=Release "
        f'-DCMAKE_SHARED_LINKER_FLAGS="-Wl,-z,max-page-size={page_size} '
        f'-Wl,-z,common-page-size={page_size}"'
    )


def build_adb_stress_commands(package_name: str = "dev.tuandung222.edgeai") -> dict[str, str]:
    """Return exact ADB commands for Android 14+ memory, thermal, and 16 KB ELF verification."""
    return {
        "trim_background": f"adb shell am send-trim-memory {package_name} BACKGROUND",
        "trim_ui_hidden": f"adb shell am send-trim-memory {package_name} UI_HIDDEN",
        "thermal_severe": "adb shell cmd thermalservice override-status 3",
        "thermal_reset": "adb shell cmd thermalservice reset",
        "meminfo": f"adb shell dumpsys meminfo {package_name}",
        "thermalservice_dump": "adb shell dumpsys thermalservice",
        "elf_alignment_readelf": (
            'llvm-readelf -lW build-android/libedge_ai_jni.so | grep -E "Type|LOAD"'
        ),
        "elf_alignment_objdump": "llvm-objdump -p build-android/libedge_ai_jni.so | grep LOAD",
    }


def check_elf_load_alignment_text(
    tool_output: str,
    required_align: int = 16384,
) -> dict[str, object]:
    """Parse single-line ``readelf -lW``, wrapped 2-line GNU ``readelf -l``, or ``objdump -p``."""
    lines = [ln.strip() for ln in tool_output.splitlines() if ln.strip()]
    load_alignments: list[int] = []
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if line.startswith("LOAD"):
            # Case 1: llvm-objdump -p ("align 2**14")
            pow_match = _OBJDUMP_POW2_RE.search(line)
            if pow_match:
                load_alignments.append(1 << int(pow_match.group(1)))
                idx += 1
                continue
            # Case 2: single-line readelf -lW (contains R/W/E flags on same line)
            tokens = line.split()
            has_flags_on_same_line = len(tokens) >= 7
            if has_flags_on_same_line:
                hex_match = _TRAILING_HEX_RE.search(line)
                if hex_match:
                    load_alignments.append(int(hex_match.group(1), 16))
                    idx += 1
                    continue
            # Case 3: wrapped 2-line GNU readelf -l (Align is trailing hex on next line)
            if idx + 1 < len(lines):
                next_hex = _TRAILING_HEX_RE.search(lines[idx + 1])
                if next_hex:
                    load_alignments.append(int(next_hex.group(1), 16))
                    idx += 2
                    continue
        idx += 1

    if not load_alignments:
        return {
            "compliant": False,
            "load_segments": [],
            "min_align": 0,
            "required_align": required_align,
        }

    min_align = min(load_alignments)
    return {
        "compliant": min_align >= required_align,
        "load_segments": load_alignments,
        "min_align": min_align,
        "required_align": required_align,
    }
