"""Android edge runtime catalog (2026 landscape) and ORT thread-scaling benchmark."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

VALID_MODALITIES = {"slm", "llm", "vision", "audio", "encoder"}

DEPRECATED_RUNTIMES: dict[str, str] = {
    "NNAPI": (
        "Officially deprecated since Android 15 (API 35). Do not use NnApiDelegate for new "
        "projects; migrate to LiteRT CompiledModel / vendor delegates (QNN, MediaTek) "
        "or ExecuTorch."
    ),
    "MediaPipe LLM Inference API": (
        "Maintenance-only mode for new generative workloads; Google AI Edge recommends LiteRT-LM "
        "(.litertlm) for active Android SLM deployment."
    ),
}

RUNTIME_CATALOG: list[dict[str, str]] = [
    {
        "name": "LiteRT / LiteRT-LM",
        "format": ".tflite / .litertlm",
        "backends": "CPU (XNNPACK), GPU, NPU (CompiledModel / vendor delegates)",
        "strengths": (
            "Turn-key Google AI Edge stack, LLGuidance constrained decoding, ModelSync, MTP."
        ),
        "watchouts": "Verify operator coverage on non-flagship SoCs before shipping NPU path.",
    },
    {
        "name": "ExecuTorch 1.0",
        "format": ".pte",
        "backends": "XNNPACK (+ Arm KleidiAI / SME2), Qualcomm QNN (Hexagon NPU)",
        "strengths": "Native torch.export lowering, Maven Central AAR, strong PyTorch fidelity.",
        "watchouts": "Requires static shapes & careful partitioning to avoid CPU fallback islands.",
    },
    {
        "name": "ONNX Runtime / ORT GenAI",
        "format": ".onnx",
        "backends": "CPU (MLAS / XNNPACK), QNN EP, NNAPI legacy (avoid on API 35+)",
        "strengths": "Cross-framework IR, mature QDQ INT8 tooling, clean Android/C++ APIs.",
        "watchouts": "Larger binary if all EPs are linked; trim operators for strict APK budgets.",
    },
    {
        "name": "llama.cpp / GGUF",
        "format": ".gguf",
        "backends": "CPU (NEON / Arm KleidiAI), Vulkan GPU",
        "strengths": "Simple C++ JNI integration, broad GGUF community quants (Q4_K_M, Q4_0).",
        "watchouts": (
            "CPU-heavy sustained runs increase thermal throttling compared with tuned NPU."
        ),
    },
    {
        "name": "Android AICore (Gemini Nano)",
        "format": "System-managed",
        "backends": "OS-shared system service & NPU",
        "strengths": "Zero APK model download cost; shared weights across system apps.",
        "watchouts": "Limited to supported devices/APIs; cannot ship custom fine-tuned weights.",
    },
]


def recommend_runtime(
    modality: str,
    target_fleet: str,
    needs_constrained_json: bool = False,
    apk_size_strict: bool = False,
    custom_pytorch_ops: bool = False,
) -> dict[str, str]:
    """Return a structured runtime recommendation based on deployment constraints."""
    mod = modality.lower().strip()
    if mod not in VALID_MODALITIES:
        raise ValueError(
            f"Unsupported modality '{modality}'. Expected one of: {sorted(VALID_MODALITIES)}"
        )
    fleet = target_fleet.lower().strip()

    if mod in {"slm", "llm"}:
        if apk_size_strict and fleet == "flagship":
            return {
                "primary": "Android AICore (Gemini Nano)",
                "fallback": "LiteRT-LM",
                "reason": (
                    "Zero app download overhead on supported flagships; fallback to LiteRT-LM "
                    "for unsupported devices or custom weights."
                ),
            }
        if needs_constrained_json:
            return {
                "primary": "LiteRT-LM",
                "fallback": "llama.cpp (grammar sampler)",
                "reason": (
                    "Built-in LLGuidance constrained decoding enforces JSON schemas at token "
                    "sampling time without post-hoc retry loops."
                ),
            }
        if custom_pytorch_ops:
            return {
                "primary": "ExecuTorch 1.0",
                "fallback": "ONNX Runtime GenAI",
                "reason": "Direct torch.export lowering + XNNPACK/KleidiAI or QNN delegation.",
            }
        if fleet == "broad_android":
            return {
                "primary": "llama.cpp / GGUF",
                "fallback": "LiteRT-LM (CPU/GPU)",
                "reason": (
                    "Predictable CPU portability via NEON/KleidiAI with zero vendor SDK lock."
                ),
            }
        return {
            "primary": "LiteRT-LM",
            "fallback": "ExecuTorch 1.0 (QNN)",
            "reason": "Strong Android integration across CPU/GPU/NPU with differential updates.",
        }

    # Vision / Audio / Encoder
    if custom_pytorch_ops:
        return {
            "primary": "ExecuTorch 1.0",
            "fallback": "ONNX Runtime",
            "reason": "Cleanest PyTorch-to-.pte lowering with XNNPACK/KleidiAI and QNN backends.",
        }
    if apk_size_strict:
        return {
            "primary": "LiteRT (CompiledModel)",
            "fallback": "ExecuTorch 1.0 (minimal build)",
            "reason": "Smallest runtime footprint and Play Services delivery integration.",
        }
    return {
        "primary": "ONNX Runtime",
        "fallback": "LiteRT (CompiledModel)",
        "reason": "Cross-framework .onnx IR, deterministic CPU execution, easy desktop CI parity.",
    }


def benchmark_ort_thread_scaling(
    onnx_path: Path,
    sample_input: np.ndarray,
    thread_counts: tuple[int, ...] = (1, 2, 4, 8),
    enable_cpu_mem_arena: bool = True,
    allow_spinning: bool = False,
    warmup: int = 5,
    runs: int = 25,
) -> list[dict[str, float | int | bool]]:
    """Measure ORT CPU latency across intra-op thread counts to spot oversubscription."""
    if runs <= 0:
        raise ValueError("runs must be positive")
    if not thread_counts or any(t <= 0 for t in thread_counts):
        raise ValueError("thread_counts must contain positive integers")

    rows: list[dict[str, float | int | bool]] = []
    for threads in thread_counts:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.enable_cpu_mem_arena = enable_cpu_mem_arena
        opts.add_session_config_entry(
            "session.intra_op.allow_spinning", "1" if allow_spinning else "0"
        )
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        sess = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        in_name = sess.get_inputs()[0].name
        for _ in range(warmup):
            sess.run(None, {in_name: sample_input})

        samples_ms: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            sess.run(None, {in_name: sample_input})
            samples_ms.append((time.perf_counter() - t0) * 1e3)

        rows.append(
            {
                "threads": threads,
                "cpu_mem_arena": enable_cpu_mem_arena,
                "median_ms": round(float(np.median(samples_ms)), 4),
                "p95_ms": round(float(np.percentile(samples_ms, 95)), 4),
            }
        )
    return rows
