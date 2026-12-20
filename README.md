# On-Device AI on Android Foundations — Smol Models & SLMs (`winter-2026`)

Giáo trình tiếng Việt theo hướng **local-first, zero-slop, executable-first** dành cho AI Engineer / ML Engineer muốn nắm vững nguyên lý hệ thống, công cụ 2026 và những rủi ro thực chiến khi đưa smol model & Small Language Model (`135M–1.7B`) lên thiết bị Android production.

- **Website (GitHub Pages):** https://tuandung222.github.io/on-device-ai-android-foundations-winter-2026/
- **Slide giảng dạy (Reveal.js):** https://tuandung222.github.io/on-device-ai-android-foundations-winter-2026/slides/
- **Báo cáo Release Gate tự động:** https://tuandung222.github.io/on-device-ai-android-foundations-winter-2026/reports/latest-release-gate.html
- **Tác giả duy nhất:** `tuandung222`

## Cấu trúc 9 Module

1. **Mobile Silicon, Roofline & Memory Physics** — SoC dị thể, tường băng thông LPDDR, mô hình Roofline & trần decode cho 6 smol models (`SmolLM2`, `Qwen2.5`, `Gemma-3`).
2. **Graph Capture, Lowering & Binary Formats** — ONNX IR, Conv+BN fusion (`ORT_ENABLE_BASIC` / `ALL`), bẫy NPU↔CPU fallback ping-pong, FlatBuffers vs Protobuf & `mmap()`.
3. **Quantization Engineering** — Affine INT8, `INT32` accumulator, Group-wise INT4, SmoothQuant (+`10.65 dB` SQNR trên kênh outlier), AWQ/GPTQ/SpinQuant, ORT Static INT8 QDQ & Dynamic UINT8.
4. **Android Runtimes & Delegation Landscape (2026)** — Cảnh báo **NNAPI deprecated (Android 15)**, so sánh LiteRT-LM, ExecuTorch 1.0, ORT GenAI, `llama.cpp`, Android AICore & thực nghiệm thread oversubscription.
5. **Smol LM Systems: Prefill, Decode & KV-Cache** — GQA/MQA, Sliding Window (`Gemma-3-1B`), Vocab lớn (`30.2%` params), Static Ring-Buffer KV-cache & INT8 KV, JSON constrained decoding.
6. **Android OS, NDK, Thermal & Packaging** — Zero-copy JNI (`DirectByteBuffer`), Native RSS vs JVM Heap, `lmkd`, Thermal API, chuẩn **16 KB Page Size (NDK r27+)**, Play AI Packs & SHA-256 atomic delivery.
7. **Benchmarking, Quality Regression & Telemetry** — Cold vs Warm, Sustained Thermal Curve (`300s`), Near-tie margin flips, Perfetto & Release Gate.
8. **Capstone: End-to-End Android Deployment Bundle** — Pipeline reproducible sinh `bundle_manifest.json` (SHA-256, `16 KB`, `arm64-v8a`), báo cáo CI tự động & 20-Point Readiness Checklist.
9. **Dev Workflow A–Z & Zero-Cost Simulators** — Cài đặt workstation, NDK cross-compile CLI, **Android Emulator 16 KB**, **Android Device Streaming (Firebase Spark)**, **Qualcomm AI Hub (`qai_hub`)**, **Firebase Test Lab (`10` ảo + `5` thật/ngày)** & kiểm tra `readelf -l`.

## Cấu trúc thư mục

```text
on-device-ai-android-foundations-winter-2026/
├── _quarto.yml, index.qmd, syllabus.qmd, glossary.qmd, styles.css
├── docs/                  # 9 bài giảng chuyên sâu (Python chunks chạy kiểm chứng trong pytest)
├── slides/                # 4 bộ slide Reveal.js kèm speaker notes
├── labs/                  # 4 bài lab độc lập chạy trên CPU
├── src/edge_android/      # Toolkit Python (specs, roofline, graph_export, quantization, runtimes, slm_kv, android_guard, benchmark_gate, dev_workflow, capstone)
├── android/               # Reference skeleton (Kotlin + C++20 JNI + CMake 16 KB align + Gradle Play AI Pack)
├── reports/               # Báo cáo Release Gate sinh tự động trong CI
├── tests/                 # Unit tests + QMD/workflow/leak guard tests
└── .github/workflows/     # lint-and-guard, test-labs, deploy-docs, demo-edge-release-gate
```

## Chạy nhanh tại máy cá nhân

```bash
uv sync
make labs       # Chạy 4 bài lab độc lập
make capstone   # Chạy end-to-end Capstone & cập nhật báo cáo
make lint       # ruff check + ruff format --check
make test       # pytest (bao gồm thực thi mọi code chunk trong docs/*.qmd)
```
