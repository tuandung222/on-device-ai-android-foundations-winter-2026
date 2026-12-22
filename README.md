# On-Device AI on Android Foundations — Small Models & SLMs (`winter-2026`)

Giáo trình tiếng Việt cô đọng, kèm code thực thi kiểm chứng dành cho AI Engineer / ML Engineer muốn nắm vững nguyên lý hệ thống, công cụ 2026 và quy trình thực chiến để đưa mô hình nhỏ & Small Language Model (`135M–1.7B`) lên thiết bị Android production.

- **Website (GitHub Pages):** https://tuandung222.github.io/on-device-ai-android-foundations-winter-2026/
- **Slide giảng dạy (Reveal.js, 5 bộ):** https://tuandung222.github.io/on-device-ai-android-foundations-winter-2026/slides/
- **Báo cáo Release Gate tự động:** https://tuandung222.github.io/on-device-ai-android-foundations-winter-2026/reports/latest-release-gate.html
- **Từ điển thuật ngữ (51 mục):** https://tuandung222.github.io/on-device-ai-android-foundations-winter-2026/glossary.html
- **Tác giả:** `tuandung222`

## Cấu trúc 10 Module (00–09)

0. **Nền tảng Kiến trúc Phần cứng, Biểu diễn Số & Đồ thị Tính toán** — Dành cho kỹ sư có nền tảng Deep Learning & toán cơ bản: `MAC`/`SIMD`, Tháp bộ nhớ (`Registers → Cache → SRAM → LPDDR`), CPU vs GPU vs NPU (`Systolic Array`), cấu trúc bit `FP32`/`BF16`/`FP16`/`INT8`/`INT4`, `1D Memory` & `Cache Line 64 B`, và `Computation Graph (DAG)` + `Operator Fusion`.

1. **Phần cứng Di động, Roofline & Giới hạn Vật lý của Bộ nhớ** — SoC không đồng nhất (`heterogeneous SoC`), LPDDR, năng lượng Horowitz (2014), Mô hình Roofline (theo băng thông hiệu dụng), `effective_bpw`, và 6 cấu hình SLM thật (`SmolLM2`, `Qwen2.5`, `Gemma-3`).
2. **Graph Capture, Lowering & Định dạng Nhị phân** — `torch.export` + `Dim`, `Conv+BN` fusion, `NCHW↔NHWC`, Static Memory Arena, Fallback ping-pong & `mmap()`.
3. **Kỹ thuật Lượng tử hóa (Quantization)** — `SQNR`, Affine INT8, `cross-terms` bất đối xứng, Group-wise INT4 (chống underflow cho scale FP16), SmoothQuant (`+10.28 dB`), Calibration, STE & ORT `QDQ` / `Dynamic UINT8`.
4. **Hệ sinh thái Runtime & Delegation trên Android (2026)** — Cảnh báo **NNAPI deprecated (API 35)**, so sánh LiteRT-LM, ExecuTorch 1.0, ORT GenAI, `llama.cpp`, AICore, code Kotlin tích hợp, Operator Stripping & Thread Scaling.
5. **Hệ thống SLM: Prefill, Decode & KV-Cache** — `GQA`/`MQA`, Sliding Window (`Gemma-3-1B`), Attention Sinks + `RoPE`, Static Ring-Buffer KV-cache, Chunked Prefill & Streaming UTF-8 tiếng Việt.
6. **Android OS, NDK, Quản lý nhiệt & Đóng gói** — Bảng đối chiếu khái niệm Python ↔ Android, mã nguồn mẫu Kotlin/C++20 JNI (`DirectByteBuffer`), `PSS/RSS/lmkd`, Android 14+ `TRIM_MEMORY_BACKGROUND`, **R8/ProGuard**, **16 KB Page Size (`onnxruntime-android:1.32.0`)**, & **`com.android.ai-pack`**.
7. **Benchmark, Kiểm soát Suy giảm Chất lượng & Telemetry** — Cold vs Warm, Thermal Curve (`300s`), đảo nhãn top-1 ở mẫu sát nút (near-tie flip), `android/edge_trace.pbtxt` Perfetto config, đánh giá tiếng Việt & Release Gate.
8. **Capstone: Android Release Bundle** — Pipeline CI **fail-closed** (`top1 >= 95%`, 64 mẫu đánh giá, `exit 1` khi không đạt), `SHA-256` Manifest, Dual-slot Rollback & Checklist 20 hạng mục phân mức ưu tiên `[P0]`/`[P1]`.
9. **Quy trình Dev A–Z & Giả lập 0 đồng** — Setup macOS/Linux/Windows, `sdkmanager`/`avdmanager`, chương trình CLI **`edge_cli_smoke`** (biên dịch từ `edge_cli_smoke.cpp`) chạy thật trên **AVD 16 KB**, **Android Device Streaming (`~30 phút`/tháng)**, **Qualcomm AI Hub (`qai_hub`)**, **Firebase Test Lab Spark** & bộ đọc phân đoạn ELF hỗ trợ `readelf -lW`, `readelf -l` (định dạng ngắt 2 dòng của GNU) và `objdump -p`.

## Cấu trúc thư mục

```text
on-device-ai-android-foundations-winter-2026/
├── _quarto.yml, index.qmd, syllabus.qmd, glossary.qmd, styles.css
├── docs/                  # 10 bài giảng chuyên sâu (00–09, Python chunks thực thi trong pytest)
├── slides/                # 5 bộ slide Reveal.js kèm biểu đồ/Mermaid & speaker notes
├── labs/                  # 4 bài lab độc lập chạy trên CPU
├── src/edge_android/      # Toolkit Python (11 module, không phụ thuộc gói nặng như scipy)
├── android/               # Reference skeleton (Kotlin + C++20 JNI + edge_cli_smoke + R8 + ai-pack + edge_trace.pbtxt)
├── reports/               # Báo cáo Release Gate tự động (bảng ma trận 5×3 gọn gàng)
├── tests/                 # Unit tests + kiểm thử rà soát QMD, rò rỉ đường dẫn & chuẩn thuật ngữ
└── .github/workflows/     # lint-and-guard, test-labs, deploy-docs, demo-edge-release-gate
```

## Chạy nhanh trên máy cá nhân

```bash
uv sync
make labs       # Chạy 4 bài lab độc lập
make capstone   # Chạy end-to-end Capstone (fail-closed) & cập nhật báo cáo
make lint       # ruff check + ruff format --check
make test       # pytest (bao gồm thực thi mọi code chunk trong docs/01..09)
```
