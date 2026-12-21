# On-Device AI on Android Foundations — Small Models & SLMs (`winter-2026`)

Giáo trình tiếng Việt cô đọng, kiểm chứng bằng mã thực thi dành cho AI Engineer / ML Engineer muốn nắm vững nguyên lý hệ thống, công cụ 2026 và quy trình thực chiến để đưa mô hình nhỏ & Small Language Model (`135M–1.7B`) lên thiết bị Android production.

- **Website (GitHub Pages):** https://tuandung222.github.io/on-device-ai-android-foundations-winter-2026/
- **Slide giảng dạy (Reveal.js, 5 bộ):** https://tuandung222.github.io/on-device-ai-android-foundations-winter-2026/slides/
- **Báo cáo Release Gate tự động:** https://tuandung222.github.io/on-device-ai-android-foundations-winter-2026/reports/latest-release-gate.html
- **Từ điển thuật ngữ (51 mục):** https://tuandung222.github.io/on-device-ai-android-foundations-winter-2026/glossary.html
- **Tác giả duy nhất:** `tuandung222`

## Cấu trúc 9 Module

1. **Phần cứng Di động, Roofline & Vật lý Bộ nhớ** — SoC dị thể, LPDDR, năng lượng Horowitz (2014), Roofline nhất quán, `effective_bpw`, và 6 cấu hình SLM thật (`SmolLM2`, `Qwen2.5`, `Gemma-3`).
2. **Graph Capture, Lowering & Định dạng Nhị phân** — `torch.export` + `Dim`, `Conv+BN` fusion, `NCHW↔NHWC`, Static Memory Arena, Fallback ping-pong & `mmap()`.
3. **Kỹ thuật Lượng tử hóa (Quantization)** — `SQNR`, Affine INT8, `cross-terms` bất đối xứng, Group-wise INT4 an toàn FP16, SmoothQuant (`+10.28 dB`), Calibration, STE & ORT `QDQ` / `Dynamic UINT8`.
4. **Android Runtimes & Delegation (2026)** — Cảnh báo **NNAPI deprecated (API 35)**, so sánh LiteRT-LM, ExecuTorch 1.0, ORT GenAI, `llama.cpp`, AICore, code Kotlin tích hợp, Operator Stripping & Thread Scaling.
5. **Hệ thống SLM: Prefill, Decode & KV-Cache** — `GQA`/`MQA`, Sliding Window (`Gemma-3-1B`), Attention Sinks + `RoPE`, Static Ring-Buffer KV-cache, Chunked Prefill & Streaming UTF-8 tiếng Việt.
6. **Android OS, NDK, Nhiệt độ & Đóng gói** — Bảng chuyển hệ Python↔Android, inline Kotlin/C++20 JNI (`DirectByteBuffer`), `PSS/RSS/lmkd`, Android 14+ `TRIM_MEMORY_BACKGROUND`, **R8/ProGuard**, **16 KB Page Size (`onnxruntime-android:1.32.0`)**, & **`com.android.ai-pack`**.
7. **Benchmark, Hồi quy Chất lượng & Telemetry** — Cold vs Warm, Thermal Curve (`300s`), Near-tie top-1 flip, `android/edge_trace.pbtxt` Perfetto config, đánh giá tiếng Việt & Release Gate.
8. **Capstone: Android Release Bundle** — Pipeline CI **fail-closed** (`top1 >= 95%`, 64 eval samples, `exit 1` khi trượt), `SHA-256` Manifest, Dual-slot Rollback & Checklist 20 điểm phân hạng `[P0]`/`[P1]`.
9. **Quy trình Dev A–Z & Simulator 0 Đồng** — Setup macOS/Linux/Windows, `sdkmanager`/`avdmanager`, binary **`edge_cli_smoke.cpp`** chạy thật trên **AVD 16 KB**, **Android Device Streaming (`~30 phút`/tháng)**, **Qualcomm AI Hub (`qai_hub`)**, **Firebase Test Lab Spark** & parser ELF `readelf -lW` / 2-line GNU / `objdump -p`.

## Cấu trúc thư mục

```text
on-device-ai-android-foundations-winter-2026/
├── _quarto.yml, index.qmd, syllabus.qmd, glossary.qmd, styles.css
├── docs/                  # 9 bài giảng chuyên sâu (Python chunks thực thi trong pytest)
├── slides/                # 5 bộ slide Reveal.js kèm biểu đồ/Mermaid & speaker notes
├── labs/                  # 4 bài lab độc lập chạy trên CPU
├── src/edge_android/      # Toolkit Python (11 module, zero scipy bloat)
├── android/               # Reference skeleton (Kotlin + C++20 JNI + edge_cli_smoke + R8 + ai-pack + edge_trace.pbtxt)
├── reports/               # Báo cáo Release Gate tự động (ma trận 5x3 gọn)
├── tests/                 # Unit tests + QMD/leak/terminology guard tests
└── .github/workflows/     # lint-and-guard, test-labs, deploy-docs, demo-edge-release-gate
```

## Chạy nhanh tại máy cá nhân

```bash
uv sync
make labs       # Chạy 4 bài lab độc lập
make capstone   # Chạy end-to-end Capstone (fail-closed) & cập nhật báo cáo
make lint       # ruff check + ruff format --check
make test       # pytest (bao gồm thực thi mọi code chunk trong docs/01..09)
```
