# Android Reference Skeleton (NDK r27+, 16 KB Page Size, Play AI Pack)

Thư mục này chứa bộ **reference skeleton** (mã nguồn mẫu tham chiếu, không kèm `gradlew` / `MainActivity` / Android SDK binary để giữ repo gọn trên CI Linux) minh họa trực tiếp các nguyên lý ở **Module 06–09**:

- `app/build.gradle.kts` - `compileSdk = 35`, NDK r27, `-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON`, `useLegacyPackaging = false`, `onnxruntime-android:1.32.0` (16 KB compliant), tách `debug` (`arm64-v8a` + `x86_64`) vs `release` (`arm64-v8a` + R8), khai báo `:ai-model-pack` & `play:ai-delivery`, **không** dùng `NnApiDelegate`.
- `app/proguard-rules.pro` - Giữ tên class & `native <methods>` khi bật R8/ProGuard ở bản release.
- `ai-model-pack/build.gradle.kts` - Plugin **Play for On-Device AI** thật (`com.android.ai-pack` / `aiPack`, `on-demand`).
- `app/src/main/cpp/CMakeLists.txt` - C++20, cờ `-Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384`, build cả `libedge_ai_jni.so` lẫn binary CLI `edge_cli_smoke`.
- `app/src/main/cpp/edge_cli_smoke.cpp` - Executable smoke test kiểm tra `sysconf(_SC_PAGESIZE)` và chạy thật trên Emulator/máy qua `adb shell` (không cần Gradle APK).
- `app/src/main/cpp/jni_bridge.cpp` - `GetDirectBufferAddress` kèm kiểm tra `nullptr`, căn chỉnh `alignof(float)`, `new (std::nothrow)` và `std::memmove`.
- `app/src/main/java/dev/tuandung222/edgeai/EdgeInferenceEngine.kt` - `AutoCloseable`, executor đơn luồng, `DirectByteBuffer` (`ByteOrder.nativeOrder()`), chống race `close()` / `RejectedExecutionException`.
- `app/src/main/java/dev/tuandung222/edgeai/ThermalMemoryGuard.kt` - Đăng ký `registerComponentCallbacks`, `PowerManager.OnThermalStatusChangedListener`, chuẩn Android 14+ (`TRIM_MEMORY_BACKGROUND`, không unload khi `TRIM_MEMORY_UI_HIDDEN`).
- `app/src/main/java/dev/tuandung222/edgeai/ModelDeliveryManager.kt` - Kiểm chứng `SHA-256`, ghi vào file tạm có tên riêng biệt (unique temp file), gọi `fd.sync()`, sau đó `ATOMIC_MOVE` (có fallback khi FUSE không hỗ trợ).
- `edge_trace.pbtxt` - Cấu hình Perfetto tối giản (ghi trong 10 giây) để trace `sched_switch`, `cpu_frequency` và `atrace`.

## Chạy thử CLI smoke binary thật trên Android Emulator (16 KB AVD)

```bash
# 1. Cross-compile cả libedge_ai_jni.so lẫn binary edge_cli_smoke
cmake -B build-android -S android/app/src/main/cpp \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 \
  -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384"
cmake --build build-android -j

# 2. Xác minh căn chỉnh ELF 16 KB (thấy 0x4000 / 2**14)
llvm-readelf -lW build-android/libedge_ai_jni.so | grep -E "Type|LOAD"
llvm-objdump -p build-android/libedge_ai_jni.so | grep LOAD

# 3. Đẩy binary thực thi edge_cli_smoke (không phải .so!) lên AVD & chạy thật
adb push build-android/edge_cli_smoke /data/local/tmp/
adb shell chmod +x /data/local/tmp/edge_cli_smoke
adb shell /data/local/tmp/edge_cli_smoke
```

## Kiểm thử áp lực bộ nhớ & nhiệt (sau khi nhúng vào app Android Studio)

```bash
adb shell am send-trim-memory dev.tuandung222.edgeai BACKGROUND
adb shell cmd thermalservice override-status 3
adb shell cmd thermalservice reset
```
