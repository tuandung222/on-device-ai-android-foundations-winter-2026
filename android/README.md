# Android Reference Skeleton (NDK r27+, 16 KB Page Size, Play AI Pack)

Thư mục này chứa bộ **reference skeleton** tối thiểu mang tính production-idiomatic để minh họa trực tiếp các nguyên lý ở **Module 06** và **Module 08**:

- `app/build.gradle.kts` — Target SDK 35, NDK r27, chỉ ship `arm64-v8a`, khai báo `:ai-model-pack`, **không** dùng `NnApiDelegate` (đã deprecated từ Android 15).
- `ai-model-pack/build.gradle.kts` — Khai báo Play for On-Device AI (`com.android.asset-pack`, chế độ `on-demand`).
- `app/src/main/cpp/CMakeLists.txt` — C++20 + linker flag `-Wl,-z,max-page-size=16384`.
- `app/src/main/cpp/jni_bridge.cpp` — Zero-copy JNI bằng `GetDirectBufferAddress`, bounds checking, quản lý `NativeSession` tường minh.
- `app/src/main/java/dev/tuandung222/edgeai/EdgeInferenceEngine.kt` — `AutoCloseable`, single-threaded executor ngoài Main Thread, `ByteBuffer.allocateDirect`.
- `app/src/main/java/dev/tuandung222/edgeai/ThermalMemoryGuard.kt` — Lắng nghe `PowerManager.OnThermalStatusChangedListener` và `ComponentCallbacks2.onTrimMemory`.
- `app/src/main/java/dev/tuandung222/edgeai/ModelDeliveryManager.kt` — Tải streaming, kiểm chứng `SHA-256`, đổi tên atomic trước khi `mmap`.

> Lưu ý: Repo này không commit Gradle Wrapper (`gradlew`) hay Android SDK binary nặng để giữ repo gọn nhẹ và build CI nhanh trên CPU Linux. Skeleton được kiểm tra tự động bằng `edge_android.android_guard.validate_android_skeleton()`.

## Dev & Test không cần mua điện thoại Android (xem chi tiết Module 09)

```bash
# 1. Cross-compile native library bằng NDK r27+ & cờ 16 KB alignment
cmake -B build-android -S android/app/src/main/cpp \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-z,max-page-size=16384"
cmake --build build-android -j

# 2. Xác minh mọi đoạn LOAD đều căn chỉnh 0x4000 (16 KB)
llvm-readelf -l build-android/libedge_ai_jni.so | grep -E "Type|LOAD"

# 3. Giả lập onTrimMemory & thermal throttling trên Android Emulator (AVD 16 KB)
adb shell am send-trim-memory dev.tuandung222.edgeai RUNNING_CRITICAL
adb shell cmd thermalservice override-status 3
adb shell cmd thermalservice reset
```
