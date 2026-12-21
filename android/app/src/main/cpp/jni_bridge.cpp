#include <jni.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>

namespace {

struct NativeSession {
    int32_t num_threads = 2;
};

NativeSession* ToSession(jlong handle) {
    return reinterpret_cast<NativeSession*>(handle);
}

bool IsFloatAligned(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) % alignof(float)) == 0;
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_dev_tuandung222_edgeai_EdgeInferenceEngine_nativeCreateHandle(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jint num_threads) {
    // Use nothrow so OOM never unwinds C++ exceptions across the extern "C" JNI boundary.
    auto* session = new (std::nothrow) NativeSession();
    if (session == nullptr) {
        return 0L;
    }
    session->num_threads = std::max(1, static_cast<int32_t>(num_threads));
    return reinterpret_cast<jlong>(session);
}

extern "C" JNIEXPORT jint JNICALL
Java_dev_tuandung222_edgeai_EdgeInferenceEngine_nativeRunZeroCopy(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jobject input_direct_buf,
    jint input_float_count,
    jobject output_direct_buf,
    jint output_float_count) {
    NativeSession* session = ToSession(handle);
    if (session == nullptr || input_float_count <= 0 || output_float_count <= 0) {
        return -1;
    }
    // Check jobject nullness BEFORE calling GetDirectBufferAddress (prevents CheckJNI abort).
    if (input_direct_buf == nullptr || output_direct_buf == nullptr) {
        return -2;
    }

    auto* in_raw = env->GetDirectBufferAddress(input_direct_buf);
    auto* out_raw = env->GetDirectBufferAddress(output_direct_buf);
    const jlong in_cap = env->GetDirectBufferCapacity(input_direct_buf);
    const jlong out_cap = env->GetDirectBufferCapacity(output_direct_buf);

    if (in_raw == nullptr || out_raw == nullptr) {
        return -3;
    }
    if (!IsFloatAligned(in_raw) || !IsFloatAligned(out_raw)) {
        return -4;
    }
    const jlong required_in =
        static_cast<jlong>(input_float_count) * static_cast<jlong>(sizeof(float));
    const jlong required_out =
        static_cast<jlong>(output_float_count) * static_cast<jlong>(sizeof(float));
    if (in_cap < required_in || out_cap < required_out) {
        return -5;
    }

    // Stub pass-through copy; replace with ORT / LiteRT / ExecuTorch C API Run() call.
    // Use std::memmove so aliased/overlapping buffers never trigger undefined behavior.
    const int32_t count = std::min(input_float_count, output_float_count);
    std::memmove(out_raw, in_raw, static_cast<std::size_t>(count) * sizeof(float));
    return 0;
}

extern "C" JNIEXPORT void JNICALL
Java_dev_tuandung222_edgeai_EdgeInferenceEngine_nativeDestroyHandle(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle) {
    delete ToSession(handle);
}
