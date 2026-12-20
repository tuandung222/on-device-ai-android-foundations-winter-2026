#include <jni.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>

namespace {

struct NativeSession {
    int32_t num_threads = 2;
    bool closed = false;
};

NativeSession* ToSession(jlong handle) {
    return reinterpret_cast<NativeSession*>(handle);
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_dev_tuandung222_edgeai_EdgeInferenceEngine_nativeCreateHandle(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jint num_threads) {
    auto session = std::make_unique<NativeSession>();
    session->num_threads = std::max(1, static_cast<int32_t>(num_threads));
    return reinterpret_cast<jlong>(session.release());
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
    if (session == nullptr || session->closed || input_float_count <= 0 || output_float_count <= 0) {
        return -1;
    }

    // Zero-copy access to JVM-allocated DirectByteBuffer without array pinning or memcpy.
    auto* in_ptr = static_cast<const float*>(env->GetDirectBufferAddress(input_direct_buf));
    auto* out_ptr = static_cast<float*>(env->GetDirectBufferAddress(output_direct_buf));
    const jlong in_cap = env->GetDirectBufferCapacity(input_direct_buf);
    const jlong out_cap = env->GetDirectBufferCapacity(output_direct_buf);

    if (in_ptr == nullptr || out_ptr == nullptr) {
        return -2;
    }
    const jlong required_in = static_cast<jlong>(input_float_count) * static_cast<jlong>(sizeof(float));
    const jlong required_out = static_cast<jlong>(output_float_count) * static_cast<jlong>(sizeof(float));
    if (in_cap < required_in || out_cap < required_out) {
        return -3;
    }

    // Placeholder kernel invocation point (delegate to ORT / LiteRT / ExecuTorch C API here).
    const int32_t count = std::min(input_float_count, output_float_count);
    std::memcpy(out_ptr, in_ptr, static_cast<size_t>(count) * sizeof(float));
    return 0;
}

extern "C" JNIEXPORT void JNICALL
Java_dev_tuandung222_edgeai_EdgeInferenceEngine_nativeDestroyHandle(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle) {
    NativeSession* session = ToSession(handle);
    if (session != nullptr) {
        session->closed = true;
        delete session;
    }
}
