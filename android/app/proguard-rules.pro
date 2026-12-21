# Keep JNI class and native method names intact under R8/ProGuard minification.
# Without these rules, release builds can crash with UnsatisfiedLinkError.

-keepclasseswithmembernames class * {
    native <methods>;
}

-keep class dev.tuandung222.edgeai.EdgeInferenceEngine {
    native <methods>;
}
