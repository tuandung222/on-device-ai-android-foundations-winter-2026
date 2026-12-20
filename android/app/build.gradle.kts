plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "dev.tuandung222.edgeai"
    compileSdk = 35
    ndkVersion = "27.2.12479018"

    defaultConfig {
        applicationId = "dev.tuandung222.edgeai"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"

        ndk {
            // Ship only arm64-v8a to cut APK size and avoid shipping unused 32-bit/x86 native libs.
            abiFilters += listOf("arm64-v8a")
        }

        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++20", "-O3")
                arguments += listOf("-DANDROID_STL=c++_shared")
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    // Play for On-Device AI (PODAI): keep large model weights out of the base APK.
    assetPacks += listOf(":ai-model-pack")

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    // Primary CPU/cross-framework runtime example:
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")

    // Alternatives depending on Module 04 runtime selection:
    // implementation("com.google.ai.edge.litertlm:litertlm-android:0.18.0")
    // implementation("org.pytorch:executorch-android:1.0.0")

    // NOTE: Do NOT add legacy NnApiDelegate / NNAPI bindings on Android 15 (API 35+).
}
