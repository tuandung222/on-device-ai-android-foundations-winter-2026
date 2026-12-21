import org.jetbrains.kotlin.gradle.dsl.JvmTarget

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
        versionName = "0.2.0"

        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++20", "-O3")
                arguments += listOf(
                    "-DANDROID_STL=c++_shared",
                    "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON",
                )
            }
        }
    }

    buildTypes {
        getByName("debug") {
            isMinifyEnabled = false
            // Allow x86_64 so PC/Linux/Windows 16 KB emulators can run debug builds.
            ndk {
                abiFilters += listOf("arm64-v8a", "x86_64")
            }
        }
        getByName("release") {
            isMinifyEnabled = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
            // Ship arm64-v8a only in production to cut APK/AAB size.
            ndk {
                abiFilters += listOf("arm64-v8a")
            }
        }
    }

    packaging {
        jniLibs {
            // Required for uncompressed, 16 KB zip-aligned native .so loading on Android 15+.
            useLegacyPackaging = false
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    // Play for On-Device AI (PODAI): keep large model weights out of the base APK/AAB.
    assetPacks += listOf(":ai-model-pack")

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

dependencies {
    // ONNX Runtime 1.32.0 ships 16 KB page-size-aligned ARM64 native libraries.
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")

    // Play for On-Device AI runtime delivery client (companion to com.android.ai-pack).
    implementation("com.google.android.play:ai-delivery:0.2.0-beta01")

    // Alternatives depending on Module 04 runtime selection:
    // Google Maven (google()): implementation("com.google.ai.edge.litertlm:litertlm-android:0.18.0")
    // Maven Central:           implementation("org.pytorch:executorch-android:1.0.0")

    // Do NOT add legacy NnApiDelegate / NNAPI bindings on Android 15 (API 35+).
}
