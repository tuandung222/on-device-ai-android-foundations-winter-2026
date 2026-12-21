cmake_minimum_required(VERSION 3.22.1)
project(edge_ai_jni LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 1. JNI shared library (loaded from Kotlin via System.loadLibrary("edge_ai_jni")).
add_library(edge_ai_jni SHARED
    jni_bridge.cpp
)
target_compile_options(edge_ai_jni PRIVATE -O3 -Wall -Wextra)
target_link_options(
    edge_ai_jni
    PRIVATE
    "-Wl,-z,max-page-size=16384"
    "-Wl,-z,common-page-size=16384"
)

# 2. Standalone CLI smoke executable for fast adb push/run testing on an AVD 16 KB image.
add_executable(edge_cli_smoke
    edge_cli_smoke.cpp
)
target_compile_options(edge_cli_smoke PRIVATE -O3 -Wall -Wextra)
target_link_options(
    edge_cli_smoke
    PRIVATE
    "-Wl,-z,max-page-size=16384"
    "-Wl,-z,common-page-size=16384"
)
