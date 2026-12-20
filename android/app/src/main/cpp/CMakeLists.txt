cmake_minimum_required(VERSION 3.22.1)
project(edge_ai_jni LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(edge_ai_jni SHARED
    jni_bridge.cpp
)

# Mandatory for Google Play 16 KB memory page size compliance on Android 15+ (NDK r27+).
target_compile_options(edge_ai_jni PRIVATE -O3 -Wall -Wextra)
target_link_options(edge_ai_jni PRIVATE "-Wl,-z,max-page-size=16384")

find_library(log-lib log)
target_link_libraries(edge_ai_jni ${log-lib})
