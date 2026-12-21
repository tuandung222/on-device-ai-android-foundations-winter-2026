#include <cmath>
#include <cstdint>
#include <cstdio>
#include <unistd.h>
#include <vector>

// Standalone native smoke test executable (cross-compile via NDK r27+ & run via adb shell).
// Verifies runtime OS page size (4096 vs 16384) without needing Gradle or a full APK.
int main() {
    const long page_size = ::sysconf(_SC_PAGESIZE);
    constexpr int32_t kDim = 64;
    std::vector<float> a(kDim, 0.5f);
    std::vector<float> b(kDim, 2.0f);

    float acc = 0.0f;
    for (int32_t i = 0; i < kDim; ++i) {
        acc += a[i] * b[i];
    }

    const bool math_ok = std::fabs(acc - static_cast<float>(kDim)) < 1e-5f;
    std::printf("edge_cli_smoke | sysconf(_SC_PAGESIZE)=%ld | dot=%.2f | status=%s\n",
                page_size,
                acc,
                math_ok ? "PASS" : "FAIL");
    return math_ok ? 0 : 1;
}
