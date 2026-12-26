// =============================================================================
// tests/test_cuda_runtime.cpp
// CUDA ランタイム互換レイヤーの edge case テスト
// =============================================================================

#include <cuda2metal/cuda_runtime.h>

#include <cuda2metal/metal_bridge.h>
#include "fixtures/phase5_2/dispatch_checks.h"
#include <type_traits>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct TestCase {
    const char* name;
    bool (*fn)();
};

bool g_device_available = true;
std::size_t g_skipped = 0;

bool expectTrue(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "    [FAIL] " << message << "\n";
        return false;
    }
    return true;
}

bool expectError(cudaError_t actual, cudaError_t expected, const char* message) {
    if (actual != expected) {
        std::cerr << "    [FAIL] " << message
                  << " actual=" << cudaGetErrorString(actual)
                  << " expected=" << cudaGetErrorString(expected) << "\n";
        return false;
    }
    return true;
}

bool expectBufferEq(const void* lhs, const void* rhs, std::size_t size, const char* message) {
    if (std::memcmp(lhs, rhs, size) != 0) {
        std::cerr << "    [FAIL] " << message << "\n";
        return false;
    }
    return true;
}

bool markSkipped(const char* message) {
    ++g_skipped;
    std::cout << "    [SKIP] " << message << "\n";
    return true;
}

void probeDeviceAvailability() {
    void* ptr = nullptr;
    const cudaError_t err = cudaMalloc(&ptr, 1);
    if (err == cudaSuccess) {
        g_device_available = true;
        cudaFree(ptr);
        cudaGetLastError();
        return;
    }

    if (err == cudaErrorUnknown) {
        g_device_available = false;
        cudaGetLastError();
        return;
    }

    g_device_available = true;
}

bool testCudaMallocRejectsNullOutParam() {
    const cudaError_t err = cudaMalloc(nullptr, 64);
    if (!expectError(err, cudaErrorInvalidValue, "cudaMalloc(nullptr, size)")) return false;
    return expectError(cudaGetLastError(), cudaErrorInvalidValue, "cudaGetLastError after invalid malloc");
}

bool testCudaMallocRejectsZeroSize() {
    void* ptr = reinterpret_cast<void*>(0x1);
    const cudaError_t err = cudaMalloc(&ptr, 0);
    if (!expectError(err, cudaErrorInvalidValue, "cudaMalloc(&ptr, 0)")) return false;
    if (!expectError(cudaGetLastError(), cudaErrorInvalidValue, "cudaGetLastError after zero-size malloc")) return false;
    return expectTrue(ptr == reinterpret_cast<void*>(0x1), "zero-size malloc should not clobber output pointer");
}

bool testCudaFreeAcceptsNullptr() {
    const cudaError_t err = cudaFree(nullptr);
    if (!expectError(err, cudaSuccess, "cudaFree(nullptr)")) return false;
    return expectError(cudaGetLastError(), cudaSuccess, "cudaGetLastError after cudaFree(nullptr)");
}

bool testCudaFreeRejectsUnknownPointer() {
    int stackValue = 42;
    const cudaError_t err = cudaFree(&stackValue);
    if (!expectError(err, cudaErrorInvalidValue, "cudaFree(stack pointer)")) return false;
    return expectError(cudaGetLastError(), cudaErrorInvalidValue, "cudaGetLastError after invalid free");
}

bool testCudaFreeRejectsDoubleFree() {
    if (!g_device_available) return markSkipped("Metal device unavailable, skipping allocation-dependent test");
    void* ptr = nullptr;
    if (!expectError(cudaMalloc(&ptr, 128), cudaSuccess, "cudaMalloc for double-free test")) return false;
    if (!expectError(cudaFree(ptr), cudaSuccess, "first cudaFree")) return false;
    const cudaError_t err = cudaFree(ptr);
    if (!expectError(err, cudaErrorInvalidValue, "second cudaFree should fail")) return false;
    return expectError(cudaGetLastError(), cudaErrorInvalidValue, "cudaGetLastError after double free");
}

bool testCudaMemcpyRejectsNullDst() {
    int src = 7;
    const cudaError_t err = cudaMemcpy(nullptr, &src, sizeof(src), cudaMemcpyHostToHost);
    if (!expectError(err, cudaErrorInvalidValue, "cudaMemcpy nullptr dst")) return false;
    return expectError(cudaGetLastError(), cudaErrorInvalidValue, "cudaGetLastError after nullptr dst");
}

bool testCudaMemcpyRejectsNullSrc() {
    int dst = 0;
    const cudaError_t err = cudaMemcpy(&dst, nullptr, sizeof(dst), cudaMemcpyHostToHost);
    if (!expectError(err, cudaErrorInvalidValue, "cudaMemcpy nullptr src")) return false;
    return expectError(cudaGetLastError(), cudaErrorInvalidValue, "cudaGetLastError after nullptr src");
}

bool testCudaMemcpyCountZeroIsNoOpSuccess() {
    int src = 123;
    int dst = 456;
    const cudaError_t err = cudaMemcpy(&dst, &src, 0, cudaMemcpyHostToHost);
    if (!expectError(err, cudaSuccess, "cudaMemcpy count=0")) return false;
    if (!expectError(cudaGetLastError(), cudaSuccess, "cudaGetLastError after zero-byte memcpy")) return false;
    return expectTrue(dst == 456, "zero-byte memcpy should not mutate destination");
}

bool testCudaMemcpyRejectsInvalidKind() {
    int src = 1;
    int dst = 0;
    const cudaError_t err = cudaMemcpy(&dst, &src, sizeof(src), static_cast<cudaMemcpyKind>(999));
    if (!expectError(err, cudaErrorInvalidMemcpyDirection, "cudaMemcpy invalid kind")) return false;
    return expectError(cudaGetLastError(), cudaErrorInvalidMemcpyDirection, "cudaGetLastError after invalid memcpy kind");
}

bool testCudaMemcpyHostToHostSupported() {
    int src[4] = {1, 2, 3, 4};
    int dst[4] = {};
    if (!expectError(cudaMemcpy(dst, src, sizeof(src), cudaMemcpyHostToHost), cudaSuccess, "cudaMemcpy HostToHost")) return false;
    return expectBufferEq(dst, src, sizeof(src), "HostToHost memcpy should preserve bytes");
}

bool testCudaMemcpyRoundTripAcrossSizes() {
    if (!g_device_available) return markSkipped("Metal device unavailable, skipping allocation-dependent test");
    const std::vector<std::size_t> sizes = {1, 4, 15, 16, 255, 256, 1027};

    for (std::size_t size : sizes) {
        std::vector<unsigned char> hostSrc(size);
        std::vector<unsigned char> hostDst(size, 0);
        for (std::size_t i = 0; i < size; ++i) {
            hostSrc[i] = static_cast<unsigned char>((i * 17 + size) % 251);
        }

        void* devPtr = nullptr;
        if (!expectError(cudaMalloc(&devPtr, size), cudaSuccess, "cudaMalloc for round-trip")) return false;
        if (!expectError(cudaMemcpy(devPtr, hostSrc.data(), size, cudaMemcpyHostToDevice), cudaSuccess, "HostToDevice")) return false;
        if (!expectError(cudaMemcpy(hostDst.data(), devPtr, size, cudaMemcpyDeviceToHost), cudaSuccess, "DeviceToHost")) return false;
        if (!expectError(cudaFree(devPtr), cudaSuccess, "cudaFree after round-trip")) return false;
        if (!expectBufferEq(hostDst.data(), hostSrc.data(), size, "round-trip data mismatch")) return false;
    }

    return true;
}

bool testCudaMemcpyDeviceToDeviceCopiesData() {
    if (!g_device_available) return markSkipped("Metal device unavailable, skipping allocation-dependent test");
    constexpr std::size_t size = 128;
    unsigned char hostSrc[size];
    unsigned char hostDst[size] = {};
    for (std::size_t i = 0; i < size; ++i) {
        hostSrc[i] = static_cast<unsigned char>((i * 9) % 253);
    }

    void* srcDev = nullptr;
    void* dstDev = nullptr;
    if (!expectError(cudaMalloc(&srcDev, size), cudaSuccess, "cudaMalloc src")) return false;
    if (!expectError(cudaMalloc(&dstDev, size), cudaSuccess, "cudaMalloc dst")) return false;
    if (!expectError(cudaMemcpy(srcDev, hostSrc, size, cudaMemcpyHostToDevice), cudaSuccess, "seed src buffer")) return false;
    if (!expectError(cudaMemcpy(dstDev, srcDev, size, cudaMemcpyDeviceToDevice), cudaSuccess, "DeviceToDevice")) return false;
    if (!expectError(cudaMemcpy(hostDst, dstDev, size, cudaMemcpyDeviceToHost), cudaSuccess, "read back dst buffer")) return false;
    if (!expectError(cudaFree(srcDev), cudaSuccess, "cudaFree src")) return false;
    if (!expectError(cudaFree(dstDev), cudaSuccess, "cudaFree dst")) return false;
    return expectBufferEq(hostDst, hostSrc, size, "DeviceToDevice bytes should match");
}

bool testMultipleAllocationsStayIndependent() {
    if (!g_device_available) return markSkipped("Metal device unavailable, skipping allocation-dependent test");
    constexpr std::size_t size = 64;
    unsigned char patternA[size];
    unsigned char patternB[size];
    unsigned char readbackA[size] = {};
    unsigned char readbackB[size] = {};

    for (std::size_t i = 0; i < size; ++i) {
        patternA[i] = static_cast<unsigned char>(i);
        patternB[i] = static_cast<unsigned char>(255 - i);
    }

    void* ptrA = nullptr;
    void* ptrB = nullptr;
    if (!expectError(cudaMalloc(&ptrA, size), cudaSuccess, "cudaMalloc A")) return false;
    if (!expectError(cudaMalloc(&ptrB, size), cudaSuccess, "cudaMalloc B")) return false;
    if (!expectTrue(ptrA != ptrB, "distinct allocations should yield distinct pointers")) return false;

    if (!expectError(cudaMemcpy(ptrA, patternA, size, cudaMemcpyHostToDevice), cudaSuccess, "write A")) return false;
    if (!expectError(cudaMemcpy(ptrB, patternB, size, cudaMemcpyHostToDevice), cudaSuccess, "write B")) return false;
    if (!expectError(cudaMemcpy(readbackA, ptrA, size, cudaMemcpyDeviceToHost), cudaSuccess, "read A")) return false;
    if (!expectError(cudaMemcpy(readbackB, ptrB, size, cudaMemcpyDeviceToHost), cudaSuccess, "read B")) return false;
    if (!expectError(cudaFree(ptrA), cudaSuccess, "free A")) return false;
    if (!expectError(cudaFree(ptrB), cudaSuccess, "free B")) return false;
    if (!expectBufferEq(readbackA, patternA, size, "allocation A content mismatch")) return false;
    return expectBufferEq(readbackB, patternB, size, "allocation B content mismatch");
}

bool testCudaGetErrorStringCoversKnownCodes() {
    return expectTrue(
        std::string(cudaGetErrorString(cudaSuccess)) == "cudaSuccess" &&
        std::string(cudaGetErrorString(cudaErrorMemoryAllocation)) == "cudaErrorMemoryAllocation" &&
        std::string(cudaGetErrorString(cudaErrorInvalidValue)) == "cudaErrorInvalidValue" &&
        std::string(cudaGetErrorString(cudaErrorInvalidMemcpyDirection)) == "cudaErrorInvalidMemcpyDirection" &&
        std::string(cudaGetErrorString(cudaErrorUnknown)) == "cudaErrorUnknown",
        "cudaGetErrorString should map all known errors"
    );
}

bool testCudaGetLastErrorResetsState() {
    cudaError_t err = cudaMemcpy(nullptr, nullptr, 4, cudaMemcpyHostToHost);
    if (!expectError(err, cudaErrorInvalidValue, "setup error for cudaGetLastError")) return false;
    if (!expectError(cudaGetLastError(), cudaErrorInvalidValue, "first cudaGetLastError")) return false;
    return expectError(cudaGetLastError(), cudaSuccess, "second cudaGetLastError should reset");
}

static_assert(kMetalMaxBufferSlots == 31 && kMetalMaxScalarBytes == 4096);
static_assert(static_cast<int>(MetalArgKind::Buffer) == 0 &&
              static_cast<int>(MetalArgKind::Scalar) == 1);
using Dispatch = cudaError_t (*)(const char*, const char*, unsigned int, unsigned int,
                                const MetalArgDesc*, std::size_t);
static_assert(std::is_same_v<decltype(&metalDispatch), Dispatch>);
static_assert(std::is_same_v<decltype(MetalArgDesc::data), const void*>);
static_assert(std::is_same_v<decltype(MetalArgDesc::slot), int>);
static_assert(std::is_same_v<decltype(MetalArgDesc::size), std::size_t>);

constexpr char MISSING[] = "phase5_1_missing.metallib";
constexpr char NAME[] = "probe";
const unsigned char PAYLOAD[4097] = {};
const MetalArgDesc VALID{MetalArgKind::Scalar, 0, PAYLOAD, sizeof(int)};

struct DeviceFault {
    DeviceFault() { metalSetFaultInjectionForTesting(MetalFaultPoint::DeviceUnavailable); }
    ~DeviceFault() { metalSetFaultInjectionForTesting(MetalFaultPoint::None); }
};

// FM-044。デバイス障害と存在しないライブラリの両方に対して検査順を確認する。
bool checkDispatch(const MetalArgDesc* args = &VALID, std::size_t count = 1,
                   unsigned grid = 1, unsigned block = 1,
                   const char* path = MISSING, const char* name = NAME,
                   cudaError_t expected = cudaErrorInvalidValue) {
    auto check = [&]() {
        const auto result = metalDispatch(path, name, grid, block, args, count);
        const auto last = cudaGetLastError();
        const auto reset = cudaGetLastError();
        return expectError(result, expected, "metalDispatch") &&
               expectError(last, expected, "dispatch lastError") &&
               expectError(reset, cudaSuccess, "dispatch reset");
    };
    {
        DeviceFault fault;
        if (!check()) return false;
    }
    return check();
}

bool testZeroDimensions() {
    return checkDispatch(&VALID, 1, 0, 1) && checkDispatch(&VALID, 1, 1, 0) &&
           checkDispatch(&VALID, 1, 0, 0);
}

bool testThreadOverflow() {
    // 上限ちょうどでは引数検査を通り、次の障害で Unknown になる。
    return checkDispatch(&VALID, 1, 8388608u, 256) &&
           checkDispatch(&VALID, 1, 16777216u, 256) &&
           checkDispatch(&VALID, 1, 2147483647u, 1, MISSING, NAME, cudaErrorUnknown);
}

bool testArgumentArray() {
    MetalArgDesc args[32];
    for (int i = 0; i < 32; ++i) args[i] = {MetalArgKind::Scalar, i, PAYLOAD, 4};
    if (!checkDispatch(nullptr) || !checkDispatch(args, 0) || !checkDispatch(args, 32) ||
        !checkDispatch(args, 31, 1, 1, MISSING, NAME, cudaErrorUnknown)) return false;
    const MetalArgDesc bad[] = {
        {static_cast<MetalArgKind>(2), 0, PAYLOAD, 4},
        {static_cast<MetalArgKind>(-1), 0, PAYLOAD, 0},
        {MetalArgKind::Buffer, 0, nullptr, 0},
        {MetalArgKind::Buffer, 0, PAYLOAD, 1},
    };
    for (const auto& arg : bad) if (!checkDispatch(&arg)) return false;
    return true;
}

bool testBindingSlots() {
    for (int slot : {-1, 0, 2, 31}) {
        MetalArgDesc args[] = {VALID, {MetalArgKind::Scalar, slot, PAYLOAD, 4}};
        if (!checkDispatch(args, 2)) return false;
    }
    return true;
}

bool testScalarSizes() {
    MetalArgDesc arg{MetalArgKind::Scalar, 0, nullptr, 4};
    if (!checkDispatch(&arg)) return false;
    arg.data = PAYLOAD;
    for (unsigned size : {0u, 1u, 4096u, 4097u}) {
        arg.size = size;
        const auto expected = size == 0 || size > 4096 ? cudaErrorInvalidValue : cudaErrorUnknown;
        if (!checkDispatch(&arg, 1, 1, 1, MISSING, NAME, expected)) return false;
    }
    return true;
}

// FM-086、FM-087。DeviceUnavailable で構造検査の直後に止める。
// Buffer の登録検査は実機側で行い、ここではホストメモリを GPU に渡さない。
bool checkMixed(const MetalArgDesc* args, int count, cudaError_t expected, const char* reason) {
    DeviceFault fault;
    cudaError_t result, last, reset;
    bool diagnostic;
    {
        cuda2metal::CaptureError capture;
        result = metalDispatch(MISSING, NAME, 1, 1, args, count);
        last = cudaGetLastError();
        reset = cudaGetLastError();
        diagnostic = capture.matches(reason);
    }
    return expectError(result, expected, "mixed dispatch") &&
           expectError(last, expected, "mixed lastError") &&
           expectError(reset, cudaSuccess, "mixed reset") &&
           expectTrue(diagnostic, reason);
}

bool testMixedBounds() {
    int n = -7;
    float alpha = 1.25f;
    MetalArgDesc args[32] = {{MetalArgKind::Buffer, 0, PAYLOAD, 0}};
    for (int i = 1; i < 32; ++i) {
        args[i] = i % 2 ? MetalArgDesc{MetalArgKind::Scalar, i, &n, sizeof(n)}
                        : MetalArgDesc{MetalArgKind::Scalar, i, &alpha, sizeof(alpha)};
    }
    for (int count : {1, 30, 31}) {
        if (!checkMixed(args, count, cudaErrorUnknown, "デバイス|device|Metal")) return false;
    }
    if (!checkMixed(args, 32, cudaErrorInvalidValue, "個数|count|引数|argument")) return false;
    for (unsigned size : {1u, 4u, 4096u, 4097u}) {
        args[3] = {MetalArgKind::Scalar, 3, PAYLOAD, size};
        const bool valid = size <= 4096;
        if (!checkMixed(args, 4, valid ? cudaErrorUnknown : cudaErrorInvalidValue,
                        valid ? "デバイス|device|Metal" : "size|サイズ")) return false;
    }
    return true;
}

bool testMixedInvalid() {
    for (int pos : {2, 3}) {
        MetalArgDesc args[] = {VALID, {MetalArgKind::Buffer, 1, PAYLOAD, 0},
                               {MetalArgKind::Scalar, 2, PAYLOAD, 4},
                               {MetalArgKind::Scalar, 3, PAYLOAD, 4}};
        auto reject = [&](MetalArgDesc bad, const char* reason) {
            args[pos] = bad;
            return checkMixed(args, 4, cudaErrorInvalidValue, reason);
        };
        if (!reject({MetalArgKind::Scalar, pos, nullptr, 4}, "null|NULL") ||
            !reject({MetalArgKind::Scalar, pos, PAYLOAD, 0}, "size|サイズ") ||
            !reject({MetalArgKind::Scalar, pos, PAYLOAD, 4097}, "size|サイズ") ||
            !reject({static_cast<MetalArgKind>(9), pos, PAYLOAD, 4}, "種別|kind|種類") ||
            !reject({MetalArgKind::Buffer, pos, PAYLOAD, 4}, "size|サイズ")) return false;
        for (int slot : {-1, 0, 4, 31}) {
            if (!reject({MetalArgKind::Scalar, slot, PAYLOAD, 4}, "slot|スロット")) return false;
        }
    }
    return true;
}

bool testDispatchNames() {
    return checkDispatch(&VALID, 1, 1, 1, nullptr) && checkDispatch(&VALID, 1, 1, 1, "") &&
           checkDispatch(&VALID, 1, 1, 1, MISSING, nullptr) &&
           checkDispatch(&VALID, 1, 1, 1, MISSING, "");
}


}  // namespace

int main() {
    const TestCase tests[] = {
        {"FM-034 zero launch dimensions", testZeroDimensions},
        {"FM-035 invalid descriptors", testArgumentArray},
        {"FM-037 invalid slots", testBindingSlots},
        {"FM-038 scalar sizes", testScalarSizes},
        {"FM-039 null or empty names", testDispatchNames},
        {"FM-086 mixed bounds", testMixedBounds},
        {"FM-087 invalid mixed arguments", testMixedInvalid},
        {"FM-050 thread overflow", testThreadOverflow},
        {"cudaMalloc rejects null out-param", testCudaMallocRejectsNullOutParam},
        {"cudaMalloc rejects zero size", testCudaMallocRejectsZeroSize},
        {"cudaFree accepts nullptr", testCudaFreeAcceptsNullptr},
        {"cudaFree rejects unknown pointer", testCudaFreeRejectsUnknownPointer},
        {"cudaFree rejects double free", testCudaFreeRejectsDoubleFree},
        {"cudaMemcpy rejects nullptr dst", testCudaMemcpyRejectsNullDst},
        {"cudaMemcpy rejects nullptr src", testCudaMemcpyRejectsNullSrc},
        {"cudaMemcpy zero count is no-op success", testCudaMemcpyCountZeroIsNoOpSuccess},
        {"cudaMemcpy rejects invalid kind", testCudaMemcpyRejectsInvalidKind},
        {"cudaMemcpy HostToHost is supported", testCudaMemcpyHostToHostSupported},
        {"cudaMemcpy round-trip across sizes", testCudaMemcpyRoundTripAcrossSizes},
        {"cudaMemcpy DeviceToDevice copies data", testCudaMemcpyDeviceToDeviceCopiesData},
        {"multiple allocations stay independent", testMultipleAllocationsStayIndependent},
        {"cudaGetErrorString covers known codes", testCudaGetErrorStringCoversKnownCodes},
        {"cudaGetLastError resets state", testCudaGetLastErrorResetsState},
    };

    std::cout << "=== cuda2metal runtime edge case tests ===\n";
    probeDeviceAvailability();
    if (!g_device_available) {
        std::cout << "[INFO] Metal device is unavailable in this environment; device-backed tests will be skipped.\n";
    }

    std::size_t passed = 0;
    for (const TestCase& test : tests) {
        std::cout << "[RUN ] " << test.name << "\n";
        const auto skippedBefore = g_skipped;
        const bool ok = test.fn();
        if (ok && g_skipped != skippedBefore) continue;
        if (ok) {
            ++passed;
            std::cout << "[PASS] " << test.name << "\n";
        } else {
            std::cout << "[FAIL] " << test.name << "\n";
        }
    }

    std::cout << passed << "/" << (sizeof(tests) / sizeof(tests[0])) << " tests passed";
    if (g_skipped > 0) {
        std::cout << " (" << g_skipped << " skipped)";
    }
    std::cout << "\n";
    return passed + g_skipped == (sizeof(tests) / sizeof(tests[0])) ? 0 : 1;
}
