// =============================================================================
// examples/cuda/memory_test.cpp
// CUDA ランタイム互換レイヤー 動作確認テスト
//
// cuda2metal_runtime ライブラリの正常系動作を確認する。
// cudaMalloc / cudaFree / cudaMemcpy / cudaGetLastError を一通り呼び出し、
// 期待通りの動作をすることを検証する。
//
// このファイルは純粋な C++（metal-cpp を直接使わない）。
// CUDA 互換ヘッダーをインクルードするだけで GPU メモリ操作が可能になることを
// 示すのがこのサンプルの目的。
// =============================================================================

#include <cuda2metal/cuda_runtime.h>

#include <cassert>   // assert()
#include <cstring>   // std::memcmp
#include <iostream>

// =============================================================================
// CUDA_CHECK マクロ
//
// CUDA コードで広く使われるエラーチェックパターン。
// API 呼び出しを包んで、失敗時にエラーメッセージを出力して即座に終了する。
//
// 使い方:
//   CUDA_CHECK(cudaMalloc(&ptr, size));
//
// なぜマクロか:
//   #call で「どの API 呼び出しが失敗したか」を文字列として取得するために
//   プリプロセッサが必要なため。ラムダや関数では __LINE__ 等と組み合わせが難しい。
// =============================================================================
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _err = (call);                                              \
        if (_err != cudaSuccess) {                                              \
            std::cerr << "  [FAIL] " << #call << "\n"                          \
                      << "         エラー: " << cudaGetErrorString(_err) << "\n"; \
            return false;                                                       \
        }                                                                       \
    } while (false)

// =============================================================================
// テスト関数群
// 各テストは bool を返す（true = PASS, false = FAIL）
// =============================================================================

// ---------------------------------------------------------------------------
// Test 1: cudaMalloc と cudaFree の基本動作
// ---------------------------------------------------------------------------
static bool testMallocFree() {
    std::cout << "[Test 1] cudaMalloc / cudaFree 基本動作\n";

    void* ptr = nullptr;

    // 確保
    CUDA_CHECK(cudaMalloc(&ptr, 1024));

    // cudaMalloc 成功後は nullptr でないこと
    if (ptr == nullptr) {
        std::cerr << "  [FAIL] cudaMalloc が nullptr を返した\n";
        return false;
    }

    // 解放
    CUDA_CHECK(cudaFree(ptr));

    std::cout << "  → PASS\n";
    return true;
}

// ---------------------------------------------------------------------------
// Test 2: cudaMemcpy HostToDevice → DeviceToHost のラウンドトリップ
//
// Apple Silicon UMA では HostToDevice / DeviceToHost ともに
// std::memcpy 相当の処理で実現される。
// データが正確にコピーされることを検証する。
// ---------------------------------------------------------------------------
static bool testMemcpyRoundtrip() {
    std::cout << "[Test 2] cudaMemcpy HostToDevice + DeviceToHost ラウンドトリップ\n";

    constexpr std::size_t N = 512;
    constexpr std::size_t BYTES = N * sizeof(float);

    // ホスト側のテストデータを用意する
    float hostSrc[N];
    float hostDst[N] = {};
    for (std::size_t i = 0; i < N; ++i) {
        hostSrc[i] = static_cast<float>(i) * 1.5f;
    }

    // GPU バッファを確保する
    float* devPtr = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&devPtr), BYTES));

    // Host → Device（CPU からバッファに書き込む）
    CUDA_CHECK(cudaMemcpy(devPtr, hostSrc, BYTES, cudaMemcpyHostToDevice));

    // Device → Host（バッファから CPU に読み出す）
    CUDA_CHECK(cudaMemcpy(hostDst, devPtr, BYTES, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(devPtr));

    // データが一致するか確認する
    if (std::memcmp(hostSrc, hostDst, BYTES) != 0) {
        std::cerr << "  [FAIL] コピー後のデータが一致しない\n";
        return false;
    }

    std::cout << "  → PASS (N=" << N << " floats, src[0]=" << hostSrc[0]
              << " dst[0]=" << hostDst[0] << ")\n";
    return true;
}

// ---------------------------------------------------------------------------
// Test 3: cudaFree(nullptr) は成功として扱われること
//
// CUDA 仕様: "Calling cudaFree with a null pointer has no effect."
// ---------------------------------------------------------------------------
static bool testFreeNullptr() {
    std::cout << "[Test 3] cudaFree(nullptr) は cudaSuccess を返す\n";

    CUDA_CHECK(cudaFree(nullptr));

    std::cout << "  → PASS\n";
    return true;
}

// ---------------------------------------------------------------------------
// Test 4: cudaMemcpy DeviceToDevice（デバイス間コピー）
//
// Apple Silicon UMA では同一物理メモリ内でのコピーとなる。
// ---------------------------------------------------------------------------
static bool testDeviceToDeviceCopy() {
    std::cout << "[Test 4] cudaMemcpy DeviceToDevice\n";

    constexpr std::size_t N = 256;
    constexpr std::size_t BYTES = N * sizeof(int);

    int* srcDev = nullptr;
    int* dstDev = nullptr;

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&srcDev), BYTES));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dstDev), BYTES));

    // ホスト側でソースバッファに書き込む
    int hostSrc[N];
    for (std::size_t i = 0; i < N; ++i) hostSrc[i] = static_cast<int>(i * 3);
    CUDA_CHECK(cudaMemcpy(srcDev, hostSrc, BYTES, cudaMemcpyHostToDevice));

    // Device → Device コピー
    CUDA_CHECK(cudaMemcpy(dstDev, srcDev, BYTES, cudaMemcpyDeviceToDevice));

    // 結果をホストに戻して検証
    int hostDst[N] = {};
    CUDA_CHECK(cudaMemcpy(hostDst, dstDev, BYTES, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(srcDev));
    CUDA_CHECK(cudaFree(dstDev));

    if (std::memcmp(hostSrc, hostDst, BYTES) != 0) {
        std::cerr << "  [FAIL] DeviceToDevice コピー後のデータが一致しない\n";
        return false;
    }

    std::cout << "  → PASS\n";
    return true;
}

// ---------------------------------------------------------------------------
// Test 5: cudaGetErrorString の動作確認
// ---------------------------------------------------------------------------
static bool testGetErrorString() {
    std::cout << "[Test 5] cudaGetErrorString\n";

    // 各エラーコードに対応する文字列を確認
    const char* s0 = cudaGetErrorString(cudaSuccess);
    const char* s1 = cudaGetErrorString(cudaErrorMemoryAllocation);
    const char* s2 = cudaGetErrorString(cudaErrorInvalidValue);
    const char* s3 = cudaGetErrorString(cudaErrorInvalidMemcpyDirection);

    if (std::string(s0) != "cudaSuccess" ||
        std::string(s1) != "cudaErrorMemoryAllocation" ||
        std::string(s2) != "cudaErrorInvalidValue" ||
        std::string(s3) != "cudaErrorInvalidMemcpyDirection") {
        std::cerr << "  [FAIL] 文字列が期待値と一致しない\n";
        return false;
    }

    std::cout << "  → PASS\n";
    return true;
}

// ---------------------------------------------------------------------------
// Test 6: cudaGetLastError のリセット動作
//
// cudaGetLastError は呼び出し後にエラー状態を cudaSuccess にリセットする（CUDA 仕様）
// ---------------------------------------------------------------------------
static bool testGetLastError() {
    std::cout << "[Test 6] cudaGetLastError のリセット動作\n";

    // 不正な引数で意図的にエラーを発生させる
    cudaError_t err1 = cudaMalloc(nullptr, 1024);  // devPtr=nullptr → InvalidValue
    if (err1 != cudaErrorInvalidValue) {
        std::cerr << "  [FAIL] cudaMalloc(nullptr) が InvalidValue を返さなかった\n";
        return false;
    }

    // 1回目: エラーコードが取得できること
    cudaError_t captured = cudaGetLastError();
    if (captured != cudaErrorInvalidValue) {
        std::cerr << "  [FAIL] cudaGetLastError が期待したエラーを返さなかった\n";
        return false;
    }

    // 2回目: リセットされて cudaSuccess が返ること
    cudaError_t reset = cudaGetLastError();
    if (reset != cudaSuccess) {
        std::cerr << "  [FAIL] 2回目の cudaGetLastError がリセットされていない\n";
        return false;
    }

    std::cout << "  → PASS\n";
    return true;
}

// =============================================================================
// エントリーポイント
// =============================================================================
int main() {
    std::cout << "=== CUDA ランタイム互換レイヤー 動作確認 ===\n\n";

    // テストを順番に実行し、1つでも失敗したらその時点で終了する
    bool allPassed =
        testMallocFree()         &&
        testMemcpyRoundtrip()    &&
        testFreeNullptr()        &&
        testDeviceToDeviceCopy() &&
        testGetErrorString()     &&
        testGetLastError();

    std::cout << "\n";
    if (allPassed) {
        std::cout << "=== 全テスト PASS ===\n";
        return 0;
    } else {
        std::cout << "=== テスト FAILED ===\n";
        return 1;
    }
}
