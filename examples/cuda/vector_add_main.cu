// =============================================================================
// examples/cuda/vector_add_main.cu
// Phase 4 E2E テスト: ホスト + カーネルが混在する CUDA ソースファイル
//
// このファイルは transpile.py によって以下の4ファイルに変換される:
//   .local/transpiled/vector_add_main.metal        : Metal シェーダー
//   .local/transpiled/vector_add_main_host.cpp     : ホストコード（<<<>>> 置換済み）
//   .local/transpiled/metal_launchers.h            : グルー関数宣言
//   .local/transpiled/metal_launchers.cpp          : グルー関数実装
//
// 変換コマンド:
//   python3 scripts/transpile.py examples/cuda/vector_add_main.cu
//
// E2E 成功条件:
//   全 1024 要素の計算結果が期待値と一致し「全要素PASS」が出力される。
//
// 終了コード:
//   0 : 成功
//   1 : CUDA API のエラー、または計算結果の不一致
//   77: Metal デバイスを利用できない（CTest では SKIP として集計される）
// =============================================================================

#include <cuda2metal/cuda_runtime.h>
#include <cassert>
#include <cmath>
#include <cstdio>

// =============================================================================
// CUDA カーネル定義
// トランスパイラがこのブロックを .metal に変換する。
// =============================================================================
__global__ void vectorAdd(const float *A, const float *B, float *C, int numElements) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < numElements) {
        C[i] = A[i] + B[i];
    }
}

// =============================================================================
// ホストコード
// トランスパイラが <<<>>> を metal_launch_vectorAdd() 呼び出しに置換する。
// =============================================================================

// 失敗した処理とエラー名を表示し、main() の終了コード 1 を返す。
// assert は NDEBUG を定義したリリースビルドで消えるため、エラー検査には使わない。
int fail(const char* operation, cudaError_t error) {
    fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(error));
    return 1;
}

int main() {
    const int    numElements = 1024;
    const size_t size        = static_cast<size_t>(numElements) * sizeof(float);

    // ホスト側の入出力バッファ
    // h_A[i] = i, h_B[i] = 2*i → 期待値: h_C[i] = 3*i
    float h_A[1024];
    float h_B[1024];
    float h_C[1024];
    for (int i = 0; i < numElements; ++i) {
        h_A[i] = static_cast<float>(i);
        h_B[i] = static_cast<float>(i * 2);
    }

    // デバイスメモリの確保（内部では MTL::Buffer が確保される）
    float *d_A = nullptr;
    float *d_B = nullptr;
    float *d_C = nullptr;
    cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&d_A), size);
    if (error == cudaErrorUnknown) {
        // 最初の確保での cudaErrorUnknown は、デバイスを取得できなかったことを示す。
        fprintf(stderr, "Metal デバイスを利用できないため、実行をスキップします。\n");
        return 77;
    }
    if (error != cudaSuccess) return fail("cudaMalloc(d_A)", error);
    error = cudaMalloc(reinterpret_cast<void**>(&d_B), size);
    if (error != cudaSuccess) return fail("cudaMalloc(d_B)", error);
    error = cudaMalloc(reinterpret_cast<void**>(&d_C), size);
    if (error != cudaSuccess) return fail("cudaMalloc(d_C)", error);

    // ホスト → デバイスへのデータ転送（Apple UMA では std::memcpy に相当）
    error = cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    if (error != cudaSuccess) return fail("cudaMemcpy(d_A)", error);
    error = cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);
    if (error != cudaSuccess) return fail("cudaMemcpy(d_B)", error);

    // カーネルの起動
    // blockSize: 1 ブロックあたりのスレッド数（Metal の threads_per_threadgroup）
    // gridSize : ブロック数（numElements 要素を blockSize 単位で割り切れる最小値）
    const int blockSize = 256;
    const int gridSize  = (numElements + blockSize - 1) / blockSize;
    vectorAdd<<<gridSize, blockSize>>>(d_A, d_B, d_C, numElements);
    // launch 構文は値を返さない。他の CUDA API が上書きする前にエラーを確認する。
    error = cudaGetLastError();
    if (error != cudaSuccess) return fail("vectorAdd launch", error);

    // デバイス → ホストへの結果取得
    error = cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) return fail("cudaMemcpy(h_C)", error);

    // 検証: 全要素が期待値（A[i] + B[i] = 3*i）と一致するか確認
    for (int i = 0; i < numElements; ++i) {
        const float expected = h_A[i] + h_B[i];
        // NaN との比較は常に false になるため、`!(差 < 許容値)` の形で不一致として扱う。
        if (!std::isfinite(h_C[i]) || !(fabsf(h_C[i] - expected) < 1e-5f)) {
            fprintf(stderr, "不一致: i=%d actual=%g expected=%g\n", i, h_C[i], expected);
            return 1;
        }
        assert(fabsf(h_C[i] - expected) < 1e-5f);
    }

    // デバイスメモリの解放（内部では MTL::Buffer::release() が呼ばれる）
    error = cudaFree(d_A);
    if (error != cudaSuccess) return fail("cudaFree(d_A)", error);
    error = cudaFree(d_B);
    if (error != cudaSuccess) return fail("cudaFree(d_B)", error);
    error = cudaFree(d_C);
    if (error != cudaSuccess) return fail("cudaFree(d_C)", error);

    printf("全要素PASS\n");
    return 0;
}
