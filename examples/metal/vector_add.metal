// =============================================================================
// vector_add.metal - ベクター加算 Metal Compute Shader
//
// CUDA との対応:
//   CUDA: __global__ void vectorAdd(float* a, float* b, float* c, int n)
//   Metal: kernel void vectorAdd(device float* a, device float* b, ...)
//
// Metal のスレッドモデル:
//   各スレッドは [[thread_position_in_grid]] で自分のインデックスを知り、
//   配列の1要素だけを処理する（データ並列パターン）。
//
//   CUDA との比較:
//     CUDA: int i = blockIdx.x * blockDim.x + threadIdx.x;
//     Metal: uint i = thread_position_in_grid; （Metal が自動計算）
// =============================================================================

#include <metal_stdlib>
using namespace metal;

// =============================================================================
// vectorAdd カーネル関数
//
// 引数:
//   a      [[buffer(0)]] - 入力ベクター A（device const = 読み取り専用）
//   b      [[buffer(1)]] - 入力ベクター B（読み取り専用）
//   result [[buffer(2)]] - 出力ベクター（書き込み先）
//   index  [[thread_position_in_grid]] - このスレッドの担当インデックス
//
// [[buffer(N)]] はホスト側の encoder->setBuffer(buf, 0, N) と対応する。
//
// `device` アドレス空間:
//   Metal のメモリ空間は CUDA と同様に分類される:
//     device      ↔ CUDA の global memory（GPU デバイスメモリ）
//     threadgroup ↔ CUDA の shared memory（スレッドグループ内共有）
//     constant    ↔ CUDA の constant memory
//     thread      ↔ CUDA の local/register
// =============================================================================
kernel void vectorAdd(
    device const float* a      [[buffer(0)]],
    device const float* b      [[buffer(1)]],
    device       float* result [[buffer(2)]],
    constant     uint&  n      [[buffer(3)]],
    uint index [[thread_position_in_grid]]
) {
    // CUDA の `if (i < n)` に対応する境界チェック
    if (index < n) {
        result[index] = a[index] + b[index];
    }
}
