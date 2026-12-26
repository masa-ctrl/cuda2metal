// =============================================================================
// examples/cuda/vector_add.cu
// CUDA ベクター加算カーネル（scripts/transpile.py の変換入力）
//
// このファイルは Phase 3 トランスパイラのテスト用入力として作成した。
// 以下の制約を満たす「変換可能な最小カーネル」を定義している:
//   - __global__ void で修飾された単一関数
//   - 1次元のスレッドインデックス (blockDim.x * blockIdx.x + threadIdx.x)
//   - Shared Memory・組み込みメモリなし
//   - ポインタ引数とスカラー引数の混在
//
// 変換後の出力先: .local/transpiled/vector_add.metal
// =============================================================================

// CUDA の関数修飾子:
//   __global__: CPU(ホスト)から呼び出し、GPU(デバイス)で実行する関数を示す。
//               Metal の kernel 修飾子に対応する。
//   __device__: GPU からのみ呼び出し可能（今回は使用しない）
//   __host__:   CPU からのみ呼び出し可能（デフォルト）
__global__ void vectorAdd(const float *A, const float *B, float *C, int numElements) {
    // スレッドインデックスの計算
    //   blockIdx.x  : グリッド内のブロック番号（Metal の threadgroup_position_in_grid に相当）
    //   blockDim.x  : 1ブロックあたりのスレッド数（Metal の threads_per_threadgroup に相当）
    //   threadIdx.x : ブロック内のスレッド番号（Metal の thread_position_in_threadgroup に相当）
    //
    //   この式全体が Metal の [[thread_position_in_grid]] に相当する。
    //   transpile.py はこの行を検出して削除し、関数引数として差し込む。
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    // 境界チェック: グリッドサイズが numElements の倍数でない場合、
    // 余分なスレッドが範囲外アクセスをしないように保護する。
    // Metal では dispatchThreadgroups + このチェック = CUDA の <<<grid,block>>> に対応。
    if (i < numElements) {
        C[i] = A[i] + B[i];
    }
}
