// =============================================================================
// include/cuda2metal/cuda_runtime.h
// CUDA ランタイム互換 API ヘッダー
//
// このヘッダーは CUDA の cuda_runtime_api.h の主要なサブセットを模倣する。
// CUDA コードを最小限の修正で Metal ランタイム上で動かすための
// 互換レイヤー（ラッパー）の公開インターフェースを定義する。
//
// 利用者は #include <cuda2metal/cuda_runtime.h> するだけでよく、
// 内部の metal-cpp / MTL::Buffer の存在を意識しなくてよい。
//
// 設計上の注意:
//   関数群は C リンケージ（extern "C"）で宣言する。
//   これにより C++ / Objective-C++ どちらのコードからも安全に呼び出せる。
//   CUDA の本家ヘッダーも同様の構造を持つ。
// =============================================================================

#pragma once

#include <cstddef>  // size_t

// =============================================================================
// cudaError_t - CUDA エラーコード列挙体
//
// CUDA の cudaError enum の主要サブセットを再現する。
// 完全な CUDA 仕様のコードは 100 以上あるが、Phase 2 では頻出するものだけ実装。
// =============================================================================
typedef enum cudaError {
    cudaSuccess                     = 0,   // 正常完了
    cudaErrorMemoryAllocation       = 2,   // メモリ確保失敗（GPU バッファ不足等）
    cudaErrorInvalidValue           = 11,  // 不正な引数（nullptr ptr 等）
    cudaErrorInvalidMemcpyDirection = 21,  // cudaMemcpy に不正な転送方向を指定
    cudaErrorUnknown                = 999, // その他の未分類エラー
} cudaError_t;

// =============================================================================
// cudaMemcpyKind - cudaMemcpy の転送方向
//
// Apple Silicon の UMA（Unified Memory Architecture）では
// CPU と GPU が物理メモリを共有するため、全方向が std::memcpy で実現できる。
// （離散 GPU を持つ CUDA とは異なり、PCIe 転送は発生しない）
// =============================================================================
typedef enum cudaMemcpyKind {
    cudaMemcpyHostToHost     = 0,  // CPU → CPU（Metal 無関係、純粋なメモリコピー）
    cudaMemcpyHostToDevice   = 1,  // CPU → GPU（UMA では同一メモリへの書き込み）
    cudaMemcpyDeviceToHost   = 2,  // GPU → CPU（UMA では同一メモリからの読み出し）
    cudaMemcpyDeviceToDevice = 3,  // GPU → GPU（UMA では同一メモリ内コピー）
} cudaMemcpyKind;

// =============================================================================
// 公開 API 関数宣言
//
// C リンケージで宣言することで、C / C++ / Objective-C++ から
// シンボル名を変えずに呼び出せる（C++ 名前マングリングを抑制）。
// =============================================================================
#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// cudaMalloc - GPU バッファの確保
//
// @param devPtr  確保したバッファへのポインタを書き込む二重ポインタ
// @param size    確保するバイト数
// @return        cudaSuccess または cudaErrorMemoryAllocation 等
//
// 実装詳細（内部）:
//   MTL::Buffer (StorageModeShared) を確保し、contents() を *devPtr に設定する。
//   contents() は CPU/GPU 双方から直接アクセスできる共有メモリアドレス。
// ---------------------------------------------------------------------------
cudaError_t cudaMalloc(void** devPtr, size_t size);

// ---------------------------------------------------------------------------
// cudaFree - GPU バッファの解放
//
// @param devPtr  cudaMalloc で取得したポインタ（nullptr は成功として扱う）
// @return        cudaSuccess または cudaErrorInvalidValue（未知のポインタ）
// ---------------------------------------------------------------------------
cudaError_t cudaFree(void* devPtr);

// ---------------------------------------------------------------------------
// cudaMemcpy - メモリコピー
//
// @param dst    コピー先ポインタ
// @param src    コピー元ポインタ
// @param count  コピーするバイト数
// @param kind   転送方向（cudaMemcpyKind）
// @return       cudaSuccess または各種エラーコード
//
// Apple Silicon UMA の恩恵:
//   全転送方向を std::memcpy で実装できる。
//   MTLBlitCommandEncoder による GPU キュー経由のコピーは不要。
// ---------------------------------------------------------------------------
cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);

// ---------------------------------------------------------------------------
// cudaGetLastError - 最後に発生したエラーコードを取得してリセット
//
// CUDA 仕様に従い、呼び出し後は内部エラー状態を cudaSuccess にリセットする。
// ---------------------------------------------------------------------------
cudaError_t cudaGetLastError();

// ---------------------------------------------------------------------------
// cudaGetErrorString - エラーコードを人間が読める文字列に変換
//
// @param error  エラーコード
// @return       静的文字列リテラルへのポインタ（解放不要）
// ---------------------------------------------------------------------------
const char* cudaGetErrorString(cudaError_t error);

#ifdef __cplusplus
}
#endif
