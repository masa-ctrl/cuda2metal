// =============================================================================
// include/cuda2metal/metal_bridge.h
// metal-cpp を隠蔽した内部ディスパッチ API
//
// このヘッダーは metal-cpp の型を一切公開しない純粋な C++ インターフェース。
// metal_launchers.cpp はこのヘッダーのみを include し、
// <Metal/Metal.hpp> には直接依存しない。
//
// 目的: _PRIVATE_IMPLEMENTATION マクロ重複定義リンクエラーの回避
//   metal-cpp を使うには NS/CA/MTL_PRIVATE_IMPLEMENTATION を
//   「ただ1つの」コンパイルユニットに定義しなければならない。
//   このプロジェクトでは src/runtime/cuda_runtime.cpp がそれを担う。
//   他のファイルが同じマクロを定義すると多重定義エラーになるため、
//   metalDispatch() という橋渡し関数でカプセル化する。
//
// 実装: src/runtime/cuda_runtime.cpp
// =============================================================================

#pragma once

#include <cstddef>  // std::size_t

#include <cuda2metal/cuda_runtime.h>  // cudaError_t

// Metal の compute 関数が使えるバッファ引数は index 0〜30 の 31個まで。
// https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
inline constexpr std::size_t kMetalMaxBufferSlots = 31;

// setBytes で直接渡せるデータの上限（4 KB）。これを超えるデータは MTL::Buffer が必要になる。
// https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/setbytes(_:length:index:)
inline constexpr std::size_t kMetalMaxScalarBytes = 4096;

// カーネル引数の渡し方
enum class MetalArgKind : int {
    Buffer = 0,  // cudaMalloc で確保したデバイスポインタ → setBuffer
    Scalar = 1,  // 値渡しの引数 → setBytes
};

// =============================================================================
// MetalArgDesc - カーネル引数1個の記述子
//
// ポインタとスカラーを1つの配列で表すことで、CUDA の引数順と
// MSL の [[buffer(N)]] を、並び順や個数によらず 1対1 で対応付ける。
// =============================================================================
struct MetalArgDesc {
    MetalArgKind kind;
    int          slot;  // [[buffer(N)]] の N。0 以上 numArgs 未満で重複不可
    const void*  data;  // Buffer: cudaMalloc の戻り値、Scalar: 値へのポインタ
    std::size_t  size;  // Buffer: 必ず 0、Scalar: 1〜kMetalMaxScalarBytes
};

// =============================================================================
// MetalFaultPoint - テスト用の障害注入点
//
// デバイス喪失やリソース枯渇は実機で意図的に再現できない。
// 失敗経路がエラーを正しく返すことを検証するため、指定した段階を失敗させる。
// =============================================================================
enum class MetalFaultPoint : int {
    None                        = 0,
    DeviceUnavailable           = 1,
    PsoCreation                 = 2,
    CommandBufferCreation       = 3,
    EncoderCreation             = 4,
    CommandBufferExecutionError = 5,
};

// テスト専用。None を設定するまで、以降のすべての metalDispatch() に影響する。
void metalSetFaultInjectionForTesting(MetalFaultPoint point);

// =============================================================================
// metalDispatch - Metal カーネルの同期ディスパッチ（内部 API）
//
// CUDA の `funcName<<<grid, block>>>(args...)` に相当する Metal 実行を行い、
// GPU の完了まで待つ。
//
// @param metallibPath  .metallib ファイルへのパス（相対パスはカレントディレクトリ基準）
// @param kernelName    呼び出す Metal カーネル関数名（例: "vectorAdd"）
// @param gridX         スレッドグループ数（CUDA の gridDim.x に相当）
// @param blockX        1グループあたりのスレッド数（CUDA の blockDim.x に相当）
// @param args          引数の記述子配列。配列内の順序は問わず、slot に従ってバインドする
// @param numArgs       args の要素数（1〜kMetalMaxBufferSlots）
//
// @return 同じ値を cudaGetLastError() 用にも記録する。
//   cudaSuccess           : GPU の実行が正常に完了した
//   cudaErrorInvalidValue : 引数、バインディング、起動条件の誤り。GPU は起動しない
//   cudaErrorUnknown      : Metal のリソース取得、生成、実行の失敗
// =============================================================================
cudaError_t metalDispatch(
    const char*         metallibPath,
    const char*         kernelName,
    unsigned int        gridX,
    unsigned int        blockX,
    const MetalArgDesc* args,
    std::size_t         numArgs
);
