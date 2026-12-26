# cuda2metal API リファレンス

> **対象フェーズ**: Phase 5-2（`P52-FM-v1.2`）
> **更新日**: 2026-12-26

**English summary.** This reference is written in Japanese. The runtime provides five CUDA host functions: `cudaMalloc`, `cudaFree`, `cudaMemcpy`, `cudaGetLastError` and `cudaGetErrorString`. The transpiler accepts one kernel and one launch per file, with `float*` / `const float*` pointers (at least one) and `int` / `float` scalars, up to 31 arguments. Listed unsupported constructs stop with a `ValueError`. See the [README](../README.md) for the supported scope and known limitations in English.

---

## 目次

1. [CUDA ホスト API（ランタイム互換レイヤー）](#1-cuda-ホスト-apiランタイム互換レイヤー)
   - [cudaMalloc](#cudamalloc)
   - [cudaFree](#cudafree)
   - [cudaMemcpy](#cudamemcpy)
   - [cudaGetLastError](#cudagetlasterror)
   - [cudaGetErrorString](#cudageterrorstring)
   - [エラーコード一覧](#エラーコード一覧)
   - [内部バッファバインディングの仕組み](#内部バッファバインディングの仕組み)
2. [内部 API: metalDispatch](#2-内部-api-metaldispatch)
3. [トランスパイラ (scripts/transpile.py)](#3-トランスパイラ-scriptstranspilepy)
   - [対応する入力仕様](#対応する入力仕様)
   - [変換ルール（Translation Contract）](#変換ルールtranslation-contract)
   - [Reject 仕様（Phase 5-2 時点）](#reject-仕様phase-5-2-時点)
   - [E2E モードの出力仕様](#e2e-モードの出力仕様)
   - [CLI の使い方](#cli-の使い方)
4. [既知の制限](#4-既知の制限)

---

## 1. CUDA ホスト API（ランタイム互換レイヤー）

**ヘッダー**: `#include <cuda2metal/cuda_runtime.h>`
**リンク**: `target_link_libraries(your_target PRIVATE cuda2metal_runtime)`

本 API は `cuda_runtime_api.h`（NVIDIA CUDA）の主要サブセットを Apple Silicon Metal 上で再実装したものである。
Apple UMA（Unified Memory Architecture）の特性を活用し、全 API が `MTL::ResourceStorageModeShared` バッファで動作する。

---

### cudaMalloc

```c
cudaError_t cudaMalloc(void** devPtr, size_t size);
```

GPU バッファを確保し、CPU・GPU 共通の共有メモリポインタを `*devPtr` に設定する。

| パラメータ | 説明 |
|---|---|
| `devPtr` | 確保した共有ポインタを書き込む二重ポインタ（`nullptr` 不可）|
| `size` | 確保するバイト数（`0` は `cudaErrorInvalidValue` を返す）|

**戻り値**

| 値 | 発生条件 |
|---|---|
| `cudaSuccess` | 正常確保 |
| `cudaErrorInvalidValue` | `devPtr == nullptr` または `size == 0` |
| `cudaErrorMemoryAllocation` | `MTL::Buffer` の確保失敗 |
| `cudaErrorUnknown` | Metal デバイスの初期化失敗 |

**内部動作**: `MTL::Device::newBuffer(size, StorageModeShared)` でバッファを確保し、`buffer->contents()`（CPU/GPU 共通アドレス）を `*devPtr` として返す。同時に内部の `bufferMap` に `{contents_ptr → MTL::Buffer*}` のエントリを登録する。

---

### cudaFree

```c
cudaError_t cudaFree(void* devPtr);
```

`cudaMalloc` で確保した GPU バッファを解放する。

| パラメータ | 説明 |
|---|---|
| `devPtr` | `cudaMalloc` が返したポインタ。`nullptr` は成功扱い（何もしない）|

**戻り値**

| 値 | 発生条件 |
|---|---|
| `cudaSuccess` | 正常解放、または `devPtr == nullptr` |
| `cudaErrorInvalidValue` | `bufferMap` に存在しないポインタ（未確保・二重解放）|

**内部動作**: `bufferMap` を逆引きして対応する `MTL::Buffer*` を取得し、`buffer->release()` を呼んでから `bufferMap` のエントリを削除する。

---

### cudaMemcpy

```c
cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
```

メモリを転送する。Apple Silicon UMA 環境では全方向が `std::memcpy` に最適化されている。

| パラメータ | 説明 |
|---|---|
| `dst` | コピー先ポインタ（`nullptr` 不可）|
| `src` | コピー元ポインタ（`nullptr` 不可）|
| `count` | コピーするバイト数（`0` は即 `cudaSuccess` を返す）|
| `kind` | 転送方向（下記参照）|

**`cudaMemcpyKind` の値**

| 定数 | 値 | 意味 |
|---|---|---|
| `cudaMemcpyHostToHost` | 0 | CPU → CPU |
| `cudaMemcpyHostToDevice` | 1 | CPU → GPU |
| `cudaMemcpyDeviceToHost` | 2 | GPU → CPU |
| `cudaMemcpyDeviceToDevice` | 3 | GPU → GPU |

**戻り値**

| 値 | 発生条件 |
|---|---|
| `cudaSuccess` | 正常転送、または `count == 0` |
| `cudaErrorInvalidValue` | `dst` または `src` が `nullptr` |
| `cudaErrorInvalidMemcpyDirection` | `kind` に未定義値を指定 |

> **Apple UMA に関する注記**: StorageModeShared バッファは CPU と GPU が同一物理アドレスを参照するため、すべての転送方向が `std::memcpy` で実装できる。離散 GPU で発生する PCIe バス転送コストは不要。

---

### cudaGetLastError

```c
cudaError_t cudaGetLastError(void);
```

最後に発生したエラーコードを取得し、内部エラー状態を `cudaSuccess` にリセットする。

CUDA 仕様に従い、**取得と同時にリセット**される。連続して呼ぶと2回目以降は `cudaSuccess` を返す。

---

### cudaGetErrorString

```c
const char* cudaGetErrorString(cudaError_t error);
```

エラーコードを人間が読める静的文字列に変換する。返却ポインタは静的リテラルのため、呼び出し側で解放してはならない。

| 入力 | 出力 |
|---|---|
| `cudaSuccess` | `"cudaSuccess"` |
| `cudaErrorMemoryAllocation` | `"cudaErrorMemoryAllocation"` |
| `cudaErrorInvalidValue` | `"cudaErrorInvalidValue"` |
| `cudaErrorInvalidMemcpyDirection` | `"cudaErrorInvalidMemcpyDirection"` |
| `cudaErrorUnknown` / その他 | `"cudaErrorUnknown"` |

---

### エラーコード一覧

```c
typedef enum cudaError {
    cudaSuccess                     = 0,
    cudaErrorMemoryAllocation       = 2,
    cudaErrorInvalidValue           = 11,
    cudaErrorInvalidMemcpyDirection = 21,
    cudaErrorUnknown                = 999,
} cudaError_t;
```

---

### 内部バッファバインディングの仕組み

```
cudaMalloc(&d_A, size)
    ↓
MTL::Device::newBuffer(size, StorageModeShared)
    ↓ (内部 bufferMap に登録)
┌──────────────────────────────────────────────────┐
│  bufferMap: { d_A(void*) → MTL::Buffer* }        │
│             { d_B(void*) → MTL::Buffer* }        │
│             { d_C(void*) → MTL::Buffer* }        │
└──────────────────────────────────────────────────┘
    ↓ metalDispatch() 呼び出し時
bufferMap から MTL::Buffer* を逆引き（未登録なら cudaErrorInvalidValue で起動しない）
    ↓
encoder->setBuffer(buffer, offset=0, index=slot)
    ↓
[[buffer(N)]] としてカーネルに届く
```

CUDA の `void*`（`contents()` が返すポインタ）と Metal の `MTL::Buffer*` の乖離を埋める `bufferMap` が、このランタイム全体のアーキテクチャ上の核心である。

---

## 2. 内部 API: metalDispatch

**ヘッダー**: `#include <cuda2metal/metal_bridge.h>`

> この関数はトランスパイラが自動生成する `metal_launchers.cpp` からのみ呼び出される内部 API である。アプリケーションコードから直接呼び出すことは想定していない。

```cpp
inline constexpr std::size_t kMetalMaxBufferSlots = 31;    // 引数の最大個数
inline constexpr std::size_t kMetalMaxScalarBytes = 4096;  // スカラー1個の最大バイト数

enum class MetalArgKind : int { Buffer = 0, Scalar = 1 };

struct MetalArgDesc {
    MetalArgKind kind;
    int          slot;  // [[buffer(N)]] の N
    const void*  data;  // Buffer: cudaMalloc の戻り値、Scalar: 値へのポインタ
    std::size_t  size;  // Buffer: 必ず 0、Scalar: バイト数（例: sizeof(int)、sizeof(float)）
};

cudaError_t metalDispatch(
    const char*         metallibPath,  // .metallib ファイルへのパス
    const char*         kernelName,    // カーネル関数名（例: "vectorAdd"）
    unsigned int        gridX,         // グリッドサイズ X（CUDA の gridDim.x）
    unsigned int        blockX,        // ブロックサイズ X（CUDA の blockDim.x）
    const MetalArgDesc* args,          // カーネル引数の記述子配列
    std::size_t         numArgs        // args の要素数
);
```

**戻り値**（同じ値を `cudaGetLastError()` 用にも記録する。失敗の原因は stderr にも出力する）

| 値 | 発生条件 |
|---|---|
| `cudaSuccess` | GPU の実行が正常に完了した |
| `cudaErrorInvalidValue` | 呼び出し側の誤り（下表）。GPU は起動せず、バッファも変更しない |
| `cudaErrorUnknown` | デバイス・キューが無効、`.metallib`・関数・PSO・CommandBuffer・Encoder の取得失敗、GPU の実行エラー |

**`cudaErrorInvalidValue` になる条件**

| 対象 | 条件 |
|---|---|
| パス、カーネル名 | `nullptr` または空文字列 |
| `gridX` / `blockX` | `0`、または 64-bit で計算した積が `INT_MAX` を超える |
| `args` / `numArgs` | `nullptr`、`0` 個、32 個以上 |
| `kind` | 未定義の値 |
| `slot` | 負、`numArgs` 以上、重複（欠番もこの検査で検出される）|
| `data` | `nullptr`。`Buffer` では未登録・解放済みのポインタも含む |
| `size` | `Buffer` で `0` 以外、`Scalar` で `0` または 4097 以上 |
| `blockX` | PSO の `maxTotalThreadsPerThreadgroup()` を超える |

同じデバイスポインタを異なる `slot` に指定することはできる。

`MetalArgDesc` はスカラーの型を持たない。`int` と `float` はどちらも 4 バイトなので、型の取り違えはここでは検出できない。型の一致は、トランスパイラが MSL・launcher・記述子を同じ引数情報から生成することで保証する。

**テスト用の障害注入**: `metalSetFaultInjectionForTesting(MetalFaultPoint)` は、実機で再現できない失敗経路を検証するためのテスト専用 API である。`None` に戻すまで以降の `metalDispatch()` すべてに影響するため、アプリケーションでは使用しない。

**設計上の役割（`_PRIVATE_IMPLEMENTATION` 問題の回避）**

metal-cpp は `NS/CA/MTL_PRIVATE_IMPLEMENTATION` マクロを **ただ1つのコンパイルユニット** にのみ定義しなければならない。このプロジェクトでは `src/runtime/cuda_runtime.cpp` がその役割を担う。

自動生成される `metal_launchers.cpp` が直接 `<Metal/Metal.hpp>` を include するとマクロ重複でリンクエラーになるため、`metal_bridge.h`（Metal 型を一切含まない純 C++ ヘッダー）を橋渡しとして使う。

**内部の実行シーケンス（同期）**

```
1. 引数・起動次元・slot・サイズの検査       // Metal のリソースに触れる前に行う
2. デバイスとキューの確認、bufferMap の逆引き // 未登録ポインタを検出
3. MTL::Device::newLibrary(metallibPath)   // .metallib の読み込み
4. MTL::Library::newFunction(kernelName)   // カーネル関数オブジェクトの取得
5. MTL::Device::newComputePipelineState()  // PSO の生成（毎回生成）とスレッド上限の検査
6. CommandQueue::commandBuffer()           // コマンドバッファの生成
7. CommandBuffer::computeCommandEncoder()  // エンコーダーの生成
8. slot ごとに setBuffer または setBytes    // MetalArgDesc の kind で選択
9. dispatchThreadgroups(gridX, blockX)     // ディスパッチ
10. endEncoding → commit → waitUntilCompleted
11. status() が Completed であることを確認  // 実行エラーを成功と誤認しない
```

どの段階でも、失敗した時点で以降の処理へ進まずにエラーを返す。

---

## 3. トランスパイラ (scripts/transpile.py)

### 対応する入力仕様

トランスパイラは以下の制約を満たす CUDA ソースファイルを受け付ける。

#### カーネル定義

| 項目 | 対応仕様 |
|---|---|
| 修飾子 | `__global__ void` のみ（`__device__`・`__host__` は未対応）|
| カーネル数 | **1ファイル1カーネル**のみ |
| 関数名 | C 識別子（例: `vectorAdd`）。予約名は使用できない（R-24、R-30）|
| 定義の位置 | ファイルスコープ。`static` や `template` を前に付けたもの、名前空間内の定義は未対応 |

#### 対応する引数型

| CUDA 引数の形式 | 変換後の MSL 引数 | 個数 |
|---|---|---|
| `const float *name` | `device const float* name [[buffer(N)]]` | `float *` と合わせて 1個以上 |
| `float *name` | `device float* name [[buffer(N)]]` | 同上 |
| `int name` | `constant int& name [[buffer(N)]]` | `float` と合わせて 0〜30個 |
| `float name` | `constant float& name [[buffer(N)]]` | `int` と合わせて 0〜30個 |

ポインタとスカラーは、個数と型を問わずどの順序でも並べられる。引数の総数は 31個（`kMetalMaxBufferSlots`）まで。
スカラーの型は宣言だけで決まり、変数名からは推定しない。値はビット列のまま GPU に渡るため、負の数、小数、`-0.0f`、`float` では表せない整数（`16777217` 等）も変化しない。

**スカラー引数は読み取り専用**: CUDA の値引数はスレッドごとのコピーなので、カーネル内で書き換えられる。一方、変換後の `constant int&` と `constant float&` は全スレッドが共有する読み取り専用の値への参照である。そのため `++n;` や `alpha = 2.0f;` のような変更には対応していない。トランスパイラは代入を検査せず、生成した `.metal` をコンパイルする時点で MSL コンパイラがエラーにする。値を変えたい場合は、カーネル内で `int m = n;` のようにローカル変数へコピーする。

#### 対応するスレッドインデックスパターン

カーネル本体の直下に、次の独立した宣言文を **0個または 1個** 記述できる。

```c
int <var> = blockDim.x * blockIdx.x + threadIdx.x;
```

トランスパイラはこの文を関数の冒頭へ移し、上限ガード付きの符号付き `int` として定義する。

```metal
uint __cuda2metal_tid [[thread_position_in_grid]]   // 内部引数
...
if (__cuda2metal_tid > 2147483647u) { return; }
int <var> = static_cast<int>(__cuda2metal_tid);
```

Metal のスレッド位置は `uint` だが、`uint` のまま `i < n` を比較すると、負の `n` が巨大な正数に変換されて範囲外へ書き込んでしまう。CUDA と同じ符号付き比較を保つために `int` へ変換する。

宣言が 0個のカーネル（例: `<<<1, 1>>>` で起動して `C[0]` だけに書く）では、内部引数とガードを生成しない。

#### 字句の扱い

コメント、文字列リテラル、文字リテラルの中にある構文は無視し、原文のまま出力する。
ただし、制御文字（R-36）、UTF-8 にできない文字（R-32）、行末のバックスラッシュ（R-13）はファイル全体、trigraph（R-37）はカーネル全体で、コメントやリテラルの中も検査する。

#### プリプロセッサの扱い

トランスパイラはプリプロセスを行わない。マクロを通すと、launch が展開後に消えるなど、検査したコードと実際のコードが食い違うため、ディレクティブは次の2形式だけを受け付ける。

```c
#include <header>
#include "header"
```

同じ行には、コメント以外を続けて書けない。定数は `#define` の代わりに `const int` などで定義する。

---

### 変換ルール（Translation Contract）

| 変換対象 | 変換前（CUDA）| 変換後（MSL）|
|---|---|---|
| カーネル修飾子 | `__global__ void f(...)` | `kernel void f(...)` |
| const ポインタ | `const float *A` | `device const float* A [[buffer(N)]]` |
| 非 const ポインタ | `float *C` | `device float* C [[buffer(N)]]` |
| `int` スカラー引数 | `int n` | `constant int& n [[buffer(N)]]`（読み取り専用）|
| `float` スカラー引数 | `float alpha` | `constant float& alpha [[buffer(N)]]`（読み取り専用）|
| スレッドインデックスの宣言 | `int i = blockDim.x * blockIdx.x + threadIdx.x;` | 内部の `uint` 引数と上限ガード、`int i = static_cast<int>(...)` |
| スカラー変数の本体内参照 | `if (i < n)` | `if (i < n)`（変更しない。符号付き比較のまま）|
| `[[buffer(N)]]` の番号 | — | 引数の登場順に 0 から連番を付与 |

#### バッファ番号の割り当て例（vectorAdd）

```
const float *A   → [[buffer(0)]]
const float *B   → [[buffer(1)]]
float       *C   → [[buffer(2)]]
int numElements  → [[buffer(3)]]
スレッド位置      → [[thread_position_in_grid]]（バッファ番号なし）
```

#### ポインタと複数スカラーの混在例

`(const float *A, float alpha, const float *B, float beta, float *C, int n)` は次のように対応する。

| slot | 引数 | MSL の型 | `MetalArgDesc` | Runtime |
|---:|---|---|---|---|
| 0 | `A` | `device const float*` | `{MetalArgKind::Buffer, 0, A, 0}` | `setBuffer` |
| 1 | `alpha` | `constant float&` | `{MetalArgKind::Scalar, 1, &alpha, sizeof(float)}` | `setBytes` |
| 2 | `B` | `device const float*` | `{MetalArgKind::Buffer, 2, B, 0}` | `setBuffer` |
| 3 | `beta` | `constant float&` | `{MetalArgKind::Scalar, 3, &beta, sizeof(float)}` | `setBytes` |
| 4 | `C` | `device float*` | `{MetalArgKind::Buffer, 4, C, 0}` | `setBuffer` |
| 5 | `n` | `constant int&` | `{MetalArgKind::Scalar, 5, &n, sizeof(int)}` | `setBytes` |

この番号は、生成される `metal_launchers.cpp` の `MetalArgDesc::slot` と **1対1で一致**しなければならない（インターフェース契約）。両者は同じ引数リストから生成される。

---

### Reject 仕様（Phase 5-2 時点）

以下のいずれかに該当する入力は、サイレントパスを行わず **即座に `ValueError` を送出**して終了する（Reject-First 原則）。
すべての検証が終わるまで出力先に触れないため、失敗時に既存の生成物は変化しない。
特記がない限り、`transpile()` と `transpile_e2e()` の双方で拒否する。

一般的な C++ の構文エラー（`int for = 2;`、`p + * q` 等）は検査せず、後段の `clang++` と `xcrun metal` に任せる。

#### 字句とプリプロセッサに関する Reject

| # | Reject 対象 |
|---|---|
| R-13 | 閉じていないコメント・文字列・文字リテラル、Raw String (`R"(...)"`)、行末バックスラッシュによる継続行 |
| R-14 | `#include <...>` と `#include "..."` 以外のすべてのディレクティブ（`#define`、`#undef`、`#if` などの条件コンパイル、`#pragma`、`#line`、`#error` 等）と `_Pragma`。行の途中にある `#` や `##` も、コメントとリテラルの外ではすべて拒否する |
| R-15 | カーネル内のディレクティブ（`#include` を含む）|
| R-16 | `#include` と同じ行の余剰トークン（コメントを除く）、`#include マクロ名` |
| R-17 | ダイグラフ `%:`、`<%`、`%>`、`<:`、`:>`。`std::vector<::ns::T>` の `<::` は、C++11 以降ダイグラフではないため使用できる |
| R-18 | `__cuda2metal` で始まる識別子（生成コード用の予約名）|
| R-31 | 行番号・ファイル位置・展開順で値が変わるもの（`__LINE__`、`__FILE__`、`__FILE_NAME__`、`__BASE_FILE__`、`__INCLUDE_LEVEL__`、`__COUNTER__`、`__TIMESTAMP__`、`__builtin_LINE` 等）|
| R-32 | 孤立サロゲートなど、UTF-8 にエンコードできない文字（コメント内も含む）|
| R-36 | NUL と制御文字（U+0000〜U+001F、U+007F〜U+009F。コメント・リテラル内も含む）。空白、`\t`、`\n`、`\r`、`\f`、`\v` は使用できる。clang は NUL を読み飛ばすため、`\0#if 0` のように隠れたディレクティブが有効になる |
| R-37 | カーネル内の trigraph（`??/` 等。コメント・リテラル内も含む）。Metal コンパイラは trigraph を展開するため、`// ...??/` の次の行がコメントになって消える |
| R-44 | コメントとリテラルの外にある ASCII 以外の空白（U+00A0 の NBSP、U+3000 の全角スペース等。ホスト側も対象）。clang は警告だけで空白として扱うため、直後の `#define` が有効になり、計算結果が変わる |

#### カーネル構造に関する Reject

| # | Reject 対象 | エラーメッセージ（部分一致）| 検出タイミング |
|---|---|---|---|
| R-1 | `__global__ void` カーネルが存在しない | `"__global__ void カーネル関数が見つかりません"` | シグネチャ解析時 |
| R-2 | カーネルが2個以上定義されている | `"複数の __global__ void カーネル"` | シグネチャ解析時 |
| R-3 | 関数本体の `{}` が閉じられていない | `"ブロックが正しく閉じられていません"` | ボディ抽出時 |
| R-19 | 非 `void` の `__global__` 関数、`__device__`・`__host__`・`__constant__`・`__managed__` の使用 | `"__global__"` / 該当する修飾子名 | シグネチャ解析時 |
| R-20 | 単体変換でカーネル外に `#include` 以外のコードがある（`transpile()` のみ）| `"カーネル外に余剰コードがあります"` | シグネチャ解析後 |
| R-29 | 生成コードの名前が入力の実コードにある（ホスト側も対象）。`metal_launch_<func>`、`metalDispatch`、`MetalArgDesc`、`MetalArgKind`、`kMetalMaxBufferSlots`、`kMetalMaxScalarBytes`、`METALLIB_PATH` | `"衝突"` | シグネチャ解析後 |

#### 引数に関する Reject

| # | Reject 対象 | エラーメッセージ（部分一致）| 検出タイミング |
|---|---|---|---|
| R-4 | 配列型引数（`float a[2][2]` 等）| `"未対応の引数"` / `"配列型引数"` | 引数解析時 |
| R-5 | `unsigned` 型修飾子（`unsigned int n` 等）| `"未対応の引数"` / `"unsigned 型修飾子"` | 引数解析時 |
| R-6 | 二重ポインタ（`float **A`）、ポインタへの参照、ポインタのデフォルト引数など | `"ポインタ引数のパースに失敗しました"` | 引数解析時 |
| R-12 | （廃止）Phase 5-1 までのスカラー個数の制限。Phase 5-2 で複数スカラーに対応した | — | — |
| R-21 | `int` と `float` 以外のスカラー型、`float` 以外のポインタ型、参照（`float& a`）、スカラーのデフォルト引数（`float a = 1.0f`）| `"未対応の引数"` | 引数解析時 |
| R-22 | ポインタの先頭の `const` 以外の修飾子（`volatile`、`__restrict__`、`float *const`、`const int n`、`const float a`、`signed int n` 等）。変数名を省略した `float * __restrict__` も含む | `"未対応の引数"` / `"修飾子"` | 引数解析時 |
| R-23 | ポインタ引数なし、空の引数リスト、空要素、名前の重複 | `"引数"` | 引数解析時 |
| R-24 | C/C++ の予約語の引数名・カーネル名、引数名 `gridX` / `blockX`（後者は E2E のみ）| `"引数名"` / `"カーネル名"` | 引数解析時・コード生成時 |
| R-33 | 引数が 32個以上 | `"上限"` | 引数解析時 |

#### カーネル本体に関する Reject

| # | Reject 対象 | エラーメッセージ（部分一致）| 検出タイミング |
|---|---|---|---|
| R-7 | `__shared__` 修飾子（共有メモリ）| `"__shared__"` | シグネチャ解析時 |
| R-8 | `.y` / `.z` 次元のスレッドインデックス（`blockIdx.y` 等）| `"1次元スレッドインデックス"` | ボディ検査時 |
| R-9 | 認識できない形式の CUDA 組み込み変数の残存 | `"1次元スレッドインデックスのパターンが認識できませんでした"` | ボディ検査時 |
| R-25 | スレッドインデックスの宣言が複数、カーネル引数と同名、本体直下の独立した文ではない、宣言より前に同名の識別子がある | `"スレッドインデックス"` | ボディ検査時 |
| R-30 | カーネル名・引数・本体での MSL の予約語・型名と拡張修飾子（下記）の使用 | `"識別子"` | コード生成時 |
| R-38 | スレッドインデックスの変数名が C/C++ の予約語（`int class = blockDim.x * ...;` 等）| `"予約語"` | ボディ検査時 |
| R-39 | 同期・バリア・warp の組み込み（下記）の使用 | `"組み込み変数・同期命令"` | コード生成時 |

R-30 の対象: `kernel`、`device`、`constant`、`thread`、`threadgroup`、`threadgroup_imageblock`、`ray_data`、`object_data`、`sampler`、`metal`、`uint`、`ushort`、`uchar`、`ulong`、`half`、`bfloat`、`restrict`、`__restrict`、`__restrict__`。
変数名としての宣言だけでなく、型としての使用（`uint x` 等）も拒否する。ホストコードでの使用（`std::thread` の `thread` 等）は対象外。

R-39 の対象（カーネル内のみ。コメント・リテラル内と、`__any_sync_hint` のような別の識別子は対象外）:

| 種別 | 識別子 |
|---|---|
| 同期・バリア | `__syncthreads`、`__syncthreads_count`、`__syncthreads_and`、`__syncthreads_or`、`__syncwarp`、`__barrier_sync`、`__barrier_sync_count` |
| メモリフェンス | `__threadfence`、`__threadfence_block`、`__threadfence_system` |
| シャッフル | `__shfl`、`__shfl_up`、`__shfl_down`、`__shfl_xor` と、それぞれに `_sync` を付けたもの |
| 投票・マスク | `__ballot`、`__any`、`__all` と、それぞれに `_sync` を付けたもの、`__activemask` |
| 一致判定 | `__match_any_sync`、`__match_all_sync` |
| リダクション | `__reduce_add_sync`、`__reduce_min_sync`、`__reduce_max_sync`、`__reduce_and_sync`、`__reduce_or_sync`、`__reduce_xor_sync` |
| 組み込み変数 | `warpSize` |

#### E2E モード（混在 .cu）追加の Reject

| # | Reject 対象 | エラーメッセージ（部分一致）| 検出タイミング |
|---|---|---|---|
| R-10 | `<<<>>>` launch が2回以上 | `"複数の CUDA launch"` | launch 検証時 |
| R-11 | launch 名と kernel 名の不一致 | `"launch 名"` | launch 検証時 |
| R-26 | 有効な launch がない（コメントや文字列の中だけにある場合を含む）| `"有効な CUDA launch"` | launch 検証時 |
| R-27 | 起動構成が `<<<grid, block>>>` の2要素ではない、`dim3` の使用、括弧の開閉の不一致、`;` の欠落 | `"不正な CUDA launch"` | launch 検証時 |
| R-28 | launch の実引数の個数がカーネルの宣言と異なる、空要素がある | `"launch"` / `"引数"` | launch 検証時 |
| R-34 | launch が `{}` ブロック直下の独立した文ではない（関数・マクロの引数内、波括弧のない `if (...) k<<<...>>>(...);` 等）| `"不正な CUDA launch"` | launch 検証時 |
| R-35 | `transpile_e2e()` の `stem` が空、`.`、`..`、またはパス区切り・制御文字を含む | `"stem"` | 解析前 |
| R-40 | launch の区切り記号の過不足（`k<<<<1,1>>>(p);`、`k<<<1,1>>>>(p);` 等）。起動構成や実引数の中の `;`、`<<<`、`>>>`（ラムダ式の本体にある `;` も含む）| `"不正な CUDA launch"` / `"複数の CUDA launch"` | launch 検証時 |
| R-41 | `output_dir` 自体、または出力する4ファイルのいずれかがシンボリックリンク（リンク先がない場合も含む）。4ファイルの実際の書き込み先が `output_dir` の直下ではない場合も拒否する | `"出力先がシンボリックリンク"` | 書き込み直前 |
| R-42 | 出力ファイルの位置に、通常ファイル以外（ディレクトリ、FIFO、デバイスファイル等）が既にある | `"通常ファイルではない"` | 書き込み直前 |
| R-43 | 出力先ディレクトリまたはその祖先の位置に、ディレクトリ以外（通常ファイル、リンク先のないリンク等）がある | `"出力先ディレクトリを作成できません"` | 書き込み直前 |

R-41 のうちファイル自体の検査と、R-42、R-43 は、単体モードの CLI の出力ファイルにも適用する。いずれも全出力ファイルを調べ終えてから書き始めるため、拒否したときに一部だけが更新されることはない。出力先より上位のディレクトリにあるリンクは許可する（macOS の `/tmp` と `/var` は OS 標準のリンクであるため）。

出力先のパスに `..` が含まれる場合は、途中のディレクトリを作成したときに実際に到達する場所を先に求め、入力ファイルとの同一性の検査、R-41〜R-43 の検査、書き込みをすべてその場所に対して行う。たとえば `missing/../source.cu` は、`missing` がまだなくても `source.cu` への出力として扱い、入力ファイルと同じなら拒否する。`missing` のように `..` で打ち消される未作成のディレクトリは、成功時も拒否時も作成しない。

`if` などの条件付きで起動する場合は、`if (...) { k<<<grid, block>>>(...); }` のように波括弧で囲む。

---

### E2E モードの出力仕様

コメントとリテラルを除いた実コードに `<<<` / `>>>` があるか、カーネルの外に `#include` 以外のコードがある場合、CLI は自動的に E2E モードに切り替わり、4ファイルを生成する。

**入力**: `examples/cuda/vector_add_main.cu`（ホスト + カーネルの混在 .cu）

**出力先**: `.local/transpiled/`

| 生成ファイル | 内容 |
|---|---|
| `<stem>.metal` | Metal シェーダー（MSL）。上記 Translation Contract に従い変換済み |
| `<stem>_host.cpp` | ホストコード。`<<<>>>` を `metal_launch_<func>()` 呼び出しに置換済み。先頭に `#include "metal_launchers.h"` を自動挿入済み |
| `metal_launchers.h` | `metal_launch_<func>()` の宣言 |
| `metal_launchers.cpp` | `metal_launch_<func>()` の実装。内部で `metalDispatch()` を呼び出す |

**生成される launcher の対応関係**

```
// 入力（CUDA）
vectorAdd<<<gridSize, blockSize>>>(d_A, d_B, d_C, numElements);

// 出力（ホストコード）
metal_launch_vectorAdd(gridSize, blockSize, d_A, d_B, d_C, numElements);

// 自動生成される metal_launchers.cpp
void metal_launch_vectorAdd(unsigned int gridX, unsigned int blockX,
                             const float* A, const float* B, float* C, int numElements) {
    const MetalArgDesc __cuda2metalArgs[] = {
        {MetalArgKind::Buffer, 0, A, 0},
        {MetalArgKind::Buffer, 1, B, 0},
        {MetalArgKind::Buffer, 2, C, 0},
        {MetalArgKind::Scalar, 3, &numElements, sizeof(int)},
    };
    (void)metalDispatch(METALLIB_PATH, "vectorAdd", gridX, blockX,
                        __cuda2metalArgs, 4);
}
```

launcher は CUDA の launch 構文と同じく値を返さない。起動の成否は、直後に `cudaGetLastError()` を呼んで確認する。

---

### CLI の使い方

```bash
# カーネルのみの .cu（単体モード。#include とコメントは書ける）
python3 scripts/transpile.py examples/cuda/vector_add.cu
# → .local/transpiled/vector_add.metal を生成

# ホスト+カーネル混在の .cu（E2E モード）
python3 scripts/transpile.py examples/cuda/vector_add_main.cu
# → .local/transpiled/ に4ファイルを生成

# 出力先を明示（単体モードのみ対応）
python3 scripts/transpile.py input.cu output.metal
```

変換できない場合は、stderr に `変換エラー: <原因>` を出力して終了コード `1` で終了し、ファイルは出力しない。
E2E モードでの出力先の指定、3個以上の引数、入力ファイルと同じ出力先、シンボリックリンクや通常ファイル以外（`/dev/null` 等）の出力先もエラーになる。

表示は端末の文字コードに依存しない。`PYTHONIOENCODING=ascii:strict` のように日本語を表示できない環境では、該当する文字を `\uXXXX` 形式で出力する。生成ファイルは常に UTF-8 で書き込む。

---

## 4. 既知の制限

### 単体モードの出力パスの末尾

単体モードで出力先を明示するとき、パスの末尾にある `/`、`/.`、`/..` は、ディレクトリの指定として扱われない。Phase 5-2 の最終レビューで見つかり、既知の制限として残している。

| 指定した出力先 | 実際の動作 |
|---|---|
| `keep.metal/` | 既存の `keep.metal` を **上書きし、終了コード 0 で終わる** |
| `keep.metal/.` | 同上 |
| `new/child/..`（`new` は未作成） | `new` という通常ファイルを作り、終了コード 0 で終わる |

出力先には、`out/kernel.metal` のように末尾がファイル名のパスを指定する。出力先を省略した場合と E2E モードは、この制限の影響を受けない。

### ランタイム

- カーネルに渡せるポインタは、`cudaMalloc` が返した値そのものだけである。`d_A + 10` のように途中を指すポインタは、`cudaErrorInvalidValue` になる。
- `cudaMemcpy` は、ポインタが確保済みか、`count` が確保したサイズに収まるかを検査しない。
- スレッドセーフではない。起動は同期実行だけで、PSO は毎回生成する。

---

## Phase 6 以降での予定変更点

| 項目 | Phase 5-2 現在 | 今後の予定 |
|---|---|---|
| パーサー | Python の字句スキャナと正規表現 | `clang` AST ベース |
| 共有メモリ | Reject (R-7) | `threadgroup` 空間へのマップ |
| PSO | 毎回生成 | `kernelName` をキーとしたハッシュキャッシュ |
| スレッドインデックス | 1次元のみ | 2次元・3次元対応 |
