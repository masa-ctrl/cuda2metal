# cuda2metal

[![CI](https://github.com/masa-ctrl/cuda2metal/actions/workflows/ci.yml/badge.svg)](https://github.com/masa-ctrl/cuda2metal/actions/workflows/ci.yml)

[English](#english) | [日本語](#日本語)

## English

**An experimental MVP that converts a small, well-defined subset of CUDA code and runs it on Apple Silicon through Metal.**

It has two parts: a Python transpiler that turns one `.cu` file into Metal Shading Language and C++, and a small C++ runtime that implements a few CUDA host functions on Metal. Input outside the supported subset is meant to stop with an error, not to produce a guess.

It is also a case study: the project was developed with [`tri-agent-workspace`](https://github.com/masa-ctrl/tri-agent-workspace), a workflow in which three AI agents design, implement and verify separately.

This is not a drop-in replacement for CUDA. Most existing CUDA programs will be rejected.

### What it supports

| | Supported | Unsupported |
|---|---|---|
| Kernel | A single `__global__ void` kernel per file | Multiple kernels, `__device__` functions, templates |
| Launch | A single `k<<<grid, block>>>(...)` per file, 1D | `dim3`, shared memory size, streams |
| Pointer arguments | `float*` and `const float*`; at least one pointer is required | Other pointer types, arrays, double pointers |
| Scalar arguments | 0-30 scalars, `int` or `float`, read-only in the kernel | `double`, `unsigned`, structs and others |
| Total arguments | 1-31, in any order | 32 or more |
| Thread index | 1D: `int i = blockDim.x * blockIdx.x + threadIdx.x;` | `.y` / `.z` and other forms |
| Kernel features | Ordinary arithmetic and control flow | `__shared__`, barriers, warp operations |
| Preprocessor | `#include` | `#define`, `#if` and other directives |
| Host API | `cudaMalloc`, `cudaFree`, `cudaMemcpy`, `cudaGetLastError`, `cudaGetErrorString` | Every other CUDA API |

The transpiler does not check all of C++. Some errors, such as assigning to a scalar argument, are reported later by the Metal or C++ compiler. The full list is in the [API reference](docs/API_REFERENCE.md) (Japanese).

### Requirements

- A Mac with Apple Silicon. Development used macOS 26; older versions have not been verified.
- Xcode with the Metal compiler. Recent versions may also need `xcodebuild -downloadComponent MetalToolchain`.
- CMake 3.24 or later and a C++17 compiler
- Python 3.9 or later, with no external packages

The transpiler and its tests need only Python and Git. CI is configured to run them on Ubuntu, macOS and Windows.

### Quick start

```bash
git clone https://github.com/masa-ctrl/cuda2metal.git
cd cuda2metal

# Check your tools. This creates nothing.
bash scripts/setup-env.sh

# Transpile first: CMake compiles the generated files
python3 -B scripts/transpile.py examples/cuda/vector_add_main.cu

cmake -S . -B .local/build
cmake --build .local/build
.local/build/bin/vector_add_e2e
```

The sample adds two vectors on the GPU, checks all 1,024 results and prints `全要素PASS` ("all elements passed"). To convert your own file, see the [usage guide](docs/USAGE.md).

### How it works

```text
vector_add_main.cu
  └─ transpile.py ─┬─ vector_add_main.metal      kernel in Metal Shading Language
                   ├─ vector_add_main_host.cpp   host code, <<<...>>> replaced by a call
                   └─ metal_launchers.h / .cpp   argument descriptors for the runtime
                          └─ metalDispatch() ─── checks the arguments, runs, waits, reports errors
```

Apple Silicon shares memory between the CPU and the GPU, so `cudaMalloc` returns a shared Metal buffer and `cudaMemcpy` is a plain memory copy. No performance measurements have been made.

### Case study: passing tests, wrong results

Before Phase 5 the test suite was green. A review that deliberately tried unusual input then found:

- changing the argument order bound buffers to the wrong slots
- `float` scalars were silently truncated to integers
- negative `int` values were cast to unsigned, and an existing test had recorded that as correct
- a failed launch returned without reporting anything

All three agents had tried the same standard example, so they shared the same blind spot. Phase 5 fixed these defects with separate seats and a Failure Matrix: a list of what must pass, what must be rejected and what is a known limitation, agreed before any code was written. The [case study](docs/CASE_STUDY.md) describes the process, and the matrices are in [docs/specifications](docs/specifications/phase5-2-failure-matrix.md) (Japanese).

The final review did not end in a clean pass either. It reported three output path problems, which the Tech Lead accepted under [Known limitations](#known-limitations).

### Tests

```bash
# Host tests. No GPU needed.
python3 -B .github/scripts/run_host_tests.py

# Runtime and device tests, after the build above
CUDA2METAL_RUN_DEVICE_TESTS=1 ctest --test-dir .local/build --output-on-failure

# End-to-end tests on a real device
CUDA2METAL_RUN_DEVICE_TESTS=1 python3 -B -m unittest -v tests.test_e2e_device
```

Recorded on an Apple Silicon Mac when Phase 5-2 was completed:

| Suite | PASS | SKIP |
|---|---:|---:|
| Python Host | 2,803 | 0 |
| CTest, runtime and device | 19 | 0 |
| Python Device end-to-end | 64 | 0 |
| **Total** | **2,886** | **0** |

This is evidence for the cases tried, not proof that no defects remain. Without a Metal device, device tests report SKIP, which is not a pass. On Windows, two FIFO tests are always left out, and symbolic link tests are left out when the system does not allow links. The [testing guide](docs/TESTING_GUIDE.md) has the details.

### Known limitations

- **An output path ending in `/` or `/.` can overwrite a file.** When you name the output of a kernel-only file, `keep.metal/` is treated as `keep.metal`, and an existing file is replaced with exit code 0. End the path with a file name. The default output is not affected.
- Include `<cuda2metal/cuda_runtime.h>`. NVIDIA's `<cuda_runtime.h>` is not provided.
- Pass kernels exactly the pointer that `cudaMalloc` returned. An offset such as `d_A + 10` is rejected at run time.
- `cudaMemcpy` does not check buffer sizes.
- A launch returns no value. Call `cudaGetLastError()` right after it.
- Launches are synchronous, pipelines are not cached, and the runtime is not thread-safe.
- The two launcher files have fixed names, so `.local/transpiled/` holds one converted program at a time.
- Error messages and most design documents are in Japanese.

### Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and [CHANGELOG.md](CHANGELOG.md).

cuda2metal is released under the [MIT License](LICENSE). It bundles Apple's metal-cpp, which is under the Apache License 2.0: see [third_party/metal-cpp/LICENSE.txt](third_party/metal-cpp/LICENSE.txt) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

This project is not affiliated with or endorsed by NVIDIA or Apple.

---

## 日本語

**CUDA のうち、範囲を明確に絞った一部のコードを変換し、Apple Silicon の Metal で動かす、実験的な MVP である。**

1つの `.cu` ファイルを Metal Shading Language と C++ に変換する Python 製のトランスパイラと、CUDA の一部のホスト関数を Metal で実装した小さな C++ ランタイムからなる。対応範囲外の入力は、推測で変換せず、エラーで止めることを方針としている。

開発手法のケーススタディでもある。3体の AI エージェントが設計・実装・検証を分担する [`tri-agent-workspace`](https://github.com/masa-ctrl/tri-agent-workspace) の手法で開発した。

CUDA をそのまま置き換えるものではない。既存の CUDA プログラムの多くは拒否される。

### 対応範囲

| | 対応 | 未対応 |
|---|---|---|
| カーネル | 1ファイルに1つの `__global__ void` | 複数のカーネル、`__device__` 関数、テンプレート |
| 起動 | 1ファイルに1つの `k<<<grid, block>>>(...)`（1次元） | `dim3`、共有メモリのサイズ、stream |
| ポインタ引数 | `float*` と `const float*`。1個以上必須 | その他のポインタ型、配列、二重ポインタ |
| スカラー引数 | `int` または `float` を 0〜30 個。カーネル内では読み取り専用 | `double`、`unsigned`、構造体など |
| 引数の総数 | 1〜31 個。順序は自由 | 32個以上 |
| スレッド番号 | 1次元の `int i = blockDim.x * blockIdx.x + threadIdx.x;` | `.y`、`.z`、その他の書き方 |
| カーネルの機能 | 通常の演算と制御構文 | `__shared__`、バリア、warp 命令 |
| プリプロセッサ | `#include` | `#define`、`#if` などのディレクティブ |
| ホスト API | `cudaMalloc`、`cudaFree`、`cudaMemcpy`、`cudaGetLastError`、`cudaGetErrorString` | その他すべての CUDA API |

トランスパイラは C++ の文法全体を検査するわけではない。スカラー引数への代入など、後の段階で Metal や C++ のコンパイラが報告する誤りもある。拒否する入力の一覧は [API リファレンス](docs/API_REFERENCE.md)にある。

### 必要環境

- Apple Silicon の Mac。開発には macOS 26 を使用した。それより古い版では確認していない。
- Metal コンパイラを含む Xcode。最近の版では、`xcodebuild -downloadComponent MetalToolchain` も必要になることがある。
- CMake 3.24 以上と、C++17 に対応したコンパイラ
- Python 3.9 以上（外部パッケージは不要）

変換とそのテストだけなら、Python と Git があればよい。CI では、Ubuntu、macOS、Windows で実行するように設定している。

### クイックスタート

```bash
git clone https://github.com/masa-ctrl/cuda2metal.git
cd cuda2metal

# ツールの有無を確認する（何も作成しない）
bash scripts/setup-env.sh

# 先に変換する。CMake は生成されたファイルをコンパイルする
python3 -B scripts/transpile.py examples/cuda/vector_add_main.cu

cmake -S . -B .local/build
cmake --build .local/build
.local/build/bin/vector_add_e2e
```

このサンプルは、2つのベクトルを GPU で加算し、1,024個の結果をすべて照合して `全要素PASS` と表示する。自分のファイルを変換する方法は[利用ガイド](docs/USAGE.md)を参照。

### 仕組み

```text
vector_add_main.cu
  └─ transpile.py ─┬─ vector_add_main.metal      カーネル（Metal Shading Language）
                   ├─ vector_add_main_host.cpp   ホストコード（<<<...>>> を関数呼び出しに置換）
                   └─ metal_launchers.h / .cpp   ランタイムに渡す引数の記述子
                          └─ metalDispatch() ─── 引数の検査、実行、完了待ち、エラーの報告
```

Apple Silicon では CPU と GPU がメモリを共有する。そのため、`cudaMalloc` は共有の Metal バッファを返し、`cudaMemcpy` は通常のメモリコピーで済む。性能の測定は行っていない。

### ケーススタディ: テストは通っていたのに、結果が誤っていた

Phase 5 の前、テストは全件通っていた。そこで標準例と異なる入力を意図的に試したところ、次の欠陥が見つかった。

- 引数の順序を変えると、バッファが誤った番号に割り当てられる
- `float` のスカラーが、黙って整数に切り捨てられる
- 負の `int` が符号なしに変換される。しかも既存のテストが、それを正しい結果として固定していた
- 起動に失敗しても、何も報告せずに戻る

3体とも同じ標準例しか試さず、同じ死角を共有していたことが原因である。Phase 5 では、担当を分離し、Failure Matrix を使ってこれらを修正した。Failure Matrix は、通すもの、拒否するもの、既知の制限とするものを、コードを書く前に合意した一覧である。経緯は[ケーススタディ](docs/CASE_STUDY.md)に、Matrix の本文は [docs/specifications](docs/specifications/phase5-2-failure-matrix.md) にある。

最終レビューも、無条件の合格ではなかった。出力パスに関する3件の問題が報告され、Tech Lead が既知の制限として受け入れた。内容は[既知の制限](#既知の制限)に記載している。

### テスト

```bash
# Host テスト（GPU は不要）
python3 -B .github/scripts/run_host_tests.py

# ランタイムと実機のテスト（上記のビルド後）
CUDA2METAL_RUN_DEVICE_TESTS=1 ctest --test-dir .local/build --output-on-failure

# 実機での一連のテスト
CUDA2METAL_RUN_DEVICE_TESTS=1 python3 -B -m unittest -v tests.test_e2e_device
```

Phase 5-2 の完了時に、Apple Silicon の Mac で記録した結果は次のとおりである。

| 対象 | PASS | SKIP |
|---|---:|---:|
| Python Host | 2,803 | 0 |
| CTest（ランタイムと実機） | 19 | 0 |
| Python Device E2E | 64 | 0 |
| **合計** | **2,886** | **0** |

これは検証したケースの証拠であり、欠陥がないことの証明ではない。Metal デバイスがない環境では実機テストが SKIP になるが、SKIP は合格ではない。Windows では、FIFO のテスト2件を常に除外し、シンボリックリンクを作れない場合はそのテストも除外する。詳細は[テストガイド](docs/TESTING_GUIDE.md)を参照。

### 既知の制限

- **末尾が `/` や `/.` の出力パスを指定すると、既存のファイルを上書きすることがある。** カーネルだけのファイルで出力先を指定した場合、`keep.metal/` は `keep.metal` として扱われ、既存のファイルが終了コード 0 で置き換わる。パスの末尾はファイル名にする。出力先を省略した場合は影響しない。
- `<cuda2metal/cuda_runtime.h>` を include する。NVIDIA の `<cuda_runtime.h>` は提供していない。
- カーネルには、`cudaMalloc` が返したポインタをそのまま渡す。`d_A + 10` のように途中を指すポインタは、実行時に拒否される。
- `cudaMemcpy` は、バッファのサイズを検査しない。
- 起動は値を返さない。直後に `cudaGetLastError()` を呼んで確認する。
- 起動は同期実行だけで、パイプラインはキャッシュしない。ランタイムはスレッドセーフではない。
- launcher の2ファイルは名前が固定なので、`.local/transpiled/` に置けるのは、1つのプログラムの変換結果だけである。
- エラーメッセージと設計文書の多くは日本語である。

### 開発への参加とライセンス

[CONTRIBUTING.md](CONTRIBUTING.md)、[SECURITY.md](SECURITY.md)、[CHANGELOG.md](CHANGELOG.md) を参照。

cuda2metal 本体は [MIT License](LICENSE) で公開している。同梱している Apple の metal-cpp には Apache License 2.0 が適用される。[third_party/metal-cpp/LICENSE.txt](third_party/metal-cpp/LICENSE.txt) と [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照。

本プロジェクトは NVIDIA および Apple とは無関係であり、両社の承認や支援を受けたものではない。
