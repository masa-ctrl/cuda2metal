# Usage Guide

[English](#english) | [日本語](#日本語)

## English

### Requirements

- A Mac with Apple Silicon
- Xcode with the Metal compiler. The Command Line Tools alone do not include it.
- CMake 3.24 or later and a C++17 compiler
- Python 3.9 or later

`bash scripts/setup-env.sh` reports what is missing without changing anything.

### Run the sample

Run every command from the repository root, in this order.

```bash
# 1. Transpile. CMake needs the generated files, so this comes first.
python3 -B scripts/transpile.py examples/cuda/vector_add_main.cu

# 2. Configure and build
cmake -S . -B .local/build
cmake --build .local/build

# 3. Run
.local/build/bin/vector_add_e2e
```

Expected output:

```text
全要素PASS
```

The exit code is `0` on success, `1` for an API error or a wrong result, and `77` when no Metal device is available. CTest reports 77 as SKIP.

### What the transpiler writes

For a file that contains host code, the output always goes to `.local/transpiled/`:

| File | Content |
|---|---|
| `<name>.metal` | The kernel in Metal Shading Language |
| `<name>_host.cpp` | The host code, with the launch replaced by a function call |
| `metal_launchers.h`, `metal_launchers.cpp` | The function that passes the arguments to the runtime |

For a file that contains only a kernel, the output is a single `.metal` file, and you can choose its path:

```bash
python3 -B scripts/transpile.py examples/cuda/vector_add.cu
python3 -B scripts/transpile.py examples/cuda/vector_add.cu .local/out/vector_add.metal
```

End that path with a file name. A path ending in `/` or `/.` is treated as the file itself and can overwrite it.

If the input is not supported, the command prints the reason to stderr, exits with `1` and leaves existing output unchanged.

### Convert your own file

1. Include `<cuda2metal/cuda_runtime.h>` instead of `<cuda_runtime.h>`.
2. Keep one kernel and one launch in the file, within the [supported scope](../README.md#what-it-supports).
3. Check `cudaGetLastError()` right after the launch.

The CMake project builds only the bundled sample. Build your own file, here `app.cu`, directly:

```bash
python3 -B scripts/transpile.py app.cu
mkdir -p .local/app

# Shader
xcrun -sdk macosx metal -c .local/transpiled/app.metal -o .local/app/app.air
xcrun -sdk macosx metallib .local/app/app.air -o .local/app/app.metallib

# Runtime
xcrun -sdk macosx clang++ -std=c++17 -x objective-c++ -I include -I third_party/metal-cpp \
  -c src/runtime/cuda_runtime.cpp -o .local/app/runtime.o

# Program
xcrun -sdk macosx clang++ -std=c++17 -I include \
  -DMETALLIB_PATH="\"$PWD/.local/app/app.metallib\"" \
  .local/transpiled/app_host.cpp .local/transpiled/metal_launchers.cpp .local/app/runtime.o \
  -framework Metal -framework Foundation -framework QuartzCore -o .local/app/app

.local/app/app
```

`metal_launchers.*` is overwritten by each conversion. Transpile the sample again before you rebuild it with CMake.

### Run the tests

```bash
python3 -B .github/scripts/run_host_tests.py
CUDA2METAL_RUN_DEVICE_TESTS=1 ctest --test-dir .local/build --output-on-failure
CUDA2METAL_RUN_DEVICE_TESTS=1 python3 -B -m unittest -v tests.test_e2e_device
```

See the [testing guide](TESTING_GUIDE.md) for what each one covers.

### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| CMake cannot find `vector_add_main_host.cpp` | The sample has not been transpiled. Run step 1 first. |
| `metal` is missing, or fails although `xcrun --find metal` succeeds | Install Xcode, then run `xcodebuild -downloadComponent MetalToolchain`. |
| `metallib` not found at run time | The program looks at `METALLIB_PATH`, which is fixed at build time. Rebuild after moving the directory. |
| The launch does nothing | Check `cudaGetLastError()` and stderr. The runtime prints the reason. |
| The Metal compiler rejects an assignment to an argument | Scalar arguments are read-only. Copy the value to a local variable. |

---

## 日本語

### 必要環境

- Apple Silicon の Mac
- Metal コンパイラを含む Xcode。Command Line Tools だけでは足りない。
- CMake 3.24 以上と、C++17 に対応したコンパイラ
- Python 3.9 以上

`bash scripts/setup-env.sh` を実行すると、何も変更せずに不足を確認できる。

### サンプルを動かす

すべてリポジトリのルートで、次の順に実行する。

```bash
# 1. 変換する。CMake が生成物を使うため、必ず最初に行う
python3 -B scripts/transpile.py examples/cuda/vector_add_main.cu

# 2. 構成してビルドする
cmake -S . -B .local/build
cmake --build .local/build

# 3. 実行する
.local/build/bin/vector_add_e2e
```

期待される出力は次のとおりである。

```text
全要素PASS
```

終了コードは、成功が `0`、API のエラーや計算結果の不一致が `1`、Metal デバイスを使えない場合が `77` である。CTest は 77 を SKIP として集計する。

### 生成されるファイル

ホストコードを含むファイルを変換すると、必ず `.local/transpiled/` に出力する。

| ファイル | 内容 |
|---|---|
| `<name>.metal` | Metal Shading Language に変換したカーネル |
| `<name>_host.cpp` | 起動構文を関数呼び出しに置き換えたホストコード |
| `metal_launchers.h`、`metal_launchers.cpp` | 引数をランタイムに渡す関数 |

カーネルだけのファイルでは `.metal` を1つだけ生成し、出力先も指定できる。

```bash
python3 -B scripts/transpile.py examples/cuda/vector_add.cu
python3 -B scripts/transpile.py examples/cuda/vector_add.cu .local/out/vector_add.metal
```

出力先の末尾は、必ずファイル名にする。`/` や `/.` で終わるパスはファイル自体の指定として扱われ、既存のファイルを上書きすることがある。

対応していない入力では、原因を stderr に表示して終了コード `1` で終わる。既存の生成物は変更しない。

### 自分のファイルを変換する

1. `<cuda_runtime.h>` の代わりに `<cuda2metal/cuda_runtime.h>` を include する。
2. カーネルと起動を1つずつにし、[対応範囲](../README.md#対応範囲)に収める。
3. 起動の直後に `cudaGetLastError()` を確認する。

CMake がビルドするのは同梱のサンプルだけである。自分のファイル（ここでは `app.cu`）は、次のように直接ビルドする。

```bash
python3 -B scripts/transpile.py app.cu
mkdir -p .local/app

# シェーダー
xcrun -sdk macosx metal -c .local/transpiled/app.metal -o .local/app/app.air
xcrun -sdk macosx metallib .local/app/app.air -o .local/app/app.metallib

# ランタイム
xcrun -sdk macosx clang++ -std=c++17 -x objective-c++ -I include -I third_party/metal-cpp \
  -c src/runtime/cuda_runtime.cpp -o .local/app/runtime.o

# プログラム本体
xcrun -sdk macosx clang++ -std=c++17 -I include \
  -DMETALLIB_PATH="\"$PWD/.local/app/app.metallib\"" \
  .local/transpiled/app_host.cpp .local/transpiled/metal_launchers.cpp .local/app/runtime.o \
  -framework Metal -framework Foundation -framework QuartzCore -o .local/app/app

.local/app/app
```

`metal_launchers.*` は変換のたびに上書きされる。サンプルを CMake で再びビルドする前に、サンプルを変換し直すこと。

### テストを実行する

```bash
python3 -B .github/scripts/run_host_tests.py
CUDA2METAL_RUN_DEVICE_TESTS=1 ctest --test-dir .local/build --output-on-failure
CUDA2METAL_RUN_DEVICE_TESTS=1 python3 -B -m unittest -v tests.test_e2e_device
```

それぞれの検証内容は[テストガイド](TESTING_GUIDE.md)を参照。

### 困ったとき

| 症状 | 原因と対処 |
|---|---|
| CMake が `vector_add_main_host.cpp` を見つけられない | サンプルを変換していない。先に手順1を実行する。 |
| `metal` がない、または `xcrun --find metal` は成功するのに動かない | Xcode を導入し、`xcodebuild -downloadComponent MetalToolchain` を実行する。 |
| 実行時に `metallib` が見つからない | 参照先の `METALLIB_PATH` はビルド時に決まる。ディレクトリを移動したら再ビルドする。 |
| 起動しても何も起きない | `cudaGetLastError()` と stderr を確認する。ランタイムが原因を表示する。 |
| Metal コンパイラが引数への代入を拒否する | スカラー引数は読み取り専用である。ローカル変数にコピーして使う。 |
