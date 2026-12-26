# Changelog

[English](#english) | [日本語](#日本語)

## English

### 0.0.1: initial public release

The first public version, containing the experimental MVP as of Phase 5-2. Earlier work was private.

- Python transpiler for a single CUDA kernel and launch, using only the standard library
- Pointer arguments (`float*`, `const float*`) and any mix of `int` and `float` scalars, up to 31 arguments in any order
- Explicit rejection of listed unsupported syntax, without touching existing output
- C++17 runtime on metal-cpp with five CUDA host functions and checked, synchronous launches
- Host, runtime and device tests, with the approved Failure Matrices
- CI definitions for Ubuntu, macOS and Windows
- English and Japanese guides, and a [case study](docs/CASE_STUDY.md) of the development process

Known limitation: in kernel-only mode, an output path ending in `/` or `/.` can overwrite an existing file. See the [README](README.md#known-limitations).

---

## 日本語

### 0.0.1: 最初の公開版

最初の公開版である。Phase 5-2 時点の実験的 MVP を収録している。これより前の開発は非公開だった。

- CUDA のカーネルと起動を1つずつ変換する、標準ライブラリだけで動く Python 製トランスパイラ
- ポインタ引数（`float*`、`const float*`）と、`int`、`float` のスカラーの混在。順序は自由で、最大31個
- 一覧にある未対応構文の明示的な拒否。既存の生成物は変更しない
- CUDA のホスト関数5つと、検査付きの同期起動を備えた、metal-cpp ベースの C++17 ランタイム
- Host、ランタイム、実機のテストと、承認済みの Failure Matrix
- Ubuntu、macOS、Windows の CI 定義
- 英語と日本語のガイドと、開発の進め方の[ケーススタディ](docs/CASE_STUDY.md)

既知の制限: カーネルだけのファイルを変換するとき、末尾が `/` や `/.` の出力パスを指定すると、既存のファイルを上書きすることがある。[README](README.md#既知の制限) を参照。
