# Case study: building cuda2metal with three separated AI seats

[English](#english) | [日本語](#日本語)

## English

This page summarizes how cuda2metal was developed and what went wrong along the way. It describes one small project. It is not a general claim about AI-assisted development.

### Setup

The project was developed in [tri-agent-workspace](https://github.com/masa-ctrl/tri-agent-workspace), a workspace template that splits the work into three seats, each with its own rules:

| Seat | Agent | Responsibility |
|---|---|---|
| Tech Lead | Antigravity | Scope, design approval, final decisions |
| Implementer | Claude Code | Code that satisfies the approved design and tests |
| QA / Spec Controller | Codex | Failure Matrix and tests written before implementation, independent review |

A human project manager set the goals and approved each phase. The rule templates and skills for each seat are published in [tri-agent-workspace](https://github.com/masa-ctrl/tri-agent-workspace).

### Phases 1 to 4: a working prototype

- **Phase 1**: run a plain Metal kernel through metal-cpp.
- **Phase 2**: implement `cudaMalloc`, `cudaMemcpy` and `cudaFree` on shared Metal buffers.
- **Phase 3**: a Python transpiler, based on regular expressions, from one CUDA kernel to MSL.
- **Phase 4**: the end-to-end path. `<<<grid, block>>>` is replaced by generated C++ glue, built with CMake and run on the GPU.

At the end of Phase 4 every test passed, and the summaries written at the time said the process had prevented silent failures. Phase 5 showed that this was not true.

### What the passing tests missed

Most tests were derived from one standard example, `vectorAdd(const float* A, const float* B, float* C, int numElements)`: pointers first, one `int` scalar last, non-negative values. All three seats reasoned from the same example. When inputs outside that pattern were tried on purpose, four defects appeared. Each one produced wrong results without an error:

1. **Argument order.** The MSL kernel numbered `[[buffer(N)]]` slots in declaration order, but the runtime bound the pointers to the first slots and the scalar to its declared position. With any other order, arguments went to the wrong slots, and a pointer and the scalar could share a slot.
2. **`float` truncation.** Scalars were rewritten as `(uint)name` inside the kernel, so a `float` scalar was silently truncated to an integer.
3. **Signed to unsigned.** The same rewrite turned negative `int` values into large unsigned numbers. An existing test asserted the rewritten output, so the defect was recorded as the expected behavior.
4. **Silent launch failure.** When `metalDispatch` failed, for example while creating the pipeline or the command buffer, it returned without reporting anything, and `cudaGetLastError()` still returned success.

Passing tests showed only that the cases someone thought of worked. They said nothing about the cases nobody tried.

### Phase 5: how the defects were fixed

Phase 5 was split into Phase 5-1 (argument order, signed integers, launch errors) and Phase 5-2 (several `int` and `float` scalars). Each part followed the same steps:

1. **Failure Matrix first.** Before any code changed, QA wrote a Failure Matrix: which inputs must pass, which must be rejected, and which stay known limitations. The Tech Lead approved it. The two matrices define 102 IDs: `FM-001` to `FM-065` in [phase5-1-failure-matrix.md](specifications/phase5-1-failure-matrix.md) and `FM-066` to `FM-102` in [phase5-2-failure-matrix.md](specifications/phase5-2-failure-matrix.md).
2. **Tests before code.** QA turned the IDs into tests. The tests for the defects failed on the old code. The Implementer changed the code until all tests passed, without editing the approved tests.
3. **Unseen review inputs.** After each implementation, an independent review used counterexamples that were not in the existing tests, such as unusual argument orders, negative strides, path tricks and reserved names. Every confirmed problem became a new matrix ID and a regression test. Both matrices went through versions v1.1 and v1.2 this way.

The fixes: arguments are described with explicit slots (`MetalArgDesc`) in any order, `int` keeps its sign, `float` values match bit for bit (including `-0.0f`), and launch failures are reported through `cudaGetLastError()`. When Phase 5-2 was completed, 2,803 Host tests, 19 CTest tests and 64 device tests passed on an Apple Silicon Mac, with no skips.

The final review still did not end in a clean pass. QA reported three problems with output paths ending in `/`, `/.` or `/..`. The Tech Lead accepted them as a known limitation. The [README](../README.md#known-limitations) describes the limitation.

### Lessons

- One shared example creates one shared blind spot. Separate seats help only if they test different inputs.
- Agree on what must be rejected before implementation starts, and write it down where tests can refer to it.
- A test that asserts generated code can lock in a defect. Check results on real values as well.
- Every failure path needs a test that proves the error is reported.
- Passing tests are evidence for the cases tried, not proof that no defects remain.

---

## 日本語

このページは、cuda2metal の開発の進め方と、その途中で起きた問題をまとめたものである。1つの小さなプロジェクトの記録であり、AI を使った開発一般について主張するものではない。

### 体制

開発には、作業を3つの席に分け、席ごとに規約を定めるワークスペースのテンプレート [tri-agent-workspace](https://github.com/masa-ctrl/tri-agent-workspace) を使った。

| 席 | エージェント | 責務 |
|---|---|---|
| Tech Lead | Antigravity | 範囲の決定、設計の承認、最終判断 |
| Implementer | Claude Code | 承認済みの設計とテストを満たすコードの作成 |
| QA / Spec Controller | Codex | 実装前の Failure Matrix とテストの作成、独立レビュー |

目標の設定と各フェーズの承認は、人間のプロジェクトマネージャーが行った。各席の規約テンプレートとスキルは [tri-agent-workspace](https://github.com/masa-ctrl/tri-agent-workspace) で公開している。

### Phase 1〜4: 動く試作品

- **Phase 1**: metal-cpp を使って、Metal のカーネルをそのまま動かす。
- **Phase 2**: `cudaMalloc`、`cudaMemcpy`、`cudaFree` を、共有の Metal バッファで実装する。
- **Phase 3**: 正規表現を使い、CUDA のカーネル1つを MSL に変換する Python 製トランスパイラ。
- **Phase 4**: 一連の流れの完成。`<<<grid, block>>>` を生成した C++ のグルーコードに置き換え、CMake でビルドして GPU で実行する。

Phase 4 の終了時にはすべてのテストが通っており、当時の総括には、この進め方で無言の失敗を防げたと書かれていた。Phase 5 で、それが誤りだと分かった。

### テストが見逃していたもの

テストの多くは、1つの標準例 `vectorAdd(const float* A, const float* B, float* C, int numElements)` から作られていた。ポインタが先、`int` のスカラーが最後に1つ、値は負でない。3つの席とも、この同じ例を前提に考えていた。この形から外れる入力を意図的に試したところ、4つの欠陥が見つかった。どれも、エラーを出さずに誤った結果を返すものだった。

1. **引数の順序。** MSL のカーネルは `[[buffer(N)]]` を宣言順に番号付けしていたが、ランタイムはポインタを先頭の番号に、スカラーを宣言上の位置の番号に割り当てていた。標準と異なる順序では引数が誤った番号に渡り、ポインタとスカラーが同じ番号を取り合うこともあった。
2. **`float` の切り捨て。** カーネル内のスカラーを `(uint)name` に書き換えていたため、`float` のスカラーが黙って整数に切り捨てられた。
3. **符号付きから符号なしへの変換。** 同じ書き換えにより、負の `int` が大きな符号なしの値になった。既存のテストが書き換え後の出力を検査していたため、この欠陥は期待どおりの動作として記録されていた。
4. **起動失敗の無視。** パイプラインやコマンドバッファの作成などで `metalDispatch` が失敗しても、何も報告せずに戻り、`cudaGetLastError()` は成功を返していた。

テストが通ることが示していたのは、誰かが思いついたケースが動くことだけだった。誰も試さなかったケースについては、何も示していなかった。

### Phase 5: 欠陥の修正方法

Phase 5 は、Phase 5-1（引数の順序、符号付き整数、起動エラー）と Phase 5-2（複数の `int` と `float` のスカラー）に分けた。どちらも同じ手順で進めた。

1. **Failure Matrix を先に作る。** コードを変える前に、通す入力、拒否する入力、既知の制限として残す入力を、QA が Failure Matrix にまとめ、Tech Lead が承認した。2つの Matrix で 102 件の ID を定めている。[phase5-1-failure-matrix.md](specifications/phase5-1-failure-matrix.md) の `FM-001`〜`FM-065` と、[phase5-2-failure-matrix.md](specifications/phase5-2-failure-matrix.md) の `FM-066`〜`FM-102` である。
2. **コードより先にテストを書く。** QA が各 ID をテストにした。欠陥に対応するテストは、旧コードでは失敗した。Implementer は、承認済みのテストを変えずに、すべてが通るまでコードを修正した。
3. **既存のテストにない入力でレビューする。** 実装のたびに、独立レビューで既存のテストに含まれない反例を試した。珍しい引数の順序、負の stride、パスの細工、予約名などである。確認された問題は、すべて新しい Matrix の ID と回帰テストにした。2つの Matrix は、こうして v1.1 と v1.2 に改訂された。

修正の内容は次のとおりである。引数は明示的な番号（`MetalArgDesc`）で任意の順序に記述する。`int` は符号を保つ。`float` は `-0.0f` を含めてビット単位で一致する。起動の失敗は `cudaGetLastError()` で報告する。Phase 5-2 の完了時には、Apple Silicon の Mac で Host 2,803件、CTest 19件、実機 64件がすべて通り、SKIP は0件だった。

最終レビューも、無条件の合格ではなかった。末尾が `/`、`/.`、`/..` の出力パスについて、QA が3件の問題を報告した。Tech Lead はこれを既知の制限として受け入れた。制限の内容は [README](../README.md#既知の制限) に記載している。

### 教訓

- 共有した1つの例は、共有した1つの死角を生む。席を分けても、試す入力が異なっていなければ効果は薄い。
- 何を拒否するかを実装前に合意し、テストから参照できる場所に書いておく。
- 生成コードの文字列を検査するテストは、欠陥を固定してしまうことがある。実際の値での結果も確かめる。
- 失敗する経路には、エラーが報告されることを確かめるテストが必要である。
- テストが通ることは試したケースの証拠であり、欠陥がないことの証明ではない。
