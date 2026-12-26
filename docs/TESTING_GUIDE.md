# Testing Guide

[English](#english) | [日本語](#日本語)

## English

In this project a test is part of the specification, not a check added afterwards. The order of authority is: approved requirements, Failure Matrix, tests, implementation.

### Layers

| Layer | Question | Where | GPU |
|---|---|---|---|
| Extract | Are the right files produced from the `.cu` input? | `tests/test_e2e.py`, `tests/test_transpiler.py` | No |
| Transform | Are arguments, slots and launches converted correctly, and is bad input rejected? | same files | No |
| Runtime | Do the host API and `metalDispatch()` behave as specified? | `tests/test_cuda_runtime.cpp`, `tests/test_metal_dispatch_device.cpp` | Partly |
| Device smoke | Does the whole pipeline give the right numbers on a real GPU? | `tests/test_e2e_device.py` | Yes |

Host and device tests stay in separate files, so a missing GPU never hides a conversion error.

### Commands

```bash
# Host tests, as CI runs them
python3 -B .github/scripts/run_host_tests.py

# Run the 2,803 Host tests directly with unittest
python3 -B -m unittest tests.test_transpiler tests.test_e2e

# Runtime and device tests. Transpile first: CMake needs the generated files.
python3 -B scripts/transpile.py examples/cuda/vector_add_main.cu
cmake -S . -B .local/build
cmake --build .local/build
CUDA2METAL_RUN_DEVICE_TESTS=1 ctest --test-dir .local/build --output-on-failure

# End-to-end on a real device
CUDA2METAL_RUN_DEVICE_TESTS=1 python3 -B -m unittest -v tests.test_e2e_device
```

### Reading the results

| Suite | Tests | Without the environment variable or a device |
|---|---:|---|
| Python Host | 2,803 | Not affected |
| CTest | 19 | `cuda_runtime_tests` always runs, but skips 4 of its 23 internal cases without a device. The 17 dispatch tests need the variable and a device. `vector_add_e2e_test` needs a device. |
| Python Device | 64 | All skipped |

- **SKIP is not PASS.** Report skipped and unexecuted tests separately.
- The 23 internal cases count as one CTest test. Use `ctest -V` to see them.
- On Windows, `run_host_tests.py` leaves out two FIFO tests because the system has no `mkfifo`. If symbolic links cannot be created, it leaves out those tests too. It prints both numbers. Any other skip is a failure.
- Conversion errors such as `int` and `float` being swapped cannot be found by size, since both are four bytes. That is why Host tests compare types and device tests compare bits.

### Adding or changing a test

1. Write the boundary first: what passes, what is rejected, what is a known limitation. Give each case an `FM-xxx` ID.
2. Agree on it before writing code.
3. Prefer Host tests. Add a device test only when the GPU matters.
4. Check the error message, not just that something failed.
5. For a defect, confirm that the new test fails without the fix.

The number of Host tests is checked in `run_host_tests.py`; update it together when adding tests.

---

## 日本語

このプロジェクトのテストは、後から加える確認ではなく、仕様の一部である。優先順位は、承認済みの要件、Failure Matrix、テスト、実装の順とする。

### 層の分け方

| 層 | 確かめること | 場所 | GPU |
|---|---|---|---|
| Extract | `.cu` から正しいファイルが生成されるか | `tests/test_e2e.py`、`tests/test_transpiler.py` | 不要 |
| Transform | 引数、スロット、起動が正しく変換され、不正な入力が拒否されるか | 同上 | 不要 |
| Runtime | ホスト API と `metalDispatch()` が仕様どおりに動くか | `tests/test_cuda_runtime.cpp`、`tests/test_metal_dispatch_device.cpp` | 一部で必要 |
| Device smoke | 変換から実行まで通したとき、実機の GPU で正しい数値になるか | `tests/test_e2e_device.py` | 必要 |

Host テストと実機テストはファイルを分ける。GPU がない環境でも、変換の誤りを見逃さないためである。

### コマンド

```bash
# CI と同じ内容（Host テスト）
python3 -B .github/scripts/run_host_tests.py

# unittest で Host テスト 2,803件を直接実行
python3 -B -m unittest tests.test_transpiler tests.test_e2e

# ランタイムと実機。CMake が生成物を使うため、先に変換する
python3 -B scripts/transpile.py examples/cuda/vector_add_main.cu
cmake -S . -B .local/build
cmake --build .local/build
CUDA2METAL_RUN_DEVICE_TESTS=1 ctest --test-dir .local/build --output-on-failure

# 実機での一連の実行
CUDA2METAL_RUN_DEVICE_TESTS=1 python3 -B -m unittest -v tests.test_e2e_device
```

### 結果の読み方

| 対象 | 件数 | 環境変数やデバイスがない場合 |
|---|---:|---|
| Python Host | 2,803 | 影響なし |
| CTest | 19 | `cuda_runtime_tests` は常に動くが、デバイスがなければ内部の23ケースのうち4件を SKIP する。dispatch の17件には環境変数とデバイスの両方が、`vector_add_e2e_test` にはデバイスが必要 |
| Python Device | 64 | すべて SKIP |

- **SKIP は PASS ではない。** スキップと未実行は、合格と分けて報告する。
- 内部の23ケースは、CTest では1件と数える。内訳は `ctest -V` で確認できる。
- Windows には `mkfifo` がないため、`run_host_tests.py` は FIFO のテスト2件を除外する。シンボリックリンクを作れない場合は、そのテストも除外する。どちらも件数を表示する。それ以外の SKIP は失敗として扱う。
- `int` と `float` はどちらも4バイトなので、サイズの検査では取り違えを見つけられない。そのため、Host テストで型を、実機テストでビット列を照合している。

### テストを追加・変更するとき

1. 先に境界を決める。通すもの、拒否するもの、既知の制限を分け、それぞれに `FM-xxx` の ID を付ける。
2. コードを書く前に合意する。
3. できるだけ Host テストで検証する。実機テストは、GPU が必要な場合だけ追加する。
4. 失敗したことだけでなく、エラーメッセージも照合する。
5. 欠陥を修正するときは、修正前の実装で新しいテストが失敗することを確かめる。

Host テストの件数は `run_host_tests.py` で検査しているため、テストを追加するときはあわせて更新する。
