# cuda2metal ディレクトリ構造 / Directory structure

```text
cuda2metal/
├── scripts/
│   ├── transpile.py             # Transpiler: .cu → MSL + C++ / トランスパイラ本体
│   └── setup-env.sh             # Read-only environment check / 環境の診断（何も作成しない）
├── include/cuda2metal/
│   ├── cuda_runtime.h           # CUDA-compatible host API / CUDA 互換のホスト API
│   └── metal_bridge.h           # Metal-free bridge for generated code / 生成コード用の橋渡し
├── src/
│   ├── runtime/cuda_runtime.cpp # Runtime on metal-cpp / ランタイムの実装
│   ├── common/                  # Reserved, empty / 予約（空）
│   └── transpiler/              # Reserved, empty / 予約（空）
├── examples/
│   ├── cuda/                    # .cu samples and a runtime sample / CUDA のサンプル
│   └── metal/                   # Plain metal-cpp sample / Metal を直接使うサンプル
├── tests/
│   ├── test_transpiler.py       # Host: single-kernel mode and CLI / 単体変換と CLI
│   ├── test_e2e.py              # Host: four-file output / 4ファイル出力の変換
│   ├── test_e2e_device.py       # Device: build and run on the GPU / 実機での実行
│   ├── test_cuda_runtime.cpp    # CTest: runtime API / ランタイム API
│   ├── test_metal_dispatch_device.cpp  # CTest: metalDispatch() on the GPU / 実機の起動
│   └── fixtures/                # Inputs and expected values / 入力と期待値
├── docs/                        # See docs/README.md / 案内は docs/README.md
│   ├── CASE_STUDY.md            # Development case study / 開発のケーススタディ
│   └── specifications/          # Approved Failure Matrices / 承認済みの Failure Matrix
├── third_party/metal-cpp/       # Apple Inc., Apache License 2.0
├── .github/                     # CI, issue and pull request templates
└── CMakeLists.txt               # Build root / ビルド定義
```

次のものは Git で追跡しない。 / Not tracked by Git:

- `.local/transpiled/`: 変換で生成した4ファイル / generated sources
- `.local/build/`: CMake の出力。実行ファイルは `.local/build/bin/` / build output

構成の考え方は [SOFTWARE_ARCHITECTURE.md](docs/SOFTWARE_ARCHITECTURE.md)、文書の一覧は [docs/README.md](docs/README.md) を参照。
