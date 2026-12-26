# =============================================================================
# examples/cuda/CMakeLists.txt
# CUDA ランタイム互換レイヤーの動作確認サンプルのビルド設定
# =============================================================================

# --- Phase 2: CUDA ランタイム API 動作確認 ---
add_executable(memory_test memory_test.cpp)

# cuda2metal_runtime をリンクする
# PUBLIC インクルードパスの伝播により、
# #include <cuda2metal/cuda_runtime.h> が自動的に解決される
target_link_libraries(memory_test PRIVATE
    cuda2metal_runtime
)

# =============================================================================
# Phase 4: E2E ベクトル加算テスト
#
# ビルドの前提:
#   python3 scripts/transpile.py examples/cuda/vector_add_main.cu
#   を事前に実行して .local/transpiled/ 配下に4ファイルを生成しておく必要がある。
# =============================================================================

set(TRANSPILED_DIR "${CMAKE_SOURCE_DIR}/.local/transpiled")

# .metal → .air のコンパイル
set(E2E_METAL_SRC "${TRANSPILED_DIR}/vector_add_main.metal")
set(E2E_METAL_AIR "${CMAKE_BINARY_DIR}/vector_add_main.air")
set(E2E_METALLIB  "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/vector_add_main.metallib")

add_custom_command(
    OUTPUT  "${E2E_METAL_AIR}"
    COMMAND xcrun -sdk macosx metal -c "${E2E_METAL_SRC}" -o "${E2E_METAL_AIR}"
    DEPENDS "${E2E_METAL_SRC}"
    COMMENT "Compiling Metal shader: vector_add_main.metal → vector_add_main.air"
)

# .air → .metallib のリンク
add_custom_command(
    OUTPUT  "${E2E_METALLIB}"
    COMMAND xcrun -sdk macosx metallib "${E2E_METAL_AIR}" -o "${E2E_METALLIB}"
    DEPENDS "${E2E_METAL_AIR}"
    COMMENT "Linking Metal library: vector_add_main.metallib"
)

# metallib ビルドを ALL ターゲットに組み込む
add_custom_target(vector_add_main_metallib ALL
    DEPENDS "${E2E_METALLIB}"
)

# E2E 実行ファイル（トランスパイラが生成した2ファイルをコンパイル）
add_executable(vector_add_e2e
    "${TRANSPILED_DIR}/vector_add_main_host.cpp"
    "${TRANSPILED_DIR}/metal_launchers.cpp"
)

# metallib の生成を vector_add_e2e のビルドより前に完了させる
add_dependencies(vector_add_e2e vector_add_main_metallib)

# metal_launchers.h のインクルードパスを解決する
# （vector_add_main_host.cpp と metal_launchers.cpp が `#include "metal_launchers.h"` を使う）
target_include_directories(vector_add_e2e PRIVATE
    "${TRANSPILED_DIR}"
)

# METALLIB_PATH をビルド時に定義する
# ${E2E_METALLIB} のフルパスを C 文字列リテラルとして埋め込む
# 実行時のカレントディレクトリに依存せずに .metallib を見つけられるようにする
target_compile_definitions(vector_add_e2e PRIVATE
    "METALLIB_PATH=\"${E2E_METALLIB}\""
)

# cuda2metal_runtime をリンク
# （PUBLIC インクルードにより <cuda2metal/cuda_runtime.h> と <cuda2metal/metal_bridge.h> が解決される）
target_link_libraries(vector_add_e2e PRIVATE
    cuda2metal_runtime
)

# ctest 用テスト登録
# E2E バイナリは metallib と同じ bin/ ディレクトリから実行する
add_test(
    NAME    vector_add_e2e_test
    COMMAND vector_add_e2e
    WORKING_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
)
# Metal デバイスを利用できない環境では終了コード 77 を返す。
# CTest はこれを FAIL ではなく SKIP として集計する。
set_tests_properties(vector_add_e2e_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "device")
