# =============================================================================
# cuda2metal - トップレベル CMakeLists.txt
#
# CUDA→Metal 変換レイヤープロジェクト
# 現時点（フェーズ0）では Metal サンプルのビルドのみ対応
# =============================================================================

cmake_minimum_required(VERSION 3.24)

project(cuda2metal
    VERSION 0.0.1
    DESCRIPTION "CUDA to Metal transpiler and runtime compatibility layer"
    LANGUAGES CXX OBJCXX  # OBJCXX は Metal フレームワークのリンクに必要
)

enable_testing()

# --- C++ 標準設定 ---
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# --- macOS / Apple Silicon 固有設定 ---
if(APPLE)
    # Metal フレームワークを検索
    find_library(METAL_FRAMEWORK Metal REQUIRED)
    find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
    find_library(QUARTZCORE_FRAMEWORK QuartzCore REQUIRED)

    message(STATUS "Metal framework: ${METAL_FRAMEWORK}")
    message(STATUS "Foundation framework: ${FOUNDATION_FRAMEWORK}")

    # metal-cpp のインクルードパス（third_party にダウンロード後に有効化）
    if(EXISTS "${CMAKE_SOURCE_DIR}/third_party/metal-cpp")
        set(METAL_CPP_DIR "${CMAKE_SOURCE_DIR}/third_party/metal-cpp")
        message(STATUS "metal-cpp が見つかりました: ${METAL_CPP_DIR}")
    else()
        message(WARNING "metal-cpp が third_party/metal-cpp に見つかりません")
        message(WARNING "scripts/setup-env.sh を実行して依存関係をダウンロードしてください")
    endif()
else()
    message(FATAL_ERROR "cuda2metal は Apple Silicon搭載の macOS が必要です")
endif()

# --- ビルド出力先をプロジェクト内に閉じ込める ---
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# --- コンパイルオプション ---
add_compile_options(
    -Wall
    -Wextra
    -Wpedantic
    -Wno-unused-parameter  # 開発初期は未使用パラメータ警告を抑制
)

# --- サブディレクトリ ---

# Phase 1: Metal サンプル
if(EXISTS "${CMAKE_SOURCE_DIR}/examples/metal/CMakeLists.txt")
    add_subdirectory(examples/metal)
endif()

# Phase 2: CUDA ランタイム互換レイヤー
# src/runtime を先に追加することで cuda2metal_runtime ターゲットが定義され、
# examples/cuda がそれをリンクできるようになる（依存順序が重要）
if(EXISTS "${CMAKE_SOURCE_DIR}/src/runtime/CMakeLists.txt")
    add_subdirectory(src/runtime)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/examples/cuda/CMakeLists.txt")
    add_subdirectory(examples/cuda)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/tests/CMakeLists.txt")
    add_subdirectory(tests)
endif()

# フェーズ3以降で有効化:
# add_subdirectory(src/transpiler)
# add_subdirectory(benchmarks)
