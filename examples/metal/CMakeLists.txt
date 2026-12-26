# =============================================================================
# examples/metal/CMakeLists.txt
#
# Metal ベクター加算サンプルのビルド設定。
#
# ビルドの流れ:
#   1. vector_add.metal → (xcrun metal)    → vector_add.air     (中間表現)
#   2. vector_add.air   → (xcrun metallib) → vector_add.metallib (GPU バイナリ)
#   3. vector_add.cpp   → (clang++ -x objective-c++) → 実行ファイル
#   4. 実行ファイルと .metallib を同じ bin/ ディレクトリに配置
# =============================================================================

# --- Metal シェーダーのコンパイル ---

set(METAL_SRC "${CMAKE_CURRENT_SOURCE_DIR}/vector_add.metal")
set(METAL_AIR "${CMAKE_CURRENT_BINARY_DIR}/vector_add.air")

# .metallib は実行ファイルと同じ bin/ に置く
# 実行時に getExecutableDir() で同一ディレクトリを探すため、場所を合わせる
set(METAL_LIB "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/vector_add.metallib")

# .metal → .air: Metal シェーダーのコンパイル（中間表現を生成）
# -c: コンパイルのみ（リンクしない）
# xcrun: Xcode に含まれる開発ツールを起動するコマンド
add_custom_command(
    OUTPUT  ${METAL_AIR}
    COMMAND xcrun -sdk macosx metal -c ${METAL_SRC} -o ${METAL_AIR}
    DEPENDS ${METAL_SRC}
    COMMENT "[Metal] コンパイル: vector_add.metal → vector_add.air"
)

# .air → .metallib: Metal ライブラリのリンク（実行時にロードされる GPU バイナリ）
add_custom_command(
    OUTPUT  ${METAL_LIB}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
    COMMAND xcrun -sdk macosx metallib ${METAL_AIR} -o ${METAL_LIB}
    DEPENDS ${METAL_AIR}
    COMMENT "[Metal] リンク: vector_add.air → vector_add.metallib"
)

# シェーダービルドターゲット
# ALL に含めることで cmake --build . 時に自動実行される
add_custom_target(vector_add_shader ALL
    DEPENDS ${METAL_LIB}
)

# --- C++ 実行ファイル ---

add_executable(vector_add vector_add.cpp)

# シェーダーが先にビルドされるよう依存関係を設定する
add_dependencies(vector_add vector_add_shader)

# metal-cpp のインクルードパス
# METAL_CPP_DIR はルート CMakeLists.txt の find で設定された変数
target_include_directories(vector_add PRIVATE
    ${METAL_CPP_DIR}
)

# vector_add.cpp を Objective-C++ としてコンパイルする
# metal-cpp は内部で Objective-C ランタイムを使うため必須。
# .cpp 拡張子のままでは C++ として扱われるので、LANGUAGE プロパティで上書きする。
set_source_files_properties(vector_add.cpp PROPERTIES
    LANGUAGE OBJCXX
)

# Metal / Foundation / QuartzCore フレームワークとリンクする
# これらの変数はルート CMakeLists.txt の find_library() で設定済み
target_link_libraries(vector_add PRIVATE
    ${METAL_FRAMEWORK}
    ${FOUNDATION_FRAMEWORK}
    ${QUARTZCORE_FRAMEWORK}
)
