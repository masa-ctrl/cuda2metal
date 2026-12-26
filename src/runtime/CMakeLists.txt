# =============================================================================
# src/runtime/CMakeLists.txt
# CUDA ランタイム互換レイヤー（静的ライブラリ）のビルド設定
#
# このライブラリ（cuda2metal_runtime）を使うターゲットは
# target_link_libraries(your_target PRIVATE cuda2metal_runtime) するだけで
# CUDA 互換 API が使えるようになる。
# インクルードパスの伝播（PUBLIC）により、ヘッダーの場所指定も不要。
# =============================================================================

# 静的ライブラリとして定義する
# STATIC: コンパイル時にリンクされる（.a ファイル）
# 将来 SHARED（.dylib）に切り替える場合は STATIC → SHARED に変更し、
# シンボル公開属性（visibility）の設定を追加すること
add_library(cuda2metal_runtime STATIC
    cuda_runtime.cpp
)

# cuda_runtime.cpp は metal-cpp を使うため Objective-C++ としてコンパイルする
# LANGUAGE プロパティで .cpp 拡張子のままでも OBJCXX コンパイラを使わせる
set_source_files_properties(cuda_runtime.cpp PROPERTIES
    LANGUAGE OBJCXX
)

# インクルードパスの設定
# PUBLIC: このライブラリをリンクするターゲットにも自動的に伝播する
#   → memory_test などから #include <cuda2metal/cuda_runtime.h> でアクセスできる
target_include_directories(cuda2metal_runtime PUBLIC
    ${CMAKE_SOURCE_DIR}/include
)

# metal-cpp のインクルードパス
# PRIVATE: 実装ファイル（cuda_runtime.cpp）の内部でのみ使用
#   → 利用者（memory_test 等）は metal-cpp の存在を意識しなくてよい
target_include_directories(cuda2metal_runtime PRIVATE
    ${METAL_CPP_DIR}
)

# Metal / Foundation / QuartzCore フレームワークとリンク
# PRIVATE: ライブラリ内部の実装詳細なので、利用者には伝播しない
target_link_libraries(cuda2metal_runtime PRIVATE
    ${METAL_FRAMEWORK}
    ${FOUNDATION_FRAMEWORK}
    ${QUARTZCORE_FRAMEWORK}
)
