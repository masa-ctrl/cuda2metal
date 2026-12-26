# =============================================================================
# tests/CMakeLists.txt
# CUDA ランタイム互換レイヤーの検証テスト
# =============================================================================

add_executable(cuda_runtime_tests
    test_cuda_runtime.cpp
)

target_link_libraries(cuda_runtime_tests PRIVATE
    cuda2metal_runtime
)

add_test(NAME cuda_runtime_tests COMMAND cuda_runtime_tests)

# 実機テストを通常の Runtime テストと分離する。Metal ツールがない場合も
# C++ 契約のコンパイルは行い、実行時に理由を付けて SKIP する。
add_executable(metal_dispatch_device_tests test_metal_dispatch_device.cpp)
target_include_directories(metal_dispatch_device_tests PRIVATE ${METAL_CPP_DIR})
target_link_libraries(metal_dispatch_device_tests PRIVATE cuda2metal_runtime)

set(fixture "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/phase5_1/dispatch.metal")
set(air "${CMAKE_CURRENT_BINARY_DIR}/dispatch.air")
set(mixed_fixture "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/phase5_2/dispatch.metal")
set(mixed_air "${CMAKE_CURRENT_BINARY_DIR}/mixed.air")
set(library "${CMAKE_CURRENT_BINARY_DIR}/dispatch.metallib")
foreach(tool metal metallib)
    execute_process(COMMAND xcrun -sdk macosx --find ${tool}
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
        RESULT_VARIABLE found_${tool} OUTPUT_QUIET ERROR_QUIET)
endforeach()
if(found_metal STREQUAL "0" AND found_metallib STREQUAL "0")
    add_custom_command(OUTPUT "${library}"
        COMMAND xcrun -sdk macosx metal "-fmodules-cache-path=${CMAKE_SOURCE_DIR}/.local/cache/phase5_1/metal"
                -c "${fixture}" -o "${air}"
        COMMAND xcrun -sdk macosx metal "-fmodules-cache-path=${CMAKE_SOURCE_DIR}/.local/cache/phase5_2/metal"
                -c "${mixed_fixture}" -o "${mixed_air}"
        COMMAND xcrun -sdk macosx metallib "${air}" "${mixed_air}" -o "${library}"
        BYPRODUCTS "${air}" "${mixed_air}" DEPENDS "${fixture}" "${mixed_fixture}" VERBATIM)
    add_custom_target(dispatch_fixture DEPENDS "${library}")
    add_dependencies(metal_dispatch_device_tests dispatch_fixture)
else()
    set(library "")
endif()

foreach(case IN ITEMS FM-036 FM-040 FM-041 FM-042-vertex FM-042-device FM-042-pso
                      FM-042-command FM-042-encoder FM-042-execution FM-043 FM-044 FM-050 FM-052
                      FM-086 FM-087 FM-088 FM-089)
    add_test(NAME dispatch_${case} COMMAND metal_dispatch_device_tests "${case}" "${library}")
    set_tests_properties(dispatch_${case} PROPERTIES SKIP_RETURN_CODE 77 LABELS "device")
endforeach()
