#!/usr/bin/env bash
# 小さな .metallib を実際に作り、Metal compiler が使えることを確認する。
#
# 最近の Xcode は Metal Toolchain を別に配布しているため、`xcrun --find metal` が
# 成功しても、コンパイルは失敗することがある。
# Toolchain の導入はシステム全体を変更するので、自動で行うのは CI だけにする。
# それ以外の環境では、導入コマンドを表示して失敗で終了する。

set -euo pipefail

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

cat > "$work/probe.metal" <<'METAL'
#include <metal_stdlib>
using namespace metal;
kernel void probe(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = 1.0f;
}
METAL

build_probe() {
    xcrun -sdk macosx metal "-fmodules-cache-path=$work/cache" \
        -c "$work/probe.metal" -o "$work/probe.air" &&
        xcrun -sdk macosx metallib "$work/probe.air" -o "$work/probe.metallib" &&
        [ -s "$work/probe.metallib" ]
}

if build_probe; then
    echo "Metal compiler: OK"
    exit
fi

if [ "${CI:-}" != "true" ]; then
    echo "ERROR: metal / metallib cannot build a shader. Install Xcode, then run:" >&2
    echo "  xcodebuild -downloadComponent MetalToolchain" >&2
    exit 1
fi

echo "Metal compiler is not usable yet. Downloading the Metal Toolchain."
xcodebuild -downloadComponent MetalToolchain

if ! build_probe; then
    echo "ERROR: metal / metallib still cannot build a shader." >&2
    exit 1
fi
echo "Metal compiler: OK after installing the Metal Toolchain"
