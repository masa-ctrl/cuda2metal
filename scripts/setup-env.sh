#!/usr/bin/env bash
# =============================================================================
# cuda2metal environment check / 開発環境の診断
#
# 使い方: bash scripts/setup-env.sh
#
# 必要なツールの有無を表示するだけで、ファイルの作成、ツールの導入、設定の変更は
# 一切行わない。不足があっても終了コードは 0 で、結果は [NG] の行で確認する。
# =============================================================================

set -u

missing=0

ok() { printf '[OK] %s\n' "$1"; }
ng() { printf '[NG] %s\n' "$1"; missing=$((missing + 1)); }

echo "cuda2metal environment check (read-only)"

echo "-- Host tests / Host テスト --"
if command -v python3 >/dev/null 2>&1; then
    ok "Python (3.9+ required): $(python3 --version 2>&1)"
else
    ng "python3 not found (3.9+ required)"
fi
if command -v git >/dev/null 2>&1; then
    ok "Git: $(git --version 2>&1)"
else
    ng "git not found"
fi

echo "-- Build and device tests / ビルドと実機テスト --"
system="$(uname -s 2>/dev/null)"
machine="$(uname -m 2>/dev/null)"
if [ "$system" = "Darwin" ] && [ "$machine" = "arm64" ]; then
    ok "Apple Silicon macOS"
else
    ng "Apple Silicon macOS required (this host: $system $machine)"
fi
if command -v cmake >/dev/null 2>&1; then
    ok "CMake (3.24+ required): $(cmake --version 2>/dev/null | head -n 1)"
else
    ng "cmake not found (3.24+ required)"
fi
if command -v xcrun >/dev/null 2>&1; then
    for tool in clang++ metal metallib; do
        if xcrun -sdk macosx --find "$tool" >/dev/null 2>&1; then
            ok "$tool found"
        else
            ng "$tool not found (install Xcode)"
        fi
    done
    echo "     metal が見つかってもコンパイルに失敗する場合は、Metal Toolchain が別途必要です:"
    echo "     xcodebuild -downloadComponent MetalToolchain"
else
    ng "xcrun not found (install Xcode)"
fi

echo "Missing items / 不足: $missing"
exit 0
