# Third-Party Notices

[English](#english) | [日本語](#日本語)

## English

cuda2metal itself is released under the [MIT License](LICENSE). That license does not cover the files under `third_party/`, which keep their own license.

### metal-cpp

| | |
|---|---|
| Location | `third_party/metal-cpp/` |
| Copyright | Apple Inc. |
| Version | 370.63.1, from `Metal/MTLVersion.hpp` |
| License | Apache License 2.0 |
| License text | [third_party/metal-cpp/LICENSE.txt](third_party/metal-cpp/LICENSE.txt) |

The runtime uses metal-cpp to call Metal from C++. The copyright and license notices in its files are kept as they are. If you redistribute cuda2metal, include that license text as well. A program you build with the runtime also contains code compiled from metal-cpp.

### Trademarks

CUDA and NVIDIA are trademarks of NVIDIA Corporation. Apple, Apple Silicon, macOS, Metal and Xcode are trademarks of Apple Inc. They are used here only to describe compatibility. This project is not affiliated with or endorsed by either company. It contains no NVIDIA source code or libraries.

---

## 日本語

cuda2metal 本体は [MIT License](LICENSE) で公開している。このライセンスは `third_party/` のファイルには適用されず、それぞれのライセンスに従う。

### metal-cpp（Apple）

| | |
|---|---|
| 場所 | `third_party/metal-cpp/` |
| 著作権者 | Apple Inc. |
| 版 | 370.63.1（`Metal/MTLVersion.hpp` の記載） |
| ライセンス | Apache License 2.0 |
| ライセンス本文 | [third_party/metal-cpp/LICENSE.txt](third_party/metal-cpp/LICENSE.txt) |

ランタイムが C++ から Metal を呼び出すために使用している。各ファイルの著作権表示とライセンス表示は、そのまま残している。cuda2metal を再配布する場合は、このライセンス本文も含めること。ランタイムを使ってビルドしたプログラムにも、metal-cpp をコンパイルしたコードが含まれる。

### 商標

CUDA と NVIDIA は NVIDIA Corporation の商標である。Apple、Apple Silicon、macOS、Metal、Xcode は Apple Inc. の商標である。いずれも互換性を説明する目的だけに使用している。本プロジェクトは両社とは無関係であり、承認や支援を受けたものではない。NVIDIA のソースコードやライブラリは含まない。
