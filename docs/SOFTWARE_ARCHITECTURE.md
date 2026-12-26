# cuda2metal ソフトウェア設計書 (Software Architecture)

## 1. 概要 (Overview)
本プロジェクト `cuda2metal` は、NVIDIA の CUDA エコシステム向けに書かれたソースコード群を、Apple Silicon 上のネイティブグラフィックス API である Metal で実行可能にするための変換レイヤーです。

大きく分けて、以下の2つの独立したコンポーネントが協調して動作するアーキテクチャを持っています。
1. **コンパイラ・フロントエンド（トランスパイラ）**: Python ベース
2. **ホスト・ランタイム（Metal 互換層）**: C++ (`metal-cpp`) ベース

---

## 2. トランスパイラ層 (scripts/transpile.py)
トランスパイラは、CUDA C++ (`.cu`) を解析し、デバイスコード (MSL) とホストコード (C++) に分割・再構築する役割を担います。

### 処理フロー
1. **パースと抽出**: 入力ソースコードから `__global__ void` 修飾子を持つ関数（CUDA カーネル）を正規表現で抽出します。
2. **MSL の生成**: 抽出したカーネルの全引数に、宣言順で `[[buffer(n)]]` を付与します。ポインタは `device float*` / `device const float*`、値渡しの `int` / `float` は `constant int&` / `constant float&` に変換します。また、`threadIdx.x` などの CUDA 固有変数を MSL の組み込み値 `[[thread_position_in_grid]]` に置換して `<stem>.metal` ファイルを生成します。
3. **C++ グルーコードの生成**: ホストコード内に存在する CUDA 特有のカーネルディスパッチ構文 `KernelName<<<grid, block>>>(args...)` を探索し、自動生成した C++ 関数 `metal_launch_KernelName(grid, block, args...)` への呼び出しに置換します。
4. **ホスト・ソースの出力**: 置換後のホスト側のソースコードを `<stem>_host.cpp` として保存します。同時に、`metal_launch_*()` 関数の実体を持つ `metal_launchers.h/cpp` を生成します。

### 引数の型とスロットの一致
CUDA の値引数は起動時に各スレッドへコピーされますが、Metal では `setBytes` で値を1回渡し、全スレッドが `constant T&` として読みます。このとき Host 側と MSL 側で `T` が食い違っても、`int` と `float` はどちらも 4 バイトなのでサイズ検査では見つからず、ビット列が別の値として読まれてしまいます。

これを防ぐため、トランスパイラは解析した引数リスト（`_Arg` の並び）だけを情報源として、次の3つを生成します。

- MSL の引数宣言（`constant float& alpha [[buffer(1)]]`）
- launcher の仮引数（`float alpha`）
- `MetalArgDesc`（`{MetalArgKind::Scalar, 1, &alpha, sizeof(float)}`）

型名は `_Arg` の1つのフィールドから、スロット番号はリスト内の位置から決まるため、引数の個数や順序によらず 1対1 で対応します。

---

## 3. ランタイム層 (src/runtime/)
実際のアプリケーション実行時に、CUDA API をフックして Metal バックエンドで処理を代行する C++ ユーティリティ群です。

### Apple UMA (Unified Memory Architecture) の恩恵
従来のディスクリート GPU (PCIe 接続) では、CPU メモリと GPU メモリが物理的に分断されているため、明示的なバス転送が必要でした。
しかし、Apple Silicon では CPU と GPU が同じ物理メモリを共有しています。そのため、当ランタイムの `cudaMalloc` は内部で `MTL::ResourceStorageModeShared` な Metal バッファを生成します。
このアーキテクチャにより、`cudaMemcpy` (HostToDevice / DeviceToHost 処理) は PCIe のバス転送を伴わず、C++ 標準の `std::memcpy` だけで実装できます。性能の測定は行っていません。

### ポインタの抽象化 (The Buffer Map)
CUDA アプリケーションは、`cudaMalloc(&d_ptr, size)` が返却する「生のアドレス (void*)」をやり取りします。しかし Metal でバッファをバウインドするには `MTL::Buffer` オブジェクトの参照が必要です。
これを透過的に繋ぐため、ランタイム内部には `std::unordered_map<void*, MTL::Buffer*>` というルックアップテーブル (`bufferMap`) が存在しています。ユーザーから「生のアドレス」が渡されるたびに、このマップを逆引きして対象の Metal バッファを特定し、コマンドエンコーダに転送処理を行います。

---

## 4. アーキテクチャ上の最大の障壁とその解決策
### C++ リンク隔離アーキテクチャ (metal_bridge.h)

**問題点**: 
Apple 公式の `metal-cpp` には、「`NS_PRIVATE_IMPLEMENTATION`, `MTL_PRIVATE_IMPLEMENTATION` などの名前空間マクロは、バイナリ全体でただ 1 つのコンパイルユニット（.cpp）にのみ展開しなければならない」という強烈な制約があります。
トランスパイラがビルド時に自動生成する実行用コード (`metal_launchers.cpp`) と、元から存在するランタイム側 (`cuda_runtime.cpp`) の両方で `<Metal/Metal.hpp>` を include すると、リンク時に多重定義（Multiple Definition）エラーが発生してコンパイルが破綻します。

**解決策**:
この問題を回避するため、純粋な `void*` や `unsigned int` といった「標準 C++ 型」のみで引数が構成された `metal_bridge.h`（橋渡しヘッダー）を用意しました。
自動生成されるグルーコード (`metal_launchers.cpp`) は、一切 Metal API のヘッダーを読み込まず、この `metalDispatch()` 関数を通して、カーネル引数を `MetalArgDesc` 配列（種別・`[[buffer(N)]]` のスロット番号・データへのポインタ・サイズ）としてランタイム側に渡します。ランタイムは GPU を起動する前にこの配列を検証し、結果を `cudaError_t` で返します。
Metal オブジェクトへの依存を `cuda_runtime.cpp` に閉じ込めることで、生成コードをリンクしてもこの多重定義エラーが起きないようにしています。
