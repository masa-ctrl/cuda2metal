# Phase 5-2 Failure Matrix — 複数の int / float スカラー

**P52-FM-v1.2**（Tech Lead 正式承認、2026-12-24）。再独立レビューの裁定を反映。
v1.1 では FM-091 に負の stride を追加し、FM-058・FM-084 を FM-100、FM-065・FM-084 を FM-101 で補強した。
v1.2 では FM-063・FM-085・FM-099 の出力保護を FM-102 で補強する。
[Phase 5-1](phase5-1-failure-matrix.md)（P51-FM-v1.2）を継承し、FM-066～FM-102 の37件を追加する。
新規 ACCEPTED は0件、未決事項は0件。承認はテストの合格を意味しない。

## 1. 検証方針と判断根拠

Phase 5-2 では、複数スカラーを受理できることに加え、**CUDA の各引数が、型・値・宣言位置を維持したまま GPU に到達すること**を合格条件とします。

特に次の5種類の Silent Corruption を重点的に検出します。

| リスク | 想定される誤実装 | 検出方法 |
|---|---|---|
| 型の取り違え | `float` を `int` として生成 | MSL・launcher・記述子の型照合と実機数値検査 |
| スロットの取り違え | スカラーを末尾に集約、同型引数を交換 | 全順列テストと非対称演算 |
| 参照元の取り違え | 全スカラーが先頭変数のアドレスを参照 | 記述子ごとの参照元照合と異なる値の実機検査 |
| 精度・符号の消失 | 小数切り捨て、負数の unsigned 化、負のゼロの消失 | binary32 ビット比較、符号付き境界値検査 |
| 無言の未実行 | dispatch 失敗や書き込み欠落を正常扱い | 起動直後のエラー、出力番兵、全要素検査 |

現行 Runtime は既に複数の `MetalArgDesc` を受け取り、各 slot に `setBuffer` または `setBytes` を適用する構造です。

一方で、`MetalArgDesc` 自体には `int` と `float` を区別する型情報がありません。両者のサイズが同じ環境では、バイト数の検査だけで型の誤りを検出できません。

このため、**Host-only の生成物検査、Runtime の直接検査、Device-backed の値検査をすべて必須**とします。

---

## 2. 適用範囲

### 2.1 今フェーズで成功させるべき範囲

- 単一の `__global__ void` カーネル。
- `float*` / `const float*` が合計1個以上。
- 無修飾の `int` / `float` スカラーが合計0個以上。
- ポインタ・スカラーを合わせた総引数数が1～31個。
- ポインタと各スカラー型の任意順序での混在。
- Phase 5-1 の符号付きインデックス意味論、1次元 launch、同期 dispatch。
- 単体変換、E2E 変換、CLI の既存出力契約。

ポインタ必須を継承するため、スカラーの最大個数は30個となります。

### 2.2 変換契約

`N` は CUDA カーネル宣言での0始まりの引数位置とします。

| CUDA 宣言 | MSL | C++ launcher | `MetalArgDesc` |
|---|---|---|---|
| `const float *A` | `device const float* A [[buffer(N)]]` | `const float* A` | `{Buffer, N, A, 0}` |
| `float *C` | `device float* C [[buffer(N)]]` | `float* C` | `{Buffer, N, C, 0}` |
| `int n` | `constant int& n [[buffer(N)]]` | `int n` | `{Scalar, N, &n, sizeof(int)}` |
| `float alpha` | `constant float& alpha [[buffer(N)]]` | `float alpha` | `{Scalar, N, &alpha, sizeof(float)}` |

表中の `Buffer`、`Scalar` はそれぞれ `MetalArgKind::Buffer`、`MetalArgKind::Scalar` を表します。

次の条件も必須とします。

1. MSL のバッファ番号は `0..K-1` の連番とし、欠番・重複を禁止する。
2. `[[thread_position_in_grid]]` はバッファスロットを消費しない。
3. Host の実引数は元の式と順序を保持する。
4. launcher の宣言と定義は、先頭の `unsigned int gridX, unsigned int blockX` に続けて元の引数列を保持する。
5. 記述子の件数は `K` と一致し、各スカラーは対応する自身の値を参照する。
6. launcher は従来どおり `(void)metalDispatch(...)` を1回だけ呼ぶ。
7. Runtime は記述子の `slot` に対応する位置へバインドする。

### 2.3 基準となる混在例

PM 決裁例を必須ケースに採用します。

```cpp
(const float *A, float alpha, const float *B,
 float beta, float *C, int n)
```

| slot | 引数 | MSL 型 | Runtime |
|---:|---|---|---|
| 0 | `A` | `device const float*` | `setBuffer` |
| 1 | `alpha` | `constant float&` | `setBytes` |
| 2 | `B` | `device const float*` | `setBuffer` |
| 3 | `beta` | `constant float&` | `setBytes` |
| 4 | `C` | `device float*` | `setBuffer` |
| 5 | `n` | `constant int&` | `setBytes` |

この対応表と同等の期待値を、変換器の内部関数に依存しないテストデータとして定義します。

---

## 3. Phase 5-1 からの契約継承・改定

`P51-FM-v1.2` の ID はすべて保存します。旧 Matrix は承認時点の履歴として維持し、Phase 5-2 側に以下の更新関係を記録します。

| 既存 ID | Phase 5-2 での扱い | 更新内容・後継 ID |
|---|---|---|
| `FM-001`～`FM-020` | 継承・拡張 | 既存成功ケースを維持。`FM-066`～`FM-075` で新しい型・個数を追加 |
| `FM-021` | 継承 | 複数スカラーを含む launch の不一致を `FM-083` で追加 |
| `FM-022` | 継承・拡張 | ポインタなし等の拒否を `FM-076`、`FM-077` で追加 |
| **`FM-023`** | **Superseded** | 複数スカラーを理由とする拒否契約を廃止。`FM-069`、`FM-071`、`FM-072` が後継 |
| **`FM-024`** | **Partially superseded** | 無修飾 `float` の拒否のみ廃止。`FM-070`～`FM-072` が後継。他の非対応型は `FM-078` でも検証 |
| `FM-025`～`FM-028` | 継承・拡張 | ポインタ・修飾子・参照・不正宣言の拒否を維持 |
| `FM-029`～`FM-031` | 継承・拡張 | `FM-075`、`FM-091`～`FM-093` で混在時の意味論を検証 |
| `FM-032`～`FM-060` | 継承 | 既存の Reject・Runtime 契約・実機回帰を維持 |
| `FM-061` | 継承・拡張 | 総数31・32の境界を `FM-074`、`FM-082`、`FM-094` に拡張 |
| `FM-062`～`FM-065` | 継承 | 制御文字、出力先保護、launch 区切り、予約語・同期命令の拒否を維持 |

### FM-023 の移行上の注意

既存の `FM-023` には、次の異なる条件が混在しています。

| 入力 | Phase 5-1 | Phase 5-2 |
|---|---|---|
| `(int n, int m)` | Reject | **Reject 維持**。ポインタなし |
| `(float *C, int n, int m)` | Reject | Success |
| `(int n, float *C, int m)` | Reject | Success |
| `(float *C, int n, int m, int p)` | Reject | Success |

`(int n, int m)` は `FM-076` に移管します。`FM-023` のテストを一括削除すると、ポインタ必須契約の回帰を見逃すためです。

---

## 4. Failure Matrix 共通判定規則

### 4.1 テスト配置記号

| 記号 | 配置先 |
|---|---|
| T | `tests/test_transpiler.py` |
| E | `tests/test_e2e.py` |
| R | `tests/test_cuda_runtime.cpp` |
| RD | `tests/test_metal_dispatch_device.cpp` |
| D | `tests/test_e2e_device.py` |

### 4.2 期待結果・失敗チャネル

| 略記 | 期待結果 |
|---|---|
| `BIND-OK` | 2.2 の変換契約を満たし、対象生成物を全件照合 |
| `VE` | 原因を特定できる `ValueError`。他の例外への漏出禁止 |
| `CLI-R` | 終了コード1、stderr に `変換エラー` と原因、成功表示・Traceback なし |
| `IV` | `metalDispatch()` の戻り値と直後の `cudaGetLastError()` が `cudaErrorInvalidValue` |
| `UK` | 同上が `cudaErrorUnknown` |
| `OK` | 同上が `cudaSuccess` |
| `GPU-OK` | 変換・コンパイル・リンク・実行成功、数値と保護領域が期待値に一致、終了コード0 |
| `MSL-R` | Metal コンパイラが対象の書き込みを拒否し、非0終了、実行工程へ進まない |

共通条件は以下とします。

- `VE` / `CLI-R` では入力不変、新規生成物なし、新規出力ディレクトリなし、既存生成物はバイト単位で不変。
- 両変換 API が対象の場合は、片方だけの Reject では不合格。
- Runtime の失敗は stderr に原因を出力し、2回目の `cudaGetLastError()` は `cudaSuccess`。
- 実行前の Runtime エラーでは GPU を起動せず、既存バッファを変更しない。
- GPU 実行開始後のエラーに書き戻しの原子性は要求しない。
- 正常ケースでは、想定外の例外・非0終了・欠落した生成物・数値不一致をすべて `FAIL` とする。

---

## 5. Failure Matrix 本体

### 5.1 Host-only — Extract

| ID | 分類 | シナリオ・入力 | 期待結果・チャネル | テスト |
|---|---|---|---|---|
| FM-066 | Success | 複数 `int`、複数 `float`、混在カーネルを単体・Host 混在形式で入力 | 単体は MSL、E2E は4ファイル生成。Host からカーネル定義を除去。CLI は終了0 | T/E |
| FM-067 | Success | 日本語コメント、CRLF、タブ、複数行宣言、コメント内の偽引数・偽 launch、実引数内の括弧・関数呼び出し | 実コードの宣言数と実引数数を正しく判定。実 launch を1件だけ置換し、式・コメント・文字列を保持 | T/E |

### 5.2 Host-only — Transform／正常系

| ID | 分類 | シナリオ・入力 | 期待結果・チャネル | テスト |
|---|---|---|---|---|
| FM-068 | Regression | スカラー0個、既存 `int` 1個。`(C)`、`(C,n)`、`(n,C)`、既存 vectorAdd 順列 | `BIND-OK`。スカラー0個では Scalar 記述子なし。既存 signed 契約維持 | T/E |
| FM-069 | Success | `int` 2個・3個以上。隣接、分散、先頭・末尾配置。`(offset,stride,limit,C)` を含む | `BIND-OK`。各スカラーが独立した `constant int&` と `sizeof(int)` を持つ | T/E |
| FM-070 | Success | `float` 1個。`(C,alpha)`、`(alpha,C)`、複数ポインタとの任意順序。`(float *C, float n)` を含む | `BIND-OK`。`constant float&`、C++ `float`、`sizeof(float)` が一致 | T/E |
| FM-071 | Success | `float` 2個以上。`alpha`、`beta`、`gamma` をポインタ前後・間に配置 | `BIND-OK`。同型でも参照元を取り違えない | T/E |
| FM-072 | Success | `A,alpha,B,beta,C,n` の全720順列。別途、複数 `int` と複数 `float` の同時混在 | `BIND-OK`。全 slot の型・名前・順序・参照元・件数が完全一致 | T/E |
| FM-073 | Success | `float n`、`int alpha`、`float offset`、`int beta`、`alpha2` 等、名前と慣習的な型が一致しない入力 | 宣言型を基準に `BIND-OK`。名前による型推定や別識別子の置換なし | T/E |
| FM-074 | Boundary | 総数30・31個。1ポインタ＋30スカラー、複数ポインタ＋混在スカラー。slot 0・30 の型を変える | `BIND-OK`。31個では slot 0～30 を過不足なく使用。スレッド位置はスロット外 | T/E |
| FM-075 | Success | `if (i < limit)`、負の `offset`、`stride`、`alpha * A[i] + beta * B[i]`、明示キャスト、類似識別子 | signed ガード・比較・演算式・キャストを保持。暗黙の `uint` 化や追加の `int` 化なし | T/E |

#### FM-072 の順列検証

6個の識別可能な引数に対して `6! = 720` 順列を生成します。

- T は各順列の MSL 宣言と全バッファ番号を照合。
- E は各順列の MSL、Host 呼び出し、launcher 宣言・定義、記述子配列を照合。
- `alpha` と `beta`、`A` と `B` の交換を別ケースとして扱う。
- 仮引数名と Host 実引数名を意図的に変える。
- 期待値は CUDA 入力と独立した型付きデータから構成する。

31引数の全順列は実施せず、最大構成では各型の先頭・中央・末尾配置、連続配置、交互配置を選択します。

### 5.3 Host-only — Reject-First

| ID | 分類 | シナリオ・入力 | 期待結果・チャネル | テスト |
|---|---|---|---|---|
| FM-076 | Reject | 空宣言、`(void)`、`(float alpha)`、`(int n,int m)`、`(float alpha,int n)`、ポインタなしの30・31スカラー | 両 API で `VE`。空引数またはポインタ必須を明示。旧「1個のみ」診断は禁止 | T/E |
| FM-077 | Reject | 宣言の空要素、末尾カンマ、名前欠落、重複名、異型同名、不正識別子、余分なトークン | 両 API で `VE`。原因を明示し、部分一致で受理しない | T/E |
| FM-078 | Reject | `double`、`unsigned int`、`long`、`short`、`char`、`size_t`、`bool`、`Widget`、`half` 等を正常引数列の先頭・中間・末尾に混入 | 両 API で `VE`。非対応型・修飾子を明示。`float` 非対応を示す旧診断は禁止 | T/E |
| FM-079 | Reject | `int*`、`double*`、`void*`、未知型ポインタ、`float**`、配列、関数ポインタ等を混入 | 両 API で `VE`。既存の非対応ポインタ・配列診断を維持 | T/E |
| FM-080 | Reject | `const float alpha`、`volatile float alpha`、`float& alpha`、`float alpha=1.0f`、`signed int n`、`float *const C` 等 | 両 API で `VE`。修飾子・参照・デフォルト引数を明示拒否 | T/E |
| FM-081 | Reject | 新しいスカラー位置で `__cuda2metal` 接頭辞、予約語、MSL 予約名、生成名、インデックス変数との衝突。E2E では `gridX`・`blockX` も含む | 対象 API で `VE`。予約名または衝突を明示 | T/E |
| FM-082 | Boundary / Reject | 総数32・33・64個。1ポインタ＋31スカラー、型混在、超過位置がポインタの場合を含む | 両 API で `VE`。総引数数の上限31超過を明示。CLI は `CLI-R` | T/E |
| FM-083 | Reject | 混在 launch の実引数不足・過剰・空要素、実 launch 0件・複数件、名前不一致、括弧不整合、追加 launch 構成 | E2E で `VE`。launch の原因を明示。単体 API でも起動コードを含む入力は `VE` | T/E |
| FM-084 | Reject | 複数スカラーと `__shared__`、`.y/.z`、非対応インデックス、同期命令、複数カーネル、device 関数、非対応ディレクティブを組み合わせる | 両 API で `VE`。新しい引数型の受理によって既存 Reject が失われない | T/E |
| FM-085 | Reject / 状態遷移 | 正常生成→非対応型・32引数・不正 launch→正常再生成。同一出力先、既存4ファイル、未作成出力先、リンク先を検証 | `VE` / `CLI-R`。拒否時の生成物・入力・リンク先は不変。再生成成功時に旧引数列が残らない | T/E |

**Reject ケースでは、検証対象以外の条件を正常に保ちます。**

例えば `double` の拒否テストでは有効なポインタ、正しい launch 名、正しい実引数数を用意します。別の理由で `ValueError` が発生して合格することを防ぎます。

---

### 5.4 C++ Runtime — `metalDispatch`

| ID | 分類 | シナリオ・入力 | 期待結果・チャネル | テスト |
|---|---|---|---|---|
| FM-086 | Boundary | 複数 Scalar と Buffer を含む記述子配列。総数1・30・31・32。Scalar サイズ1・4・4096・4097も個別検査 | 有効な構造は事前検証を通過。障害注入等の後続失敗は `UK`。32個・サイズ超過は `IV` | R/RD |
| FM-087 | Reject | 混在配列の2個目以降・末尾で Scalar data が null、size 0・4097、重複・負・範囲外 slot、不正 kind、Buffer size 不正 | `IV`。後続のデバイス障害より引数エラーを優先。GPU 起動なし、正常バッファ不変 | R/RD |
| FM-088 | Success | 手書き MSL と混在記述子を用い、配列順と slot 順を意図的に異ならせる。同じ読み取り専用値を異なる slot へ指定するケースも含む | `OK`。slot に従った各型の値が実機で一致。異なる slot の共有を誤って拒否しない | RD |
| FM-089 | 状態遷移 / Reject | 正常→異常→正常。各回でスカラー値を変更。混在記述子で既存5障害点を個別注入 | 正常は `OK`、不正記述子は `IV`、Metal 障害は `UK`。エラー取得後のリセット、再実行時の値更新を確認 | RD |

#### Runtime 契約の維持

以下を維持します。

- `metal_bridge.h` の既存 API・構造体・列挙値は維持する。
- `kMetalMaxBufferSlots = 31` を維持する。
- `kMetalMaxScalarBytes = 4096` を維持する。
- Runtime の一般的な Scalar サイズ許容範囲を4バイトに狭めない。
- 変換器が生成する `int` / `float` の記述子については、それぞれ正しい `sizeof(T)` を要求する。

`FM-086` では、事前検証成功と GPU 実行成功を区別します。存在しないライブラリに対する `UK` は、引数検証を通過したことの確認に限定し、GPU 成功の証拠には含めません。

---

### 5.5 Device-backed — E2E Smoke

| ID | 分類 | シナリオ・入力 | 期待結果・チャネル | テスト |
|---|---|---|---|---|
| FM-090 | Success / 精度 | `float` 1個・複数個を入力。正数、負数、`+0.0f`、`-0.0f`、小数、隣接する binary32 値を出力へ直接コピー | `GPU-OK`。直接コピー結果は全32ビット一致。符号・小数部・下位ビットの消失なし | D |
| FM-091 | Success / signed | `(int offset,int stride,int limit,float *C)`。第6.2節の9件（`stride = 3` の8件と `stride = -2` の1件） | `GPU-OK`。符号付き参照値と一致。非正の limit では出力と保護領域が全要素不変 | D |
| FM-092 | Success / 混在 | `A,alpha,B,beta,C,n` の代表順序、スカラー先頭・末尾・交互配置。負の係数、小数係数、端数スレッド | `GPU-OK`。非対称な積和の全要素が独立参照値と一致。入力と保護領域不変 | D |
| FM-093 | Success / 型識別 | 複数 `int`・複数 `float` を混在。整数の下位ビットを判定する演算、float の直接コピー、同型スカラーの交換を検出する独立出力 | `GPU-OK`。整数精度、float ビット列、各 slot 固有の値が一致 | D |
| FM-094 | Boundary | 総数31個の生成カーネルを実機実行。1ポインタ＋30混在スカラー、別途ポインタ末尾配置。全スカラーを結果に使用 | `GPU-OK`。slot 0～30 の全引数を個別識別でき、欠落・交換・重複なし | D |
| FM-095 | Reject / 既存制限 | `float alpha` への代入・複合代入、`int n` のインクリメント。対照としてローカルコピーへの変更 | 仮引数への変更は `MSL-R`。ローカルコピーはコンパイル・実行成功。読み取り専用契約を両型に適用 | D |

---

## 6. 実機数値検証の詳細

### 6.1 FM-090 — float の転送精度

単純な `==` 比較では `+0.0f` と `-0.0f` の差を検出できません。

スカラーを算術演算なしで出力バッファに格納し、Host 側で `std::memcpy` を用いてビット列を比較します。

| 入力 | 期待する binary32 | 検出対象 |
|---|---|---|
| `0.0f` | `0x00000000` | ゼロ転送 |
| `-0.0f` | `0x80000000` | 符号ビット消失 |
| `1.5f` | `0x3FC00000` | 小数切り捨て |
| `-2.25f` | `0xC0100000` | 負数・小数の保持 |
| `0.1f` | `0x3DCCCCCD` | 小数精度 |
| `1.0f` | `0x3F800000` | 基準値 |
| `1.0f` の直後の表現可能値 | `0x3F800001` | 最下位ビット消失 |

`sizeof(float) == 4`、`sizeof(int) == 4` をテスト環境の前提として確認します。

### 6.2 FM-091 — 符号付き整数

例えば以下の処理を検証対象とします。

```cpp
if (i < limit) {
    C[i] = (float)(offset + stride * i);
}
```

| offset | stride | limit | 有効範囲の参照値 |
|---:|---:|---|---|
| -7 | 3 | `INT_MIN, -5, 0, 1, 255, 256, 257, 1024` | `3 * i - 7` |
| 5 | -2 | `257` | `5 - 2 * i` |

両構成とも `block = 256`、負数・ゼロでも正の grid で起動します。
同じ `limit = 257` で増加列と減少列を照合し、stride の固定化や符号の取り違えを検出します。

`limit <= 0` では全要素不変とし、同一カーネルの正数ケースで実際に書き込みが起きることも確認します。

整数演算がオーバーフローする入力は使用しません。

### 6.3 FM-092 — 混在積和

検証式は次の形を基準とします。

```cpp
if (i < n) {
    C[i] = alpha * A[i] + beta * B[i];
}
```

| 項目 | 基準値 |
|---|---|
| `A[i]` | `10 + 3*i` |
| `B[i]` | `1 + i` |
| `alpha` | `-1.5f` |
| `beta` | `0.25f` |
| `n` | `1, 255, 256, 257, 1024` |
| `C` 初期値 | `-8192.0f` |

基準値では参照式を独立に整理できます。

\[
C[i] = -14.75 - 4.25i
\]

この範囲では二進数で正確に表現できる値を用いるため、演算についても厳密一致を要求できます。

係数と入力を非対称にすることで、`A/B`、`alpha/beta` の交換を検出します。さらに直接コピー検査を併用し、入力と係数が同時に交換されて積和結果だけが一致するケースも見逃さないようにします。

### 6.4 FM-093 — int / float のビット列取り違え

次のような値を同一カーネルに含めます。

| 型 | 入力例 | 狙い |
|---|---|---|
| `int` | `16777217` | `float` 経由で失われる整数下位ビット |
| `int` | `-7` | 符号保持 |
| `float` | `1.25f` | 整数への誤変換 |
| `float` | `-2.5f` | 負数・小数 |
| `float` | `-0.0f` | 符号ビット |

整数 `16777217` は、そのまま `float` 出力へキャストすると精度検査が成立しません。整数として等値判定や剰余演算を行い、その結果を正確に表現できる値として出力します。

各スカラーを独立した出力要素に反映し、単一の合計値だけで合否を判断しません。

### 6.5 FM-094 — 最大31引数

次の2構成を最低限の実機必須ケースとします。

| 構成 | slot 0 | slot 1～29 | slot 30 |
|---|---|---|---|
| 出力先頭 | `float *C` | 異なる値の `int` / `float` | `float` |
| 出力末尾 | `int` | 異なる値の `int` / `float` | `float *C` |

30個のスカラーをそれぞれ異なる出力位置に反映し、全30値を照合します。

全引数を実際の計算で使用し、未使用引数があっても合格する検査を防止します。

### 6.6 全 Smoke ケースの共通条件

- `cudaMalloc`、`cudaMemcpy`、`cudaFree` の戻り値を確認。
- launch 直後、他の CUDA API を呼ぶ前に `cudaGetLastError()` を確認。
- 起動対象全域とその後方に16要素以上の保護領域を確保。
- 有効範囲、余剰スレッド範囲、保護領域を全要素確認。
- 読み取り専用入力バッファの内容を確認。
- 有限値を期待するケースでは NaN / Inf を明示的に失敗扱い。
- `NDEBUG` 有効時にも数値検査とエラー検査を実行。
- 失敗時は stderr にケース、要素位置、期待値、実測値を出力し、終了コード1。
- 成功時は全検査完了後に `全要素PASS` を出力し、終了コード0。

---


## 7. Tech Lead の追加反例

| ID | 分類 | シナリオ・入力 | 期待結果・チャネル | テスト |
|---|---|---|---|---|
| FM-096 | Success | `float float_scale, int int_limit, float int_like, int float_like, float a, int b` と明示キャスト `(float)` / `(int)`、コメント、文字列の共存 | `BIND-OK`。インデックス変換以外のボディ、キャスト、コメント、文字列を1文字も破壊せず、各 slot の定数参照型と記述子が完全一致 | T/E |
| FM-097 | Reject | `float *C, int a, b`、`long float x`、`short int x`、`double float x`、`int float x`、`unsigned float x`。複数・非対応スカラーの診断も検査 | 両 API で `VE`。スカラーが「1個のみ」「int のみ対応」という旧案内を禁止 | T/E |
| FM-098 | Boundary | 同一カーネルで `INT_MAX = 2147483647`、`INT_MIN = -2147483648`、`FLT_MAX = 0x7F7FFFFF`、`-FLT_MAX = 0xFF7FFFFF`、`FLT_MIN = 0x00800000`、`-0.0f = 0x80000000` を複数の setBytes で同時転送 | `GPU-OK`。整数は整数のまま厳密等値判定し、float は全32ビット一致。各 slot の汚染、切り捨て、符号反転なし | D |
| FM-099 | Reject | ① E2E の4出力の各位置または単体出力ファイルの位置に既存ディレクトリがある再変換。② 実コードの代替角括弧 `<:` / `:>` | ① 最初の書き込み前に `VE`（E2E API）/ `CLI-R`（両モード）。先行出力を含め1バイトも更新しない。② `<%`、`%>`、`%:` 同様、両 API で `VE` | T/E |

### 7.1 独立レビューの追加反例（v1.1）

| ID | 分類 | シナリオ・入力 | 期待結果・チャネル | テスト |
|---|---|---|---|---|
| FM-100 | Reject | コメント・文字列・文字リテラルと正規の `#include <...>` / `#include "..."` 行を除いた実コードに残るすべての `#`（行途中、`##`、U+00A0・U+3000 直後の `#define` / `#if` 等）。また、コメント・リテラル外の非 ASCII 空白は `#` の有無を問わず拒否。Host 部分も対象 | 書き込み前に両 API で `VE`、単体・混在 CLI で `CLI-R`。残存 `#` または非 ASCII 空白を示す。正規の include とコメント・リテラル内の例は受理（FM-062 の制御文字拒否は維持） | T/E |
| FM-101 | Reject | カーネル実コードに下表の同期・バリア・warp 組み込みが独立した識別子として出現 | 両 API で書き込み前に `VE`。対象命令名または未対応の命令種別を示す。コメント・リテラル内と別識別子の部分一致は拒否しない | T/E |

FM-101 は FM-065 の対象に次の28命令を追加します。

| 種別 | 識別子 |
|---|---|
| 同期・バリア | `__syncthreads_count`、`__syncthreads_and`、`__syncthreads_or`、`__barrier_sync`、`__barrier_sync_count` |
| シャッフル | `__shfl`、`__shfl_up`、`__shfl_down`、`__shfl_xor`、`__shfl_sync`、`__shfl_up_sync`、`__shfl_down_sync`、`__shfl_xor_sync` |
| 投票・マスク | `__ballot`、`__ballot_sync`、`__activemask`、`__any`、`__any_sync`、`__all`、`__all_sync` |
| 一致判定 | `__match_any_sync`、`__match_all_sync` |
| リダクション | `__reduce_add_sync`、`__reduce_min_sync`、`__reduce_max_sync`、`__reduce_and_sync`、`__reduce_or_sync`、`__reduce_xor_sync` |

### 7.2 再独立レビューの追加反例（v1.2）

| ID | 分類 | シナリオ・入力 | 期待結果・チャネル | テスト |
|---|---|---|---|---|
| FM-102 | Reject | 単体 CLI の出力ファイルパスまたは `transpile_e2e()` の `output_dir` が未作成の中間ディレクトリと `..` を含み、実効到達先が下記の保護条件に違反する | 最初の `mkdir` より前に単体 CLI は `CLI-R`、E2E API は `VE`。中間ディレクトリも作らず、入力・既存ファイル・リンク・リンク先をすべて保持 | T/E |

ディレクトリ作成後に実際に到達するパスを作成前に求め、全出力について次の検査を終えてから書き込みを開始する。

1. 単体 CLI の出力が入力と同一なら拒否する（`source.cu` に対する `missing/../source.cu`）。
2. E2E の `output_dir` 自体（`fresh/../out` の `out`）または各出力ファイル自体がシンボリックリンクなら拒否する。`missing/..` 直下の `metal_launchers.cpp` が同じ場所の `keep.cpp` を指す場合も含む。
3. 出力ファイル位置のディレクトリや FIFO 等の非通常ファイルを拒否する。`stem=e`、`output_dir=missing/..` で `metal_launchers.cpp` がディレクトリなら、既存の `e.metal` を更新せず、残りの生成物も作らない。
4. 出力先ディレクトリまたはその祖先が通常ファイルなら拒否する。`a/b/../../out` のように複数階層を戻る場合も同じ検査を適用する。

## 8. 三層テスト計画

### 8.1 Host-only

**対象 ID：`FM-066`～`FM-085`、`FM-096`、`FM-097`、`FM-099`～`FM-102`（26件）**

| 段階 | 検証内容 |
|---|---|
| Extract | カーネル抽出、4ファイル生成、launch の識別、コメント・式の保持 |
| Transform | 型、順序、slot、記述子、signed 意味論、非対応構文、出力保護 |

実行コマンド

```bash
python3 -B -m unittest -v \
  tests/test_transpiler.py \
  tests/test_e2e.py
```

Metal、GPU、Xcode に依存させません。

各パラメータ化入力には個別のテスト ID を割り当て、複数の失敗を独立集計します。

### 8.2 C++ Runtime

**対象 ID：`FM-086`～`FM-089`（4件）**

| 区分 | 検証内容 |
|---|---|
| R | ABI、構造検証、総数・サイズ・slot 境界、エラー優先順位 |
| RD | 実機バインディング、異順序記述子、障害注入、復旧、値更新 |

Runtime は macOS の Metal フレームワークを必要とします。Python Host-only の実行結果とは分離します。

実行コマンド

```bash
cmake -S . -B .local/build/phase5_2

cmake --build .local/build/phase5_2 \
  --target cuda_runtime_tests metal_dispatch_device_tests

ctest --test-dir .local/build/phase5_2 \
  -R '^cuda_runtime_tests$' --output-on-failure

CUDA2METAL_RUN_DEVICE_TESTS=1 \
  ctest --test-dir .local/build/phase5_2 \
  -R '^dispatch_' --output-on-failure
```

既存の `FM-034`～`FM-044`、`FM-050`、`FM-052` も回帰対象に含めます。

### 8.3 Device-backed E2E Smoke

**対象 ID：`FM-090`～`FM-095`、`FM-098`（7件）**

実行コマンド

```bash
CUDA2METAL_RUN_DEVICE_TESTS=1 \
  python3 -B -m unittest -v tests/test_e2e_device.py
```

検証経路：

```text
                 CUDA 入力
                     │
              transpile_e2e()
                     │
         ┌───────────┴───────────┐
         │                       │
      MSL 生成              Host / glue 生成
         │                       │
    metal → metallib         C++17 ビルド
         │                       │
         └───────────┬───────────┘
                     │
               metalDispatch
                     │
           setBuffer / setBytes
                     │
                Metal GPU
                     │
          エラー・数値・番兵検査
```

既存の Device-backed Smoke 18件は回帰対象として維持します。

### 8.4 環境依存と SKIP

| 条件 | 判定 |
|---|---|
| 実機ゲート未設定 | RD/D は理由付き `SKIP` |
| Apple Silicon macOS 以外 | 該当する実機検証は理由付き `SKIP` |
| Metal デバイスなし | 独立したデバイス確認に基づき `SKIP` |
| `xcrun`、`metal`、`metallib` 等の不足 | 対象テストを理由付き `SKIP` |
| 前提成立後の生成失敗 | `FAIL` |
| 正常入力のコンパイル・リンク失敗 | `FAIL` |
| 使用可能なデバイスでの Runtime 初期化・実行失敗 | `FAIL` |
| 数値・ビット列・番兵不一致 | `FAIL` |
| 未実装 | `FAIL` |

出力先権限の不足等で検証環境自体を構築できない場合は、原因を記録して未実行として扱います。製品の出力保護機能が失敗した場合は `FAIL` です。

---

## 9. 対象外・既知制限

### 9.1 継承する対象外範囲

- Clang AST への移行および CUDA/C++ 全構文解析。
- `__shared__`、2D/3D インデックス、未対応同期・warp 操作。
- 複数カーネル、複数 launch、動的共有メモリ、stream。
- PSO キャッシュ、非同期 dispatch、マルチスレッド対応。
- OS の書き込み途中の障害に対するトランザクション保証。
- FM-102 の検査中・書き込み中に別プロセスがパスを変更する競合（TOCTOU）、特殊マウント、POSIX ハードリンク共有。
- 一般的な C++ 式の完全な型推論・構文検査。

このうち入力構文として識別できる未対応 CUDA 機能には、既存の明示 Reject を要求します。

### 9.2 確定事項とレビュー境界

- OQ-01。両 API とも対応ポインタが最低1個必要。総数1～31、スカラー0～30。ポインタなしは FM-076 で拒否する。
- OQ-02。両スカラー型は読み取り専用。仮引数への書き込みは FM-095 の Metal コンパイルで拒否する。Python での左辺値解析は対象外。
- OQ-03。有限正規化数（正負、小数、ULP 隣接値、正規化両端を含む）と正負のゼロの直接転送は std::memcpy による binary32 全32ビット一致を要求する。正確に表現できる積和は厳密一致。有限値を期待した場合の NaN / Inf は常に FAIL。Metal 既定 fast-math 下の非正規化数のフラッシュ挙動、NaN ペイロードや Inf の演算伝播保証は対象外。
- OQ-04。カーネル仮引数は両 API で2.2の型だけを許可する。Host 実引数の式と順序は独自キャストや加工なしに保持する。一般 C++ 実引数の型推論と一般 C++ 文・式の構文検査は C++ / Metal コンパイラの責務とする。
- P51-FM-v1.2 の対象外規定を継承する。Clang AST のスコープ解決が必要な `<metal_stdlib>` 標準マクロと同名のホスト側定数再定義、POSIX ハードリンク（`os.link`）共有、OS 書き込み途中の I/O 障害注入、PSO キャッシュ、非同期 dispatch、マルチスレッド対応は独立レビューの差し戻し事由に含めない。

## 10. 成果物

| パス | 内容 |
|---|---|
| `docs/specifications/phase5-2-failure-matrix.md` | 承認済み Matrix 本体と旧 ID の更新関係 |
| `tests/fixtures/phase5_2/contract.py` | 型付き引数データ、順列、境界値、拒否入力、独立期待値 |
| `tests/fixtures/phase5_2/smoke.py` | ケース別の CUDA 入力、独立した出力期待値 |
| `tests/fixtures/phase5_2/dispatch_checks.h` | Runtime の stderr 診断検査 |
| `tests/fixtures/phase5_2/smoke.cu` | 複数スカラーの実機数値検証雛形 |
| `tests/fixtures/phase5_2/dispatch.metal` | Runtime 直接検証用の手書き MSL |
| `tests/fixtures/phase5_1/contract.py` | 旧契約と矛盾する拒否ケースの承認済み移管 |
| `tests/test_transpiler.py` | 単体変換・CLI 検証 |
| `tests/test_e2e.py` | Extract・Transform・生成物相互照合 |
| `tests/test_cuda_runtime.cpp` | 混在記述子の事前検証 |
| `tests/test_metal_dispatch_device.cpp` | 実機 Runtime 検証 |
| `tests/test_e2e_device.py` | 新規 Smoke・ビット検査・既存回帰 |
| `tests/CMakeLists.txt` | 実機 fixture と CTest 登録 |
| `.local/transpiled/phase5_2/` | ケース別生成物 |
| `.local/build/phase5_2/` | ビルド成果物・検証ログ |
| `.local/cache/phase5_2/` | コンパイラキャッシュ |
