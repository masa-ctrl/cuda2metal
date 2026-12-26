# Phase 5-1 Failure Matrix

**P51-FM-v1.2**　Tech Lead 承認済み。
全65件。初版の54件に独立レビュー追補の7件（v1.1）、再独立レビュー追補の4件（v1.2）を追加。再独立レビューの OQ-1・OQ-2 を含め決裁済み。未決事項・新規 ACCEPTED は各0件。

## 適用範囲と確定事項

### 引数と変換（OQ-01～05、09、11、12）

- 単一の `__global__ void` に `float*` または `const float*` が最低1個必要。星の前後の空白は任意。スカラーは `int <ident>` が0個か1個。宣言全体を照合し、表の非対応型・修飾・構文を両 API で Reject する。
- 行・ブロックコメント、文字列・文字リテラルを実コードから分離し、引用符とバックスラッシュのエスケープを扱う。条件ディレクティブ（#if、#ifdef、#ifndef、#elif、#else、#endif）、Raw String、行末バックスラッシュ継続は両 API で Reject する。
- `transpile_e2e()` はホスト実コードの有効な launch が正確に1件必要。生成物は `<stem>.metal`、`<stem>_host.cpp`、`metal_launchers.h`、`metal_launchers.cpp`。単体 `transpile()` はカーネル外の余剰コードや起動記号を拒否する。
- CLI は実コードに `<<<` / `>>>` があるか、カーネル外に #include 以外のホストトークンがあれば E2E。実 launch のない main も E2E で拒否する。単体の `examples/cuda/vector_add.cu` はコメント内の起動例を無視して成功する。
- 全検証と全出力文字列の生成後に初めて出力先作成・書き込みを許す。検証失敗時にはディレクトリも作らない。
- MSL は内部の `uint` 仮引数で `[[thread_position_in_grid]]` を受け、冒頭で INT_MAX 超過を弾いてから元の変数を signed int として定義する（例は `if (tid > 2147483647u) { return; } int i = static_cast<int>(tid);`）。内部名は任意。スカラーも signed int のまま比較・演算し、強制 uint 化、コメント・別名の置換を禁止する。
- CUDA の宣言順で MSL の `device const float*`、`device float*`、`constant int&` に `[[buffer(N)]]` を0から連番で割り当てる。スレッド位置はスロットを使わない。Host 実引数と launcher 宣言・定義で順序・const を保持する。先頭2引数は unsigned int の grid と block。
- glue は同順の MetalArgDesc 配列を作る。Buffer は `{MetalArgKind::Buffer, slot, ptrName, 0}`、Scalar は `{MetalArgKind::Scalar, slot, &scalarVar, sizeof(int)}`。一度だけ `(void)metalDispatch(...);` に渡す。対応スロットに setBuffer / setBytes し、スカラーなしなら setBytes なし。

### Runtime 契約（OQ-06～08）

```cpp
#pragma once
#include <cstddef>
#include <cuda2metal/cuda_runtime.h>
inline constexpr std::size_t kMetalMaxBufferSlots = 31;
inline constexpr std::size_t kMetalMaxScalarBytes = 4096;
enum class MetalArgKind : int { Buffer = 0, Scalar = 1 };
struct MetalArgDesc { MetalArgKind kind; int slot; const void* data; std::size_t size; };
enum class MetalFaultPoint : int {
    None = 0, DeviceUnavailable = 1, PsoCreation = 2, CommandBufferCreation = 3,
    EncoderCreation = 4, CommandBufferExecutionError = 5
};
void metalSetFaultInjectionForTesting(MetalFaultPoint point);
cudaError_t metalDispatch(const char* metallibPath, const char* kernelName,
                          unsigned int gridX, unsigned int blockX,
                          const MetalArgDesc* args, std::size_t numArgs);
```

1. デバイス確認・ライブラリ読み込みより先に FM-034、035、037～039、050 の全項目を検査する。積は両辺を uint64_t に拡張する。slot は 0 以上 numArgs 未満で重複不可。Buffer の null 検査もここで行う。
2. bufferMap の登録と PSO のスレッド上限を encode / commit 前に確認する。違反は IV。デバイス・キュー無効、ライブラリ・関数・PSO・CommandBuffer・Encoder の取得失敗、waitUntilCompleted 後の status が Completed 以外なら UK。失敗後の段階へ進まない。
3. FM-042 は実ライブラリの vertex 関数を取得した上で compute PSO 作成失敗を確認し、別に全5障害点を個別に注入する。各回 None に戻す。戻り値と lastError を他の CUDA API より先に確認し、2回目の取得は成功とする。

## ケース一覧

### 共通の判定規則

各表の期待欄では、以下の略記を使用します。

| 略記 | 期待する結果・失敗チャネル |
|---|---|
| `VE` | 原因を特定できる `ValueError`。`IndexError`、`TypeError` 等への漏出は禁止 |
| `CLI-R` | 終了コード `1`、stderr に `変換エラー` と原因、成功表示・未処理の traceback なし |
| `IV` | 戻り値と直後の `cudaGetLastError()` がともに `cudaErrorInvalidValue` |
| `UK` | 戻り値と直後の `cudaGetLastError()` がともに `cudaErrorUnknown` |
| `OK` | 戻り値と直後の `cudaGetLastError()` がともに `cudaSuccess` |
| `GPU-OK` | コンパイル、リンク、実行が成功し、全対象要素と保護領域が期待値に一致 |

`VE` と `CLI-R` では、入力ファイルの不変、新規生成物なし、既存生成物の内容不変を共通条件とします。

Runtime の事前検証エラーでは GPU 実行を開始せず、既存バッファの内容を変更しないことを求めます。GPU 実行開始後の障害については書き戻しの原子性を仮定しません。

### テスト配置記号

| 記号 | 配置先 |
|---|---|
| `T` | `tests/test_transpiler.py` |
| `E` | `tests/test_e2e.py` |
| `R` | `tests/test_cuda_runtime.cpp` |
| `RD` | `tests/test_metal_dispatch_device.cpp` |
| `D` | `tests/test_e2e_device.py` |

### 1 Host-only — Extract

| ID | 分類 | シナリオ・入力 | 期待結果・チャネル | テスト |
|---|---|---|---|---|
| FM-001 | Success | 正常な単一カーネル・単一 launch | 4ファイル生成。Host からカーネル定義を除去 | E |
| FM-002 | Success | 正常なカーネル単体。launch なし | `transpile()` 成功。CLI 単体モードでは `.metal` のみ生成 | T |
| FM-003 | Reject | `transpile_e2e()` に launch 0件 | `VE`、`launch` と不在理由を明示 | E |
| FM-004 | Reject | `// <<<` または行コメント内に完全な launch があるだけ | `VE`、CLI は `CLI-R` | E/T |
| FM-005 | Reject | 複数行の `/* ... */` 内にのみ launch | `VE`、CLI は `CLI-R` | E/T |
| FM-006 | Reject | 文字列リテラル内にのみ `<<<` または完全な launch | `VE`、CLI は `CLI-R` | E/T |
| FM-007 | Success | 有効な launch 1件とコメント・文字列内の偽 launch が共存 | 実行コードの1件だけ置換。コメント・文字列を保持 | E |
| FM-008 | Reject | 実行コード中に launch 2件以上 | `VE`、`複数の CUDA launch` | E |
| FM-009 | Reject | カーネル名と launch 名が異なる | `VE`、`launch 名` と不一致を明示 | E |
| FM-010 | Reject | `>>>` 欠落、grid/block 欠落、引数括弧欠落、対応外の launch 指定 | `VE`、不正な launch と明示 | E |
| FM-011 | Reject | 空入力、カーネルなし、複数カーネル、閉じ括弧不足 | `VE`、既存 R-1～R-3 の診断を維持 | T/E |
| FM-012 | Success | 日本語コメント、CRLF、複数行、空白・タブ、コメント内の `{}` や `__global__` | 実コードの境界を正しく抽出。偽の構文を数えない | E |
| FM-013 | Reject | 未閉鎖のブロックコメント・文字列・文字、条件コンパイル、Raw String、継続行 | `VE`、字句解析の失敗原因を明示 | E/T |

### 2 Host-only — Transform／バインディング

| ID | 分類 | シナリオ・入力 | 期待結果・チャネル | テスト |
|---|---|---|---|---|
| FM-014 | Success | `(A, B, C, n)` | ポインタ0、1、2、スカラー3。既存契約維持 | E |
| FM-015 | Success | `(A, B, n, C)` | ポインタ0、1、3、スカラー2 | E |
| FM-016 | Success | `(A, n, B, C)` | ポインタ0、2、3、スカラー1 | E |
| FM-017 | Success | `(n, A, B, C)` | ポインタ1、2、3、スカラー0 | E |
| FM-018 | Success | `(A, B, C)` | ポインタ0、1、2。スカラー転送なし | E |
| FM-019 | Success | `(C)`、`(C,n)`、`(n,C)` | 最小ポインタ構成でも順序・件数が一致 | T/E |
| FM-020 | Success | 異なるポインタ数・宣言順、`const float*` と `float*` の混在 | 識別子、MSL の const、アドレス空間、全スロットが一致 | T/E |
| FM-021 | Reject | launch 実引数の不足・過剰、空要素 | `VE`、引数個数または形式の不一致を明示 | E |
| FM-022 | Reject | ポインタなし、空宣言、(void)、宣言引数の空要素、末尾カンマ、重複名、不正識別子 | `VE`、不正な引数を明示 | T/E |

FM-014～020 では MSL、Host 呼び出し、launcher ヘッダー、launcher 実装を相互照合します。

特に FM-020 は、ポインタ3個とスカラー1個の全24順列、およびスカラーなしの全6順列をパラメータ化します。期待値は元の CUDA 引数列から独立に定義します。

### 3 Host-only — Transform／型境界・符号

| ID | 分類 | シナリオ・入力 | 期待結果・チャネル | テスト |
|---|---|---|---|---|
| FM-023 | Reject | `int n, int m`、3個以上、離れた位置の複数スカラー | 両変換 API で `VE`。既存の `スカラー引数は 1個のみ` を維持 | T/E |
| FM-024 | Reject | `float`、`double`、`unsigned int`、`long`、`short`、`char`、`size_t`、`bool`、未知型のスカラー | 両変換 API で `VE`。未対応型を明示 | T/E |
| FM-025 | Reject | `int*`、`double*`、`void*`、`char*`、未知型ポインタ | `VE`、未対応のポインタ型を明示 | T/E |
| FM-026 | Reject | `float**`、`float***`、配列型、関数ポインタ | `VE`、既存の二重ポインタ・配列診断を維持 | T/E |
| FM-027 | Reject | `volatile`、`__restrict__`、`float *const`、非対応の修飾子表記 | `VE`、修飾子を明示 | T/E |
| FM-028 | Reject | `int&`、`float*&`、`int n=1`、`float *A=nullptr`、宣言末尾の余分なトークン | `VE`。部分一致による受理を禁止 | T/E |
| FM-029 | Success | `if (i < n)`、`if (i < numElements)` | スカラーへの強制 `uint` 変換なし。符号付き比較として成立 | T/E |
| FM-030 | Success | `C[i] = A[i] + offset`、`C[i] = (float)n` | 符号付きスカラーの演算と明示キャストを保持 | T/E |
| FM-031 | Success | `// n`、`/* n */`、`n2`、`numElementsExtra` | コメントと別識別子を変更しない | T |
| FM-032 | Reject | 従来の `__shared__`、`.y/.z`、非対応の組み込み変数使用 | `VE`、既存 R-7～R-9 の診断を維持 | T/E |
| FM-033 | Reject | 正常生成後、同じ出力先で未対応型・launch 0件を再変換 | `VE` または `CLI-R`。既存4ファイルがバイト単位で不変 | E/T |

FM-023～028 は `transpile()` と `transpile_e2e()` の双方で検証します。片方だけの Reject では合格にしません。

### 4 C++ Runtime — `metalDispatch`

エラーコードの分類は以下の通りです。

- 呼び出し側の引数・バインディング・起動条件の不正は `cudaErrorInvalidValue`。
- Metal リソース取得・生成・実行の失敗は `cudaErrorUnknown`。

| ID | 分類 | シナリオ・入力 | 期待結果・チャネル | テスト |
|---|---|---|---|---|
| FM-034 | Reject | `(gridX,blockX)` が `(0,1)`、`(1,0)`、`(0,0)` | `IV`。GPU 起動なし | R |
| FM-035 | Reject | args が null、件数 0・32 以上、不正 kind、Buffer の data が null または size が非 0 | IV。配列外参照なし。31 件は上限内 | R/RD |
| FM-036 | Reject | 配列要素が `nullptr`、未登録のホストアドレス、解放済みポインタ | `IV`。正常バッファも更新されない | RD |
| FM-037 | Reject | スロット重複、負値、範囲外、欠番 | `IV`。不正なバインドを実行しない | R/RD |
| FM-038 | Reject / 境界 | Scalar の data が null、size が 0・4097 以上 | IV。1～4096 バイトはサイズ検査を通過 | R |
| FM-039 | Reject | `metallibPath` または `kernelName` が null・空文字列 | `IV`。クラッシュなし | R |
| FM-040 | Reject | 存在しない `.metallib`、読み込み不能・破損ライブラリ | `UK`。GPU 起動なし | RD |
| FM-041 | Reject | 有効な `.metallib` に存在しない `kernelName` | `UK`。GPU 起動なし | RD |
| FM-042 | Reject | PSO 作成失敗、Device・Queue・CommandBuffer・Encoder の取得失敗、GPU 実行失敗 | `UK`。失敗段階を越えて処理を継続しない | RD |
| FM-043 | 境界 | `blockX = 1`、`L`、`L+1`。`L` は対象 PSO の上限 | 1 と `L` は `OK`、`L+1` は `IV`。超過時は起動なし | RD |
| FM-044 | 状態遷移 | 正常→異常→エラー取得2回→正常、異常の連続実行 | 異常直後に該当エラー、2回目は `cudaSuccess`。再実行でも状態破損なし | R/RD |

### 5 Device-backed — E2E Smoke／数値回帰

| ID | 分類 | シナリオ・入力 | 期待結果・チャネル | テスト |
|---|---|---|---|---|
| FM-045 | Success | FM-014～018 の5構成を生成・コンパイル・実行 | `GPU-OK`。全構成で引数の取り違えなし | D |
| FM-046 | Success | 境界チェックで `n = 0, -5, INT_MIN`。正の grid/block で起動 | `GPU-OK`。出力と保護領域が全要素不変 | D |
| FM-047 | Success | `offset = -3, 0, 3` で `C[i] = A[i] + offset` | `GPU-OK`。全要素が符号付き参照値と一致 | D |
| FM-048 | Success | `n = 1, 255, 256, 257, 1024` と端数スレッドを含む起動 | `GPU-OK`。有効範囲のみ更新し、余剰領域は不変 | D |

---

### 6 Tech Lead 独立反例

| ID | 分類 | シナリオ・入力 | 期待結果・チャネル | テスト |
|---|---|---|---|---|
| FM-049 | Reject | launch 第3引数 1024、第3・4引数 0, stream、カンマ入り dim3 | VE。block に後続引数を取り込まない | E |
| FM-050 | Reject | gridX × blockX が INT_MAX 超過。8388608 × 256、16777216 × 256 | IV。32-bit 積の wrap でも起動せずバッファ不変 | R/RD |
| FM-051 | Reject | 予約プレフィックス `__cuda2metal`、引数とスレッド変数の同名、インデックス計算の複数出現 | 両 API で VE | T/E |
| FM-052 | Success / Reject | 同じ有効ポインタを slot 0 と 1、または 0 と 0 に指定 | 前者は OK / GPU-OK、後者は IV | RD |
| FM-053 | Reject | 非 void の global 関数、device 関数混在。単体 API では別関数・ホスト文・起動記号も対象 | VE。余剰コードを破棄しない | T/E |
| FM-054 | Reject | E2E 入力に CLI 第2引数 out.metal | CLI-R。指定先・既定先とも出力なし | T |

### 7 Host-only — 独立レビュー追補（v1.1）

両 API は `transpile()` と `transpile_e2e()` を指す。識別子とマクロは実コードで判定する。UTF-8 エンコード可能性はコメントを含む入力全体で検査する。

| ID | 分類 | シナリオ・入力 | 期待結果・チャネル | テスト |
|---|---|---|---|---|
| FM-055 | Reject | 孤立サロゲート（`\ud800` 等）を含む入力。正常生成後にカーネルを変更し Host 末尾に不正文字を置く再変換も含む | 両 API で `VE`。書き込み開始前に拒否。新規出力なし、既存4ファイルは切り詰めも部分更新もなくバイト単位で不変 | T/E |
| FM-056 | Reject | launch の起動構成（`1,(2`、`1,2)`、`1,((3),0,stream`、`1,[2` 等）または実引数の括弧不整合。関数・マクロ呼び出しなど丸括弧内部の非独立文 launch | E2E で `VE`、出力なし。括弧の不整合で第3引数以降のカンマを見落とさない | E |
| FM-057 | Reject | 変数名のない `float * __restrict__`、`float * __restrict`、下記の予約語・生成名との識別子衝突 | 両 API で修飾子または予約名・衝突を示す `VE`。`metal_launch_<カーネル名>` の衝突は Host 混在を含む E2E で必須、単体でも拒否可 | T/E |
| FM-058 | Reject | `#include <...>` と `#include "..."` 以外の全ディレクティブ（`#define IGNORE(...)` で launch を包む例、`#undef`、`#pragma`、`#line`、`#error` 等）。include と同じ行の余剰トークン（`#include <stdio.h> k<<<1,1>>>(p);` 等） | 両 API で `VE`、CLI で `CLI-R`。マクロで消える launch や読み飛ばされる余剰コードを許さない | T/E |
| FM-059 | Reject | 行番号・ファイル位置・展開順に依存する組み込みマクロ（`__LINE__`、`__FILE__`、`__COUNTER__` 等） | 両 API で `VE`。`.metal` 切り出しによる値の変化を防ぐ | T/E |
| FM-060 | Reject | E2E の `stem` が空文字、`.`、`..`、パス区切りを含む値（`../adjacent`、`sub/name`、`sub\name` 等）、制御文字・NUL を含む値 | 書き込み前に `VE`。`output_dir` 自体も含め、出力先とその親にファイル・ディレクトリを一切作成しない | E |
| FM-061 | Boundary / Reject | ポインタのみ、または末尾1個が `int` のカーネル引数総数が31個と32個 | 両 API に `kMetalMaxBufferSlots` を適用。31個は成功しスロット0～30を保持。32個以上は `VE` | T/E |

FM-057 はカーネル名・仮引数名に C/C++ 予約語を認めない。スレッドインデックス変数名は FM-065 で扱う。これらの予約語に加え、次の識別子も FM-057 の拒否対象とする。

- 拡張修飾子は `__restrict__`、`__restrict`、`restrict`。
- MSL の予約語・アドレス空間・組み込み型名等は `kernel`、`device`、`constant`、`thread`、`threadgroup`、`threadgroup_imageblock`、`ray_data`、`object_data`、`sampler`、`metal`、`uint`、`ushort`、`uchar`、`ulong`、`half`、`bfloat`。
- グルー内部名は `metalDispatch`、`MetalArgDesc`、`MetalArgKind`、`kMetalMaxBufferSlots`、`kMetalMaxScalarBytes`、`METALLIB_PATH` および当該カーネルの `metal_launch_<カーネル名>`。

### 8 Host-only — 再独立レビュー追補（v1.2）

| ID | 分類 | シナリオ・入力 | 期待結果・チャネル | テスト |
|---|---|---|---|---|
| FM-062 | Reject / 境界 | ソース全体の NUL または制御文字（U+0000～U+001F、U+007F～U+009F）。コメント・リテラル内、唯一の launch を囲む `\x00#if 0` と `\x00#endif` も含む | 書き込み前に両 API で `VE`、単体・混在 CLI で `CLI-R`。標準空白（空白、`\t`、`\n`、`\r`、`\f`、`\v`）は許容 | T/E |
| FM-063 | Success / Reject | 単体・混在 CLI の標準出力が非 UTF-8（`PYTHONIOENCODING=ascii:strict`）。別途、出力先が下記のリンクまたは直下から逸脱するパス | 正常入力は表示時に失敗せず終了0、単体1ファイル・混在4ファイルを生成。不正な出力先は E2E で `VE`、CLI で `CLI-R`。全出力とリンク先を保護 | T/E |
| FM-064 | Reject | `k<<<<1,1>>>(p);`、`k<<<1,1>>>>(p);` 等の過剰な区切り記号。起動構成または実引数の実コードに `;`、`<<<`、`>>>` が混入（`k<<<1,1>>>(p;);`、`k<<<1,1>>>(p>>>);` 等） | E2E で不正な launch を示す `VE`。括弧と引数個数が合っていても出力しない | E |
| FM-065 | Reject | `int <var> = blockDim.x * blockIdx.x + threadIdx.x;` の変数名が C/C++ 予約語（`class`、`for` 等）。またはカーネル実コードの `warpSize`、`__syncthreads`、`__syncwarp`、`__threadfence`、`__threadfence_block`、`__threadfence_system` | 両 API で予約名または未対応の組み込み・同期命令を示す `VE`。コメント・リテラル内や別識別子の部分一致は対象外 | T/E |

FM-063（OQ-1）では、次の条件を**最初の書き込み前**に検査する。

- 単体 CLI の出力ファイル（既定・明示指定）、E2E の `output_dir` 自体、直下の `<stem>.metal`、`<stem>_host.cpp`、`metal_launchers.h`、`metal_launchers.cpp` のいずれか自体がシンボリックリンクなら拒否する。リンク先が同じディレクトリ内でも、未作成でも拒否し、リンクとリンク先の作成・変更・置換を行わない。
- E2E の各ファイルの解決先は `output_dir.resolve()` の直下に限る。解決前の対象自体の `is_symlink()` も検査する。macOS の `/var` や `/tmp` のように祖先にリンクがある通常の出力先は許容する。

## 対象外・前提境界

再独立レビューの指摘（一般構文部分および OQ-2 後半）は以下の裁定に従う。後段のコンパイルで拒否されるこれらの入力を Python が事前に拒否しないことは、以後の独立レビューで差し戻し事由としない。

- 一般 C++ 文・式の構文検査は `clang++` / `xcrun metal` が担う。一般ローカル宣言の予約語構文エラー（`int for = 2;` 等）と launch 実引数内の一般演算子構文エラーは対象外。FM-064 の区切り記号と FM-065 のインデックス宣言・未対応 CUDA 組み込みは明示拒否する。
- Phase 5 のスカラー値引数は MSL の読み取り専用 `constant T&`（現段階では `constant int&`）に変換する。仮引数の変更（`++n;`、`n = 1;` 等）は非対応で、MSL コンパイラが書き込みを拒否する。Python では左辺値の代入解析を行わない。
- Clang AST 移行と CUDA/C++ 全構文解析は Phase 6 以降の範囲。OS 書き込み途中の障害注入、PSO キャッシュ、非同期 dispatch、マルチスレッド対応も対象外。複数スカラーや float スカラーの成功は Phase 5-2 に送り、今回は明示拒否する。

## 実行・集計（OQ-10）

共有入力と期待値は `tests/fixtures/phase5_1/contract.py`、実機用シェーダーと数値テスト雛形は同ディレクトリの `dispatch.metal` と `smoke.cu` に置く。RD は `tests/CMakeLists.txt` で CTest に登録する。

- T/E は Host-only。R は macOS の Runtime テスト。RD/D は Apple Silicon 実機で `CUDA2METAL_RUN_DEVICE_TESTS=1` を設定する。Metal デバイス・xcrun・Metal コンパイラ等の不足は理由付き SKIP。前提成立後のビルド・実行・数値不一致は FAIL。
- D の検出数は `smoke_cases()` 17件と `test_generated_e2e_binary_runs_vector_add` 1件の計18件。別途、既存サンプル `examples/cuda/vector_add_main.cu` はデバイス不在時に終了コード77（CTest の `SKIP_RETURN_CODE 77`）を返し、戻り値と数値を NDEBUG に依存せず検査する。
- 追補した欠陥は修正前の失敗と修正後の成功を確認してから閉じる。
- D はケース別に `.local/transpiled/phase5_1/` と `.local/build/phase5_1/` を使う。生成した MSL を metal、metallib で処理し、C++17 の Host・glue・Runtime と実行する。CUDA 戻り値と起動直後のエラー、終了コード、全入力・出力・番兵を確認する。非対称の差で順序を識別し、正の起動次元で負数・ゼロと正数の対照を取る。NDEBUG でも NaN / Inf を含む不一致を検出する。
- PASS、FAIL、SKIP、未実行、ACCEPTED を分離する。未実装を SKIP に含めない。実装後に独立レビューし、必須全件 PASS、重大欠陥・未決事項0件で完了判定に進む。
