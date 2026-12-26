# Security Policy

[English](#english) | [日本語](#日本語)

## English

### Supported versions

Only the latest state of the `main` branch is maintained. This is an experimental project without a guaranteed response time.

### Reporting a vulnerability

Please do not put the details in a public issue.

1. If the repository's **Security** tab shows **Report a vulnerability**, use it. The report stays private between you and the maintainer.
2. If that button is not available, open an issue that only asks for a private contact. Do not include the details, a proof of concept or affected paths.

Useful information for the private report: the version or commit, the smallest input that triggers the problem, what happened and what you expected.

A wrong calculation result without a security impact is an ordinary bug. Report it in a public issue.

### Before you run untrusted code

- **The transpiler is not a sandbox.** Host code in a `.cu` file is copied into the generated C++. Building and running it means running that author's code with your permissions.
- Being accepted by the transpiler says nothing about safety. Read untrusted `.cu` files before you build them.
- `cudaMemcpy` does not check buffer sizes, and kernels are not checked for out-of-range access.
- When you name an output file, end the path with a file name. A trailing `/` or `/.` can overwrite an existing file, as described in the [README](README.md#known-limitations).

---

## 日本語

### 対象の版

保守の対象は、`main` ブランチの最新の状態だけである。実験的なプロジェクトであり、対応までの時間は保証しない。

### 脆弱性の報告

詳細を公開の Issue に書かないこと。

1. リポジトリの **Security** タブに **Report a vulnerability** が表示される場合は、それを使う。内容は報告者とメンテナーだけに非公開で共有される。
2. ボタンがない場合は、非公開の連絡方法を尋ねるだけの Issue を作る。詳細、実証コード、影響するパスは書かない。

非公開の報告には、版またはコミット、再現できる最小の入力、実際の動作、期待した動作を書いてもらえると助かる。

安全性に影響しない計算結果の誤りは、通常の不具合である。公開の Issue で報告してほしい。

### 信頼できないコードを動かす前に

- **トランスパイラはサンドボックスではない。** `.cu` のホストコードは、生成される C++ にそのまま入る。ビルドして実行すると、その作者のコードを自分の権限で動かすことになる。
- トランスパイラを通ったことは、安全であることを意味しない。信頼できない `.cu` は、ビルドの前に内容を読むこと。
- `cudaMemcpy` はバッファのサイズを検査せず、カーネルの範囲外アクセスも検査しない。
- 出力先を指定するときは、パスの末尾をファイル名にする。末尾の `/` や `/.` は、[README](README.md#既知の制限) に書いたとおり、既存のファイルを上書きすることがある。
