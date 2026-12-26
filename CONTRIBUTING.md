# Contributing

[English](#english) | [日本語](#日本語)

## English

Issues and pull requests are welcome in English or Japanese.

### Before you start

- For a typo or a small documentation fix, open a pull request directly.
- For anything that changes conversion, the runtime, the CLI or the tests, open an issue first and agree on the boundary: what passes, what is rejected and what stays a limitation.
- The most valuable report is input that converts without an error but gives a wrong result. Please include the smallest `.cu` file that shows it.
- Do not report vulnerabilities in a public issue. See [SECURITY.md](SECURITY.md).

### Making a change

1. Use Python 3.9 or later and the standard library only. Do not add external packages.
2. Work on a branch, and set a commit email you are happy to publish.
3. Run the Host tests. They need no GPU:

   ```bash
   python3 -B .github/scripts/run_host_tests.py
   ```

4. If you changed the runtime or the generated code, run the device tests on an Apple Silicon Mac as well. The commands are in the [testing guide](docs/TESTING_GUIDE.md). If you have no device, say so in the pull request.
5. Write commit messages in English, following Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).

### Rules for tests

- Reject by default. If a case is not specified, stop with a clear error instead of guessing.
- Do not weaken, skip or delete an approved test to make a change pass. If a test looks wrong, explain why and refer to its `FM-xxx` ID.
- When you fix a defect, add a matrix entry and a regression test that fails without the fix.
- Report skipped and unexecuted tests separately from passing ones.

### Documentation

Public guides contain an English section followed by a Japanese one. If you can write only one language, say so in the pull request. Never include credentials, personal email addresses or absolute paths from your own machine.

---

## 日本語

Issue とプルリクエスト（pull request）は、英語でも日本語でも歓迎する。

### 始める前に

- 誤字や小さな文書の修正は、そのままプルリクエストを送ってよい。
- 変換、ランタイム、CLI、テストを変更する場合は、先に Issue を作り、境界を合意する。通すもの、拒否するもの、制限として残すものを決める。
- 最も価値があるのは、エラーなく変換されるのに結果が誤る入力の報告である。再現できる最小の `.cu` を添えてほしい。
- 脆弱性は公開の Issue に書かない。[SECURITY.md](SECURITY.md) を参照。

### 変更の手順

1. Python 3.9 以上の標準ライブラリだけを使う。外部パッケージは追加しない。
2. ブランチで作業し、公開してよいメールアドレスをコミットに設定する。
3. Host テストを実行する。GPU は不要である。

   ```bash
   python3 -B .github/scripts/run_host_tests.py
   ```

4. ランタイムや生成コードを変更した場合は、Apple Silicon の Mac で実機テストも実行する。コマンドは[テストガイド](docs/TESTING_GUIDE.md)にある。実機がない場合は、プルリクエストにその旨を書く。
5. コミットメッセージは英語で書き、Conventional Commits（`feat:`、`fix:`、`docs:`、`test:`、`chore:`）に従う。

### テストの扱い

- 既定は拒否である。仕様にない入力は、推測で処理せず、明確なエラーで止める。
- 変更を通すために、承認済みのテストを緩めたり、スキップや削除をしたりしない。テストが誤っていると思う場合は、`FM-xxx` の ID と根拠を示す。
- 欠陥を修正するときは、Matrix への追記と、修正前に失敗する回帰テストを加える。
- スキップと未実行は、合格と分けて報告する。

### 文書

公開文書は、英語、日本語の順に並べる。片方の言語でしか書けない場合は、プルリクエストにその旨を書く。認証情報、個人のメールアドレス、自分の環境の絶対パスは書かない。
