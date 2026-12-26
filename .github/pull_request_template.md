## Summary / 概要

<!-- What changes, and why. Link the issue. / 変更の内容と理由。Issue へのリンク。 -->

## Failure Matrix

<!-- FM-xxx IDs added or affected, or "none". / 追加・影響する FM-xxx。なければ「なし」。 -->

## Tests / テスト

SKIP and tests you did not run are not PASS. / SKIP と未実行は PASS に含めない。

| Suite / 対象 | PASS | FAIL | SKIP | Not run / 未実行 |
|---|---:|---:|---:|---:|
| Host and package contracts | | | | |
| CTest | | | | |
| Python Device | | | | |

## Checklist / 確認

- [ ] Unspecified input is rejected, not guessed / 仕様にない入力を推測で通していない
- [ ] No approved test was weakened, skipped or deleted / 承認済みテストを緩和、スキップ、削除していない
- [ ] A regression test fails without the fix / 修正前に失敗する回帰テストがある
- [ ] No personal data or absolute paths / 個人情報と絶対パスを含まない
