#!/usr/bin/env python3
"""Host-only テストを実行する（CI 用の入口）。

承認済みのテストは編集できないため、Windows で実行できないケースはここで suite から
外す。外した件数は別に表示し、PASS には含めない。
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOST_MODULES = ("tests.test_transpiler", "tests.test_e2e")
EXPECTED_HOST_TESTS = 2803
FIFO_TESTS = frozenset((
    "tests.test_transpiler.CliEffectivePathTests.test_fm_102_fifo",
    "tests.test_e2e.E2EEffectivePathTests.test_fm_102_fifo",
))


def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


def load(*names):
    return list(flatten(unittest.defaultTestLoader.loadTestsFromNames(names)))


def can_create_symlinks():
    """実際に1つ作って確かめる。Windows では権限または開発者モードが必要になる。"""
    with tempfile.TemporaryDirectory(prefix="c2m-link-") as tmp:
        link = os.path.join(tmp, "link")
        try:
            os.symlink(os.path.join(tmp, "target"), link)
        except OSError:
            return False
        os.unlink(link)
        return True


def needs_symlink(test_id):
    return "OutputLinkTests." in test_id or "_link" in test_id


def main():
    sys.path.insert(0, str(ROOT))

    host = load(*HOST_MODULES)
    if len(host) != EXPECTED_HOST_TESTS:
        print(f"ERROR: loaded {len(host)} Host tests, expected {EXPECTED_HOST_TESTS}", file=sys.stderr)
        return 1

    if os.name == "nt":
        if not hasattr(os, "mkfifo"):
            remaining = [test for test in host if test.id() not in FIFO_TESTS]
            excluded = len(host) - len(remaining)
            if excluded != len(FIFO_TESTS):
                print(f"ERROR: found {excluded} FIFO tests, expected {len(FIFO_TESTS)}", file=sys.stderr)
                return 1
            host = remaining
            print(f"Excluded {excluded} FIFO tests (os.mkfifo unavailable on Windows)")
        if not can_create_symlinks():
            remaining = [test for test in host if not needs_symlink(test.id())]
            skipped = len(host) - len(remaining)
            host = remaining
            print(f"Skipped {skipped} symlink tests (symbolic link privilege unavailable)")

    print(f"Running {len(host)} of {EXPECTED_HOST_TESTS} Host tests", flush=True)
    suite = unittest.TestSuite(host)
    planned = suite.countTestCases()
    result = unittest.TextTestRunner().run(suite)

    for test, reason in result.skipped:
        print(f"ERROR: unexpected skip: {test.id()}: {reason}", file=sys.stderr)
    # 承認済みの除外は実行前に済ませてある。実行中の SKIP は想定外なので失敗にする。
    if not result.wasSuccessful() or result.skipped or result.expectedFailures:
        return 1
    if result.testsRun != planned:
        print(f"ERROR: ran {result.testsRun} tests, planned {planned}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
