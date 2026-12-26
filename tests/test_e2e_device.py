"""Phase 5-1 / 5-2 Device-backed Smoke。生成物と実行ファイルはケース間で共有しない。"""
import os
import platform
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.transpile import transpile_e2e
from tests.fixtures.phase5_2 import contract as p52
from tests.fixtures.phase5_2.smoke import smoke_cases as scalar_smoke_cases
from tests.fixtures.phase5_1.contract import DECL, ROOT, cases, workspace

BUILD = ROOT / ".local/build/phase5_1"
CACHE = ROOT / ".local/cache/phase5_1"
FIXTURE = ROOT / "tests/fixtures/phase5_1/smoke.cu"
FRAMEWORKS = ("-framework", "Metal", "-framework", "Foundation", "-framework", "QuartzCore")


def smoke_cases():
    # FM-045。非対称演算で入力の入れ替わりを識別する。
    for order in ("ABCn", "ABnC", "AnBC", "nABC", "ABC"):
        yield "045_" + order, order, 5
    # FM-046。負数でも正の起動次元で同じカーネルの正数対照を取る。
    for n in (0, -5, -2147483648, 5):
        yield "046_" + str(n).replace("-", "neg"), "AnBC", n
    # FM-047
    for offset in (-3, 0, 3):
        yield "047_" + str(offset).replace("-", "neg"), "AoC", offset
    # FM-048
    for n in (1, 255, 256, 257, 1024):
        yield f"048_{n}", "ABCn", n


def smoke_source(order, value):
    decl = dict(DECL, o="int offset")
    body = "C[i] = A[i] - B[i];"
    expected = "9 + 2 * j"
    if "n" in order:
        body = "if (i < n) " + body
        expected = "j < value ? 9 + 2 * j : -8192.0f"
    elif "o" in order:
        body = "C[i] = A[i] + offset;"
        expected = "10 + 3 * j + value"
    if "n" not in order:
        expected = f"j < grid * block ? {expected} : -8192.0f"
    source = FIXTURE.read_text(encoding="utf-8")
    for name, content in {
        "PARAMS": ", ".join(decl[k] for k in order),
        "ACTUAL": ", ".join("value" if k in "no" else "d" + k for k in order),
        "BODY": body,
        "EXPECTED": expected,
        "VALUE": str(value),
        "GRID": str((value + 255) // 256 if value > 0 and "n" in order else 2),
    }.items():
        source = source.replace("@" + name + "@", content)
    return source


def vector_add_source():
    # FM-045 の既存サンプル回帰。元のファイルは変えず検証部分を強化する。
    source = (ROOT / "examples/cuda/vector_add_main.cu").read_text(encoding="utf-8")
    assertion = "assert(fabsf(h_C[i] - expected) < 1e-5f);"
    if assertion not in source:
        raise AssertionError("サンプルの数値検査を確認してください")
    source = source.replace(assertion, "if (!std::isfinite(h_C[i]) || h_C[i] != expected) return 1;")
    source = re.sub(r"^    (cuda(?:Malloc|Memcpy|Free)\(.*\));$",
                    r"    if (\1 != cudaSuccess) return 1;", source, flags=re.M)
    return source.replace("d_C, numElements);", "d_C, numElements);\n    if (cudaGetLastError() != cudaSuccess) return 1;")


@unittest.skipUnless(os.getenv("CUDA2METAL_RUN_DEVICE_TESTS") == "1",
                     "実機検証には CUDA2METAL_RUN_DEVICE_TESTS=1 が必要です")
class DeviceBuild(unittest.TestCase):
    build_root = BUILD
    cache = CACHE
    workspace = staticmethod(workspace)

    @classmethod
    def run_cmd(cls, *args, **kwargs):
        result = subprocess.run(args, cwd=cls.build, text=True, capture_output=True,
                                env=cls.env, **kwargs)
        if result.returncode:
            raise AssertionError(f"{args}\n{result.stdout}\n{result.stderr}")
        return result.stdout

    @classmethod
    def setUpClass(cls):
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise unittest.SkipTest("Apple Silicon macOS が必要です")
        if not shutil.which("xcrun"):
            raise unittest.SkipTest("xcrun がありません")
        cls.build_root.mkdir(parents=True, exist_ok=True)
        cls.cache.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=cls.build_root)
        cls.addClassCleanup(temp.cleanup)
        cls.build = Path(temp.name)
        cls.env = dict(os.environ, TMPDIR=temp.name, CLANG_MODULE_CACHE_PATH=str(cls.cache))
        for tool in ("metal", "metallib", "clang++"):
            if subprocess.run(["xcrun", "-sdk", "macosx", "--find", tool], cwd=cls.build,
                              capture_output=True, env=cls.env).returncode:
                raise unittest.SkipTest(f"{tool} がありません")
        # Runtime の不具合を SKIP にしないよう、Metal 自体で利用可否を調べる。
        cls.compiler = ("xcrun", "-sdk", "macosx", "clang++", "-std=c++17", "-DNDEBUG",
                        "-I", ROOT / "include")
        cls.run_cmd(*cls.compiler, "-x", "objective-c++", "-", *FRAMEWORKS, "-o", "probe",
                    input="#import <Metal/Metal.h>\nint main(){return MTLCreateSystemDefaultDevice()?0:77;}")
        probe = subprocess.run([cls.build / "probe"], cwd=cls.build, env=cls.env)
        if probe.returncode == 77:
            raise unittest.SkipTest("Metal デバイスなし")
        probe.check_returncode()
        cls.run_cmd(*cls.compiler, "-x", "objective-c++", "-I", ROOT / "third_party/metal-cpp",
                    "-c", ROOT / "src/runtime/cuda_runtime.cpp", "-o", "runtime.o")

    def compile_and_run(self, source, assignment=None):
        build = self.build / self._testMethodName
        build.mkdir()
        air, lib, binary = build / "case.air", build / "case.metallib", build / "smoke"
        with self.workspace() as tmp:
            out = Path(tmp)
            transpile_e2e(source, "sample", out)
            self.assertEqual({p.name for p in out.iterdir()},
                             {"sample.metal", "sample_host.cpp", "metal_launchers.h", "metal_launchers.cpp"})
            command = ("xcrun", "-sdk", "macosx", "metal", f"-fmodules-cache-path={self.cache / 'metal'}",
                       "-c", out / "sample.metal", "-o", air)
            if assignment:
                # FM-095。別の構文エラーやツール異常による非0終了は合格にしない。
                result = subprocess.run(command, cwd=build, env=self.env, text=True, capture_output=True)
                self.assertGreater(result.returncode, 0)
                self.assertIn(assignment, result.stderr)
                self.assertRegex(result.stderr, r"(?i)error:.*(?:const|read.only|assign|increment|modifiable)")
                return
            self.run_cmd(*command)
            self.run_cmd("xcrun", "-sdk", "macosx", "metallib", air, "-o", lib)
            self.run_cmd(*self.compiler, f'-DMETALLIB_PATH="{lib}"', out / "sample_host.cpp",
                         out / "metal_launchers.cpp", "runtime.o", *FRAMEWORKS, "-o", binary)
            self.assertIn("全要素PASS", self.run_cmd(binary))


@cases(smoke_cases())
class E2EDeviceSmokeTests(DeviceBuild):
    def check_case(self, order, value):
        self.compile_and_run(smoke_source(order, value))

    def test_generated_e2e_binary_runs_vector_add(self):
        self.compile_and_run(vector_add_source())


@cases(scalar_smoke_cases())
class ScalarDeviceSmokeTests(DeviceBuild):
    build_root = ROOT / ".local/build/phase5_2"
    cache = ROOT / ".local/cache/phase5_2"
    workspace = staticmethod(p52.workspace)

    def check_case(self, source, assignment=None):
        self.compile_and_run(source, assignment)
