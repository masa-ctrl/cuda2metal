import os
import shutil
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

from scripts.transpile import transpile
from tests.fixtures.phase5_2 import contract as p52
from tests.fixtures.phase5_1.contract import (
    CONTROL_ERROR, DECL, DIRECTIVE_ERROR, FAKES, INDEX, LAUNCH, LINK_ERROR, OUTPUTS,
    ROOT, STANDARD_SPACE, cases, check_signed, check_slots, compact, control_sources,
    hidden_launch, ignored_launch, invalid_directives, invalid_kernels, kernel,
    mixed, orders, snapshot, workspace,
)


@cases(invalid_kernels())
class KernelRejectTests(unittest.TestCase):
    def check_case(self, source, launch, reason):
        with self.assertRaisesRegex(ValueError, reason, msg=source):
            transpile(source)


@cases(orders())
class KernelOrderTests(unittest.TestCase):
    def check_case(self, order):
        metal = transpile(kernel(", ".join(DECL[name] for name in order)))
        check_slots(self, metal, order)


@cases([("053_" + str(i), extra) for i, extra in enumerate(
    ("void f() {}", "int main() {}", "int x;", "k<<<1,1>>>(C);", "<<<", ">>>")
)])
class ExtraCodeTests(unittest.TestCase):
    # FM-053
    def check_case(self, extra):
        with self.assertRaisesRegex(ValueError, r"\S"):
            transpile(kernel() + extra)


class TranspileFunctionTests(unittest.TestCase):
    def test_fm_062_standard_space(self):
        check_signed(self, transpile(kernel(body=STANDARD_SPACE + INDEX)))

    def test_fm_065_only_code_tokens(self):
        body = INDEX + """
        // warpSize __syncthreads() __syncwarp()
        /* __threadfence() __threadfence_block() __threadfence_system() */
        int warpSizeHint = 1;
        for (int j = 0; j < warpSizeHint; ++j) C[i] = j;
        """
        self.assertIn("j<warpSizeHint", compact(transpile(kernel(body=body))))

    # FM-029、FM-030、FM-031
    def test_signed_offset_and_identifiers(self):
        body = INDEX.replace("int i", "int pos") + """
        // offset
        /* offset */
        C[pos] = A[pos] + offset;
        """
        result = transpile(kernel("const float* A, float* C, int offset", body))
        check_signed(self, result, "pos")
        self.assertIn("C[pos]=A[pos]+offset;", compact(result))
        self.assertIn("// offset", result)
        self.assertIn("/* offset */", result)

    def test_preserves_comments_and_identifiers(self):
        body = INDEX + """
        // n
        /* n */
        int n2 = n;
        int numElementsExtra = n2;
        if (i < n) C[i] = (float)n;
        """
        result = transpile(kernel("float* C, int n", body))
        for fragment in ("// n", "/* n */", "int n2 = n;", "int numElementsExtra = n2;",
                         "if (i < n)", "(float)n;"):
            self.assertIn(fragment, result)

    def test_transpile_vector_add_contract(self) -> None:
        source = textwrap.dedent(
            """\
            __global__ void vectorAdd(const float *A, const float *B, float *C, int numElements) {
                int i = blockDim.x * blockIdx.x + threadIdx.x;
                if (i < numElements) {
                    C[i] = A[i] + B[i];
                }
            }
            """
        )

        result = transpile(source)

        self.assertIn("kernel void vectorAdd(", result)
        self.assertIn("device const float* A [[buffer(0)]]", result)
        self.assertIn("device const float* B [[buffer(1)]]", result)
        self.assertIn("device float* C [[buffer(2)]]", result)
        self.assertIn("constant int& numElements [[buffer(3)]]", result)
        check_signed(self, result)
        self.assertNotIn("blockDim.x * blockIdx.x + threadIdx.x", result)
        self.assertIn("if (i < numElements)", result)

    def test_transpile_preserves_signed_scalar_and_comments(self) -> None:
        source = textwrap.dedent(
            """\
            __global__ void vectorAdd(float *C, int numElements) {
                int i = blockDim.x * blockIdx.x + threadIdx.x;
                // numElements の符号を保持
                if (i < numElements) {
                    C[i] = (float)numElements;
                }
            }
            """
        )

        result = transpile(source)

        self.assertIn("// numElements の符号を保持", result)
        self.assertIn("if (i < numElements)", result)
        self.assertIn("C[i] = (float)numElements;", result)

    def test_transpile_raises_when_kernel_missing(self) -> None:
        source = "void helper(float *A) { A[0] = 1.0f; }"
        with self.assertRaisesRegex(ValueError, "__global__ void カーネル関数が見つかりません"):
            transpile(source)

    def test_transpile_raises_when_body_braces_are_unbalanced(self) -> None:
        source = "__global__ void broken(float *A) { if (A[0] > 0) { A[0] = 1.0f; }"
        with self.assertRaisesRegex(ValueError, "ブロックが正しく閉じられていません"):
            transpile(source)

    def test_transpile_raises_on_double_pointer_argument(self) -> None:
        source = "__global__ void broken(float **A) { }"
        with self.assertRaisesRegex(ValueError, "ポインタ引数のパースに失敗しました"):
            transpile(source)

    def test_transpile_rejects_multiple_kernels(self) -> None:
        source = textwrap.dedent(
            """\
            __global__ void first(float *A) { }
            __global__ void second(float *B) { }
            """
        )
        with self.assertRaisesRegex(ValueError, "複数の __global__ void カーネル"):
            transpile(source)

    def test_transpile_rejects_2d_array_argument(self) -> None:
        source = "__global__ void broken(float a[2][2]) { }"
        with self.assertRaisesRegex(ValueError, "未対応の引数"):
            transpile(source)

    def test_transpile_rejects_unsigned_int_scalar(self) -> None:
        source = "__global__ void broken(unsigned int n) { }"
        with self.assertRaisesRegex(ValueError, "未対応の引数"):
            transpile(source)

    def test_transpile_rejects_non_contract_thread_index(self) -> None:
        source = "__global__ void broken(float *A) { int i = blockIdx.y * blockDim.x + threadIdx.x; }"
        with self.assertRaisesRegex(ValueError, "1次元スレッドインデックス"):
            transpile(source)

    def test_transpile_rejects_shared_memory_qualifier(self) -> None:
        source = "__global__ void broken(float *A) { __shared__ float s[16]; }"
        with self.assertRaisesRegex(ValueError, "__shared__"):
            transpile(source)


class CliWorkspace(unittest.TestCase):
    def setUp(self):
        # CLI は __file__ 基準で出力するので、既存の glue に触れないよう隔離する。
        temp = workspace()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        shutil.copytree(ROOT / "scripts", self.root / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
        self.output = self.root / ".local" / "transpiled"
        self.source = self.root / "mix.cu"

    def run_cli(self, *args: str, io_encoding="utf-8") -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-B", str(self.root / "scripts" / "transpile.py"), *args],
            cwd=self.root,
            env={**os.environ, "PYTHONIOENCODING": io_encoding},
            encoding="utf-8",
            capture_output=True,
            check=False,
        )

    def check_reject(self, source, *extra, reason=None):
        self.source.write_text(source, encoding="utf-8")
        before = snapshot(self.root)
        result = self.run_cli(str(self.source), *extra)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertRegex(result.stderr, r"変換エラー[：: ]+\S")
        if reason is not None:
            self.assertRegex(result.stderr, reason)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNotIn("変換完了", result.stdout)
        self.assertEqual(snapshot(self.root), before)


@cases((label, source, CONTROL_ERROR) for label, source in control_sources())
@cases(invalid_directives(with_host=True))
class TranspileCliTests(CliWorkspace):
    def test_cli_fails_without_arguments(self) -> None:
        completed = self.run_cli()
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("使い方:", completed.stderr)

    def test_cli_fails_for_missing_input_file(self) -> None:
        completed = self.run_cli("does-not-exist.cu")
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("入力ファイルが見つかりません", completed.stderr)

    def test_cli_writes_default_output_path(self) -> None:
        with workspace() as tmpdir:
            input_path = Path(tmpdir) / "sample_kernel.cu"
            input_path.write_text(
                textwrap.dedent(
                    """\
                    __global__ void sample(float *A, int n) {
                        int i = blockDim.x * blockIdx.x + threadIdx.x;
                        if (i < n) {
                            A[i] = (float)n;
                        }
                    }
                    """
                ),
                encoding="utf-8",
            )

            default_output = self.output / "sample_kernel.metal"

            completed = self.run_cli(str(input_path))

            self.assertEqual(completed.returncode, 0, msg=completed.stderr)
            self.assertTrue(default_output.exists())
            result = default_output.read_text(encoding="utf-8")
            self.assertIn("kernel void sample(", result)
            self.assertIn("constant int& n [[buffer(1)]]", result)
            check_signed(self, result)

    def test_kernel_only_without_launch(self):
        # FM-002。起動記号・CUDA 組み込み名を含む説明コメントも有効な入力。
        self.source.write_bytes((ROOT / "examples/cuda/vector_add.cu").read_bytes())
        metal = transpile(self.source.read_text(encoding="utf-8"))
        self.assertIn("kernel void vectorAdd(", metal)

    def test_cli_kernel_only_example(self):
        self.source.write_bytes((ROOT / "examples/cuda/vector_add.cu").read_bytes())
        result = self.run_cli(str(self.source))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(snapshot(self.output)), {Path("mix.metal")})
        self.assertIn("kernel void vectorAdd(", (self.output / "mix.metal").read_text())

    def test_cli_kernel_only_with_include(self):
        source = "#include <cuda_runtime.h>\n" + kernel(body=INDEX + "\n// <<<grid,block>>>")
        self.source.write_text(source, encoding="utf-8")
        result = self.run_cli(str(self.source))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(snapshot(self.output)), {Path("mix.metal")})

    def check_case(self, source, reason=DIRECTIVE_ERROR):
        # FM-058、FM-062。単体・混在ともにファイル生成前に原因を報告する。
        self.check_reject(source, reason=reason)

    def test_fm_062_hidden_launch(self):
        self.seed_outputs()
        self.check_reject(hidden_launch(), reason=CONTROL_ERROR)

    def test_fm_062_host_literal(self):
        self.check_reject(mixed(kernel(), 'const char *s = "a\x85b";\n' + LAUNCH),
                          reason=CONTROL_ERROR)

    def test_fm_062_standard_space(self):
        self.source.write_text(kernel(body=STANDARD_SPACE + INDEX), encoding="utf-8")
        result = self.run_cli(str(self.source))
        self.assertEqual(result.returncode, 0, result.stderr)
        check_signed(self, (self.output / "mix.metal").read_text(encoding="utf-8"))

    def check_ascii_cli(self, source, outputs):
        self.source.write_text(source, encoding="utf-8")
        result = self.run_cli(str(self.source), io_encoding="ascii:strict")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("UnicodeEncodeError", result.stderr)
        files = snapshot(self.output)
        self.assertEqual(set(files), set(map(Path, outputs)))
        metal = files[Path("mix.metal")].decode("utf-8")
        self.assertIn("// 日本語", metal)
        check_signed(self, metal)
        for name in outputs[1:]:
            self.assertIn("metal_launch_k(", compact(files[Path(name)].decode("utf-8")))

    def test_fm_063_ascii_single(self):
        self.check_ascii_cli(kernel(body=INDEX + "\n// 日本語"), ("mix.metal",))

    def test_fm_063_ascii_mixed(self):
        self.check_ascii_cli(mixed(kernel(body=INDEX + "\n// 日本語")), OUTPUTS)

    def test_fm_063_single_default_link(self):
        self.output.mkdir(parents=True)
        (self.output / "mix.metal").symlink_to(self.root / "absent")
        self.check_reject(kernel(), reason=LINK_ERROR)

    def test_fm_063_single_explicit_link(self):
        neighbor = self.root / "neighbor"
        neighbor.write_bytes(b"keep")
        path = self.root / "out.metal"
        path.symlink_to(neighbor)
        self.check_reject(kernel(), str(path), reason=LINK_ERROR)

    def test_fm_063_single_parent_link(self):
        parent = self.root / "alias"
        self.output.parent.mkdir()
        parent.symlink_to(self.output.parent, target_is_directory=True)
        self.source.write_text(kernel(), encoding="utf-8")
        result = self.run_cli(str(self.source), str(parent / "out.metal"))
        self.assertEqual(result.returncode, 0, result.stderr)
        check_signed(self, (self.output.parent / "out.metal").read_text(encoding="utf-8"))

    def test_fm_063_mixed_output_link(self):
        self.output.mkdir(parents=True)
        (self.output / "metal_launchers.cpp").symlink_to("../neighbor")
        self.check_reject(mixed(kernel()), reason=LINK_ERROR)

    def test_fm_063_mixed_directory_link(self):
        self.output.parent.mkdir()
        neighbor = self.root / "neighbor"
        neighbor.mkdir()
        self.output.symlink_to(neighbor, target_is_directory=True)
        self.check_reject(mixed(kernel()), reason=LINK_ERROR)

    def test_fm_058_macro_wraps_launch(self):
        self.check_reject(ignored_launch(), reason=DIRECTIVE_ERROR)

    # FM-003～FM-006
    def test_cli_no_launch(self):
        self.check_reject(mixed(kernel(), ""))

    def test_cli_line_comment(self):
        self.check_reject(mixed(kernel(), FAKES["004_line"]))

    def test_cli_block_comment(self):
        self.check_reject(mixed(kernel(), FAKES["005_block"]))

    def test_cli_literal(self):
        self.check_reject(mixed(kernel(), FAKES["006_literal"]))

    def test_cli_rejects_second_argument(self):
        # FM-054
        self.check_reject(mixed(kernel()), str(self.root / "out.metal"))

    def seed_outputs(self):
        # FM-033
        self.source.write_text(mixed(kernel()), encoding="utf-8")
        result = self.run_cli(str(self.source))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(snapshot(self.output)), 4)

    def test_reject_preserves_existing_outputs_type(self):
        self.seed_outputs()
        self.check_reject(mixed(kernel("double* C")))

    def test_reject_preserves_existing_outputs_launch(self):
        self.seed_outputs()
        self.check_reject(mixed(kernel(), ""))

    def test_reject_preserves_existing_single_output(self):
        output = self.root / "old.metal"
        output.write_bytes(bytes(range(256)))
        self.check_reject(kernel("double* C"), str(output))

    def test_reject_does_not_create_single_output_directory(self):
        self.check_reject(kernel("double* C"), str(self.root / "new" / "out.metal"))


@cases(p52.bindings())
class ScalarKernelTests(unittest.TestCase):
    def check_case(self, sample):
        p52.check_metal(self, sample, transpile(sample.source(False)))


@cases(p52.lexical_rejections(False))
@cases(p52.builtin_rejections(False))
@cases(p52.rejects(False))
class ScalarKernelRejectTests(unittest.TestCase):
    def check_case(self, source, reason):
        with self.assertRaisesRegex(ValueError, reason) as error:
            transpile(source)
        self.assertNotRegex(str(error.exception), p52.OBSOLETE)


def scalar_cli_cases():
    for host in (False, True):
        suffix = "_e2e" if host else "_single"
        for label, sample in p52.extract_cases():
            yield label + suffix, host, "extract", sample
        for label, source, reason in p52.overflow(host):
            yield label + suffix, host, "reject", source, reason
        for label, source, reason in p52.lexical_rejections(host):
            yield label + suffix, host, "reject", source, reason
            yield label + "_existing" + suffix, host, "existing", source, reason
        for label, source, reason in p52.transitions(host):
            yield label + suffix, host, "transition", source, reason
        for name in OUTPUTS if host else OUTPUTS[:1]:
            yield "085_link_" + name.replace(".", "_") + suffix, host, "link", name
            yield "099_dir_" + name.replace(".", "_") + suffix, host, "dir", name


@cases(scalar_cli_cases())
class ScalarCliTests(CliWorkspace):
    def generate(self, sample, host):
        source = sample.source(host).encode()
        self.source.write_bytes(source)
        result = self.run_cli(str(self.source))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.source.read_bytes(), source)
        self.assertEqual(set(snapshot(self.output)), set(map(Path, OUTPUTS if host else OUTPUTS[:1])))
        p52.check_metal(self, sample, (self.output / "mix.metal").read_text())
        if host:
            self.assertNotIn("__global__", (self.output / "mix_host.cpp").read_text())

    def check_case(self, host, action, value, reason=None):
        if action == "extract":
            self.generate(value, host)
        elif action == "reject":
            self.check_reject(value, reason=reason)
        elif action == "existing":
            self.output.mkdir(parents=True)
            for name in OUTPUTS if host else OUTPUTS[:1]:
                (self.output / name).write_bytes(b"keep\x00")
            self.check_reject(value, reason=reason)
        elif action == "dir":
            p52.obstruct(self.output, value, host)
            self.check_reject(mixed(kernel()) if host else kernel(), reason=p52.DIR_ERROR)
        elif action == "link":
            self.output.mkdir(parents=True)
            target = self.root / "neighbor"
            target.write_bytes(b"keep")
            (self.output / value).symlink_to(target)
            self.check_reject(p52.Sample(p52.MIX).source(host), reason=LINK_ERROR)
        else:
            self.check_reject(value, reason=reason)
            self.generate(p52.Sample((p52.C, p52.N)), host)
            self.check_reject(value, reason=reason)
            self.generate(p52.Sample((p52.ALPHA, p52.C, p52.BETA)), host)


@cases(p52.output_obstacles(("out.metal",)))
class CliEffectivePathTests(CliWorkspace):
    def test_fm_102_overwrite_input(self):
        self.source = self.root / "source.cu"
        self.check_reject(kernel(), "missing/../source.cu",
                          reason=r"(?i)同じ|同一|上書き|same file|overwrite")

    def check_case(self, name, kind, reason):
        with p52.output_obstacle(self.root / name, kind):
            self.check_reject(kernel(), "missing/../" + name, reason=reason)

    def test_fm_102_parent_file(self):
        (self.root / "out").write_bytes(b"keep")
        self.check_reject(kernel(), "a/b/../../out/k.metal", reason=p52.PATH_CONFLICT)

    def test_fm_102_ancestor_file(self):
        (self.root / "out").write_bytes(b"keep")
        self.check_reject(kernel(), "missing/../out/sub/k.metal", reason=p52.PATH_CONFLICT)


if __name__ == "__main__":
    unittest.main()
