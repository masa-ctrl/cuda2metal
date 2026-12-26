import re
import textwrap
import unittest
from pathlib import Path

from scripts.transpile import transpile_e2e
from tests.fixtures.phase5_2 import contract as p52
from tests.fixtures.phase5_1.contract import (
    CONTROL_ERROR, DECL, DIRECTIVE_ERROR, ENCODING_ERROR, FAKES, INDEX, LAUNCH,
    LINK_ERROR, MACRO_ERROR, NAME_ERROR, OUTPUTS, ROOT, STANDARD_SPACE, cases,
    check_signed, check_slots, compact, hidden_launch, ignored_launch,
    invalid_kernels, kernel, mixed, orders, snapshot, workspace,
)

VECTOR_ADD = ROOT / "examples/cuda/vector_add_main.cu"


class E2EExtractTransformTests(unittest.TestCase):
    def transpile_into_tempdir(self, source: str, stem: str = "sample") -> Path:
        tempdir = workspace()
        self.addCleanup(tempdir.cleanup)
        output_dir = Path(tempdir.name)
        transpile_e2e(source, stem, output_dir)
        return output_dir

    def test_extract_generates_four_artifacts(self) -> None:
        source = VECTOR_ADD.read_text(encoding="utf-8")
        output_dir = self.transpile_into_tempdir(source, "vector_add_main")

        self.assertTrue((output_dir / "vector_add_main.metal").exists())
        self.assertTrue((output_dir / "vector_add_main_host.cpp").exists())
        self.assertTrue((output_dir / "metal_launchers.h").exists())
        self.assertTrue((output_dir / "metal_launchers.cpp").exists())

    def test_transform_rewrites_launch_and_injects_header(self) -> None:
        source = VECTOR_ADD.read_text(encoding="utf-8")
        output_dir = self.transpile_into_tempdir(source, "vector_add_main")
        host_cpp = (output_dir / "vector_add_main_host.cpp").read_text(encoding="utf-8")
        non_comment_lines = "\n".join(
            line for line in host_cpp.splitlines() if not line.lstrip().startswith("//")
        )

        self.assertIn('#include "metal_launchers.h"', host_cpp)
        self.assertNotIn("<<<", non_comment_lines)
        self.assertIn("metal_launch_vectorAdd(gridSize, blockSize, d_A, d_B, d_C, numElements);", host_cpp)

    def test_transform_preserves_buffer_binding_contract(self) -> None:
        source = VECTOR_ADD.read_text(encoding="utf-8")
        output_dir = self.transpile_into_tempdir(source, "vector_add_main")
        metal_src = (output_dir / "vector_add_main.metal").read_text(encoding="utf-8")
        launcher_cpp = (output_dir / "metal_launchers.cpp").read_text(encoding="utf-8")

        self.assertIn("device const float* A [[buffer(0)]]", metal_src)
        self.assertIn("device const float* B [[buffer(1)]]", metal_src)
        self.assertIn("device float* C [[buffer(2)]]", metal_src)
        self.assertIn("constant int& numElements [[buffer(3)]]", metal_src)

        check_descriptors(self, launcher_cpp, "vectorAdd", ["A", "B", "C", "numElements"])

    def test_transform_launcher_signature_matches_cuda_argument_order(self) -> None:
        source = VECTOR_ADD.read_text(encoding="utf-8")
        output_dir = self.transpile_into_tempdir(source, "vector_add_main")
        launcher_h = (output_dir / "metal_launchers.h").read_text(encoding="utf-8")

        self.assertIn(
            "void metal_launch_vectorAdd(unsigned int gridX, unsigned int blockX, const float* A, const float* B, float* C, int numElements);",
            launcher_h,
        )

    def test_rejects_multiple_kernels(self) -> None:
        source = textwrap.dedent(
            """\
            __global__ void first(float *A) { }
            __global__ void second(float *B) { }
            int main() { first<<<1, 1>>>(A); }
            """
        )

        with self.assertRaisesRegex(ValueError, "複数の __global__ void カーネル"):
            self.transpile_into_tempdir(source)

    def test_rejects_array_argument(self) -> None:
        source = textwrap.dedent(
            """\
            __global__ void kernel(float a[2][2]) { }
            int main() { kernel<<<1, 1>>>(a); }
            """
        )

        with self.assertRaisesRegex(ValueError, "配列型引数"):
            self.transpile_into_tempdir(source)

    def test_rejects_unsigned_modifier(self) -> None:
        source = textwrap.dedent(
            """\
            __global__ void kernel(float *A, unsigned int n) { }
            int main() { kernel<<<1, 1>>>(A, n); }
            """
        )

        with self.assertRaisesRegex(ValueError, "unsigned 型修飾子"):
            self.transpile_into_tempdir(source)

    def test_rejects_shared_memory(self) -> None:
        source = textwrap.dedent(
            """\
            __global__ void kernel(float *A) { __shared__ float scratch[16]; }
            int main() { kernel<<<1, 1>>>(A); }
            """
        )

        with self.assertRaisesRegex(ValueError, "__shared__"):
            self.transpile_into_tempdir(source)

    def test_rejects_multiple_launches(self) -> None:
        source = textwrap.dedent(
            """\
            __global__ void kernel(float *A) { }
            int main() {
                kernel<<<1, 1>>>(A);
                kernel<<<2, 2>>>(A);
            }
            """
        )

        with self.assertRaisesRegex(ValueError, "複数の CUDA launch"):
            self.transpile_into_tempdir(source)

    def test_rejects_mismatched_launch_name(self) -> None:
        source = textwrap.dedent(
            """\
            __global__ void kernel(float *A) { }
            int main() { other<<<1, 1>>>(A); }
            """
        )

        with self.assertRaisesRegex(ValueError, "launch 名"):
            self.transpile_into_tempdir(source)

    def test_fm_069_multiple_scalars(self):
        # 旧 FM-023。MSL 予約語 kernel を避けて引数の受理を検証する。
        sample = p52.Sample((p52.Arg("float*", "A"), p52.N, p52.M))
        out = self.transpile_into_tempdir(sample.source(True), "mix")
        check_outputs(self, out, sample)

    def test_rejects_non_contract_thread_index(self) -> None:
        source = textwrap.dedent(
            """\
            __global__ void kernel(float *A, int n) {
                int i = blockIdx.y * blockDim.x + threadIdx.x;
            }
            int main() { kernel<<<1, 1>>>(A, n); }
            """
        )

        with self.assertRaisesRegex(ValueError, "1次元スレッドインデックス"):
            self.transpile_into_tempdir(source)

    def test_host_cpp_contains_no_kernel_definition_after_extract(self) -> None:
        source = VECTOR_ADD.read_text(encoding="utf-8")
        output_dir = self.transpile_into_tempdir(source, "vector_add_main")
        host_cpp = (output_dir / "vector_add_main_host.cpp").read_text(encoding="utf-8")

        self.assertNotRegex(host_cpp, re.compile(r"__global__\s+void\s+vectorAdd"))


def check_descriptors(test, cpp, function, order, scalars=None):
    if scalars is None:
        scalars = {"n": "int", "numElements": "int"}
    # FM-014～FM-020。引数のコピーを取る実装でもコピー元を照合する。
    code = compact(cpp)
    array = re.search(r"MetalArgDesc(\w+)\[\d*\]=?\{(.*?)\};", code)
    test.assertIsNotNone(array, cpp)
    name, entries = array.groups()
    # 明示した配列長が過大だと、末尾がゼロ初期化された余分な記述子になる。
    extent = code.split(f"MetalArgDesc{name}[", 1)[1].split("]", 1)[0]
    test.assertIn(extent, ("", str(len(order))))
    expected = []
    for slot, param in enumerate(order):
        if param in scalars:
            dtype = scalars[param]
            scalar = re.search(rf"MetalArgKind::Scalar,{slot},&(\w+),sizeof\({dtype}\)", entries)
            test.assertIsNotNone(scalar, entries)
            value = scalar[1]
            if value != param:
                test.assertNotIn(value, order)
                test.assertIn(f"{dtype}{value}={param};", code)
            expected.append(f"{{MetalArgKind::Scalar,{slot},&{value},sizeof({dtype})}}")
        else:
            expected.append(f"{{MetalArgKind::Buffer,{slot},{param},0}}")
    test.assertEqual(entries.rstrip(","), ",".join(expected))
    test.assertEqual(code.count("metalDispatch("), 1)
    call = f'(void)metalDispatch(METALLIB_PATH,"{function}",gridX,blockX,{name},'
    test.assertIn(call, code)
    count = code.split(call)[1].split(");")[0]
    if re.fullmatch(r"[a-zA-Z_]\w*", count):
        assignment = re.search(rf"{count}=([^;]+);", code)
        test.assertIsNotNone(assignment, code)
        count = assignment[1]
    test.assertIn(count, (str(len(order)), f"std::size({name})",
                          f"sizeof({name})/sizeof({name}[0])", f"sizeof({name})/sizeof(MetalArgDesc)"))


@cases(orders())
class BindingTests(unittest.TestCase):
    def check_case(self, order):
        params = ", ".join(DECL[name] for name in order)
        actual = ", ".join("count" if name == "n" else "d_" + name for name in order)
        source = mixed(kernel(params), f"k<<<gx, bx>>>({actual});")
        with workspace() as tmp:
            out = Path(tmp)
            transpile_e2e(source, "sample", out)
            check_slots(self, (out / "sample.metal").read_text(), order)
            host = compact((out / "sample_host.cpp").read_text())
            self.assertEqual(host.count("metal_launch_k("), 1)
            self.assertIn(compact(f"metal_launch_k(gx,bx,{actual});"), host)
            signature = compact("void metal_launch_k(unsigned int gridX,unsigned int blockX," + params + ")")
            cpp = (out / "metal_launchers.cpp").read_text()
            self.assertIn(signature + ";", compact((out / "metal_launchers.h").read_text()))
            self.assertIn(signature + "{", compact(cpp))
            check_descriptors(self, cpp, "k", order)


def invalid_e2e():
    for label, source, launch, reason in invalid_kernels():
        yield label, mixed(source, launch), reason
    # FM-003、FM-004、FM-005、FM-006
    yield "003_kernel_only", kernel(), "launch"
    for label, fake in {"003_missing": "", **FAKES}.items():
        yield label, mixed(kernel(), fake), "launch"
    yield "011_empty_file", "", "カーネル|kernel|空|empty"
    yield "008_multiple", mixed(kernel(), LAUNCH * 2), "複数の CUDA launch"
    # FM-008、FM-009
    yield "009_mismatch", mixed(kernel(), LAUNCH.replace("k<<<", "f<<<")), "launch 名"
    # FM-010
    for n, launch in enumerate(("k<<<g,b(C);", "k<<<,b>>>(C);", "k<<<g,>>>(C);",
                                "k<<<g>>>(C);", "k<<<g,b>>>C;", "k<<<g,b>>>(C;")):
        yield f"010_{n}", mixed(kernel(), launch), "launch|起動"
    # FM-021
    for n, actual in enumerate(("C", "C,n,A", "C,,n", ",n", "C,", "")):
        yield (f"021_{n}", mixed(kernel("float *C, int n"), f"k<<<1,1>>>({actual});"),
               "引数|argument|parameter")
    # FM-049
    for n, config in enumerate(("grid,block,1024", "grid,block,0,stream",
                                "dim3(1,2,3),block", "grid,dim3(1,2,3)")):
        yield f"049_{n}", mixed(kernel(), f"k<<<{config}>>>(C);"), "launch|起動|構成|dim3"

    # FM-055。Host だけに不正文字がある場合も先行する .metal を作らない。
    yield "055_host", mixed(kernel()) + "// \ud800", ENCODING_ERROR

    # FM-056。開閉数が同じでも種類が違う場合や、後続のカンマを隠す場合も拒否する。
    for label, launch in [
        ("open", "k<<<1,(2>>>(p);"),
        ("close", "k<<<1,2)>>>(p);"),
        ("stream", "k<<<1,((3),0,stream>>>(p);"),
        ("square", "k<<<1,[2>>>(p);"),
        ("mismatch", "k<<<1,(2]>>>(p);"),
        ("actual_open", "k<<<1,2>>>((p);"),
        ("actual_mismatch", "k<<<1,2>>>(p[0));"),
        ("call", "consume(k<<<1,2>>>(p););"),
        ("nested", "IGNORE((k<<<1,2>>>(p);))"),
    ]:
        yield ("056_" + label, mixed(kernel(), launch),
               r"(?i)launch|起動|括弧|独立|bracket|parenthes|delimiter|statement")

    # FM-057。カーネル側だけでなく Host 側で生成関数を隠す場合も拒否する。
    yield "057_launcher_param", mixed(kernel("float *metal_launch_k")), NAME_ERROR
    yield "057_launcher_host", mixed(kernel(), "int metal_launch_k;\n" + LAUNCH), NAME_ERROR
    yield "057_host_glue", mixed(kernel(), "int metalDispatch;\n" + LAUNCH), NAME_ERROR
    yield "058_macro_wraps_launch", ignored_launch(), DIRECTIVE_ERROR
    yield "059_host", mixed(kernel(), "k<<<1,__LINE__>>>(p);"), MACRO_ERROR

    yield "062_hidden_launch", hidden_launch(), CONTROL_ERROR
    yield "062_host_tail", mixed(kernel()) + "// \x9f", CONTROL_ERROR

    # FM-064。引数の個数と括弧は正しく保ち、区切り記号だけを壊す。
    for label, launch in [
        ("extra_open", "k<<<<1,1>>>(p);"),
        ("extra_close", "k<<<1,1>>>>(p);"),
        ("config_semicolon", "k<<<1,1;>>>(p);"),
        ("config_open", "k<<<1,1<<<2>>>(p);"),
        ("config_close", "k<<<1,1>>>2>>>(p);"),
        ("actual_semicolon", "k<<<1,1>>>(p;);"),
        ("actual_open", "k<<<1,1>>>(p<<<);"),
        ("actual_close", "k<<<1,1>>>(p>>>);"),
        ("nested_semicolon", "k<<<1,1>>>(f(p;));"),
        ("nested_close", "k<<<1,1>>>(f(p>>>));"),
    ]:
        yield ("064_" + label, mixed(kernel(), launch),
               r"(?i)launch|起動|構成|引数|区切|delimiter|argument|<<<|>>>")


@cases(invalid_e2e())
class E2ERejectTests(unittest.TestCase):
    def check_case(self, source, reason):
        with workspace() as tmp:
            target = Path(tmp) / "absent"
            with self.assertRaisesRegex(ValueError, reason, msg=source):
                transpile_e2e(source, "sample", target)
            self.assertFalse(target.exists())


@cases([
    ("060_empty", ""), ("060_dot", "."), ("060_parent", ".."),
    ("060_escape", "../adjacent"), ("060_slash", "sub/name"),
    ("060_backslash", r"sub\name"), ("060_newline", "bad\nname"),
    ("060_control", "bad\x01name"), ("060_nul", "bad\0name"),
])
class StemRejectTests(unittest.TestCase):
    def check_case(self, stem):
        # FM-060。親も隔離し、../adjacent による出力先外への書き込みを検出する。
        with workspace() as tmp:
            parent = Path(tmp)
            reason = r"(?i)stem|名前|ファイル名|パス|区切|制御|name|path|separator|control|nul"
            with self.assertRaisesRegex(ValueError, reason):
                transpile_e2e(mixed(kernel()), stem, parent / "absent")
            self.assertEqual(snapshot(parent), {})


@cases(("063_" + name.replace(".", "_") + "_" + kind, name, kind)
       for name in OUTPUTS for kind in ("existing", "dangling", "inside"))
class OutputLinkTests(unittest.TestCase):
    # FM-063。リンク先を含めて一時領域内に閉じ、部分書き込みや既存出力の破壊を検出する。
    def setUp(self):
        tmp = workspace()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.neighbor = self.root / "neighbor"

    def check_reject(self):
        before = snapshot(self.root)
        with self.assertRaisesRegex(ValueError, LINK_ERROR):
            transpile_e2e(mixed(kernel()), "mix", self.out)
        self.assertEqual(snapshot(self.root), before)

    def check_case(self, name, kind):
        self.out.mkdir()
        if kind == "inside":
            target = self.out / "neighbor"
        else:
            target = self.neighbor
        if kind != "dangling":
            target.write_bytes(b"keep")
            for other in OUTPUTS:
                if other != name:
                    (self.out / other).write_bytes(b"old")
        (self.out / name).symlink_to(target)
        self.check_reject()

    def test_fm_063_directory_link(self):
        self.neighbor.mkdir()
        self.out.symlink_to(self.neighbor, target_is_directory=True)
        self.check_reject()

    def test_fm_063_dangling_directory_link(self):
        self.out.symlink_to(self.neighbor, target_is_directory=True)
        self.check_reject()

    def test_fm_063_ancestor_link(self):
        self.neighbor.mkdir()
        alias = self.root / "alias"
        alias.symlink_to(self.neighbor, target_is_directory=True)
        transpile_e2e(mixed(kernel()), "mix", alias / "out")
        self.assertEqual(set(snapshot(self.neighbor / "out")), set(map(Path, OUTPUTS)))


class ExtractAndSignedTests(unittest.TestCase):
    def setUp(self):
        tmp = workspace()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def generate(self, source, filename):
        transpile_e2e(source, "sample", self.out)
        return (self.out / filename).read_text(encoding="utf-8")

    def test_host_reserved_identifier(self):
        # FM-051
        source = mixed(kernel(), "float* __cuda2metalPtr; k<<<1,1>>>(__cuda2metalPtr);")
        with self.assertRaisesRegex(ValueError, "__cuda2metal|予約|reserved"):
            transpile_e2e(source, "sample", self.out)
        self.assertFalse(snapshot(self.out))

    def test_extract_ignores_fake_launches(self):
        # FM-007。エスケープされた引用符とバックスラッシュの直後にも実コードが続く。
        fake = "\n".join([FAKES["004_line"], FAKES["005_block"], FAKES["006_literal"],
                          r"char quote = '\''; char slash = '\\';", "int tag = '<<<';"])
        host = self.generate(mixed(kernel(), fake + "\n" + LAUNCH), "sample_host.cpp")
        self.assertIn(fake, host)
        self.assertEqual(host.count("metal_launch_k("), 1)
        self.assertIn("metal_launch_k(grid,block,d_C);", compact(host))

    def test_extract_lexical_boundaries(self):
        # FM-001、FM-012
        source = ("// 日本語 __global__ void fake(float *x) { }\n"
                  + mixed(kernel("float\t* C", INDEX + "\n/* } */\nC[i] = 7;"),
                          "k<<<\n grid,\tblock\n>>>(d_C);")).replace("\n", "\r\n")
        host = self.generate(source, "sample_host.cpp")
        self.assertIn("日本語", host)
        self.assertNotIn("C[i]", host)
        self.assertIn("metal_launch_k(grid,block,d_C);", compact(host))
        self.assertIn("C[i]=7;", compact((self.out / "sample.metal").read_text()))

    def test_preserves_signed_bounds_check(self):
        # FM-029、FM-030
        source = kernel("float *C, int n", INDEX + "\nif (i < n) C[i] = (float)n;")
        metal = self.generate(mixed(source, "k<<<1,1>>>(C,n);"), "sample.metal")
        check_signed(self, metal)
        self.assertIn("if(i<n)C[i]=(float)n;", compact(metal))

    def test_preserves_signed_scalar_arithmetic(self):
        source = kernel("float *C, int offset, const float *A", INDEX + "\nC[i] = A[i] + offset;")
        metal = self.generate(mixed(source, "k<<<1,1>>>(C,x,A);"), "sample.metal")
        check_signed(self, metal)
        self.assertIn("C[i]=A[i]+offset;", compact(metal))

    def check_preserved(self, invalid):
        # FM-033。再生成で同じバイト列にならないよう初回のカーネルを変える。
        self.generate(mixed(kernel(body=INDEX + "\nC[i] = 7;")), "sample.metal")
        before = snapshot(self.out)
        self.assertEqual(len(before), 4)
        with self.assertRaisesRegex(ValueError, r"\S"):
            transpile_e2e(invalid, "sample", self.out)
        self.assertEqual(snapshot(self.out), before)

    def test_reject_preserves_existing_outputs_type(self):
        self.check_preserved(mixed(kernel("double *C")))

    def test_reject_preserves_existing_outputs_launch(self):
        self.check_preserved(mixed(kernel(), ""))

    def test_fm_055_preserves_four_outputs(self):
        # UnicodeEncodeError も ValueError の派生型。例外だけでは途中の切り詰めを見逃す。
        self.check_preserved(mixed(kernel(body=INDEX + "\nC[i] = 8;")) + "// \ud800")

    def test_fm_062_preserves_four_outputs(self):
        self.check_preserved(hidden_launch())

    def test_fm_062_standard_space(self):
        source = mixed(kernel(body=STANDARD_SPACE + INDEX), STANDARD_SPACE + LAUNCH)
        host = self.generate(source, "sample_host.cpp")
        self.assertIn("metal_launch_k(grid,block,d_C);", compact(host))

    def test_fm_064_comments_in_launch(self):
        launch = "k<<<1 /* ; <<< >>> */,1>>>(p /* ; <<< >>> */);"
        host = self.generate(mixed(kernel(), launch), "sample_host.cpp")
        self.assertIn("metal_launch_k(1,1,p);", compact(host))

    def test_fm_065_only_code_tokens(self):
        body = INDEX + '\n// __syncthreads()\nint warpSizeHint = 1;\nC[i] = warpSizeHint;'
        metal = self.generate(mixed(kernel(body=body)), "sample.metal")
        self.assertIn("C[i]=warpSizeHint;", compact(metal))


def check_outputs(test, out, sample):
    test.assertEqual(set(snapshot(out)), set(map(Path, OUTPUTS)))
    metal, host, header, cpp = [(out / name).read_text(encoding="utf-8") for name in OUTPUTS]
    p52.check_metal(test, sample, metal)
    test.assertNotIn("__global__", host)
    test.assertIn('#include "metal_launchers.h"', host)
    test.assertEqual(host.count("metal_launch_k("), 1)
    test.assertIn(compact(f"metal_launch_k(gx,bx,{sample.actual});"), compact(host))
    if sample.multiline:
        test.assertIn(p52.FAKE, host)
        test.assertIn(sample.actual, host)
    signature = compact(f"void metal_launch_k(unsigned int gridX,unsigned int blockX,{sample.params})")
    for text, end in [(header, ";"), (cpp, "{")]:
        test.assertEqual(compact(text).count("metal_launch_k("), 1)
        test.assertIn(signature + end, compact(text))
    check_descriptors(test, cpp, "k", [a.name for a in sample.args],
                      {a.name: a.type for a in sample.args if "*" not in a.type})


@cases(p52.bindings())
class ScalarBindingTests(unittest.TestCase):
    def check_case(self, sample):
        with p52.workspace() as tmp:
            out = Path(tmp) / "out"
            transpile_e2e(sample.source(True), "mix", out)
            check_outputs(self, out, sample)


def scalar_rejections():
    for label, source, reason in p52.rejects(True):
        yield label, "absent", source, reason
    for group in (p52.lexical_rejections, p52.builtin_rejections):
        for label, source, reason in group(True):
            yield label, "absent", source, reason
            yield label + "_existing", "transition", source, reason
    for label, source, reason in p52.transitions(True):
        yield label, "transition", source, reason
    for name in OUTPUTS:
        suffix = name.replace(".", "_")
        yield "085_link_" + suffix, "link", name, LINK_ERROR
        yield "099_dir_" + suffix, "dir", name, p52.DIR_ERROR


@cases(scalar_rejections())
class ScalarOutputTests(unittest.TestCase):
    def check_case(self, action, value, reason):
        with p52.workspace() as tmp:
            root = Path(tmp)
            out = root / "out"
            source = value
            if action == "dir":
                p52.obstruct(out, value, True)
                source = mixed(kernel())
            elif action == "link":
                out.mkdir()
                target = root / "neighbor"
                target.write_bytes(b"keep")
                (out / value).symlink_to(target)
                source = p52.Sample(p52.MIX).source(True)
            elif action == "transition":
                transpile_e2e(p52.Sample((p52.C, p52.N)).source(True), "mix", out)
            before = snapshot(root)
            try:
                with self.assertRaisesRegex(ValueError, reason) as error:
                    transpile_e2e(source, "mix", out)
                self.assertNotRegex(str(error.exception), p52.OBSOLETE)
            finally:
                self.assertEqual(snapshot(root), before)
            if action == "transition":
                sample = p52.Sample((p52.ALPHA, p52.C, p52.BETA))
                transpile_e2e(sample.source(True), "mix", out)
                check_outputs(self, out, sample)


@cases(p52.output_obstacles(("e.metal", "e_host.cpp", "metal_launchers.h", "metal_launchers.cpp")))
class E2EEffectivePathTests(unittest.TestCase):
    def setUp(self):
        tmp = p52.workspace()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def check_reject(self, relative, reason):
        # 未作成の中間ディレクトリ、リンク、リンク先も含めて比較する。
        before = snapshot(self.root)
        try:
            with self.assertRaisesRegex(ValueError, reason):
                transpile_e2e(mixed(kernel()), "e", self.root / relative)
        finally:
            self.assertEqual(snapshot(self.root), before)

    def check_case(self, name, kind, reason):
        # 後続出力の拒否時に既存の MSL 更新と新規ファイル作成の両方を検出する。
        if name != "e.metal":
            (self.root / "e.metal").write_bytes(b"old\x00")
        with p52.output_obstacle(self.root / name, kind):
            self.check_reject("missing/..", reason)

    def test_fm_102_output_dir_link(self):
        neighbor = self.root / "neighbor"
        neighbor.mkdir()
        (self.root / "out").symlink_to(neighbor, target_is_directory=True)
        self.check_reject("fresh/../out", LINK_ERROR)

    def test_fm_102_output_dir_file(self):
        (self.root / "out").write_bytes(b"keep")
        self.check_reject("a/b/../../out", p52.PATH_CONFLICT)

    def test_fm_102_ancestor_file(self):
        (self.root / "out").write_bytes(b"keep")
        self.check_reject("missing/../out/sub", p52.PATH_CONFLICT)


if __name__ == "__main__":
    unittest.main()
