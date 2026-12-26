"""P51-FM-v1.2 の両 API で共用する CUDA 入力と、宣言順から求めた期待値。"""
import itertools
import os
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
INDEX = "int i = blockDim.x * blockIdx.x + threadIdx.x;"
LAUNCH = "k<<<grid, block>>>(d_C);"
DECL = {"A": "const float * A", "B": "const float* B", "C": "float *C", "n": "int n"}
DECL.update({f"p{i}": f"float *p{i}" for i in range(32)})
ENCODING_ERROR = r"(?i)utf-?8|unicode|surrogate|encod|サロゲート|エンコード|文字コード"
NAME_ERROR = r"(?i)修飾|予約|識別子|衝突|qualifier|reserved|identifier|collision|conflict|keyword"
DIRECTIVE_ERROR = r"(?i)#|include|プリプロセッサ|ディレクティブ|preprocess|directive|マクロ|macro"
MACRO_ERROR = r"(?i)__LINE__|__FILE__|__COUNTER__|マクロ|macro"
CONTROL_ERROR = r"(?i)制御|コントロール|control|nul|U\+[0-9a-f]{4}|\\x[0-9a-f]{2}"
LINK_ERROR = r"(?i)リンク|symlink|symbolic link|出力先.*外|outside|escape"
STANDARD_SPACE = " \t\n\r\f\v"
OUTPUTS = ("mix.metal", "mix_host.cpp", "metal_launchers.h", "metal_launchers.cpp")
FAKES = {
    "004_marker": "// <<<",
    "004_line": "// " + LAUNCH,
    "005_block": "/* 日本語\n" + LAUNCH + "\n*/",
    "006_marker": 'const char* s = "<<<";',
    "006_literal": r'const char* s = "\" k<<<grid, block>>>(d_C); \\";',
}


def workspace():
    base = ROOT / ".local" / "transpiled" / "phase5_1"
    base.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=base)


def snapshot(root):
    # FM-063。リンク自体の置換とリンク先の変更を区別し、切れたリンクも記録する。
    entries = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            value = os.readlink(path)
        else:
            value = path.read_bytes() if path.is_file() else None
        entries[path.relative_to(root)] = value
    return entries


def kernel(params="float *C", body=INDEX):
    return f"__global__ void k({params}) {{\n{body}\n}}\n"


def mixed(source, launch=LAUNCH):
    return source + "\nint main() {\n" + launch + "\n}\n"


def cases(rows):
    """各入力に独立した unittest ID を付け、複数の失敗も個別に数える。"""
    def install(cls):
        for label, *args in rows:
            name = "test_fm_" + label
            if hasattr(cls, name):
                raise ValueError(name)
            setattr(cls, name, lambda self, args=args: self.check_case(*args))
        return cls
    return install


def invalid_directives(with_host=False):
    # FM-058。カーネル外に置き、カーネル内限定の診断では見逃す入力を検証する。
    for directive in ("define IGNORE(...)", "undef X", "pragma once", "line 42",
                      "error stop", "unknown X"):
        source = "#" + directive + "\n" + kernel()
        yield "058_" + directive.split()[0], mixed(source) if with_host else source
    for label, line in [
        ("angle_launch", "#include <stdio.h> k<<<1,1>>>(p);"),
        ("quoted_extra", '#include "types.h" int ignored;'),
        ("quoted_literal", '#include "types.h" "extra"'),
        ("macro_header", "#include HEADER"),
    ]:
        yield "058_" + label, line + "\n" + kernel()


def ignored_launch():
    # FM-058。プリプロセス後に唯一の launch が消える。
    return "#define IGNORE(...)\n" + mixed(kernel(), "IGNORE(k<<<1,1>>>(p);)")


def control_sources():
    # FM-062。isspace() は U+0085 なども空白とみなすため、許可する6文字を明示する。
    for point in itertools.chain(range(0x20), range(0x7f, 0xa0)):
        if chr(point) not in STANDARD_SPACE:
            yield f"062_u{point:04x}", kernel(body=f"/*{chr(point)}*/\nC[0] = 1;")
    yield "062_define", kernel(body="\x00#define N 5\nC[0] = N;")
    yield "062_code", kernel(body="C[0] =\x1f 1;")
    yield "062_line", kernel() + "// \x00"
    yield "062_string", kernel(body='const char *s = "a\x80b";')
    yield "062_char", kernel(body="C[0] = '\x7f';")


def hidden_launch():
    # FM-062。Clang が行頭の NUL を無視すると唯一の launch が消える。
    return mixed(kernel(body="C[0] = 1;"),
                 "\x00#if 0\nfloat *p = nullptr;\nk<<<1,1>>>(p);\n\x00#endif\nreturn 0;")


def slot_orders(count):
    # FM-061。スカラーもポインタと同じく Metal の1スロットを使う。
    pointers = [f"p{i}" for i in range(count)]
    yield f"061_{count}_buffers", pointers
    yield f"061_{count}_scalar", pointers[:-1] + ["n"]


def invalid_kernels():
    # FM-011、FM-013 は字句・構文の破損箇所を識別できること。
    for label, source, reason in [
        ("011_empty", "", "カーネル|kernel|空|empty"),
        ("011_missing", "void helper() {}", "__global__ void カーネル関数が見つかりません"),
        ("011_multiple", kernel() * 2, "複数の __global__ void カーネル"),
        ("011_brace", kernel().rstrip()[:-1], "ブロックが正しく閉じられていません"),
        ("011_paren", kernel().replace(")", ""), "カーネル|括弧|引数|kernel"),
        ("013_comment", kernel() + "/*", "コメント|comment"),
        ("013_string", kernel() + '"abc', "文字|リテラル|string|literal"),
        ("013_char", kernel() + "'x", "文字|リテラル|char|literal"),
        ("013_raw", kernel(body='const char* s = R"(abc)";'), "raw|Raw|リテラル"),
        ("013_continuation", kernel(body="int x = 1 + \\\n2;"), "継続|バックスラッシュ|continu|splice"),
    ]:
        yield label, source, LAUNCH, reason
    yield "013_balanced", kernel(body="#if 0\nC[0] = 1;\n#endif"), LAUNCH, "#|条件|プリプロセッサ|ディレクティブ|preprocess|directive"
    for directive in ("if 1", "ifdef X", "ifndef X", "elif 1", "else", "endif"):
        yield ("013_" + directive.split()[0], kernel(body="#" + directive), LAUNCH,
               "#|条件|プリプロセッサ|ディレクティブ|preprocess|directive")

    # FM-022、FM-023、FM-024、FM-025、FM-026、FM-027、FM-028。宣言以外の失敗で通らないよう実引数の数を合わせる。
    declarations = {
        "022": ["", "void", "int n", ",float *C", "float *C,", "float *C,,int n",
                "float *C, int C", "float *C, float *C", "float *1x", "float *x-y"],
        # FM-023 のポインタありは FM-069、FM-024 の float は FM-070 で受理する。
        "076": ["int n, int m"],
        "024": [f"float *C, {t} n" for t in
                ("double", "unsigned int", "long", "short", "char", "size_t", "bool", "Widget")],
        "025": [f"{t} *C" for t in ("int", "double", "void", "char", "Widget")],
        "026": ["float **C", "float ***C", "float C[]", "float C[2][2]", "float (*C)(int)"],
        "027": ["volatile float *C", "float *restrict C", "float *__restrict__ C",
                "float *const C", "float const *C", "float *C, const int n",
                "float *C, signed int n", "float *C, volatile int n"],
        "028": ["float *C, int &n", "float *&C", "float *C, int n=1",
                "float *C=nullptr", "float *C extra", "float *C, int n extra"],
    }
    for fm, params in declarations.items():
        for number, param in enumerate(params):
            actual = ", ".join(f"d{j}" for j, part in enumerate(param.split(","))
                               if part and part != "void")
            reason = r"引数|ポインタ|識別子|重複|修飾|型|宣言|argument|parameter|pointer|identifier|type|qualifier"
            if fm in ("024", "025", "027"):
                token = param.split(", ")[-1].replace("*", " ").split()
                reason = "|".join(token[:-1]) + "|型|修飾|type|qualifier"
            elif param == "int n, int m":
                reason = "ポインタ|pointer|float\\s*\\*"
            elif param == "float **C":
                reason = "ポインタ引数のパースに失敗しました"
            elif "[" in param:
                reason = "配列型引数"
            yield f"{fm}_{number}", kernel(param), f"k<<<1, 1>>>({actual});", reason

    # FM-032、FM-051、FM-053
    yield "032_shared", kernel(body="__shared__ float s[8];"), LAUNCH, "__shared__"
    for ref in ("blockIdx.y", "threadIdx.z", "blockDim.z", "threadIdx.x", "gridDim.x"):
        yield "032_" + ref.replace(".", "_"), kernel(body=f"int i = {ref};"), LAUNCH, "1次元スレッドインデックス"
    reserved = "__cuda2metal|予約|reserved"
    yield "051_param", kernel("float *__cuda2metalX"), LAUNCH, reserved
    yield "051_local", kernel(body=INDEX + "\nint __cuda2metalX = i;"), LAUNCH, reserved
    yield "051_name", kernel().replace(" k(", " __cuda2metalX("), LAUNCH.replace("k<<<", "__cuda2metalX<<<"), reserved
    yield "051_index", kernel(body=INDEX.replace("int i", "int __cuda2metalIdx")), LAUNCH, reserved
    yield "051_collision", kernel("float *C, int i"), "k<<<1, 1>>>(C, i);", "衝突|重複|同名|インデックス|conflict|collision"
    yield "051_duplicate", kernel(body=INDEX + "\n" + INDEX.replace("int i", "int j")), LAUNCH, "複数|重複|インデックス|multiple"
    yield "053_nonvoid", kernel().replace("void k", "int k"), LAUNCH, "global|void|関数|カーネル|function|kernel"
    for label, extra in [("return", "__global__ int f(float *x) { return 0; }"),
                         ("device", "__device__ void f() {}")]:
        yield "053_" + label, extra + "\n" + kernel(), LAUNCH, "global|device|関数|カーネル|未対応|function|kernel"

    # FM-055。コメント内の文字も MSL 出力時に UTF-8 へ変換される。
    yield "055_surrogate", kernel(body=INDEX + "\n// \ud800"), LAUNCH, ENCODING_ERROR

    # FM-057。修飾子だけを仮引数名と誤認する場合と、生成先での名前衝突を分ける。
    names = (
        "__restrict__", "__restrict", "kernel", "device", "constant", "thread",
        "threadgroup", "threadgroup_imageblock", "ray_data", "object_data",
        "sampler", "metal", "uint", "ushort", "uchar", "ulong", "half", "bfloat",
        "metalDispatch", "MetalArgDesc", "MetalArgKind", "kMetalMaxBufferSlots",
        "kMetalMaxScalarBytes", "METALLIB_PATH",
    )
    for name in names:
        yield "057_param_" + name, kernel("float * " + name), LAUNCH, NAME_ERROR
    yield "057_scalar", kernel("float *C, int half"), "k<<<1,1>>>(p,1);", NAME_ERROR
    yield "057_index", kernel(body=INDEX.replace("int i", "int thread")), LAUNCH, NAME_ERROR
    yield "057_local", kernel(body="int restrict = 0;"), LAUNCH, NAME_ERROR
    for name in ("class", "device"):
        yield ("057_kernel_" + name, kernel().replace("void k(", f"void {name}("),
               f"{name}<<<1,1>>>(p);", NAME_ERROR)

    for label, source in invalid_directives():
        yield label, source, LAUNCH, DIRECTIVE_ERROR

    # FM-059。切り出し後に行番号やファイル名、展開順が変わる。
    for macro in ("__LINE__", "__FILE__", "__COUNTER__"):
        value = macro + "[0]" if macro == "__FILE__" else macro
        yield "059_" + macro, kernel(body=f"C[0] = {value};"), LAUNCH, MACRO_ERROR

    for label, order in slot_orders(32):
        params = ", ".join(DECL[name] for name in order)
        actual = ", ".join(order)
        yield (label, kernel(params), f"k<<<1,1>>>({actual});",
               r"(?i)31|上限|超過|スロット|limit|maximum|too many|slot")

    for label, source in control_sources():
        yield label, source, LAUNCH, CONTROL_ERROR

    # FM-065。一般ローカル宣言と区別し、変換器が取り出すインデックス名だけを変える。
    for name in ("class", "for", "return", "_Bool"):
        body = INDEX.replace("int i", f"int {name}") + f"\nC[{name}] = 1;"
        yield "065_index_" + name, kernel(body=body), LAUNCH, NAME_ERROR
    for name in ("warpSize", "__syncthreads", "__syncwarp", "__threadfence",
                 "__threadfence_block", "__threadfence_system"):
        body = "C[0] = warpSize;" if name == "warpSize" else f"{name}();"
        reason = rf"(?i){name}|組み込み|同期|フェンス|built-?in|sync|fence|barrier"
        yield "065_" + name, kernel(body=body), LAUNCH, reason


def orders():
    # FM-014、FM-015、FM-016、FM-017、FM-018 を含む FM-020 の30順列と FM-019 の最小構成。
    ids = {"ABCn": "014", "ABnC": "015", "AnBC": "016", "nABC": "017", "ABC": "018"}
    for names in ("ABCn", "ABC", "C", "Cn"):
        for order in itertools.permutations(names):
            key = "".join(order)
            yield ids.get(key, "019" if len(key) <= 2 else "020") + "_" + key, key
    yield from slot_orders(31)


def compact(code):
    return re.sub(r"\s+", "", re.sub(r"//[^\n]*|/\*.*?\*/", "", code, flags=re.S))


def check_slots(test, metal, order):
    expected = []
    for slot, name in enumerate(order):
        param = "constantint&n" if name == "n" else "device" + compact(DECL[name])
        expected.append(f"{param}[[buffer({slot})]]")
    code = compact(metal)
    test.assertEqual(code.count("kernelvoidk("), 1)
    test.assertEqual(code.count("[[buffer("), len(order))
    test.assertEqual([arg for arg in code.split("kernelvoidk(")[-1].split("){")[0].split(",")
                      if "[[buffer(" in arg], expected)


def check_signed(test, metal, var="i"):
    # FM-029。内部名を捕捉し、ガードが signed 変換に先行することを確認する。
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", metal, flags=re.S)
    tid = re.findall(r"\buint\s+(\w+)\s*\[\[thread_position_in_grid\]\]", code)
    test.assertEqual(len(tid), 1)
    test.assertNotEqual(tid[0], var)
    name = tid[0]
    limit = r"(?:2147483647[uU]?|0x7[fF]{7}[uU]?|INT_MAX)"
    guard = rf"if\((?:{name}>{limit}|{limit}<{name}|{name}>=2147483648[uU])\)(?:\{{return;\}}|return;)"
    cast = rf"(?:static_cast<int>\({name}\)|int\({name}\)|\(int\){name}|{name})"
    test.assertRegex(compact(code), rf"\)\{{{guard}(?:const)?int{var}={cast};")
    test.assertNotRegex(code, r"\(\s*uint\s*\)|static_cast\s*<\s*uint\s*>")
