"""P52-FM-v1.2。CUDA 宣言を解析せず、型・名前・実引数から期待値を組み立てる。"""
import itertools
import os
import tempfile
from contextlib import contextmanager
from typing import NamedTuple

from tests.fixtures.phase5_1.contract import (
    DIRECTIVE_ERROR, INDEX, LINK_ERROR, NAME_ERROR, OUTPUTS, ROOT, check_signed, compact, kernel, mixed,
)


def workspace():
    base = ROOT / ".local/transpiled/phase5_2"
    base.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=base)


class Arg(NamedTuple):
    type: str
    name: str
    expr: str = ""

    @property
    def declaration(self):
        return f"{self.type} {self.name}"

    @property
    def actual(self):
        return self.expr or "host_" + self.name


A, B, C = Arg("const float*", "A"), Arg("const float*", "B"), Arg("float*", "C")
N, M, P = (Arg("int", name) for name in ("n", "m", "p"))
ALPHA, BETA, GAMMA = (Arg("float", name) for name in ("alpha", "beta", "gamma"))
MIX = (A, ALPHA, B, BETA, C, N)
FAKE = '// 日本語 k<<<1,1>>>(p, q);\nconst char* s = "k<<<2,2>>>(x, y);";'


class Sample(NamedTuple):
    args: tuple
    body: str = ""
    multiline: bool = False
    preamble: str = ""

    @property
    def params(self):
        return ", ".join(a.declaration for a in self.args)

    @property
    def actual(self):
        return ", ".join(a.actual for a in self.args)

    def source(self, host):
        params = self.params
        if self.multiline:
            params = params.replace(", ", ", /* 偽引数 int x, */\n\t")
        source = self.preamble + kernel(params, INDEX + "\n" + self.body)
        if host:
            launch = f"k<<<gx, bx>>>({self.actual});"
            source = mixed(source, (FAKE + "\n" if self.multiline else "") + launch)
        return source.replace("\n", "\r\n") if self.multiline else source


def scalars(count):
    return tuple(Arg(("int", "float")[i % 2], f"s{i}") for i in range(count))


def extract_cases():
    for label, args in [("ints", (C, N, M)), ("floats", (ALPHA, C, BETA)), ("mix", MIX)]:
        yield "066_" + label, Sample(args)
    yield "100_ignored", Sample(
        (C, ALPHA, N),
        '// \u00a0#define alpha 99.0f\n/* \u3000#if 0 ## */\n'
        'const char* text = "\u3000#define n 0";\n'
        "char hash = '#';\nif (i < n) C[i] = alpha;",
        preamble='#include <cuda_runtime.h>\n#include "types.h"\n')


def bindings():
    yield from extract_cases()
    yield "067_lexical", Sample((
        C, Arg("float", "alpha", "scale((x + 1), 2.5) /* , 偽 */"),
        Arg("int", "n", "(limit(3, 4) + 0.25)")),
        '// 日本語 k<<<gx, bx>>>(C, 2, 3);\nif (i < n) C[i] = alpha;', True)
    for args in [(C,), (C, N), (N, C), *itertools.permutations((A, B, C)),
                 *itertools.permutations((A, B, C, N))]:
        yield "068_" + "".join(a.name for a in args), Sample(args)
    for j, args in enumerate([(C, N, M), (N, C, M), (C, N, M, P),
                              (Arg("int", "offset", "-7"), Arg("int", "stride"),
                               Arg("int", "limit"), C)]):
        yield f"069_{j}", Sample(args)
    for j, args in enumerate([(C, ALPHA), (ALPHA, C), (C, Arg("float", "n")),
                              *itertools.permutations((A, C, ALPHA))]):
        yield f"070_{j}", Sample(args)
    for j, args in enumerate([(ALPHA, BETA, C), (C, ALPHA, BETA), (ALPHA, A, BETA, C, GAMMA)]):
        yield f"071_{j}", Sample(args)
    for args in itertools.permutations(MIX):
        yield "072_" + "_".join(a.name for a in args), Sample(args)
    yield "072_two_each", Sample((N, ALPHA, C, M, BETA))
    yield "073_names", Sample((C, Arg("float", "n"), Arg("int", "alpha"), Arg("float", "offset"),
                               Arg("int", "beta"), Arg("float", "alpha2")),
                              "C[i] = n + (float)alpha + offset + (float)beta + alpha2;")
    for count in (30, 31):
        values = scalars(count - 1)
        for pos in (0, 15, count - 1):
            yield f"074_{count}_{pos}", Sample(values[:pos] + (C,) + values[pos:])
        group = scalars(count - 2)
        yield f"074_{count}_grouped", Sample(group[1::2] + (A, C) + group[::2])
    yield "074_all_int", Sample((C,) + tuple(Arg("int", f"x{i}") for i in range(30)))
    yield "074_all_float", Sample(tuple(Arg("float", f"x{i}") for i in range(30)) + (C,))
    yield "075_signed", Sample((A, ALPHA, B, BETA, C, Arg("int", "offset", "-7"),
                                Arg("int", "stride"), Arg("int", "limit")),
                               "int offset2 = offset + stride * i;\n"
                               "if (i < limit) C[i] = alpha * A[i] + beta * B[i] + (float)offset2;")
    yield "096_substrings", Sample((
        C, Arg("float", "float_scale"), Arg("int", "int_limit"),
        Arg("float", "int_like"), Arg("int", "float_like"), Arg("float", "a"), Arg("int", "b")),
        '// a b float_scale int_limit (float) (int)\n'
        'const char* text = "float int a b int_like float_like";\n'
        '/* (int)a */ if (i < int_limit) C[i] = (float)b + a * float_scale + (int)int_like + float_like;')
    yield "101_ignored", Sample(
        (C, ALPHA, N),
        '// __syncthreads_count(n)\n/* __barrier_sync(0); __reduce_add_sync */\n'
        'const char* text = "__shfl_sync(1u, alpha, 0) __match_all_sync __activemask";\n'
        'int __any_sync_hint = n;\nint my__ballot = __any_sync_hint;\n'
        'if (i < my__ballot) C[i] = alpha;')


def check_metal(test, sample, metal):
    check_signed(test, metal)
    code = compact(metal)
    test.assertEqual(code.count("kernelvoidk("), 1)
    params = code.split("kernelvoidk(")[1].split("){")[0].split(",")
    expected = []
    for slot, arg in enumerate(sample.args):
        decl = ("device " + arg.declaration if "*" in arg.type
                else f"constant {arg.type}& {arg.name}")
        expected.append(compact(decl) + f"[[buffer({slot})]]")
    test.assertEqual([p for p in params if "[[thread_position_in_grid]]" not in p], expected)
    test.assertEqual(code.count("[[buffer("), len(expected))
    if sample.body:
        test.assertIn(sample.body, metal.replace("\r\n", "\n"))


TYPE_ERROR = r"型|修飾|宣言|type|qualifier|declaration"
LIMIT_ERROR = r"(?i)(?:上限|超過|スロット|limit|maximum|too many|slot).*31|31.*(?:まで|上限|超|limit|slot)"
DIR_ERROR = r"(?i)ディレクトリ|通常ファイル|directory|regular file"
PATH_CONFLICT = DIR_ERROR + r"|file exists|既に存在|衝突"
DIGRAPH_ERROR = r"(?i)ダイグラフ|digraph|<:|:>"
# 単体 API の「カーネル定義 1個のみ」は有効。旧スカラー制限と区別する。
OBSOLETE = (r"(?i)スカラー[^。\n]*?1\s*個のみ|\bint\s*のみ対応|"
            r"only (?:one|1) scalar|only int (?:is )?supported")


def declaration_case(label, params, reason, host):
    args = ", ".join(f"v{j}" for j, part in enumerate(params.split(",")) if part.strip() not in ("", "void"))
    source = kernel(params)
    return label, mixed(source, f"k<<<1,1>>>({args});") if host else source, reason


def overflow(host):
    for count in (32, 33, 64):
        for pos in (0, count - 1):
            args = list(scalars(count - 1))
            args.insert(pos, C)
            yield f"082_{count}_{pos}", Sample(args).source(host), LIMIT_ERROR


SPACE_ERROR = r"(?i:空白|非\s*ascii|non-?ascii|white\s*space|unicode|U\+[0-9a-f]{4})"


def lexical_rejections(host):
    # FM-100。# と非 ASCII 空白を単独でも試し、一方の検出だけで通るのを防ぐ。
    def source(body):
        return Sample((C, ALPHA, N), body).source(host)

    write = "if (i < n) C[i] = alpha;"
    reason = DIRECTIVE_ERROR + "|" + SPACE_ERROR
    for point in (0x00A0, 0x3000):
        space = chr(point)
        yield f"100_define_u{point:04x}", source(f"{space}#define alpha 99.0f\n{write}"), reason
        yield f"100_if_u{point:04x}", source(f"{space}#if 0\n{write}\n{space}#endif"), reason
    # include 行を除く前に、ヘッダー名の手前の非 ASCII 空白も検出する。
    yield "100_include_space", "#include\u00a0<cuda_runtime.h>\n" + source(write), reason
    for label, body in [("mid", "C[i] = #alpha;"), ("paste", "C[i] = al##pha;"),
                        ("trailing", write + " #")]:
        yield "100_" + label, source(body), DIRECTIVE_ERROR
    # U+0085 は FM-062 の制御文字としても禁止されている。
    for point in (0x0085, 0x00A0, 0x1680, *range(0x2000, 0x200B),
                  0x2028, 0x2029, 0x202F, 0x205F, 0x3000):
        yield f"100_space_u{point:04x}", source(f"C[i] ={chr(point)}alpha;"), SPACE_ERROR
    if host:
        for label, token, reason in [("hash", "#", DIRECTIVE_ERROR), ("space", "\u3000", SPACE_ERROR)]:
            yield "100_host_" + label, source(write).replace("host_n", token + "host_n"), reason


def unsupported_builtins():
    # FM-101。各入力に対象命令を1つだけ置き、引数の型・個数を命令に合わせる。
    for suffix in ("count", "and", "or"):
        yield "__syncthreads_" + suffix, "n > 0"
    yield "__barrier_sync", "0"
    yield "__barrier_sync_count", "0, 32"
    for suffix in ("", "_up", "_down", "_xor"):
        yield "__shfl" + suffix, "alpha, 1"
        yield "__shfl" + suffix + "_sync", "0xffffffffu, alpha, 1"
    for name in ("__ballot", "__any", "__all"):
        yield name, "n > 0"
        yield name + "_sync", "0xffffffffu, n > 0"
    yield "__activemask", ""
    yield "__match_any_sync", "0xffffffffu, n"
    yield "__match_all_sync", "0xffffffffu, n, &predicate"
    for op in ("add", "min", "max", "and", "or", "xor"):
        yield f"__reduce_{op}_sync", "0xffffffffu, n"


def builtin_rejections(host):
    kind = r"組み込み|同期|バリア|warp|built-?in|synchro|barrier|シャッフル|投票|リダクション"
    for name, args in unsupported_builtins():
        call = f"{name}({args});"
        if name == "__match_all_sync":
            call = "int predicate;\n" + call
        elif name == "__syncthreads_count":
            call = "C[i] = alpha * " + call
        reason = rf"(?i){name}|{kind}"
        yield "101_" + name[2:], Sample((C, ALPHA, N), call).source(host), reason
    # 直後に開き括弧がない場合も、識別子として出現すれば拒否する。
    yield "101_parenthesized", Sample((C, ALPHA, N), "(__activemask)();").source(host), rf"(?i)__activemask|{kind}"


def rejects(host):
    for j, params in enumerate(["", "void", "float alpha", "int n, int m", "float alpha, int n",
                                Sample(scalars(30)).params, Sample(scalars(31)).params]):
        reason = r"ポインタ|pointer|float\s*\*" if j >= 2 else r"空|引数がありません|empty|float\s*\*"
        yield declaration_case(f"076_{j}", params, reason, host)
    for j, (bad, reason) in enumerate([
        (", int n", "カンマ|空|comma|empty"), ("float alpha,", "カンマ|空|comma|empty"),
        ("float", TYPE_ERROR), ("float x, float x", "重複|duplicate"),
        ("float x, int x", "重複|duplicate"), ("float 1x", TYPE_ERROR + "|識別子|identifier"),
        ("int x extra", TYPE_ERROR),
    ]):
        yield declaration_case(f"077_{j}", "float *C, " + bad, reason, host)
    for t in ("double", "unsigned int", "long", "short", "char", "size_t", "bool", "Widget", "half"):
        for pos in range(3):
            args = ["float *C", "float alpha"]
            args.insert(pos, t + " x")
            yield declaration_case(f"078_{t.replace(' ', '_')}_{pos}", ", ".join(args), TYPE_ERROR, host)
    for j, bad in enumerate(("int *x", "double *x", "void *x", "Widget *x", "float **x",
                             "float x[3]", "float (*x)(int)")):
        reason = "配列|array" if "[" in bad else r"ポインタ|pointer|\*"
        yield declaration_case(f"079_{j}", "float *C, int n, " + bad, reason, host)
    for j, bad in enumerate(("const float alpha", "volatile float alpha", "float& alpha",
                             "float alpha=1.0f", "signed int n", "float *const C")):
        yield declaration_case(f"080_{j}", "float *out, int m, " + bad, TYPE_ERROR + "|参照|デフォルト", host)
    names = ["__cuda2metalX", "class", "thread", "kernel", "metalDispatch", "metal_launch_k", "i"]
    for name in names + (["gridX", "blockX"] if host else []):
        yield declaration_case("081_" + name, "float *C, int n, float " + name, NAME_ERROR, host)
    yield from overflow(host)
    source = kernel("float *C, float alpha, int n")
    call = "k<<<1,1>>>(p,x,y);"
    for j, launch in enumerate(("k<<<1,1>>>(p,x);", "k<<<1,1>>>(p,x,y,z);", "k<<<1,1>>>(p,,y);",
                                "", call * 2, call.replace("k", "other"), "k<<<1,1>>>(p,(x,y);",
                                "k<<<1,1,0>>>(p,x,y);", "k<<<1,1,0,s>>>(p,x,y);")):
        reason = r"launch|起動|実引数|括弧" if host else r"単体|余剰|カーネル外|host|launch"
        yield f"083_{j}", mixed(source, launch), reason
    for label, bad, reason in [
        ("shared", source.replace(INDEX, "__shared__ float x[4];"), "__shared__"),
        ("y", source.replace("threadIdx.x", "threadIdx.y"), "インデックス|index"),
        ("z", source.replace("blockDim.x", "blockDim.z"), "インデックス|index"),
        ("index", source.replace(INDEX, "int i = threadIdx.x;"), "インデックス|index"),
        ("sync", source.replace(INDEX, "__syncthreads();"), "__syncthreads|同期"),
        ("multiple", source + kernel().replace("void k", "void other"), "複数|multiple"),
        ("device", "__device__ void f() {}\n" + source, "__device__|修飾"),
        ("define", "#define X 1\n" + source, "#|ディレクティブ|マクロ"),
    ]:
        yield "084_" + label, mixed(bad, call) if host else bad, reason
    for j, bad in enumerate(("int a, b", "long float x", "short int x", "double float x",
                             "int float x", "unsigned float x", "double x", "unsigned int x")):
        yield declaration_case(f"097_{j}", "float *C, " + bad, TYPE_ERROR, host)
    for label, expr in [("open", "C<:0]"), ("close", "C[0:>"), ("both", "C<:0:>")]:
        bad = kernel(body=INDEX + "\n" + expr + " = 1;")
        yield "099_" + label, mixed(bad) if host else bad, DIGRAPH_ERROR
    if host:
        yield "099_config", mixed(kernel(), "k<<<1,dims<:0>>>(p);"), DIGRAPH_ERROR
        yield "099_actual", mixed(kernel(), "k<<<1,1>>>(p:>);"), DIGRAPH_ERROR


def transitions(host):
    yield declaration_case("085_type", "float *C, int n, double x", TYPE_ERROR, host)
    _, source, reason = next(overflow(host))
    yield "085_count", source, reason
    if host:
        yield "085_launch", mixed(kernel("float *C, float x, int n"), "k<<<1,1>>>(p,x);"), "引数|launch"


def obstruct(out, target, host):
    # FM-099。後続の出力先で失敗しても先行ファイルの部分更新を検出する。
    out.mkdir(parents=True)
    for name in OUTPUTS if host else OUTPUTS[:1]:
        if name == target:
            (out / name).mkdir()
            (out / name / "keep").write_bytes(b"keep")
        else:
            (out / name).write_bytes(b"old\x00")


def output_obstacles(names):
    # FM-102。実効到達先に障害を置き、呼び出し側では未作成要素と .. を残したまま渡す。
    for name in names:
        suffix = name.replace(".", "_")
        yield "102_link_" + suffix, name, "link", LINK_ERROR
        yield "102_dir_" + suffix, name, "dir", DIR_ERROR
    yield "102_fifo", names[-1], "fifo", DIR_ERROR + "|FIFO"


@contextmanager
def output_obstacle(path, kind):
    if kind == "link":
        target = path.with_name("keep.cpp")
        target.write_bytes(b"keep\x00")
        path.symlink_to(target.name)
        yield
    elif kind == "dir":
        path.mkdir()
        (path / "keep").write_bytes(b"keep\x00")
        yield
    elif kind == "fifo":
        # 小さな生成物が誤って FIFO に書かれても、読み手待ちでテストを停止させない。
        os.mkfifo(path)
        reader = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        try:
            yield
            if not os.path.samestat(path.lstat(), os.fstat(reader)):
                raise AssertionError("出力先の FIFO が置換されました")
            if os.read(reader, 1):
                raise AssertionError("出力先の FIFO に書き込まれました")
        finally:
            os.close(reader)
    else:
        raise ValueError(f"未知の出力先種別: {kind}")
