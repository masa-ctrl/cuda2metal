"""FM-090～FM-095、FM-098。出力ごとに独立した参照値を使う実機用 CUDA 入力。"""
from pathlib import Path

from tests.fixtures.phase5_2.contract import Arg, Sample

OUTPUT = Arg("float*", "C", "z.ptr")
MIN_INT = "(-2147483647 - 1)"


def render(label, args, body, expected, grid=1):
    template = Path(__file__).with_suffix(".cu").read_text(encoding="utf-8")
    sample = Sample(tuple(args))
    for key, text in {"CASE": "FM-" + label, "PARAMS": sample.params, "ACTUAL": sample.actual,
                      "BODY": body, "EXPECTED": expected, "GRID": str(grid)}.items():
        template = template.replace("@" + key + "@", text)
    return template


def transfers(label, values, last=False):
    # 1 thread だけが各 slot を別要素に保存する。int は float 化する前に比較する。
    args, body, expected = [], [], []
    for j, (dtype, value) in enumerate(values):
        name = f"s{j}"
        args.append(Arg(dtype, name, value))
        if dtype == "int":
            expr = f"({name} == {value} ? 1.0f : 0.0f)"
            reference = "1.0f"
        else:
            expr = name
            reference = value
        body.append(f"C[{j}] = {expr};")
        expected.append(f"expected[{j}] = {reference};")
    args.insert(len(args) if last else 0, OUTPUT)
    return label, render(label, args, "if (i == 0) {\n" + "\n".join(body) + "\n}", "\n".join(expected))


def smoke_cases():
    # FM-090。0x1.000002p0f は 1.0f の次の binary32（0x3F800001）。
    floats = [("float", v) for v in ("0.0f", "-0.0f", "1.5f", "-2.25f", "0.1f", "1.0f", "0x1.000002p0f")]
    for j, entry in enumerate(floats):
        yield transfers(f"090_single_{j}", [entry])
    yield transfers("090_all", floats)

    # FM-091。GPU へ渡す値と Host 参照式を別々に指定し、stride の固定化も検出する。
    signed_body = "if (i < limit) C[i] = (float)(offset + stride * i);"
    for limit in (-2147483648, -5, 0, 1, 255, 256, 257, 1024):
        label = "091_limit_" + str(limit).replace("-", "neg")
        value = MIN_INT if limit == -2147483648 else str(limit)
        args = [Arg("int", "offset", "-7"), Arg("int", "stride", "3"), Arg("int", "limit", value), OUTPUT]
        yield label, render(label, args, signed_body,
                            f"for (int j = 0; j < {value}; ++j) expected[j] = 3 * j - 7;",
                            max(1, (limit + 255) // 256))
    label = "091_stride_neg2_limit_257"
    args = [Arg("int", "offset", "5"), Arg("int", "stride", "-2"), Arg("int", "limit", "257"), OUTPUT]
    yield label, render(label, args, signed_body,
                        "for (int j = 0; j < 257; ++j) expected[j] = 5 - 2 * j;", grid=2)

    for n in (1, 255, 256, 257, 1024):
        values = {"A": Arg("const float*", "A", "x.ptr"), "B": Arg("const float*", "B", "y.ptr"),
                  "C": OUTPUT, "a": Arg("float", "alpha", "-1.5f"), "b": Arg("float", "beta", "0.25f"),
                  "n": Arg("int", "n", str(n))}
        for order in ("AaBbCn", "abnABC", "ABCabn", "aAbBnC"):
            label = f"092_{order}_{n}"
            yield label, render(label, [values[k] for k in order],
                                "if (i < n) C[i] = alpha * A[i] + beta * B[i];",
                                f"for (int j = 0; j < {n}; ++j) expected[j] = -14.75f - 4.25f * j;",
                                (n + 255) // 256)
        if n == 1:
            # 入力と係数が同時に交換されても積和だけでは検出できない。
            yield "092_identity", render("092_identity", list(values[k] for k in "AaBbCn"),
                                         "if (i < n) { C[0] = A[0]; C[1] = alpha; C[2] = B[0]; C[3] = beta; }",
                                         "expected[0] = 10; expected[1] = -1.5f; expected[2] = 1; expected[3] = 0.25f;")

    yield transfers("093_precision", [("int", "16777217"), ("float", "1.25f"), ("int", "-7"),
                                      ("float", "-2.5f"), ("float", "-0.0f")])
    values = [("float", f"-{j}.25f") if j % 2 else ("int", str(100 + j)) for j in range(30)]
    yield transfers("094_first", values)
    yield transfers("094_last", values, last=True)
    yield transfers("098_extremes", [("int", "2147483647"), ("float", "0x1.fffffep127f"),
                                      ("int", MIN_INT), ("float", "-0x1.fffffep127f"),
                                      ("float", "0x1p-126f"), ("float", "-0.0f")])

    args = [OUTPUT, Arg("float", "alpha", "1.25f"), Arg("int", "n", "2")]
    yield "095_local", render("095_local", args,
                              "float x = alpha; int y = n; x += 1.0f; ++y; if (i < y) C[i] = x;",
                              "for (int j = 0; j < 3; ++j) expected[j] = 2.25f;")
    for label, assignment in [("095_assign", "alpha = 2.0f;"), ("095_add", "alpha += 1.0f;"),
                              ("095_increment", "++n;")]:
        yield label, render(label, args, assignment + " if (i < n) C[i] = alpha;", ""), assignment
