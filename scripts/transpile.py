#!/usr/bin/env python3
# =============================================================================
# scripts/transpile.py
# CUDA カーネル → Metal Shading Language (MSL) 簡易トランスパイラ
#
# 対応スコープ（Phase 5-2 / P52-FM-v1.2）:
#   - __global__ void で修飾された単一の関数
#   - float* / const float* が 1個以上、int / float スカラーが 0個以上（順序は任意、総数 31個まで）
#   - 1次元スレッドインデックス (blockDim.x * blockIdx.x + threadIdx.x) が 0個または 1個
#   - プリプロセッサディレクティブは #include <...> と #include "..." のみ
#   - 上記以外の構文・型は推測せず ValueError で拒否する（Reject-First）
#
# 使い方:
#   python3 scripts/transpile.py <input.cu> [output.metal]
#   出力先を省略すると .local/transpiled/<stem>.metal に保存する。
#   ホストコードを含む入力は E2E モードになり、.local/transpiled/ に4ファイルを出力する。
#
# 変換ルール（Translation Contract）:
#   __global__ void f(...)   → kernel void f(...)
#   const float *name        → device const float* name [[buffer(N)]]
#   float *name              → device float* name       [[buffer(N)]]
#   int name                 → constant int& name       [[buffer(N)]]
#   float name               → constant float& name     [[buffer(N)]]
#                              （どちらも読み取り専用。カーネル内での代入は MSL コンパイラが拒否する）
#   int i = blockDim.x * blockIdx.x + threadIdx.x;
#                            → uint の [[thread_position_in_grid]] を内部引数で受け、
#                              INT_MAX の上限ガード後に int i として定義する
#   N は CUDA の宣言順に 0 から始まる連番。
#
# 設計の要点: 同じ長さのマスク
#   コメントとリテラルを同じ長さの別文字に置き換えた「マスク済みコード」を作り、
#   構文の判定はマスク側、出力の切り出しは原文側で行う。両者の位置は常に一致するので、
#   コメントや文字列の中の偽の構文を無視しながら、原文をそのまま保持できる。
# =============================================================================

import io
import json
import os
import re
import stat
import sys
from pathlib import Path
from typing import List, NamedTuple, Optional, Tuple

# 生成コードが内部で使う識別子の接頭辞。入力側での使用を禁止して名前の衝突を防ぐ。
_RESERVED_PREFIX = '__cuda2metal'
_THREAD_ID = _RESERVED_PREFIX + '_tid'
_ARG_ARRAY = _RESERVED_PREFIX + 'Args'

# metal_launch_<kernel>() の先頭2引数。カーネル引数と同名だと launcher が壊れる。
_LAUNCHER_PARAMS = ('gridX', 'blockX')

# metal_bridge.h の kMetalMaxBufferSlots と同じ値。Metal の [[buffer(N)]] は N = 0〜30。
_MAX_BUFFER_SLOTS = 31

# 値渡しで受け取れる型。どちらも CUDA と MSL で同じ 32-bit 表現を持つため、setBytes で
# ビット列をそのまま渡せる。double は MSL になく、long などは表現が保証されないので含めない。
_SCALAR_TYPES = ('int', 'float')

# 生成する launcher が参照する名前。入力側で宣言されると、本物の関数や型が隠れてしまう。
_GLUE_NAMES = ('metalDispatch', 'MetalArgDesc', 'MetalArgKind',
               'kMetalMaxBufferSlots', 'kMetalMaxScalarBytes', 'METALLIB_PATH')

# CUDA C++ では普通の識別子だが、MSL では予約語や組み込み型になる名前と、拡張修飾子。
_MSL_RESERVED = frozenset("""
    __restrict__ __restrict restrict
    kernel device constant thread threadgroup threadgroup_imageblock ray_data
    object_data sampler metal uint ushort uchar ulong half bfloat
""".split())

_CPP_KEYWORDS = frozenset("""
    _Alignas _Alignof _Atomic _Bool _Complex _Generic _Imaginary _Noreturn
    _Static_assert _Thread_local
    alignas alignof and and_eq asm auto bitand bitor bool break case catch char
    char16_t char32_t class compl const const_cast constexpr continue decltype
    default delete do double dynamic_cast else enum explicit export extern false
    float for friend goto if inline int long mutable namespace new noexcept not
    not_eq nullptr operator or or_eq private protected public register
    reinterpret_cast restrict return short signed sizeof static static_assert
    static_cast struct switch template this thread_local throw true try typedef
    typeid typename union unsigned using virtual void volatile wchar_t while xor
    xor_eq
""".split())

# スレッド間の同期や SIMD 幅に依存する CUDA の組み込み。対応する MSL の
# threadgroup_barrier() や simd_shuffle() などへの変換を実装するまでは拒否する。
# 接頭辞ではなく完全な名前で列挙し、利用者が定義した似た名前を巻き込まないようにする。
_UNSUPPORTED_BUILTINS = frozenset("""
    warpSize __syncthreads __syncwarp
    __threadfence __threadfence_block __threadfence_system
    __syncthreads_count __syncthreads_and __syncthreads_or
    __barrier_sync __barrier_sync_count
    __shfl __shfl_up __shfl_down __shfl_xor
    __shfl_sync __shfl_up_sync __shfl_down_sync __shfl_xor_sync
    __ballot __ballot_sync __activemask __any __any_sync __all __all_sync
    __match_any_sync __match_all_sync
    __reduce_add_sync __reduce_min_sync __reduce_max_sync
    __reduce_and_sync __reduce_or_sync __reduce_xor_sync
""".split())

# =============================================================================
# 正規表現パターン定義
# すべてマスク済みコードに適用する。
# =============================================================================

# 字句スキャナ。選択肢は上から順に試されるため、並び順に意味がある。
#   word: 識別子と数値。1'024 の桁区切りを文字リテラルの開始と誤認しないよう、
#         数値全体を1つの字句として読み進める。
_LEX_RE = re.compile(
    r'''(?P<line>//[^\r\n]*)'''
    r'''|(?P<block>/\*.*?\*/)'''
    r'''|(?P<open_comment>/\*)'''
    r'''|(?P<raw>(?<!\w)(?:u8|[uUL])?R")'''
    r'''|(?P<string>"(?:\\.|[^"\\\r\n])*")'''
    r'''|(?P<char>'(?:\\.|[^'\\\r\n])*')'''
    r'''|(?P<open_literal>["'])'''
    r'''|(?P<word>\.?\d(?:[eEpP][+-]|'\w|[\w.])*|\w+)''',
    re.DOTALL
)

# 標準空白 (\t \n \v \f \r とスペース) 以外の制御文字。
_CONTROL_RE = re.compile(r'[\x00-\x08\x0e-\x1f\x7f-\x9f]')

# ASCII 以外の空白（NBSP、全角スペースなど）。U+180E は Python の \s に含まれないが、
# 古い Unicode で空白だったため、clang が空白として扱う場合に備えて加える。
_NON_ASCII_SPACE_RE = re.compile(r'[^\S\x00-\x7f]|\u180e')

# trigraph。`??/` は `\` を表す。C++17 では廃止されたが、Metal コンパイラは今も展開する。
_TRIGRAPH_RE = re.compile(r"\?\?[=/'()!<>-]")

# 行末のバックスラッシュ継続。clang は後続の空白も継続とみなすため、それに合わせる。
_SPLICE_RE = re.compile(r'\\[ \t\f\v]*(?:[\r\n]|\Z)')

# プリプロセッサディレクティブ1行。グループ 1: 名前、グループ 2: 残り
_DIRECTIVE_RE = re.compile(r'(?:\A|(?<=[\r\n]))[ \t\f\v]*#[ \t\f\v]*(\w*)([^\r\n]*)')

# #include の `include` より後ろ。閉じ記号の後ろに空白（コメントを含む）以外を許さない。
_INCLUDE_TARGET_RE = re.compile(r'\s*(?:<[^<>]+>|(?P<quoted>"+))\s*')
_QUOTED_HEADER_RE = re.compile(r'"[^"\r\n]+"')

# ダイグラフ。%: は #、<% %> は { }、<: :> は [ ] の別表記であり、ディレクティブや括弧、
# 配列型引数の検査をすり抜けてしまう。
# 例外として、`std::vector<::ns::T>` の `<::` は C++11 以降 `<` と `::` に分かれる
# （直後が `:` か `>` の場合を除く）。正しいコードなので拒否しない。
# https://eel.is/c++draft/lex.pptoken
_DIGRAPH_RE = re.compile(r'%:|<%|%>|<:(?!:(?![:>]))|:>')

# 値がソースの行・ファイル・展開順で決まるマクロと組み込み関数。
_POSITION_MACRO_RE = re.compile(
    r'\b(?:__(?:LINE|FILE|FILE_NAME|BASE_FILE|INCLUDE_LEVEL|COUNTER|TIMESTAMP)__'
    r'|__builtin_(?:LINE|COLUMN|FILE|FILE_NAME|source_location))\b')

_QUALIFIER_RE = re.compile(r'\b__(?:device|host|shared|constant|managed)__\b')
_KERNEL_SIG_RE = re.compile(r'__global__\s+void\s+([A-Za-z_]\w*)\s*\(', re.ASCII)

# 引数は宣言全体を fullmatch で照合する。部分一致では末尾の余分なトークンを見逃す。
_POINTER_RE = re.compile(r'(const\s+)?(\w+)\s*\*\s*([A-Za-z_]\w*)', re.ASCII)
_SCALAR_RE = re.compile(r'(\w+)\s+([A-Za-z_]\w*)', re.ASCII)
_ARG_QUALIFIER_RE = re.compile(r'\b(?:const|volatile|signed|register|static|restrict|__restrict(?:__)?)\b')

_THREAD_IDX_RE = re.compile(
    r'(?<!\w)int\s+([A-Za-z_]\w*)\s*=\s*'
    r'blockDim\.x\s*\*\s*blockIdx\.x\s*\+\s*threadIdx\.x\s*;',
    re.ASCII
)

_BRACKETS = {'(': ')', '[': ']', '{': '}'}


# =============================================================================
# 字句解析と共通ヘルパー
# =============================================================================

def _line_of(source: str, pos: int) -> str:
    return f"（{source.count(chr(10), 0, pos) + 1}行目）"


def _blank(text: str, start: int, end: int) -> str:
    """text[start:end] を同じ長さの空白に置き換える。位置の対応を保つために使う。"""
    return text[:start] + ' ' * (end - start) + text[end:]


def _mask(source: str) -> str:
    """
    コメントを空白、文字列・文字リテラルを引用符の連続に置き換えた同じ長さの文字列を返す。

    ブロックコメント内の改行も空白にする。C++ ではコメントは1個の空白として扱われ、
    `#include <x> /* 改行 */ 余剰` のディレクティブはコメントの後ろまで続くため。

    @raises ValueError 継続行、Raw String、閉じていないコメントやリテラルがある場合
    """
    splice = _SPLICE_RE.search(source)
    if splice:
        raise ValueError(
            f"行末のバックスラッシュによる継続行は未対応です{_line_of(source, splice.start())}。")

    def replace(m: 're.Match') -> str:
        kind, text = m.lastgroup, m.group()
        if kind == 'word':
            return text
        if kind in ('line', 'block'):
            return ' ' * len(text)
        if kind in ('string', 'char'):
            return text[0] * len(text)
        where = _line_of(source, m.start())
        if kind == 'raw':
            raise ValueError(f'Raw String リテラル (R"...") は未対応です{where}。')
        if kind == 'open_comment':
            raise ValueError(f"ブロックコメント /* が閉じられていません{where}。")
        raise ValueError(f"文字列または文字リテラルが閉じられていません{where}。")

    return _LEX_RE.sub(replace, source)


def _match_bracket(text: str, start: int) -> int:
    """text[start] の開き括弧に対応する閉じ括弧の位置を返す。対応が崩れていれば -1。"""
    stack = []
    for pos in range(start, len(text)):
        ch = text[pos]
        if ch in _BRACKETS:
            stack.append(_BRACKETS[ch])
        elif ch in ')]}':
            if ch != stack.pop():
                return -1
            if not stack:
                return pos
    return -1


def _open_brackets(text: str) -> Optional[str]:
    """
    text の終わりで閉じられていない開き括弧を、外側から順に並べて返す（例: '{('）。
    種類の違う括弧で閉じている場合や、開き括弧のない閉じ括弧がある場合は None。
    """
    stack = ''
    for ch in text:
        if ch in _BRACKETS:
            stack += ch
        elif ch in ')]}':
            if not stack or _BRACKETS[stack[-1]] != ch:
                return None
            stack = stack[:-1]
    return stack


def _split_commas(text: str) -> List[str]:
    """
    括弧の外側にあるカンマだけで分割し、前後の空白を除いて返す。

    @raises ValueError 括弧の対応が崩れている場合。深さを正しく数えられず、
                       区切りのカンマを見落とすため、分割結果を信用できない
    """
    if _open_brackets(text) != '':
        raise ValueError(f"括弧の開閉が対応していません: {text.strip()!r}")
    parts, depth, start = [], 0, 0
    for pos, ch in enumerate(text):
        if ch in _BRACKETS:
            depth += 1
        elif ch in ')]}':
            depth -= 1
        elif ch == ',' and depth == 0:
            parts.append(text[start:pos].strip())
            start = pos + 1
    parts.append(text[start:].strip())
    return parts


# =============================================================================
# 引数パース
# =============================================================================

class _Arg(NamedTuple):
    """
    カーネル引数1個。リスト内の位置がそのまま [[buffer(N)]] のスロット番号になる。

    MSL、launcher、記述子の型名はすべて type から作る。int と float はどちらも 4 バイトで、
    食い違っても Runtime のサイズ検査では見つからず、別の値として読まれてしまうため。
    """
    type: str          # ポインタなら指す先の型、スカラーなら値の型
    is_pointer: bool
    is_const: bool
    name: str

    def cpp(self) -> str:
        """launcher の宣言。Host 側の型検査を保つため const を維持する。"""
        const = 'const ' if self.is_const else ''
        return f"{const}{self.type}{'*' if self.is_pointer else ''} {self.name}"

    def msl(self, slot: int) -> str:
        """
        MSL の引数宣言。
        device  : GPU バッファのアドレス空間（CUDA の global memory に相当）
        constant: 全スレッドが同じ値を読む定数空間。setBytes の値は参照で受け取る。
        """
        space = f'device {self.cpp()}' if self.is_pointer else f'constant {self.type}& {self.name}'
        return f'    {space} [[buffer({slot})]]'

    def descriptor(self, slot: int) -> str:
        """metalDispatch() に渡す MetalArgDesc の初期化子。"""
        if self.is_pointer:
            return f'{{MetalArgKind::Buffer, {slot}, {self.name}, 0}}'
        return f'{{MetalArgKind::Scalar, {slot}, &{self.name}, sizeof({self.type})}}'


def _parse_arg(raw: str) -> _Arg:
    """引数宣言1個を解析する。未対応の宣言は原因を示して ValueError にする。"""
    pointer = _POINTER_RE.fullmatch(raw)
    if pointer and _ARG_QUALIFIER_RE.fullmatch(pointer[3]):
        # `float * __restrict__` のように変数名を省略すると、修飾子が変数名に見える。
        raise ValueError(
            f"未対応の引数: 修飾子 '{pointer[3]}' は未対応です（変数名もありません）: {raw!r}")
    if pointer and pointer[2] == 'float':
        return _Arg(pointer[2], True, bool(pointer[1]), pointer[3])
    scalar = _SCALAR_RE.fullmatch(raw)
    if scalar and scalar[1] in _SCALAR_TYPES:
        return _Arg(scalar[1], False, False, scalar[2])

    # ここから先は拒否が確定しており、診断を選ぶだけ。
    if _ARG_QUALIFIER_RE.search(raw) and not pointer:
        raise ValueError(f"未対応の引数: 対応していない修飾子が含まれています: {raw!r}")
    if pointer:
        raise ValueError(f"未対応の引数: ポインタ型 '{pointer[2]}*' は未対応です（float* のみ対応）: {raw!r}")
    if '*' in raw:
        raise ValueError(f"未対応の引数: ポインタ引数のパースに失敗しました: {raw!r}")
    if scalar:
        raise ValueError(
            f"未対応の引数: スカラー型 '{scalar[1]}' は未対応です（int と float のみ対応）: {raw!r}")
    if '&' in raw:
        raise ValueError(f"未対応の引数: 参照型の引数は未対応です（値渡しにしてください）: {raw!r}")
    if '=' in raw:
        raise ValueError(f"未対応の引数: デフォルト引数は未対応です: {raw!r}")
    raise ValueError(f"未対応の引数: 引数の宣言を解釈できません: {raw!r}")


def _parse_args(text: str) -> List[_Arg]:
    """引数リスト全体を解析し、個数と名前の制約を検査する。"""
    if text.strip() in ('', 'void'):
        raise ValueError("カーネル引数がありません。float* または const float* が 1個以上必要です。")
    if '[' in text:
        raise ValueError(
            "未対応の引数: 配列型引数 ([]) が含まれています。"
            "ポインタ形式 (float *a) に書き換えてください。")
    if re.search(r'\bunsigned\b', text):
        raise ValueError(
            "未対応の引数: unsigned 型修飾子が含まれています。スカラー引数は int と float のみ対応しています。")

    parts = _split_commas(text)
    if '' in parts:
        raise ValueError("カーネル引数の宣言に空要素または余分なカンマがあります。")
    args = [_parse_arg(part) for part in parts]

    names = [arg.name for arg in args]
    for name in names:
        if name in _CPP_KEYWORDS:
            raise ValueError(f"引数名に C/C++ の予約語は使用できません: '{name}'")
        if names.count(name) > 1:
            raise ValueError(f"引数名が重複しています: '{name}'")

    if not any(arg.is_pointer for arg in args):
        raise ValueError("ポインタ引数がありません。float* または const float* が 1個以上必要です。")
    if len(args) > _MAX_BUFFER_SLOTS:
        raise ValueError(
            f"カーネル引数が上限を超えています: {len(args)}個"
            f"（Metal のバッファスロットは {_MAX_BUFFER_SLOTS}個まで）。")
    return args


# =============================================================================
# 翻訳単位の解析
# =============================================================================

class _Unit(NamedTuple):
    """解析済みの入力。位置はすべて source と code で共通。"""
    source: str        # 原文
    code: str          # マスク済みコード。ディレクティブ行も空白にしてある
    host_code: str     # code からカーネルも除いたもの
    has_host: bool     # カーネルの外に #include 以外のコードがあるか
    name: str
    args: List[_Arg]
    start: int         # `__global__` の位置
    end: int           # 本体を閉じる `}` の次の位置
    body_start: int    # 本体の `{` の次の位置


def _check_directive(source: str, m: 're.Match') -> None:
    """
    正規形式の #include 以外のディレクティブを拒否する。

    このトランスパイラはプリプロセスを行わない。マクロや条件分岐を通すと、launch が
    展開後に消えるなど、ここで見えているコードと実際のコードが食い違う。
    """
    where = _line_of(source, m.end())
    if m[1] != 'include':
        raise ValueError(
            f"プリプロセッサディレクティブ #{m[1]} は未対応です{where}。"
            '使用できるのは #include <...> と #include "..." のみです。')
    target = _INCLUDE_TARGET_RE.fullmatch(m[2])
    if target and target['quoted']:
        # マスク後は `"a" "b"` と1個の文字列を区別できないことがあるため、原文でも確かめる。
        begin = m.start(2) + target.start('quoted')
        end = m.start(2) + target.end('quoted')
        target = _QUOTED_HEADER_RE.fullmatch(source, begin, end)
    if not target:
        raise ValueError(
            f"#include の形式が不正か、同じ行に余剰トークンがあります{where}。"
            '#include <...> または #include "..." だけを1行に記述してください。')


def _parse_unit(source: str) -> _Unit:
    """transpile() と transpile_e2e() に共通の解析。両 API の拒否条件をここで揃える。"""
    try:
        source.encode('utf-8')
    except UnicodeEncodeError as e:
        raise ValueError(
            f"UTF-8 にエンコードできない文字 U+{ord(source[e.start]):04X} が"
            f"含まれています{_line_of(source, e.start)}。") from e
    control = _CONTROL_RE.search(source)
    if control:
        # clang は NUL を空白として読み飛ばす。`\0#if 0` はここではディレクティブに見えないが、
        # clang では有効になり、変換した launch が黙って消える。コメント内も含めて拒否する。
        raise ValueError(
            f"制御文字 U+{ord(control[0]):04X} が含まれています{_line_of(source, control.start())}。"
            "使用できるのは空白、タブ、改行、復帰、改ページ、垂直タブのみです。")
    masked = _mask(source)

    reserved = re.search(rf'\b{_RESERVED_PREFIX}\w*', masked)
    if reserved:
        raise ValueError(
            f"'{_RESERVED_PREFIX}' で始まる識別子は生成コード用の予約名です: "
            f"'{reserved[0]}'{_line_of(source, reserved.start())}")
    digraph = _DIGRAPH_RE.search(masked)
    if digraph:
        raise ValueError(
            f"ダイグラフ '{digraph[0]}' は未対応です{_line_of(source, digraph.start())}。")
    space = _NON_ASCII_SPACE_RE.search(masked)
    if space:
        # clang は警告だけで空白として扱う。行頭の全角スペースに続く #define も有効になり、
        # 引数がマクロで置き換わって計算結果が変わる。
        raise ValueError(
            f"ASCII 以外の空白文字 U+{ord(space[0]):04X} がコード中にあります"
            f"{_line_of(source, space.start())}。半角スペースに置き換えてください。")

    # --- プリプロセッサ ---
    code = masked
    includes = list(_DIRECTIVE_RE.finditer(masked))
    for m in includes:
        _check_directive(source, m)
        code = _blank(code, m.start(), m.end())
    # 正規の #include を除いた後の # は、行頭の判定をすり抜けたディレクティブか、
    # マクロ定義の外では無効な演算子 (#, ##) であり、どちらも正しいコードには現れない。
    stray = code.find('#')
    if stray != -1:
        raise ValueError(
            f"未対応のプリプロセッサ記号 '#' がコード中にあります{_line_of(source, stray)}。"
            '使用できるのは独立した行の #include <...> と #include "..." のみです。')
    if re.search(r'\b_Pragma\b', code):
        raise ValueError("プリプロセッサ演算子 _Pragma は未対応です（#pragma と同じ扱い）。")
    position = _POSITION_MACRO_RE.search(code)
    if position:
        # カーネルを .metal に切り出すと行番号やファイル名が変わり、計算結果も変わる。
        raise ValueError(
            f"位置や展開順で値が変わるマクロ '{position[0]}' は未対応です"
            f"{_line_of(source, position.start())}。")

    # --- カーネルの位置 ---
    qualifier = _QUALIFIER_RE.search(code)
    if qualifier:
        raise ValueError(
            f"{qualifier[0]} は未対応の CUDA 修飾子です{_line_of(source, qualifier.start())}。"
            "対応する関数は __global__ void カーネル 1個のみです。")
    starts = [m.start() for m in re.finditer(r'\b__global__\b', code)]
    if not starts:
        raise ValueError(
            "__global__ void カーネル関数が見つかりません。\n"
            "対応フォーマット: __global__ void funcName(args) { ... }")
    signatures = [_KERNEL_SIG_RE.match(code, pos) for pos in starts]
    if None in signatures:
        pos = starts[signatures.index(None)]
        raise ValueError(
            "__global__ 関数は `__global__ void 名前(引数)` の形式のみ対応しています"
            f"{_line_of(source, pos)}。")
    if len(starts) > 1:
        raise ValueError(
            f"複数の __global__ void カーネルが検出されました ({len(starts)}個)。"
            "1ファイル1カーネルのみ対応しています。")

    signature, start = signatures[0], starts[0]
    # 直前に static や template<...> が残る場合、カーネルの除去後にそれらが次の宣言へ
    # 付いて意味が変わる。文の区切りの直後だけを許可する。
    before = code[:start].rstrip()
    if _open_brackets(before) != '' or (before and before[-1] not in ';}'):
        raise ValueError(
            "カーネルはファイルスコープに、他の修飾子や宣言を前に付けずに定義してください"
            f"{_line_of(source, start)}。")

    paren = signature.end() - 1
    close = _match_bracket(code, paren)
    if close == -1 or re.search(r'[{};]', code[paren:close]):
        raise ValueError("カーネル引数リストの括弧が正しく閉じられていません。")
    args = _parse_args(code[paren + 1:close])

    opening = re.compile(r'\s*\{').match(code, close + 1)
    if not opening:
        raise ValueError("カーネル本体の '{' が見つかりません")
    closing = _match_bracket(code, opening.end() - 1)
    if closing == -1:
        raise ValueError("カーネル本体の '{}' ブロックが正しく閉じられていません")
    end = closing + 1

    # カーネル内の `// ...??/` は、MSL では継続行になって次の行までコメントに変わる。
    # Host 側は C++17 なので展開されず、"what??!" のような文字列も安全に通せる。
    trigraph = _TRIGRAPH_RE.search(source, start, end)
    if trigraph:
        raise ValueError(
            f"カーネル内の trigraph '{trigraph[0]}' は未対応です{_line_of(source, trigraph.start())}。"
            "Metal コンパイラが別の文字に展開し、コードの意味が変わります。")

    for m in includes:
        if start <= m.start() < end:
            raise ValueError(
                f"カーネル内のプリプロセッサディレクティブ #{m[1]} は未対応です{_line_of(source, m.end())}。")

    # --- 生成する launcher との衝突 ---
    # Host 側での宣言も対象にする。同名の関数があるとオーバーロード解決でそちらが
    # 選ばれ、GPU を起動しないまま成功に見えるおそれがある。
    for name in (*_GLUE_NAMES, f'metal_launch_{signature[1]}'):
        collision = re.search(rf'\b{name}\b', code)
        if collision:
            raise ValueError(
                f"識別子 '{name}' は生成コードの名前と衝突しています"
                f"{_line_of(source, collision.start())}。")

    host_code = _blank(code, start, end)
    return _Unit(source, code, host_code, bool(host_code.strip()),
                 signature[1], args, start, end, opening.end())


def _check_kernel_names(unit: _Unit) -> None:
    """
    カーネル内の名前が MSL の予約語や、未対応の CUDA 組み込みではないことを確認する。

    宣言と使用を構文的に区別せず、型としての `uint` なども含めて一律に拒否する。
    識別子全体で照合するため、`warpSizeHint` のような別の名前は対象にならない。
    他の誤りの診断を隠さないよう、最後に検査する。
    """
    if unit.name in _CPP_KEYWORDS:
        raise ValueError(f"カーネル名に C/C++ の予約語は使用できません: '{unit.name}'")
    for m in re.finditer(r'\w+', unit.code[unit.start:unit.end]):
        if m[0] in _UNSUPPORTED_BUILTINS:
            raise ValueError(
                f"CUDA の組み込み変数・同期命令・warp 命令 '{m[0]}' は未対応です"
                f"{_line_of(unit.source, unit.start + m.start())}。")
        if m[0] in _MSL_RESERVED:
            raise ValueError(
                f"識別子 '{m[0]}' は MSL の予約語または未対応の修飾子のため、カーネル内では使用できません"
                f"{_line_of(unit.source, unit.start + m.start())}。")


# =============================================================================
# MSL 生成
# =============================================================================

def _extract_thread_index(unit: _Unit) -> Tuple[str, str]:
    """
    本体からスレッドインデックスの宣言文を取り除き、(変数名, 残りの本体) を返す。
    宣言がなければ変数名は空文字列になる。

    宣言文は MSL 関数の冒頭へ移動する。移動で意味が変わり得る位置にある宣言は拒否する。
    """
    code = unit.code[unit.body_start:unit.end - 1]
    body = unit.source[unit.body_start:unit.end - 1]

    if '<<<' in code:
        raise ValueError("カーネル内での CUDA launch (<<<>>>) は未対応です。")
    if re.search(r'\b(?:blockIdx|threadIdx|blockDim|gridDim)\s*\.\s*[yz]\b', code):
        raise ValueError(
            "契約外のスレッドインデックスパターン: "
            "1次元スレッドインデックス (blockDim.x * blockIdx.x + threadIdx.x) のみ対応しています。"
            ".y / .z を使う多次元インデックスは未対応です。")

    matches = list(_THREAD_IDX_RE.finditer(code))
    if len(matches) > 1:
        raise ValueError(
            f"1次元スレッドインデックスの計算が複数あります（{len(matches)}個）。1個のみ対応しています。")

    rest = code
    if matches:
        rest = _blank(code, matches[0].start(), matches[0].end())
    if re.search(r'\b(?:blockIdx|threadIdx|blockDim|gridDim)\b', rest):
        raise ValueError(
            "1次元スレッドインデックスのパターンが認識できませんでした。"
            "サポート形式: int <var> = blockDim.x * blockIdx.x + threadIdx.x;")
    if not matches:
        return '', body

    m = matches[0]
    var = m[1]
    if var in _CPP_KEYWORDS:
        raise ValueError(f"スレッドインデックスの変数名に C/C++ の予約語は使用できません: '{var}'")
    before = code[:m.start()]
    if _open_brackets(before) != '' or (before.strip() and before.rstrip()[-1] not in ';}'):
        raise ValueError(
            "1次元スレッドインデックスの計算は、カーネル本体直下の独立した int 宣言文として記述してください。")
    if var in (arg.name for arg in unit.args):
        raise ValueError(f"スレッドインデックス変数 '{var}' がカーネル引数と同名で衝突しています。")
    if re.search(rf'\b{var}\b', before):
        raise ValueError(f"スレッドインデックス変数 '{var}' が宣言より前で使われています。")

    # マスク側が空白の文字（空白とコメント）だけを残し、宣言文の途中のコメントを保持する。
    head, tail = body[:m.start()], body[m.end():]
    kept = ''.join(c for c, masked in zip(body[m.start():m.end()], m[0]) if masked.isspace())
    if not kept.strip():
        kept = ''
        blank_line = re.match(r'[ \t]*\r?\n', tail)
        if blank_line and not head.rpartition('\n')[2].strip():
            head, tail = head.rstrip(' \t'), tail[blank_line.end():]
    return var, head + kept + tail


def _generate_msl(unit: _Unit) -> str:
    """解析済みのカーネルから MSL ソースを組み立てる。"""
    var, body = _extract_thread_index(unit)
    _check_kernel_names(unit)
    params = [arg.msl(slot) for slot, arg in enumerate(unit.args)]
    guard = ''
    if var:
        # [[thread_position_in_grid]] は uint だが、CUDA 側の変数は int である。
        # uint のまま比較すると負の n が巨大な正数に変換され、範囲外へ書き込んでしまう。
        # そのため内部引数で受け、int に収まることを確認してから int として定義する。
        params.append(f'    uint {_THREAD_ID} [[thread_position_in_grid]]')
        guard = (
            f'    if ({_THREAD_ID} > 2147483647u) {{ return; }}\n'
            f'    int {var} = static_cast<int>({_THREAD_ID});\n')

    params_str = ',\n'.join(params)
    body = body.strip('\r\n')
    return (
        "// Auto-generated by cuda2metal transpiler\n"
        "// Source: CUDA kernel → Metal Shading Language\n"
        "//\n"
        "// 警告: このファイルは自動生成されています。直接編集しないでください。\n"
        "// 再生成: python3 scripts/transpile.py <input.cu>\n"
        "\n"
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        f"kernel void {unit.name}(\n"
        f"{params_str}\n"
        ") {\n"
        f"{guard}"
        f"{body}\n"
        "}\n"
    )


def transpile(source: str) -> str:
    """
    カーネル単体の CUDA ソースを MSL ソースに変換する。

    @param source  CUDA ソースコード。カーネルの外には #include とコメントだけを書ける
    @return        変換後の MSL ソースコード
    @raises ValueError  対応範囲外の入力の場合
    """
    unit = _parse_unit(source)
    if unit.has_host:
        # 黙って捨てると、変換されなかったコードに利用者が気づけない。
        raise ValueError("カーネル外に余剰コードがあります。単体変換ではカーネル定義 1個のみ対応しています。")
    return _generate_msl(unit)


# =============================================================================
# E2E 変換処理: 混在 .cu → 4ファイル出力
# =============================================================================

def _generate_host(unit: _Unit) -> str:
    """
    ホストコードからカーネルを除き、唯一の launch を metal_launch_<func>() に置換する。

    置換は記号と関数名だけの最小編集にする。引数を組み立て直すと、途中にある
    `// コメント` が後続のコードを飲み込むなど、原文の意味を壊すおそれがある。
    """
    code = unit.host_code
    launches = [m.start() for m in re.finditer('<<<', code)]
    if not launches:
        raise ValueError(
            "有効な CUDA launch (<<<grid, block>>>) が見つかりません。"
            "コメントと文字列を除くホストコードに launch が 1件必要です。")
    if len(launches) > 1:
        raise ValueError(
            f"複数の CUDA launch (<<<>>>) が検出されました ({len(launches)}個)。"
            "1ファイルあたり 1 launch のみ対応しています。")

    left = launches[0]
    where = _line_of(unit.source, left)
    name = re.search(r'(\w+)\s*\Z', code[:left])
    if not name:
        raise ValueError(f"不正な CUDA launch です{where}: <<< の直前にカーネル名がありません。")
    if name[1] != unit.name:
        raise ValueError(
            f"launch 名 '{name[1]}' が kernel 名 '{unit.name}' と一致しません{where}。"
            "<<<>>> の直前の関数名を __global__ void の定義名と一致させてください。")

    # 関数やマクロの引数の中にある launch は、展開後に実行される保証がない。
    before = code[:name.start()].rstrip()
    enclosing = _open_brackets(before)
    if not enclosing or enclosing.strip('{') or before[-1] not in '{;}':
        raise ValueError(
            f"不正な CUDA launch です{where}: "
            "launch は関数の {} ブロック直下に、独立した文として記述してください。")

    # --- 起動構成 <<<grid, block>>> ---
    right = code.find('>>>', left)
    config = code[left + 3:right]
    if right == -1 or ';' in config:
        raise ValueError(
            f"不正な CUDA launch です{where}: '>>>' がないか、起動構成に ';' が含まれています。")
    # find() は `<<<<` の先頭3文字、`>>>>` の先頭3文字に一致し、余った1文字が式に混ざる。
    if config.lstrip().startswith('<') or config.rstrip().endswith('>') \
            or code[right + 3:].lstrip().startswith('>'):
        raise ValueError(
            f"不正な CUDA launch です{where}: 区切り記号 <<< または >>> の前後に余分な '<' / '>' があります。")
    if _open_brackets(config) != '':
        raise ValueError(f"不正な CUDA launch です{where}: 起動構成の括弧の開閉が対応していません。")
    dims = _split_commas(config)
    if len(dims) != 2 or '' in dims:
        # 第3引数以降（shared memory のサイズと stream）は Metal 側に渡せない。
        raise ValueError(
            f"不正な CUDA launch です{where}: 起動構成は <<<grid, block>>> の2要素のみ対応しています。")
    if re.search(r'\bdim3\b|[{}]', config):
        raise ValueError(
            f"不正な CUDA launch です{where}: 起動構成の dim3 と波括弧は未対応です。1次元の整数を指定してください。")

    # --- 実引数 (args); ---
    opening = re.compile(r'\s*\(').match(code, right + 3)
    paren = opening.end() - 1 if opening else -1
    close = _match_bracket(code, paren) if opening else -1
    if close == -1 or not re.compile(r'\s*;').match(code, close + 1):
        raise ValueError(
            f"不正な CUDA launch です{where}: `名前<<<grid, block>>>(引数);` の形式で記述してください。")
    arguments = code[paren + 1:close]
    # 括弧の対応と引数の個数は合っていても、式としては成立しない記号。
    stray = re.search(r';|<<<|>>>', arguments)
    if stray:
        raise ValueError(
            f"不正な CUDA launch です{where}: 実引数の中に区切り記号 '{stray[0]}' が含まれています。")
    actual = _split_commas(arguments)
    if '' in actual:
        raise ValueError(f"launch の実引数に空要素があります{where}。引数の個数を確認してください。")
    if len(actual) != len(unit.args):
        raise ValueError(
            f"launch の引数個数が一致しません{where}: "
            f"カーネルの宣言は {len(unit.args)}個、実引数は {len(actual)}個です。")

    # 後ろから編集すると、前方の位置がずれない。
    host = unit.source
    edits = [
        (unit.start, unit.end, ''),
        (name.start(1), name.end(1), f'metal_launch_{unit.name}'),
        (left, left + 3, '('),
        (right, right + 3, ', '),
        (paren, paren + 1, ''),
    ]
    for start, end, text in sorted(edits, reverse=True):
        host = host[:start] + text + host[end:]
    # launcher ヘッダーは組み込み型だけを使うため、先頭に置いても他の include に依存しない。
    return '#include "metal_launchers.h"\n' + host


def _generate_launchers(unit: _Unit, stem: str) -> Tuple[str, str]:
    """metal_launchers.h と metal_launchers.cpp の内容を返す。"""
    names = [arg.name for arg in unit.args]
    for reserved in _LAUNCHER_PARAMS:
        if reserved in names:
            raise ValueError(f"引数名 '{reserved}' は launcher の仮引数と衝突するため使用できません。")

    params = [f'unsigned int {name}' for name in _LAUNCHER_PARAMS]
    params += [arg.cpp() for arg in unit.args]
    signature = f"void metal_launch_{unit.name}({', '.join(params)})"
    descriptors = ''.join(
        f'        {arg.descriptor(slot)},\n' for slot, arg in enumerate(unit.args))
    default_path = json.dumps(stem + '.metallib', ensure_ascii=False)
    banner = (
        "// Auto-generated by cuda2metal transpiler\n"
        "// 警告: このファイルは自動生成されています。直接編集しないでください。\n"
        "// 再生成: python3 scripts/transpile.py <input.cu>\n"
    )

    header = (
        f"{banner}"
        "#pragma once\n"
        "\n"
        f"// CUDA の {unit.name}<<<gridX, blockX>>>(...) に相当する同期起動。\n"
        "// 起動の成否は直後の cudaGetLastError() で確認できる。\n"
        f"{signature};\n"
    )
    implementation = (
        f"{banner}"
        "\n"
        '#include "metal_launchers.h"\n'
        "#include <cuda2metal/metal_bridge.h>\n"
        "\n"
        "// METALLIB_PATH: ビルド時定義（-DMETALLIB_PATH=...）で注入する。\n"
        "// 未定義の場合は、実行時のカレントディレクトリにあるファイルを使う。\n"
        "#ifndef METALLIB_PATH\n"
        f"#define METALLIB_PATH {default_path}\n"
        "#endif\n"
        "\n"
        f"{signature} {{\n"
        "    // {種別, [[buffer(N)]] の N, データ, バイト数}\n"
        f"    const MetalArgDesc {_ARG_ARRAY}[] = {{\n"
        f"{descriptors}"
        "    };\n"
        "    // CUDA の launch 構文は値を返さない。エラーは lastError に記録される。\n"
        f'    (void)metalDispatch(METALLIB_PATH, "{unit.name}", gridX, blockX,\n'
        f"                        {_ARG_ARRAY}, {len(unit.args)});\n"
        "}\n"
    )
    return header, implementation


def _e2e_output_names(stem: str) -> Tuple[str, str, str, str]:
    return f'{stem}.metal', f'{stem}_host.cpp', 'metal_launchers.h', 'metal_launchers.cpp'


def _check_stem(stem: str) -> None:
    """stem がファイル名1個分であることを確認し、出力先ディレクトリの外への書き込みを防ぐ。"""
    # `\` は macOS では普通の文字だが、Windows では区切りになるため OS によらず拒否する。
    if (stem in ('', '.', '..') or re.search(r'[/\\\x00-\x1f\x7f-\x9f\ud800-\udfff]', stem)
            or Path(stem).name != stem):
        raise ValueError(
            f"出力ファイルの基底名 (stem) が不正です: {stem!r}。"
            "パス区切りと制御文字を含まないファイル名を指定してください。")


def _require_directory(path: Path) -> None:
    if not path.is_dir():
        raise ValueError(f"出力先ディレクトリを作成できません。ディレクトリではないパスがあります: {path}")


def _effective_path(path: Path) -> Path:
    """
    途中のディレクトリをすべて作成した場合に path が指す場所を、何も作成せずに求める。

    `missing/../out` は、missing がない間は OS から「存在しない」と見えるため、out が
    リンクや入力ファイルでも検査を素通りし、mkdir() が missing を作った時点で out に届く。
    検査と書き込みの両方に戻り値を使うことで、この食い違いをなくす。

    先頭から1要素ずつ進み、途中のリンクは OS と同じく `..` の適用前にたどる（文字列だけで
    `link/..` を消すと別の場所になる）。最後の要素がリンクかどうかは呼び出し側が検査する
    ため、たどらずに残す。

    @raises ValueError 途中に、ディレクトリ以外のものやリンク先のないリンクがある場合
    """
    absolute = path.absolute()
    parts = absolute.parts[1:]
    current = Path(absolute.anchor)
    for index, part in enumerate(parts):
        if part == '..':
            current = current.parent
            continue
        current = current / part
        if index == len(parts) - 1:
            break
        try:
            current.lstat()
        except FileNotFoundError:
            continue  # これから作成する要素。直後の `..` は1つ前に戻るだけになる
        _require_directory(current)
        current = Path(os.path.realpath(current))
    return current


def _reject_symlinks(paths: List[Path]) -> None:
    """
    出力対象そのものがシンボリックリンクなら拒否する。

    write_bytes() はリンクをたどるため、出力先の外にある別のファイルを上書きしてしまう。
    exists() はリンク先のないリンクを見逃すので、リンク自体を is_symlink() で調べる。
    祖先のリンクは対象にしない（macOS の /tmp と /var は OS 標準のリンク）。
    """
    for path in paths:
        if path.is_symlink():
            raise ValueError(f"出力先がシンボリックリンクのため書き込めません: {path}")


def _reject_non_files(paths: List[Path]) -> None:
    """
    出力ファイルの位置に、通常ファイル以外のものが既にあれば拒否する。

    書き込み中に初めて失敗すると、先に書いた生成物だけが新しくなる。FIFO では読み手が
    現れるまで停止し、デバイスファイルでは生成物が残らないまま成功に見える。
    """
    for path in paths:
        try:
            mode = path.stat().st_mode
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(mode):
            raise ValueError(f"出力先に通常ファイルではないもの（ディレクトリなど）が既にあります: {path}")


def transpile_e2e(source: str, stem: str, output_dir: Path) -> None:
    """
    ホストコードとカーネルコードが混在する .cu ファイルを4ファイルに変換して出力する。

    出力ファイル:
      <stem>.metal          : Metal シェーダー
      <stem>_host.cpp       : ホストコード（<<<>>> を metal_launch_* 呼び出しに置換）
      metal_launchers.h     : グルー関数の宣言
      metal_launchers.cpp   : グルー関数の実装（metalDispatch() を呼び出す）

    @param source      .cu ファイル全体の文字列
    @param stem        出力ファイルの基底名（例: "vector_add_main"）
    @param output_dir  出力先ディレクトリ
    @raises ValueError 対応範囲外の入力の場合、出力対象がシンボリックリンクや通常ファイル
                       以外の場合、出力先ディレクトリを作成できない場合。このとき出力先には一切触れない
    """
    _check_stem(stem)
    unit = _parse_unit(source)
    host = _generate_host(unit)
    header, implementation = _generate_launchers(unit, stem)
    # 全ファイルをバイト列まで確定させてから書き込む。write_text() はファイルを空にした後で
    # エンコードするため、そこで失敗すると既存の生成物が壊れ、新旧の混在も起きる。
    contents = [text.encode('utf-8')
                for text in (_generate_msl(unit), host, header, implementation)]

    # 4件すべてを調べ終えてから書き始める。1件ずつ調べて書くと、途中で拒否したときに
    # 新旧の生成物が混在する。
    output_dir = _effective_path(output_dir)
    outputs = [output_dir / name for name in _e2e_output_names(stem)]
    _reject_symlinks([output_dir])
    if output_dir.exists():
        _require_directory(output_dir)
    _reject_symlinks(outputs)
    _reject_non_files(outputs)
    base = os.path.realpath(output_dir)
    for output in outputs:
        if os.path.dirname(os.path.realpath(output)) != base:
            raise ValueError(f"出力ファイルが出力先ディレクトリの外を指しています: {output}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for output, content in zip(outputs, contents):
        output.write_bytes(content)


# =============================================================================
# エントリーポイント
# =============================================================================

def _reject_overwriting_input(input_path: Path, outputs: List[Path]) -> None:
    for output in outputs:
        if output.exists() and output.samefile(input_path):
            raise ValueError(f"出力先が入力ファイルと同じです: {output}")


def _run(input_path: Path, output_args: List[str]) -> None:
    """入力を読み込み、モードを判定して変換する。"""
    if len(output_args) > 1:
        raise ValueError(f"余分な引数があります: {' '.join(output_args[1:])}")

    default_dir = Path(__file__).resolve().parent.parent / '.local' / 'transpiled'
    source = input_path.read_text(encoding='utf-8-sig')

    # コメント内の起動例などに惑わされないよう、実コードだけでモードを決める。
    unit = _parse_unit(source)
    if unit.has_host or '<<<' in unit.code or '>>>' in unit.code:
        if output_args:
            raise ValueError(
                "ホストコードを含む入力（E2E モード）では出力ファイルを指定できません。"
                "4ファイルを .local/transpiled/ に出力します。")
        names = _e2e_output_names(input_path.stem)
        _reject_overwriting_input(input_path, [default_dir / name for name in names])
        transpile_e2e(source, input_path.stem, default_dir)
        print("E2E変換完了 (4ファイル出力):")
        print(f"  入力    : {input_path}")
        print(f"  出力先  : {default_dir}")
        print(f"  生成物  : {', '.join(names)}")
        return

    output_path = Path(output_args[0]) if output_args else default_dir / (input_path.stem + '.metal')
    output_path = _effective_path(output_path)
    _reject_symlinks([output_path])
    _reject_non_files([output_path])
    _reject_overwriting_input(input_path, [output_path])
    msl = transpile(source).encode('utf-8')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(msl)
    print("変換完了:")
    print(f"  入力: {input_path}")
    print(f"  出力: {output_path}")


def main() -> None:
    """
    コマンドライン引数を受け取り、変換を実行する。

    使い方:
      python3 scripts/transpile.py <input.cu>
      python3 scripts/transpile.py <input.cu> <output.metal>
    """
    # 端末の文字コードで表せない文字は \uXXXX と表示する。既定の strict では、ファイルを
    # 書き終えた後の print が UnicodeEncodeError になり、成功した変換が失敗に見える。
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors='backslashreplace')

    if len(sys.argv) < 2:
        print(f"使い方: python3 {sys.argv[0]} <input.cu> [output.metal]", file=sys.stderr)
        print("  output.metal を省略すると .local/transpiled/<stem>.metal に保存します。", file=sys.stderr)
        sys.exit(1)

    input_path = Path(sys.argv[1])
    if not input_path.is_file():
        print(f"エラー: 入力ファイルが見つかりません: {input_path}", file=sys.stderr)
        sys.exit(1)

    try:
        _run(input_path, sys.argv[2:])
    except (ValueError, OSError) as e:
        # UTF-8 として読めない入力の UnicodeDecodeError も ValueError に含まれる。
        print(f"変換エラー: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
