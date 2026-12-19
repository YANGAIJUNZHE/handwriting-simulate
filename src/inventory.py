"""Count writing targets in the rendered Markdown, including figure descriptions.

Glyph IDs are literal Unicode characters. Punctuation and math intentionally
overlap: a tablet sample for a shared glyph can be used in either context.
Counts for punctuation cover all contexts. Math counts cover math occurrences
plus Latin letters and digits from prose, table cells and optional code.
"""

import argparse
from collections import Counter
import re
import unicodedata

from .config import INVENTORY_PATH, PAPER_MD, ProjectConfig
from .storage import write_json


APPENDIX = re.compile(r"^##\s+附[：:]\s*核心计算程序.*$", re.MULTILINE)
PROCEDURAL = {
    r"\frac": "分式线", r"\sqrt": "根号", r"\int": "积分号", r"\sum": "求和号",
    r"\left": "伸缩左定界符", r"\right": "伸缩右定界符", r"\hat": "帽形重音",
}
GLYPHS = {
    r"\kappa": "κ", r"\sigma": "σ", r"\lambda": "λ", r"\delta": "δ",
    r"\varepsilon": "ε", r"\alpha": "α", r"\in": "∈", r"\le": "≤",
    r"\ge": "≥", r"\neq": "≠", r"\approx": "≈", r"\gg": "≫",
    r"\times": "×", r"\cdot": "·", r"\dots": "…", r"\|": "‖", r"\Vert": "‖",
    r"\lVert": "‖", r"\rVert": "‖", r"\{": "{", r"\}": "}", r"\%": "%",
    r"\mathbb{R}": "ℝ",
}
LABELS = {
    "κ": "卡帕 κ", "σ": "西格玛 σ", "λ": "拉姆达 λ", "δ": "德尔塔 δ",
    "ε": "艾普西隆 ε", "α": "阿尔法 α", "ℝ": "实数集", "‖": "范数双竖线",
    "×": "乘号", "·": "点乘号", "…": "省略号", "∈": "属于", "≈": "约等于",
    "≠": "不等于", "≤": "小于等于", "≥": "大于等于", "≫": "远大于",
    "=": "等号", "<": "小于", ">": "大于", "+": "加号", "-": "减号或连字符",
    "*": "星号", "/": "斜线", "%": "百分号", "–": "短横线", "|": "竖线",
    "(": "左圆括号", ")": "右圆括号", "[": "左方括号", "]": "右方括号",
    "{": "左花括号", "}": "右花括号", ".": "小数点或英文句点", ",": "英文逗号",
    "（": "中文左括号", "）": "中文右括号", "、": "顿号", "，": "中文逗号",
    "。": "句号", "：": "中文冒号", "；": "分号", "“": "左引号", "”": "右引号",
    '"': "英文双引号", ":": "英文冒号", "@": "矩阵乘法符", "_": "下划线",
}
# Four actual characters per group. Keeping this explicit makes the reference
# set stable when appendix frequencies change.
REFERENCE_GROUPS = {
    "独体": "一人大小", "左右": "矩阵扰误", "上下": "算条界等",
    "包围或半包围": "因图同病", "复杂多部件": "微缩激谱",
}
MATH_TOKEN = re.compile(r"\\mathbb\{R\}|\\text\{--\}|\\[a-zA-Z]+|\\.|.", re.S)
# Protect math before Markdown unescapes backslashes or splits table cells.
# Code spans and fences keep their literal contents.
MARKUP_SPANS = re.compile(
    r"(?P<code>(?P<fence>\x60{3,}|~{3,})[^\n]*\n.*?^(?P=fence)[ \t]*$"
    r"|(?P<ticks>\x60+)[^\n]*?(?P=ticks))"
    r"|(?P<display>\$\$)(?P<block>.+?)\$\$|(?<!\\)\$(?P<inline>[^\n$]+?)(?<!\\)\$",
    re.M | re.S,
)
PLACEHOLDER = re.compile(r"(\ue000[0-9]+\ue001)")


def is_hanzi(glyph: str) -> bool:
    return len(glyph) == 1 and unicodedata.name(glyph, "").startswith("CJK UNIFIED IDEOGRAPH-")


def math_glyphs(source, structures):
    for token in MATH_TOKEN.findall(source):
        if token in GLYPHS:
            yield GLYPHS[token]
        elif token in PROCEDURAL:
            structures[token] += 1
        elif token in (r"\max", r"\min"):
            yield from token[1:]
        elif token == r"\text{--}":
            yield "–"
        elif token in (r"\mathrm", r"\text", r"\quad", r"\qquad", "{", "}", "^", "_") or token.isspace():
            continue
        elif token.startswith("\\"):
            raise ValueError(f"Unmapped math command {token!r}")
        else:
            yield token


def glyph_entry(glyph: str, count: int) -> dict:
    if glyph.isascii() and glyph.isalpha():
        label = ("大写 " if glyph.isupper() else "小写 ") + glyph
    elif glyph.isdigit():
        label = "数字 " + glyph
    else:
        label = LABELS.get(glyph, glyph)
    return {"id": glyph, "glyph": glyph, "label": label, "count": count}


def entries(counts: Counter) -> list[dict]:
    return [glyph_entry(ch, n) for ch, n in
            sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))]


def count_document(source: str) -> dict:
    # Serving an already generated inventory does not require the Markdown parser.
    from markdown_it import MarkdownIt

    hanzi, punct, math = Counter(), Counter(), Counter()
    structures = Counter(dict.fromkeys(PROCEDURAL, 0))
    formulas = []

    def protect(match):
        if match["code"] is not None:
            return match[0]
        formulas.append(match["block"] or match["inline"])
        return f"\ue000{len(formulas) - 1}\ue001"

    def record(glyph, in_math=False):
        if is_hanzi(glyph):
            hanzi[glyph] += 1
        if unicodedata.category(glyph)[0] in "PS":
            punct[glyph] += 1
        if (in_math and not is_hanzi(glyph)) or (glyph.isascii() and glyph.isalnum()):
            math[glyph] += 1

    def scan(tokens):
        for token in tokens:
            if token.children:
                scan(token.children)
            elif token.type == "text":
                for part in PLACEHOLDER.split(token.content):
                    if PLACEHOLDER.fullmatch(part):
                        for glyph in math_glyphs(formulas[int(part[1:-1])], structures):
                            record(glyph, in_math=True)
                    else:
                        for glyph in part:
                            record(glyph)
            elif token.type in ("code_inline", "fence", "code_block"):
                for glyph in token.content:
                    record(glyph)
            elif token.type == "list_item_open" and token.info.isdigit():
                for glyph in token.info + token.markup:
                    record(glyph)

    scan(MarkdownIt().enable("table").parse(MARKUP_SPANS.sub(protect, source)))
    refs = [{**glyph_entry(ch, hanzi[ch]), "structure": kind}
            for kind, group in REFERENCE_GROUPS.items() for ch in group if hanzi[ch]]
    procedural = [{"command": cmd, "label": label, "count": structures[cmd]}
                  for cmd, label in PROCEDURAL.items()]
    return {"hanzi": entries(hanzi), "punctuation": entries(punct),
            "math_symbols": entries(math), "procedural_structures": procedural,
            "sdt_reference_hanzi": refs}


def verify_document_coverage(source: str, samples_dir=None) -> dict:
    """Verify every Hanzi & math/punctuation symbol in `source` has captured/SDT vector strokes."""
    from .config import USER_SAMPLES_DIR
    from .stage2_strokes.hanzi_track import variants
    from .storage import read_json

    root = samples_dir or USER_SAMPLES_DIR
    sdt = read_json(root / "hanzi_strokes.json") or {}
    overrides = read_json(root / "hanzi_override.json") or {}
    math_samples = read_json(root / "math_symbols.json") or {}
    sdt_chars = sdt.get("characters", sdt)
    ovr_chars = overrides.get("characters", overrides)
    sym_map = math_samples.get("symbols", math_samples)

    inv = count_document(source)
    missing_hanzi = sorted(
        row["id"] for row in inv["hanzi"]
        if not (variants(sdt_chars.get(row["id"])) or variants(ovr_chars.get(row["id"])))
    )
    req_syms = {row["id"] for key in ("math_symbols", "punctuation") for row in inv[key]}
    missing_symbols = sorted(ch for ch in req_syms if not variants(sym_map.get(ch)))
    if missing_hanzi or missing_symbols:
        raise ValueError(
            f"Document uses out-of-inventory glyphs: missing_hanzi={missing_hanzi}, "
            f"missing_symbols={missing_symbols}"
        )
    return inv


def build_inventory(include_appendix: bool = ProjectConfig().include_appendix) -> dict:
    source = PAPER_MD.read_text(encoding="utf-8-sig")
    body = count_document(APPENDIX.split(source, 1)[0])
    full = count_document(source)
    counts = {}
    for label, section in (("without_appendix", body), ("with_appendix", full)):
        if len(section["sdt_reference_hanzi"]) != 20:
            raise ValueError("The paper changed. Choose 20 SDT reference characters from its text.")
        counts[label] = {key: {"unique": sum(row["count"] > 0 for row in rows),
                               "occurrences": sum(row["count"] for row in rows)}
                         for key, rows in section.items()}
        # Punctuation already includes its math occurrences.
        capture = {row["id"]: row["count"] for key in ("math_symbols", "punctuation")
                   for row in section[key]}
        counts[label]["capture_symbols"] = {"unique": len(capture), "occurrences": sum(capture.values())}
    return {"include_appendix": include_appendix, "counts": counts,
            **(full if include_appendix else body)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-appendix", action="store_true", default=ProjectConfig().include_appendix)
    inventory = build_inventory(parser.parse_args().include_appendix)
    write_json(INVENTORY_PATH, inventory, pretty=True)
    for label, counts in inventory["counts"].items():
        print(label, " ".join(f"{k}={v['unique']}" for k, v in counts.items()))
    print(f"Wrote {INVENTORY_PATH} (include_appendix={inventory['include_appendix']})")


if __name__ == "__main__":
    main()
