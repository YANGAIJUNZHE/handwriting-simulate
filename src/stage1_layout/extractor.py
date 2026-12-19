"""Render the paper locally. Run with python -m src.stage1_layout.extractor."""

import argparse
from dataclasses import asdict
from html import escape
import json
from pathlib import Path
import re
import subprocess

from markdown_it import MarkdownIt

from ..config import OUTPUT_DIR, PAPER_MD, PageLayout
from ..inventory import APPENDIX, GLYPHS, MARKUP_SPANS, PLACEHOLDER
from ..storage import write_json
from ..writing_style import LEGACY_STYLE, resolve_style
from .stationery_grid import grid_settings, paginate


def _plot_data(rows):
    """Read the actual three plotted columns, retaining Table 1's precision."""
    def number(cell):
        match = re.fullmatch(r"\$(\d+(?:\.\d+)?)\s*\\times\s*10\^\{(-?\d+)\}\$", cell)
        if not match:
            raise ValueError(f"Unexpected Table 1 number: {cell!r}")
        return float("e".join(match.groups()))

    return [{"n": int(row[0]), "residual": number(row[2]), "error": number(row[3]),
             "bound": number(row[4])} for row in rows[1:]]


def _document(source, *, style=LEGACY_STYLE):
    equations, blocks, rows = [], [], []

    def protect(match):
        if match["code"] is not None:
            return match[0]
        key = len(equations)
        equations.append({"tex": (match["block"] or match["inline"]).strip(),
                          "display": match["block"] is not None})
        return f"\ue000{key}\ue001"

    def inline(children):
        tags = {"strong_open": "<strong>", "strong_close": "</strong>",
                "em_open": "<em>", "em_close": "</em>", "softbreak": " ",
                "hardbreak": "<br>"}
        result = []
        for token in children:
            if token.type == "code_inline":
                result.append(f"<code>{escape(token.content)}</code>")
            elif token.type == "text":
                for part in PLACEHOLDER.split(token.content):
                    if PLACEHOLDER.fullmatch(part):
                        result.append(f'<span data-eq="{int(part[1:-1])}"></span>')
                    else:
                        result.append(escape(part))
            else:
                result.append(tags.get(token.type, ""))
        return "".join(result)

    # A display between items in section 4 interrupts MarkdownIt's ordered list.
    # Keep the literal 2. and 3. markers by starting new blocks at those lines.
    protected = MARKUP_SPANS.sub(protect, source)
    protected = re.sub(r"(?<!\n)\n(?=\d+\. \*\*)", "\n\n", protected)
    tokens = MarkdownIt().enable("table").parse(protected)
    marker = ""
    for i, token in enumerate(tokens):
        if token.type == "list_item_open":
            marker = token.info + token.markup + " "
        elif token.type == "table_open":
            # A bold caption directly before a table need not carry a number.
            if (style.center_table_caption and blocks and blocks[-1]["kind"] == "paragraph"
                    and re.fullmatch(r"<strong>.*</strong>", blocks[-1]["html"])):
                blocks[-1]["kind"] = "caption"
            rows = []
            table = []
        elif token.type == "tr_open":
            rows.append([])
            table.append([])
        elif token.type == "table_close":
            blocks.append({"kind": "table", "rows": table})
        elif token.type in ("fence", "code_block"):
            for line in token.content.splitlines():
                blocks.append({"kind": "code", "html": escape(line) or "<br>"})
        elif token.type == "inline":
            tag = tokens[i - 1].tag
            if tag in ("th", "td"):
                table[-1].append(inline(token.children))
                rows[-1].append(PLACEHOLDER.sub(
                    lambda m: "$" + equations[int(m[0][1:-1])]["tex"] + "$", token.content))
                continue
            if token.children and token.children[0].type == "image":
                blocks.append({"kind": "figure", "alt": token.children[0].content,
                               "series": _plot_data(rows) if rows else []})
                continue
            kind = {"h1": "title", "h2": "h2", "h3": "h3"}.get(tag, "paragraph")
            if marker:
                kind = "list_item"
            elif PLACEHOLDER.fullmatch(token.content) and equations[int(token.content[1:-1])]["display"]:
                kind = "display_math"
            elif token.content.startswith(("**表 ", "**图 ")):
                kind = "caption"
            blocks.append({"kind": kind, "html": escape(marker) + inline(token.children)})
            marker = ""
    return blocks, equations


def extract_layout(paper_path=PAPER_MD, *, include_appendix=False, layout=PageLayout(),
                   output_path=None, edge_path=None, stationery=None, style=LEGACY_STYLE, seed=0):
    """Return a JSON-ready layout. Only write an artifact if output_path is supplied."""
    style = resolve_style(style)
    source = Path(paper_path).read_text(encoding="utf-8-sig")
    if not include_appendix:
        source = APPENDIX.split(source, 1)[0]
    blocks, equations = _document(source, style=style)
    if min(layout.size_px) <= 0 or layout.rule_spacing_mm <= 0:
        raise ValueError("Page size and rule spacing must be positive")
    settings = asdict(layout)
    settings["writing_style"] = style.name
    settings["single_row_table_header"] = bool(style.table_no_rules and style.table_natural_wander)
    if stationery is not None:
        settings.update(grid_settings(layout, stationery))
    request = {"blocks": blocks, "equations": equations, "symbols": GLYPHS,
               "layout": settings, "size": layout.size_px,
               "edgePath": str(edge_path) if edge_path else None}
    result = subprocess.run(
        ["node", str(Path(__file__).with_name("extract_layout.mjs"))],
        input=json.dumps(request, ensure_ascii=False), text=True, encoding="utf-8",
        capture_output=True, timeout=120,
    )
    if result.returncode:
        raise RuntimeError(f"Layout extraction failed:\n{result.stderr}")
    pages = json.loads(result.stdout)
    if stationery is not None:
        pages = paginate(pages[0], blocks, settings, stationery, style=style, seed=seed)
    document = {"schema_version": 1, "include_appendix": include_appendix,
                "style": style.name, "layout": settings, "pages": pages}
    if output_path is not None:
        write_json(Path(output_path), document)
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-appendix", action="store_true")
    parser.add_argument("--ruled-paper", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "layout_ast.json")
    args = parser.parse_args()
    doc = extract_layout(include_appendix=args.include_appendix,
                         layout=PageLayout(ruled_paper=args.ruled_paper), output_path=args.output)
    print(f"Wrote {len(doc['pages'])} pages to {args.output}")


if __name__ == "__main__":
    main()
