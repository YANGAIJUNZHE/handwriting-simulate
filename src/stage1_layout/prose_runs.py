"""Group contiguous prose Hanzi glyphs into line-bound ProseRuns for continuous stroke generation."""

from collections import defaultdict
from statistics import median

PROSE_BLOCKS = frozenset({"paragraph", "list_item"})


def _is_prose_hanzi(glyph) -> bool:
    return (
        not glyph.get("eq_id")
        and glyph.get("block_kind") in PROSE_BLOCKS
        and glyph.get("kind") == "hanzi"
    )


def _make_run(page_index: int, line_id, glyphs: list[dict], occurrence: int) -> dict:
    text = "".join(g["text"] for g in glyphs)
    x0 = min(g["x"] for g in glyphs)
    y0 = min(g["y"] for g in glyphs)
    x1 = max(g["x"] + g["w"] for g in glyphs)
    y1 = max(g["y"] + g["h"] for g in glyphs)
    em = median(g.get("font_size_px", 54.0) for g in glyphs)
    baseline_y = median(g.get("baseline_y", g["y"] + g["h"]) for g in glyphs)
    pressure_bias = median(g.get("pressure_bias", 0.0) for g in glyphs)
    return {
        "run_key": f"p{page_index}:l{line_id}:occ{occurrence}:{text}",
        "page_index": page_index,
        "line_id": line_id,
        "occurrence": occurrence,
        "text": text,
        "glyph_ids": [g["id"] for g in glyphs],
        "x": round(x0, 3),
        "y": round(y0, 3),
        "w": round(x1 - x0, 3),
        "h": round(y1 - y0, 3),
        "em": round(em, 3),
        "baseline_y": round(baseline_y, 3),
        "pressure_bias": round(pressure_bias, 4),
        "stationery_row": glyphs[0].get("stationery_row"),
    }


def extract_prose_runs(page: dict, *, min_len: int = 2, max_len: int = 24) -> list[dict]:
    """Extract contiguous Hanzi prose runs on a page without crossing lines, math, or punctuation."""
    if min_len < 1 or max_len < min_len:
        raise ValueError(f"Invalid prose run length bounds: min_len={min_len}, max_len={max_len}")

    by_line = defaultdict(list)
    for g in page.get("glyphs", []):
        by_line[g["line_id"]].append(g)

    runs = []
    seen_text = defaultdict(int)
    page_index = page.get("page_index", 0)

    for line_id, line_glyphs in by_line.items():
        current = []

        def flush():
            nonlocal current
            if len(current) >= min_len:
                for start in range(0, len(current), max_len):
                    chunk = current[start : start + max_len]
                    if len(chunk) >= min_len:
                        txt = "".join(g["text"] for g in chunk)
                        occ = seen_text[txt]
                        seen_text[txt] += 1
                        runs.append(_make_run(page_index, line_id, chunk, occ))
            current = []

        for g in line_glyphs:
            if _is_prose_hanzi(g):
                current.append(g)
            else:
                flush()
        flush()
    return runs


def export_document_prose_runs(layout_ast: dict, *, min_len: int = 2, max_len: int = 24) -> dict:
    """Build a JSON-ready manifest of all ProseRuns across a document for Colab DiffInk inference."""
    all_runs = []
    unique_texts = {}
    for page in layout_ast.get("pages", []):
        page_runs = extract_prose_runs(page, min_len=min_len, max_len=max_len)
        for run in page_runs:
            all_runs.append(run)
            unique_texts.setdefault(run["text"], 0)
            unique_texts[run["text"]] += 1

    return {
        "schema": "diffink_prose_manifest_v1",
        "style": layout_ast.get("style", "legacy"),
        "page_count": len(layout_ast.get("pages", [])),
        "run_count": len(all_runs),
        "unique_text_count": len(unique_texts),
        "min_len": min_len,
        "max_len": max_len,
        "runs": all_runs,
    }
