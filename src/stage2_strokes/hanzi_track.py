"""Track A. A manual correction replaces all SDT variants for that Hanzi."""

from ..writing_style import LEGACY_STYLE
from .geometry import fit_strokes


def variants(entry):
    """Accept capture records, SDT variant lists and bare stroke arrays."""
    if isinstance(entry, dict):
        entry = entry.get("variants", entry.get("strokes", []))
    if not entry:
        return []
    if isinstance(entry[0], dict):
        return [item["strokes"] for item in entry if item.get("strokes")]
    if isinstance(entry[0][0][0], (list, tuple)):
        return entry
    return [entry]


def sampled_strokes(glyph, entry, source, rng, recent, *, style=LEGACY_STYLE, seed=0):
    options = variants(entry)
    if not options:
        return []
    key = source, glyph["symbol_id"]
    # Keep the manuscript stream varied even when figure labels interrupt
    # it. With two candidates, the immediately preceding use takes priority.
    body = glyph.get("block_kind") != "figure_label"
    allowed = list(range(len(options)))
    if recent is not None and len(allowed) > 1:
        if key in recent:
            allowed.remove(recent[key])
        previous = recent.get(("body", *key))
        if body and len(allowed) > 1 and previous in allowed:
            allowed.remove(previous)
    index = rng.choice(allowed)
    if recent is not None:
        recent[key] = index
        if body:
            recent["body", *key] = index
    is_formula_math = (
        source == "math_symbols"
        and bool(glyph.get("eq_id"))
        and glyph.get("block_kind") not in {"figure_label", "page_number", "table_cell", "code"}
    )
    paths = fit_strokes(options[index], glyph, source, rng, sample=True,
                        warp=source == "hanzi_override" and len(options) == 1,
                        math_warp=is_formula_math, style=style, seed=seed)
    for path in paths:
        path["variant"] = index
    return paths


def hanzi_strokes(glyph, overrides, sdt, rng, recent=None, *, style=LEGACY_STYLE, seed=0):
    key = glyph["symbol_id"]
    for source, database in (("hanzi_override", overrides), ("sdt", sdt)):
        paths = sampled_strokes(glyph, database.get(key), source, rng, recent, style=style, seed=seed)
        if paths:
            return source, paths
    return "font_fallback", []
