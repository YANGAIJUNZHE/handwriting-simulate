"""Track B. Symbols shared between prose and mathematics use the same ID."""

from ..writing_style import LEGACY_STYLE
from .builtin_math_strokes import builtin_strokes
from .geometry import fit_strokes
from .hanzi_track import sampled_strokes


def math_strokes(glyph, samples, rng, recent=None, *, style=LEGACY_STYLE, seed=0):
    key = glyph["symbol_id"]
    paths = sampled_strokes(glyph, samples.get(key), "math_symbols", rng, recent, style=style, seed=seed)
    if paths:
        return "math_symbols", paths
    paths = builtin_strokes(key)
    if paths:
        return "builtin_math", fit_strokes(paths, glyph, "builtin_math", rng, style=style, seed=seed)
    return "font_fallback", []
