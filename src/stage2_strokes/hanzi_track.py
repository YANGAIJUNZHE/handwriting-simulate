"""Track A. A manual correction replaces all SDT variants for that Hanzi."""

from math import hypot
from random import Random

from ..writing_style import LEGACY_STYLE
from .geometry import cubic, fit_strokes, stroke


def _unit_vec(a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    dist = hypot(dx, dy)
    if dist < 1e-6:
        return None
    return dx / dist, dy / dist, dist


def _carry_pen(paths, glyph, *, style=LEGACY_STYLE, seed=0):
    """Apply subtle intra-character stroke momentum and occasional light connecting flights."""
    if (
        not style.continuous_prose
        or glyph.get("kind") != "hanzi"
        or glyph.get("block_kind") not in {"paragraph", "list_item"}
        or len(paths) < 2
    ):
        return paths

    speed = float(glyph.get("writing_speed", 0.0))
    em = float(glyph.get("font_size_px", 54.0))
    c_rng = Random(f"carry:{seed}:{glyph.get('id', '')}:{glyph.get('symbol_id', '')}")
    out = [paths[0]]
    flight_added = False

    for nxt in paths[1:]:
        prev = out[-1]
        p_pts = prev.get("points") or []
        n_pts = nxt.get("points") or []
        if len(p_pts) >= 2 and len(n_pts) >= 2:
            p1, p2 = p_pts[-1], n_pts[0]
            v1_info = _unit_vec(p_pts[-2], p1)
            v2_info = _unit_vec(p2, n_pts[1])
            vg_info = _unit_vec(p1, p2)
            if v1_info and v2_info and vg_info:
                v1x, v1y, _ = v1_info
                v2x, v2y, _ = v2_info
                vgx, vgy, d = vg_info
                dot1 = v1x * vgx + v1y * vgy
                dot2 = vgx * v2x + vgy * v2y
                dot12 = v1x * v2x + v1y * v2y

                # Subtle exit/entry momentum carry for forward-compatible consecutive strokes.
                if d <= 0.34 * em and dot1 >= 0.15 and dot2 >= 0.15 and dot12 >= -0.15:
                    pull1 = min(2.0, d * c_rng.uniform(0.05, 0.09))
                    pull2 = min(1.6, d * c_rng.uniform(0.04, 0.07))
                    p_pts[-1] = [round(p1[0] + vgx * pull1, 3), round(p1[1] + vgy * pull1, 3), p1[2]]
                    n_pts[0] = [round(p2[0] - vgx * pull2, 3), round(p2[1] - vgy * pull2, 3), p2[2]]
                    p1, p2 = p_pts[-1], n_pts[0]
                    d = hypot(p2[0] - p1[0], p2[1] - p1[1])

                # Occasional delicate intra-character ligature (轻牵丝) during fast continuous phrases.
                if (
                    not flight_added
                    and speed >= 0.18
                    and 0.045 * em <= d <= 0.24 * em
                    and dot1 >= 0.42
                    and dot2 >= 0.38
                    and dot12 >= 0.15
                ):
                    prob = min(0.55, 0.18 + 0.30 * max(0.0, speed - 0.18))
                    if "casia_short_jump_rate" in glyph:
                        observed = float(glyph["casia_short_jump_rate"])
                        prob *= max(0.35, min(1.15, observed / 0.25))
                        prob = min(0.45, prob)
                    if c_rng.random() < prob:
                        c1 = (p1[0] + v1x * d * 0.33, p1[1] + v1y * d * 0.33, 0.19)
                        c2 = (p2[0] - v2x * d * 0.33, p2[1] - v2y * d * 0.33, 0.17)
                        flight_pts = cubic((p1[0], p1[1], 0.24), c1, c2, (p2[0], p2[1], 0.21), steps=10)
                        flight = stroke(
                            flight_pts,
                            prev.get("source", "sdt"),
                            color=prev.get("color", "ink"),
                            width_scale=round(prev.get("width_scale", 1.0) * 0.36, 4),
                        )
                        flight["is_flight"] = True
                        flight["nib_profile"] = "flight"
                        if "variant" in prev:
                            flight["variant"] = prev["variant"]
                        if "pressure_bias" in prev:
                            flight["pressure_bias"] = prev["pressure_bias"]
                        out.append(flight)
                        flight_added = True
        out.append(nxt)
    return out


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
        if key in recent and recent[key] in allowed:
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
    if source in ("sdt", "hanzi_override", "casia"):
        paths = _carry_pen(paths, glyph, style=style, seed=seed)
    return paths


# CASIA_PLANB_HANZI
def hanzi_strokes(
    glyph, overrides, sdt, rng, recent=None, *,
    style=LEGACY_STYLE, seed=0, casia=None, casia_title=None,
):
    key = glyph["symbol_id"]
    if (
        style.neat_title_hanzi
        and glyph.get("block_kind") == "title"
        and casia_title
        and key in casia_title
    ):
        paths = sampled_strokes(
            glyph, casia_title.get(key), "casia", rng, recent,
            style=style, seed=seed,
        )
        if paths:
            return "casia", paths
    databases = (
        ("casia", casia or {}),
        ("hanzi_override", overrides),
        ("sdt", sdt),
    )
    for source, database in databases:
        paths = sampled_strokes(glyph, database.get(key), source, rng, recent, style=style, seed=seed)
        if paths:
            return source, paths
    return "font_fallback", []
