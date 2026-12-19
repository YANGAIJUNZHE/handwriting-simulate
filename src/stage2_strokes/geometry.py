"""Shared centreline geometry. Pressure is independent of the pen width."""

from math import cos, radians, sin, tau
from random import Random

from ..math_style import DEFAULT_MATH_STYLE
from ..writing_style import LEGACY_STYLE


def cubic(a, b, c, d, steps=16):
    """Sample a cubic Bézier including both endpoints."""
    points = []
    for i in range(steps + 1):
        t = i / steps
        s = 1 - t
        points.append(tuple(s**3*u + 3*s*s*t*v + 3*s*t*t*w + t**3*z
                            for u, v, w, z in zip(a, b, c, d)))
    return points


def stroke(points, source, color="ink", width_scale=1.0):
    samples = []
    for i, point in enumerate(points):
        x, y = point[:2]
        pressure = point[2] if len(point) > 2 else .68 if i in (0, len(points)-1) else .78
        samples.append([round(x, 3), round(y, 3), round(pressure, 4)])
    return {"points": samples, "source": source, "color": color, "width_scale": width_scale}


VERTICAL = frozenset("1lI|/()[]{}‖丨了（）")
HORIZONTAL = frozenset("-−一–=二")
COMPACT = frozenset("。，、；：！？“”‘’.,;:·…")


def fit_policy(glyph):
    """The DOM measures ink, not the proportions of the captured hand."""
    key = glyph["symbol_id"]
    if key in VERTICAL:
        return "vertical"
    if key in HORIZONTAL:
        return "horizontal"
    if key in COMPACT or glyph.get("kind") == "punctuation":
        return "compact"
    return "hanzi" if glyph.get("kind") == "hanzi" else "math"


def _scales(policy, dx, dy, w, h):
    # A zero extent denotes a straight line or a tap. Never divide by it.
    sx = w / dx if dx else 0
    sy = h / dy if dy else 0
    if policy == "vertical":
        sx = sy or sx
    elif policy == "horizontal":
        sy = sx or sy
    elif policy == "compact":
        sx = sy = min(sx, sy) if sx and sy else sx or sy
    elif policy in ("hanzi", "math") and sx and sy:
        low, high = (.88, 1.15) if policy == "hanzi" else (.91, 1.11)
        ratio = min(high, max(low, sx / sy))
        sy = min(sy, sx / ratio)
        sx = ratio * sy
    return sx, sy


def _math_warp_amp(key, is_script, span, rng):
    """Classified smooth spatial warp amplitude so symbols stay lively without distorting thin stems."""
    if key == "1":
        lo, hi = .0015, .0045
    elif key == "‖":
        lo, hi = .0030, .0075
    elif key in "-−=":
        lo, hi = .0030, .0075
    elif key.isdigit():
        lo, hi = .0070, .0145
    elif key in "()":
        lo, hi = .0080, .0175
    elif key.isupper():
        lo, hi = .0080, .0165
    else:
        lo, hi = .0100, .0210
    amp = rng.uniform(lo, hi) * span
    return amp * (.70 if is_script else 1.0)


def _comma_flick(paths, glyph, rng):
    """Retain the captured downstroke slant, discarding loops and retraced starts."""
    path = max(paths, key=lambda pts: max(p[1] for p in pts) - min(p[1] for p in pts))
    tip = max(path, key=lambda p: p[1])
    start = min(path, key=lambda p: p[1])
    slant = (start[0] - tip[0]) / max(1e-5, tip[1] - start[1])
    slant = min(.65, max(.32, .33 + .46 * slant + rng.uniform(-.07, .07)))
    w, h = glyph["w"], glyph["h"]
    length = h * rng.uniform(.68, .84)
    run = min(w * .78, length * slant)
    x = glyph["x"] + (w - run) * rng.uniform(.22, .42)
    y = glyph["y"] + h * rng.uniform(.91, .98)
    bend = rng.uniform(.08, .28)
    return cubic((x + run, y - length, .21),
                 (x + run * (1 - bend), y - .63 * length, .40),
                 (x + .48 * run, y - .36 * length, .26),
                 (x, y, .035), steps=10)


def fit_strokes(paths, glyph, source, rng, *, sample=False, warp=False, math_warp=False,
                style=LEGACY_STYLE, seed=0):
    """Fit all paths together, retaining raw pressure until ink deposition."""
    w, h = glyph["w"], glyph["h"]
    cx, cy = glyph["x"] + w/2, glyph["y"] + h/2
    key = glyph["symbol_id"]
    policy = fit_policy(glyph)
    angle = radians(glyph.get("angle", 0))
    shear = glyph.get("shear", 0) - (.13 if glyph.get("italic") and not sample else 0)
    if sample:
        if style.neat_title_hanzi and glyph.get("block_kind") == "title":
            shear += rng.uniform(-.006, .006)
        else:
            shear += rng.uniform(-.015, .015)
    if policy == "vertical":
        # Protect '1' and '‖' natural slant, while allowing parentheses fuller expression.
        if key == "1":
            angle *= .50
            shear *= .45
        elif key == "‖":
            angle *= .55
            shear *= .60
        elif key in "()":
            angle *= .85
            shear *= .85
        else:
            angle *= .60
            shear *= .65
    ca, sa = cos(angle), sin(angle)
    x0 = y0 = 0
    dx = dy = 1
    if sample:
        xs, ys = zip(*(p[:2] for path in paths for p in path))
        x0, y0 = min(xs), min(ys)
        dx, dy = max(xs)-x0, max(ys)-y0
    elif key in (".", "·", "…"):
        h *= .35
    # Synthetic paths already have optical side bearings in their unit square.
    inset = min(.135*w, .05*glyph["font_size_px"])
    limit = w - inset
    sx, sy = _scales(policy if sample else "synthetic", dx, dy, limit, h)
    # Guard against accidentally stretched dot captures (e.g. a horizontal dab for '·').
    if sample and key in (".", "·") and dx > 0 and dy > 0:
        max_dot = max(4.0, .16 * glyph["font_size_px"])
        if sx * dx > max_dot:
            sx = max_dot / dx
        if sy * dy > max_dot:
            sy = max_dot / dy
        if key == "·" and dx / dy > 2.6:
            # Compress an accidental horizontal swipe back toward a crisp dot.
            sx = min(sx, max(sy * 1.45, .10 * glyph["font_size_px"] / dx))
            sy = max(sy, min(.11 * glyph["font_size_px"] / dy, sx * 0.9))
    if warp:
        # One spatial field per character. Crossings, retracings and pen lifts
        # share the same displacement at identical coordinates.
        phase_x, phase_y = rng.uniform(0, tau), rng.uniform(0, tau)
        amplitude = rng.uniform(.015, .030) * max(sx*dx, sy*dy)

    # Isolated RNG for math_warp / SDT-warp / Latin-warp so enabling warp never disturbs variant selection.
    m_amp = 0.0
    norm_gap_scale = 1.0
    norm_bar_dy = (0.0, 0.0)
    norm_bar_sy = (1.0, 1.0)
    norm_bar_shear = (0.0, 0.0)
    norm_bar_bow = (0.0, 0.0)
    gid_key = glyph.get("id") or f"{round(cx, 1)}:{round(cy, 1)}"
    if math_warp and sample and not warp:
        m_rng = Random(f"mw:{seed}:{gid_key}:{key}")
        is_script = glyph.get("ast_role") in {"superscript", "subscript", "limit_upper", "limit_lower"}
        span = max(sx * dx, sy * dy)
        m_amp = _math_warp_amp(key, is_script, span, m_rng)
        mp0, mp1, mp2 = m_rng.uniform(0, tau), m_rng.uniform(0, tau), m_rng.uniform(0, tau)
        if key == "‖" and len(paths) == 2:
            rich_norm = style.independent_norm_bars
            norm_gap_scale = m_rng.uniform(.86, 1.18) if rich_norm else m_rng.uniform(.92, 1.10)
            dy_lim = .074 if rich_norm else .045
            norm_bar_dy = (m_rng.uniform(-dy_lim, dy_lim) * h, m_rng.uniform(-dy_lim, dy_lim) * h)
            sy_lo, sy_hi = (.92, 1.07) if rich_norm else (.95, 1.05)
            norm_bar_sy = (m_rng.uniform(sy_lo, sy_hi), m_rng.uniform(sy_lo, sy_hi))
            # Give the two vertical bars independent tilt & gentle curve so ‖ never looks ruler-parallel,
            # while allowing a natural spread (some nearly parallel, most subtly divergent).
            sh_lim = .064 if rich_norm else .032
            sh_base = m_rng.uniform(-sh_lim * .48, sh_lim * .48)
            sh_div = m_rng.choice((-1, 1)) * m_rng.uniform(.015, sh_lim) if rich_norm else m_rng.uniform(-sh_lim, sh_lim)
            norm_bar_shear = (sh_base - .5 * sh_div, sh_base + .5 * sh_div)
            bow_lim = .030 if rich_norm else .018
            norm_bar_bow = (m_rng.uniform(-bow_lim, bow_lim) * h, m_rng.uniform(-bow_lim, bow_lim) * h)
    elif sample and not warp and style.sdt_warp and source == "sdt":
        m_rng = Random(f"sw:{seed}:{gid_key}:{key}")
        span = max(sx * dx, sy * dy)
        if key in "一二了":
            m_amp = m_rng.uniform(.003, .0075) * span
        else:
            m_amp = m_rng.uniform(.0065, .0165) * span
        mp0, mp1, mp2 = m_rng.uniform(0, tau), m_rng.uniform(0, tau), m_rng.uniform(0, tau)
    elif (sample and not warp and style.latin_warp and source == "math_symbols"
          and not glyph.get("eq_id")
          and glyph.get("block_kind") not in {"figure_label", "page_number", "table_cell"}):
        m_rng = Random(f"lw:{seed}:{gid_key}:{key}")
        span = max(sx * dx, sy * dy)
        if key == "1":
            m_amp = m_rng.uniform(.0015, .004) * span
        elif key.isalnum():
            m_amp = m_rng.uniform(.007, .0155) * span
        else:
            m_amp = 0.0
        mp0, mp1, mp2 = m_rng.uniform(0, tau), m_rng.uniform(0, tau), m_rng.uniform(0, tau)

    local = []
    for path_idx, path in enumerate(paths):
        points = []
        is_norm_bar = (key == "‖" and len(paths) == 2 and path_idx < 2)
        bar_dy = norm_bar_dy[path_idx] if is_norm_bar else 0.0
        bar_sy = norm_bar_sy[path_idx] if is_norm_bar else 1.0
        bar_sh = norm_bar_shear[path_idx] if is_norm_bar else 0.0
        bar_bow = norm_bar_bow[path_idx] if is_norm_bar else 0.0
        bar_u_mid = (sum(pt[0] for pt in path) / len(path) - x0 - dx / 2) if (is_norm_bar and path) else 0.0
        n_pts = max(1, len(path) - 1)
        for pt_idx, point in enumerate(path):
            u, v = point[0]-x0-dx/2, point[1]-y0-dy/2
            x = sx * u * norm_gap_scale
            y = sy * v * bar_sy + bar_dy
            if is_norm_bar:
                t_norm = pt_idx / n_pts
                x += bar_sh * (sy * v) + bar_bow * sin(3.14159 * t_norm)
                # Keep the two bars from crossing each other even with strong divergence.
                if bar_u_mid < 0:
                    x = min(x, -0.14 * max(limit, 4.0))
                elif bar_u_mid > 0:
                    x = max(x, 0.14 * max(limit, 4.0))
            if warp:
                x += amplitude*sin(3.6*v + 1.8*u + phase_x)
                y += amplitude*cos(3.9*u - 1.7*v + phase_y)
            elif m_amp:
                nu = u / max(dx, 1e-4)
                nv = v / max(dy, 1e-4)
                x += m_amp * (.72 * sin(3.4 * nv + 1.6 * nu + mp0) + .28 * sin(5.1 * nv - 2.0 * nu + mp2))
                y += m_amp * (.76 * cos(3.1 * nu - 1.7 * nv + mp1) + .24 * sin(4.7 * nu + 1.4 * nv + mp2))
            x += shear*y
            points.append((ca*x-sa*y, sa*x+ca*y, point[2] if len(point) > 2 else .76))
        local.append(points)

    # Centre the transformed bounding box, shrinking both axes together only
    # when a rotated corner would enter a neighbouring slot. Thin horizontal
    # marks may use a little whitespace above/below their optical centre.
    ox = oy = 0
    scale = 1
    if sample:
        xs, ys = zip(*(p[:2] for path in local for p in path))
        ox, oy = (max(xs)+min(xs))/2, (max(ys)+min(ys))/2
        height = max(h, .10*limit) if policy == "horizontal" else h
        scale = min(1, limit/max(.001, max(xs)-min(xs)), height/max(.001, max(ys)-min(ys)))
        scale *= rng.uniform(.986, 1)
    weight = style.bold_weight_scale if glyph.get("bold") else 1
    role = glyph.get("ast_role")
    if role in {"superscript", "subscript", "limit_upper", "limit_lower"}:
        weight *= .88
    elif glyph.get("eq_id") and glyph.get("font_size_px", 50) < 30:
        # Slightly lighter nib pressure on shrunk nested inline fractions prevents ink crowding.
        weight *= .87

    is_formula = (
        source == "math_symbols"
        and bool(glyph.get("eq_id"))
        and glyph.get("block_kind") not in {"figure_label", "page_number", "table_cell", "code"}
    )
    nib_profile = None
    if is_formula:
        st = DEFAULT_MATH_STYLE
        if role in {"superscript", "subscript", "limit_upper", "limit_lower"}:
            weight *= st.script_weight_boost
        elif glyph.get("font_size_px", 50) < 30:
            weight *= st.small_weight_boost
        elif key in "-−=":
            weight *= st.short_horizontal_weight
            nib_profile = "math_short_horizontal"
        elif key in "1‖":
            weight *= st.thin_vertical_weight
        else:
            weight *= st.body_weight

    if sample and source == "math_symbols" and style.light_comma_flick and key in {",", "，"}:
        # Separate stream keeps sample selection and neighbouring glyphs reproducible.
        flick_rng = Random(f"comma:{seed}:{gid_key}")
        item = stroke(_comma_flick(local, glyph, flick_rng), source, width_scale=.81 * weight)
        item["nib_profile"] = "comma_flick"
        if "id" in glyph:
            item["glyph_id"] = glyph["id"]
        return [item]

    result = []
    for path in local:
        points = [(cx + (x-ox)*scale, cy + (y-oy)*scale, p) for x, y, p in path]
        if len(points) == 1:
            x, y, p = points[0]
            points.append((x, y + min(.2*h, .04*glyph["font_size_px"]), p))
        item = stroke(points, source, width_scale=weight)
        if nib_profile:
            item["nib_profile"] = nib_profile
        if "id" in glyph:
            item["glyph_id"] = glyph["id"]
        if "pressure_bias" in glyph:
            item["pressure_bias"] = glyph["pressure_bias"]
        result.append(item)
    return result
