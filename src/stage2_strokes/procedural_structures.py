"""Procedural paths shaped to match the writer's real mathematical stroke style."""

from math import radians, sin, tan, tau

from ..math_style import DEFAULT_MATH_STYLE, clamp, sample_fraction_angle
from .builtin_math_strokes import builtin_strokes
from .geometry import cubic, fit_strokes, stroke
from .hand_drawn_lines import hand_line
from .hanzi_track import variants


def _sampled_structure(item, rng, samples, recent=None):
    if not samples:
        return None
    kind = item["type"]
    key = kind
    if kind == "delim":
        side = item.get("side", "")
        sym = item.get("symbol_id", "")
        if sym == "(":
            key = "left_paren_tall"
        elif sym == ")":
            key = "right_paren_tall"
        else:
            key = f"delim_{side}_{sym}"
    options = variants(samples.get(key))
    if not options:
        return None
    allowed = list(range(len(options)))
    if recent is not None and len(allowed) > 1 and ("struct", key) in recent:
        allowed.remove(recent["struct", key])
    idx = rng.choice(allowed)
    if recent is not None:
        recent["struct", key] = idx
    glyph_like = dict(
        id=item.get("id", key),
        symbol_id=item.get("symbol_id", key),
        kind="math_symbol",
        x=item["x"],
        y=item["y"],
        w=item["w"],
        h=item["h"],
        font_size_px=max(item["w"], item["h"]),
        angle=rng.uniform(-1.5, 1.5),
        shear=rng.uniform(-.02, .02),
    )
    return fit_strokes(options[idx], glyph_like, kind, rng, sample=True)


def _tall_delim_from_paren_sample(item, math_samples, rng, recent=None):
    """Map the writer's own captured '(' / ')' strokes smoothly onto a tall delimiter."""
    sym = item.get("symbol_id", "")
    if sym not in ("(", ")") or not math_samples:
        return None
    options = variants(math_samples.get(sym))
    if not options:
        return None
    key = ("tall_delim", sym)
    allowed = list(range(len(options)))
    if recent is not None and len(allowed) > 1 and key in recent:
        allowed.remove(recent[key])
    idx = rng.choice(allowed)
    if recent is not None:
        recent[key] = idx

    x, y, w, h = (item[k] for k in ("x", "y", "w", "h"))
    left = item.get("side") == "left"
    # Slight independent curve lean & vertical asymmetry so paired parens never look mirrored.
    skew = rng.uniform(-.045, .025) if left else rng.uniform(-.035, .035)
    top_trim = rng.uniform(.005, .035)
    bot_trim = rng.uniform(.005, .035)
    raw_paths = options[idx]
    xs = [pt[0] for p in raw_paths for pt in p]
    ys = [pt[1] for p in raw_paths for pt in p]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    dx, dy = max(x1 - x0, 1e-4), max(y1 - y0, 1e-4)

    # Cap visual width so tall parens stay slender & energetic like the writer's quiz hand.
    eff_w = min(w * rng.uniform(.90, 1.04), max(w * .75, h * rng.uniform(.13, .21)))
    cx = x + w / 2
    eff_h = h * (1.0 - top_trim - bot_trim)
    y_start = y + h * top_trim

    result = []
    for path in raw_paths:
        pts = []
        for pt in path:
            u = (pt[0] - x0) / dx - 0.5
            v = (pt[1] - y0) / dy
            px = cx + u * eff_w + skew * (v - 0.5) * eff_h * 0.35
            py = y_start + v * eff_h
            # Keep strictly inside item's horizontal safety box + tiny natural give.
            px = max(x, min(x + w, px))
            py = max(y, min(y + h, py))
            p = pt[2] if len(pt) > 2 else .76
            pts.append((px, py, min(.90, max(.42, p))))
        if len(pts) >= 2:
            result.append(stroke(pts, "delim", width_scale=DEFAULT_MATH_STYLE.delim_weight))
    return result or None


def draw_structure(item, rng, samples=None, recent=None, *, math_samples=None):
    sampled = _sampled_structure(item, rng, samples, recent)
    if sampled:
        return sampled

    kind = item["type"]
    x, y, w, h = (item[k] for k in ("x", "y", "w", "h"))
    st = DEFAULT_MATH_STYLE

    def pen(path, weight=1.0):
        return stroke([(x + pt[0]*w, y + pt[1]*h, *pt[2:]) for pt in path], kind, width_scale=weight)

    if kind == "frac_bar":
        unit = item.get("unit", max(0.5, h / 2.2))
        tilt_deg = item.get("tilt_deg")
        if tilt_deg is None:
            tilt_deg = sample_fraction_angle(rng, w, unit, st)
        theta = radians(tilt_deg)
        cx, cy = x + w / 2, y + h / 2
        left_ext = item.get("left_ext_px", rng.uniform(.8, 2.8) * unit)
        right_ext = item.get("right_ext_px", rng.uniform(1.6, 5.2) * unit)
        left, right = x - left_ext, x + w + right_ext
        bow = item.get("bow_px", rng.uniform(.45, 1.35) * unit)
        max_off = item.get("max_offset_px", 1.15 * unit)
        pts = hand_line(
            (left, cy + (left - cx) * tan(theta)),
            (right, cy + (right - cx) * tan(theta)),
            rng,
            bow=bow,
            drift=.40 * unit,
            tremor=.14 * unit,
            step=max(4.5, 7.0 * unit),
            pin_start=False,
            pin_end=False,
            base_pressure=.77,
            pressure_var=.075,
            max_offset=max_off,
        )
        return [stroke(pts, kind, width_scale=st.frac_weight)]

    if kind == "sqrt":
        k = min(.42, .64*h/w)
        path = cubic((0, .61, .68), (.20*k, .46, .74), (.22*k, .53, .80), (.41*k, .98, .85))
        path += cubic(path[-1], (.66*k, .62, .77), (.77*k, .29, .73), (k, .04, .82))[1:]
        path += cubic(path[-1], (k+.1, .04, .78), (1, -.015, .74), (.99, .075, .58))[1:]
        return [pen(path, weight=1.08)]

    if kind == "big_int":
        # Three-stage slender hand-drawn integral matching the writer's quiz hand:
        # brisk top-right hook, natural forward-leaning downstroke, quick bottom-left hook.
        lean = rng.uniform(-.035, .035)
        top_x = clamp(.96 + rng.uniform(-.04, .03), .86, .99)
        bot_x = clamp(.03 + rng.uniform(-.02, .04), .01, .12)
        mid_top_x = clamp(.64 + lean, .56, .72)
        mid_bot_x = clamp(.32 - lean, .24, .40)
        path = cubic(
            (top_x, rng.uniform(.07, .12), .58),
            (top_x - .05, rng.uniform(-.01, .02), .70),
            (mid_top_x + .06, .01, .78),
            (mid_top_x, .17, .80),
            steps=10,
        )
        path += cubic(
            path[-1],
            (mid_top_x - .07, .35, .76),
            (mid_bot_x + .11, .67, .73),
            (mid_bot_x, .84, .80),
            steps=22,
        )[1:]
        path += cubic(
            path[-1],
            (mid_bot_x - .05, .98, .84),
            (bot_x + .08, 1.01, .68),
            (bot_x, rng.uniform(.88, .94), .48),
            steps=10,
        )[1:]
        return [pen(path, weight=st.int_weight)]

    if kind == "big_sum":
        # Brisk, compact hand-drawn summation matching quiz_1/quiz_2:
        # short slightly rising top bar, energetic asymmetric waist, quick bottom sweep.
        waist_x = rng.uniform(.39, .54)
        waist_y = rng.uniform(.44, .55)
        top_rise = rng.uniform(.015, .065)
        bot_rise = rng.uniform(.025, .080)
        path = [(.92, .065 - top_rise * .5, .68)]
        for c1, c2, end in [
            ((.70, .075 - top_rise * .2, .74), (.26, .035, .81), (.12, .105 + top_rise * .2, .86)),
            ((.17, .22, .78), (waist_x - .07, waist_y - .09, .69), (waist_x, waist_y, .75)),
            ((waist_x + .04, waist_y + .05, .82), (waist_x - .05, waist_y + .10, .83), (waist_x - .11, waist_y + .17, .76)),
            ((.25, .74, .73), (.08, .91, .86), (.10, .955, .87)),
            ((.33, .935 - bot_rise * .2, .79), (.72, .91 - bot_rise * .5, .69), (.96, .89 - bot_rise * .7, .57)),
        ]:
            path.extend(cubic(path[-1], c1, c2, end, steps=9)[1:])
        return [pen(path, weight=st.sum_weight)]

    if kind == "delim":
        from_sample = _tall_delim_from_paren_sample(item, math_samples, rng, recent)
        if from_sample:
            return from_sample
        left = item["side"] == "left"
        skew = rng.uniform(-.045, .045)
        result = []
        for path in builtin_strokes(item["symbol_id"]):
            n = max(1, len(path) - 1)
            phase = rng.uniform(0, tau)
            amp = rng.uniform(.010, .024)
            pts = []
            for i, (u, v) in enumerate(path):
                t = i / n
                p = .66 + .16 * sin(t * 3.14159) + rng.uniform(-.03, .03)
                wob = amp * sin(phase + 2.2 * tau * t) * sin(3.14159 * t)
                pts.append((u + skew*(v-.5) + wob, .01 + v*(.98 if left else .965), min(.88, max(.48, p))))
            result.append(pen(pts, weight=st.delim_weight))
        return result

    if kind == "accent_hat":
        # Writer's signature right-skewed caret: gently rising left leg, apex around 0.62,
        # steeper right leg sweeping lower.
        apex_x = clamp(rng.gauss(st.hat_apex_mean, st.hat_apex_sigma), .50, .74)
        apex_y = rng.uniform(.00, .08)
        left_y = rng.uniform(.69, .90)
        right_y = rng.uniform(.88, 1.00)
        leg1 = cubic(
            (.02, left_y, .64),
            (.16, left_y - .08, .74),
            (apex_x - .10, apex_y + .10, .82),
            (apex_x, apex_y, .87),
            steps=8,
        )
        leg2 = cubic(
            leg1[-1],
            (apex_x + .08, apex_y + .15, .85),
            (.85, right_y - .20, .72),
            (.98, right_y, .54),
            steps=8,
        )
        return [pen(leg1 + leg2[1:], weight=st.hat_weight)]

    if kind == "table_line":
        vertical = item["orientation"] == "vertical"
        unit = (w if vertical else h) / 2.36
        left_ext, right_ext = rng.uniform(2, 6) * unit, rng.uniform(2, 7) * unit
        if vertical:
            a, b = (x + w/2, y), (x + w/2, y + h)
        else:
            a, b = (x, y + h/2), (x + w, y + h/2)
        pts = hand_line(
            a, b, rng,
            bow=min(2.6 * unit, 2.8),
            drift=min(1.4 * unit, 1.5),
            tremor=min(0.42 * unit, 0.45),
            step=max(12.0, 22.0 * unit),
            pin_start=False, pin_end=False,
            overshoot_start=left_ext, overshoot_end=right_ext,
            base_pressure=0.74, pressure_var=0.065,
        )
        return [stroke(pts, kind, width_scale=.80 if item.get("edge") == "header" else .95)]

    raise ValueError(f"Unsupported structure {kind!r}")
