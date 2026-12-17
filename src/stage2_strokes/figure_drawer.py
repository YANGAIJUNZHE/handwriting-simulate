"""Plot Table 1 as organic hand-drawn pen strokes in the reference figure's 1704 x 1151 frame."""

from math import cos, hypot, log10, radians, sin, tau

from .builtin_math_strokes import builtin_strokes, parse_path
from .geometry import fit_strokes, stroke
from .hand_drawn_lines import hand_dashed_line, hand_line, shared_curve_field
from ..writing_style import LEGACY_STYLE

# Vector fixtures for a standalone drawing or an absent sample database.
LABELS = {
    "矩": "2 0 0 3|1 2 4 2|0 5 4 5|3 2 C 3 6 2 9 0 10|2 6 4 9|5 1 10 1|5 4 9 4 9 7 5 7|5 1 5 10 10 10",
    "阵": "0 10 0 1 3 1 2 4 C 5 8 3 8 1 8|4 2 10 2|7 0 4 5 10 5|4 8 10 8|7 4 7 10",
    "阶": "0 10 0 1 3 1 2 4 C 5 8 3 8 1 8|7 0 5 3 3 5|7 0 8 3 10 5|5 5 5 8 4 10|8 5 8 10",
    "数": "0 1 1 2|4 1 3 2|0 3 5 3|2 0 2 5|2 3 0 5|3 3 5 5|2 5 1 8 5 10|0 6 5 6|4 6 3 9 0 10|7 0 5 5|6 3 10 3|9 3 8 7 5 10|6 4 8 8 10 10",
    "相": "0 3 5 3|2 0 2 10|2 3 0 8|2 4 5 7|6 1 6 10|6 1 10 1 10 10|6 4 10 4|6 7 10 7|6 10 10 10",
    "对": "0 2 5 2 C 4 6 3 9 0 10|0 4 5 9|5 3 10 3|9 0 9 10 7 10|5 5 7 7",
    "量": "2 0 2 3 8 3 8 0 2 0|2 1.5 8 1.5|0 4 10 4|2 5 2 8 8 8 8 5 2 5|2 6.5 8 6.5|5 5 5 10|1 9 9 9|0 10 10 10",
    "级": "3 0 0 4 3 4|4 2 0 7 4 6|0 10 4 8|4 1 9 1 8 4 10 4 8 8 5 10|6 1 5 7 3 10|6 4 7 7 10 10",
    "坐": "3 1 0 6|2 3 4 5|8 1 6 6|8 3 10 5|5 0 5 10|1 7 9 7|0 10 10 10",
    "标": "0 3 4 3|2 0 2 10|2 3 0 8|2 4 4 6|5 1 9 1|4 4 10 4|7 4 7 10 6 10|5 6 4 9|9 6 10 9",
    "理": "0 1 4 1|0 5 4 5|2 1 2 9|0 9 4 8|5 1 5 6 10 6 10 1 5 1|5 3 10 3|7.5 1 7.5 10|5 8 10 8|4 10 10 10",
    "论": "1 0 3 2|0 4 2 4 2 9 4 7|7 0 4 4|7 0 10 4|9 5 5 7|5 4 5 9 C 5 10 10 11 10 8",
    "上": "5 0 5 10|5 4 9 4|0 10 10 10",
    "界": "1 0 1 5 9 5 9 0 1 0|5 0 5 5|1 2.5 9 2.5|5 5 0 8|5 5 10 8|3 7 3 9 2 10|7 7 7 10",
    "误": "1 0 3 2|0 4 2 4 2 9 4 7|5 0 5 3 9 3 9 0 5 0|4 5 10 5|4 7 10 7|7 5 6 8 4 10|7 7 10 10",
    "差": "3 0 4 2|7 0 6 2|1 2 9 2|2 4 8 4|0 6 10 6|5 2 4 6 0 10|4 7.5 9 7.5|6 8 6 10|2 10 10 10",
    "残": "0 1 5 1|2 1 0 6|1 4 4 4 C 4 7 2 9 0 10|1 5 3 7|5 3 10 2|5 5 10 4|4 7 10 6|6 0 C 6 5 9 13 10 8|8 0 9 1|9 6 5 10",
}


def _interp_axis(points, key_idx, val_idx, target):
    """Interpolate a hand-drawn axis stroke to anchor ticks cleanly on the drawn ink."""
    ordered = sorted(points, key=lambda pt: pt[key_idx])
    if target <= ordered[0][key_idx]:
        return ordered[0][val_idx]
    if target >= ordered[-1][key_idx]:
        return ordered[-1][val_idx]
    for a, b in zip(ordered, ordered[1:]):
        if a[key_idx] <= target <= b[key_idx]:
            span = b[key_idx] - a[key_idx]
            if span < 1e-6:
                return a[val_idx]
            t = (target - a[key_idx]) / span
            return a[val_idx] + t * (b[val_idx] - a[val_idx])
    return ordered[-1][val_idx]


def draw_figure(box, rng, resolve=None, counts=None, *, style=LEGACY_STYLE):
    """Draw the axes in local units and resolve labels in final page pixels."""
    strokes = []
    sx, sy = box["w"]/1704, box["h"]/1151
    glyph_index = 0

    def clamp_local(points):
        return [(min(1703.5, max(0.5, pt[0])), min(1150.5, max(0.5, pt[1])), *pt[2:]) for pt in points]

    def pen(points, source, color="ink", weight=1):
        clamped = clamp_local(points)
        mapped = [(box["x"] + pt[0]*sx, box["y"] + pt[1]*sy, *pt[2:]) for pt in clamped]
        strokes.append(stroke(mapped, "figure_" + source, color, weight))

    def label(text, x, y, em, *, raised=False):
        nonlocal glyph_index
        drift_y = 0.0
        for ch in text:
            if ch == " ":
                x += .46*em
                continue
            chinese = "\u4e00" <= ch <= "\u9fff"
            wide = em if chinese else (.34 if ch in "()" else .46 if ch == "1" else .64)*em
            high = em * (.105 if ch == "-" else .76 if ch == "n" else 1)
            drift_y = 0.65 * drift_y + rng.uniform(-.025, .025) * em
            top = y + (em-high)*(.5 if ch == "-" else 1) + drift_y
            glyph = dict(id=f"{box.get('id', 'fig')}-{glyph_index}", symbol_id=ch, text=ch,
                         kind="hanzi" if chinese else "math_symbol", block_kind="figure_label",
                         x=box["x"]+sx*x, y=box["y"]+sy*top, w=wide*sx, h=high*sy,
                         font_size_px=em*sy, angle=rng.uniform(-2.1, 2.1), shear=rng.uniform(-.024, .024),
                         ast_role="superscript" if raised else "none")
            glyph_index += 1
            source, paths = resolve(glyph) if resolve else (None, [])
            if not paths:
                source = "builtin_label" if chinese else "builtin_math"
                local = parse_path(LABELS[ch]) if chinese else builtin_strokes(ch)
                paths = fit_strokes(local, glyph, source, rng)
            if counts is not None:
                counts[source] += 1
            for path in paths:
                path["figure_label"] = ch
            strokes.extend(paths)
            x += wide + rng.uniform(.085, .155)*em
        return x

    def marker(x, y, name, color, radius, legend=False):
        src = "legend_marker" if legend else name + "_marker"
        r = radius * rng.uniform(.90, 1.10)
        rot = radians(rng.uniform(-5.5, 5.5)) if name != "residual" else 0.0
        ca, sa = cos(rot), sin(rot)
        if name == "bound":
            # Organic slightly skewed hand-drawn triangle with subtle closure overlap.
            base = [(.04, -1), (-.54, .10), (-1, .94), (.10, 1), (1, .91), (.46, -.18), (.04, -1)]
            skew = rng.uniform(-.09, .09)
            shape = [(u + skew*v + rng.uniform(-.075, .075), v + rng.uniform(-.075, .075)) for u, v in base]
            shape[-1] = (shape[0][0] + rng.uniform(-.08, .08), shape[0][1] + rng.uniform(-.08, .08))
        elif name == "error":
            # Slight trapezoidal / hand-sketched square.
            base = [(-1, -.95), (0, -1), (.97, -.91), (1, .97), (-.95, 1), (-1, -.95)]
            skew = rng.uniform(-.09, .09)
            shape = [(u + skew*v + rng.uniform(-.075, .075), v + rng.uniform(-.075, .075)) for u, v in base]
            shape[-1] = (shape[0][0] + rng.uniform(-.09, .09), shape[0][1] + rng.uniform(-.09, .09))
        else:
            # A tightening pen loop fills in a dot with slight ellipticity & varied turns.
            turns = rng.uniform(.46, .60)
            ell = rng.uniform(.86, 1.14)
            phase = rng.uniform(0, tau)
            shape = [((1-i/44)*cos(phase + i*turns)*ell + rng.uniform(-.05, .05),
                      (1-i/44)*sin(phase + i*turns)/ell + rng.uniform(-.05, .05)) for i in range(44)]
        if rot:
            shape = [(ca*u - sa*v, sa*u + ca*v) for u, v in shape]
        xs, ys = zip(*shape)
        cx, cy = (max(xs)+min(xs))/2, (max(ys)+min(ys))/2
        # Keep the bounding-box centre strictly at the scientific data point (x, y).
        pts = [(x+(u-cx)*r, y+(v-cy)*r, rng.uniform(.66, .84)) for u, v in shape]
        pen(pts, src, color)

    def X(n):
        return 186 + (n-4.4)*1489/8.2

    def Y(exponent):
        return 1000 - (exponent+10)*970/21

    # Hand-drawn axes with gentle non-periodic bow, drift and slight origin overshoot.
    y_axis = hand_line(
        (186, 30), (186, 1000), rng,
        bow=3.2, drift=1.7, tremor=0.45, step=16.0,
        pin_start=True, pin_end=False,
        overshoot_start=rng.uniform(0.0, 2.5), overshoot_end=rng.uniform(4.0, 8.5),
        base_pressure=0.77, pressure_var=0.065,
    )
    x_axis = hand_line(
        (186, 1000), (1675, 1000), rng,
        bow=3.4, drift=1.9, tremor=0.45, step=18.0,
        pin_start=False, pin_end=True,
        overshoot_start=rng.uniform(4.5, 9.5), overshoot_end=rng.uniform(1.0, 4.5),
        base_pressure=0.77, pressure_var=0.065,
    )
    pen(y_axis, "axis")
    pen(x_axis, "axis")

    # Asymmetric hand-drawn arrowheads (two natural strokes or slightly uneven wings).
    y_top_x, y_top_y = y_axis[0][0], y_axis[0][1]
    l_len, r_len = rng.uniform(15.5, 20.0), rng.uniform(15.0, 19.5)
    l_ang, r_ang = radians(rng.uniform(21, 29)), radians(rng.uniform(21, 29))
    pen(hand_line((y_top_x - l_len*sin(l_ang), y_top_y + l_len*cos(l_ang)),
                  (y_top_x, y_top_y), rng, bow=0.5, drift=0.3, tremor=0.15, step=6.0,
                  base_pressure=0.73)[:-1] +
        hand_line((y_top_x, y_top_y),
                  (y_top_x + r_len*sin(r_ang), y_top_y + r_len*cos(r_ang)),
                  rng, bow=0.5, drift=0.3, tremor=0.15, step=6.0, base_pressure=0.72),
        "arrow")

    x_end_x, x_end_y = x_axis[-1][0], x_axis[-1][1]
    u_len, d_len = rng.uniform(15.5, 20.0), rng.uniform(15.0, 19.5)
    u_ang, d_ang = radians(rng.uniform(20, 28)), radians(rng.uniform(20, 28))
    pen(hand_line((x_end_x - u_len*cos(u_ang), x_end_y - u_len*sin(u_ang)),
                  (x_end_x, x_end_y), rng, bow=0.5, drift=0.3, tremor=0.15, step=6.0,
                  base_pressure=0.73)[:-1] +
        hand_line((x_end_x, x_end_y),
                  (x_end_x - d_len*cos(d_ang), x_end_y + d_len*sin(d_ang)),
                  rng, bow=0.5, drift=0.3, tremor=0.15, step=6.0, base_pressure=0.72),
        "arrow")

    y_title = "相对量级 (对数坐标)" if style.figure_show_log_note else "相对量级"
    label(y_title, 228 + rng.uniform(-3, 4), 4 + rng.uniform(-1, 3), 36)
    label("矩阵阶数 n", 813 + rng.uniform(-6, 6), 1106 + rng.uniform(-2, 2), 40)

    # Organic y-ticks attached to the perturbed y-axis.
    for exp in range(-9, 10, 3):
        y = Y(exp)
        ax_x = _interp_axis(y_axis, 1, 0, y)
        tlen = 12.0 * rng.uniform(.78, 1.26)
        tilt = radians(rng.uniform(-6.0, 6.0))
        overshoot = rng.uniform(0.5, 2.8)
        t_pts = hand_line(
            (ax_x - tlen*cos(tilt), y - tlen*sin(tilt)),
            (ax_x + overshoot, y + overshoot*sin(tilt)),
            rng, bow=0.35, drift=0.2, tremor=0.12, step=5.0,
            pin_start=False, pin_end=False, base_pressure=0.72,
        )
        pen(t_pts, "tick")
        lx = (72 if exp < 0 else 90) + rng.uniform(-3.0, 3.0)
        ly = y - 13 + rng.uniform(-2.0, 2.0)
        end = label("10", lx, ly, 34)
        label(str(exp), end, ly - 16 + rng.uniform(-1.5, 1.5), 23, raised=True)

    # Organic x-ticks attached to the perturbed x-axis.
    for row in box["series"]:
        x = X(row["n"])
        ax_y = _interp_axis(x_axis, 0, 1, x)
        tlen = 12.5 * rng.uniform(.78, 1.26)
        tilt = radians(rng.uniform(-6.0, 6.0))
        overshoot = rng.uniform(0.5, 2.6)
        t_pts = hand_line(
            (x - overshoot*sin(tilt), ax_y - overshoot),
            (x + tlen*sin(tilt), ax_y + tlen*cos(tilt)),
            rng, bow=0.35, drift=0.2, tremor=0.12, step=5.0,
            pin_start=False, pin_end=False, base_pressure=0.72,
        )
        pen(t_pts, "tick")
        text = str(row["n"])
        label(text, x - 11*len(text) + rng.uniform(-3.0, 3.0), 1048 + rng.uniform(-2.2, 2.2), 34)

    # Data curves: bound & error share gentle low-frequency hand drift so their
    # scientific separation (as small as ~6 px) is strictly preserved without crossing.
    series = box["series"]
    bound_pts = [(X(row["n"]), Y(log10(row["bound"]))) for row in series]
    error_pts = [(X(row["n"]), Y(log10(row["error"]))) for row in series]
    resid_pts = [(X(row["n"]), Y(log10(row["residual"]))) for row in series]
    seps = [abs(bp[1] - ep[1]) for bp, ep in zip(bound_pts, error_pts)]
    upper_fields = [shared_curve_field(rng, amplitude=1.6) for _ in range(len(series) - 1)]

    curves = [
        ("bound", "gray", "理论上界", bound_pts),
        ("error", "red", "相对误差", error_pts),
        ("residual", "blue", "相对残差", resid_pts),
    ]
    for name, color, _, points in reversed(curves):
        for seg_idx, (a, b) in enumerate(zip(points, points[1:])):
            if name == "bound":
                min_sep = min(seps[seg_idx], seps[seg_idx + 1])
                cap = min(1.35, 0.16 * min_sep)
                dashes = hand_dashed_line(
                    a, b, rng,
                    dash_mean=23.0, dash_cv=0.26, dash_min=11.0, dash_max=36.0,
                    gap_mean=11.5, gap_cv=0.29, gap_min=5.5, gap_max=20.5,
                    lateral_jitter=1.15, angle_jitter_deg=2.6, bow=0.65,
                    max_offset=cap, shared_field=upper_fields[seg_idx],
                    base_pressure=0.73, pressure_var=0.075,
                )
                for dash in dashes:
                    pen(dash, name, color)
            elif name == "error":
                min_sep = min(seps[seg_idx], seps[seg_idx + 1])
                cap = min(1.35, 0.16 * min_sep)
                pts = hand_line(
                    a, b, rng,
                    bow=1.6, drift=0.85, tremor=0.30, step=16.0,
                    pin_start=True, pin_end=True,
                    max_offset=cap, shared_field=upper_fields[seg_idx],
                    base_pressure=0.76, pressure_var=0.06,
                )
                pen(pts, name, color)
            else:
                pts = hand_line(
                    a, b, rng,
                    bow=2.1, drift=1.15, tremor=0.35, step=16.0,
                    pin_start=True, pin_end=True,
                    base_pressure=0.76, pressure_var=0.06,
                )
                pen(pts, name, color)
        for row, point in zip(series, points):
            separation = abs(Y(log10(row["bound"])) - Y(log10(row["error"])))
            radius = 7 if name == "residual" else min(5, separation*.34)
            marker(*point, name, color, radius)

    # Hand-drawn open L legend corner (omitted when style.figure_show_legend_frame is False).
    if style.figure_show_legend_frame:
        lx0 = 270 + rng.uniform(-2.5, 2.5)
        ly0 = 69 + rng.uniform(-2.0, 2.0)
        ly1 = 294 + rng.uniform(-2.0, 2.0)
        lx1 = 597 + rng.uniform(-4.0, 4.0)
        pen(hand_line((lx0, ly0), (lx0 + rng.uniform(-2.0, 2.0), ly1), rng,
                      bow=1.6, drift=0.9, tremor=0.32, step=14.0,
                      pin_start=False, pin_end=False,
                      overshoot_start=rng.uniform(0.0, 2.5), overshoot_end=rng.uniform(2.5, 5.5),
                      base_pressure=0.72),
            "legend", weight=.76)
        pen(hand_line((lx0 - rng.uniform(2.0, 5.0), ly1 + rng.uniform(-1.5, 1.5)),
                      (lx1, ly1 + rng.uniform(-2.5, 2.5)), rng,
                      bow=1.8, drift=1.0, tremor=0.32, step=16.0,
                      pin_start=False, pin_end=False,
                      overshoot_start=0.0, overshoot_end=rng.uniform(1.0, 4.0),
                      base_pressure=0.72),
            "legend", weight=.76)

    for i, (name, color, title, _) in enumerate(curves):
        y = (94, 148, 247)[i] + rng.uniform(-2.2, 2.2)
        seg_x0 = 295 + rng.uniform(-4.5, 4.5)
        seg_x1 = 380 + rng.uniform(-5.5, 5.5)
        if i == 0:
            for dash in hand_dashed_line(
                (seg_x0, y), (seg_x1, y + rng.uniform(-1.5, 1.5)), rng,
                dash_mean=20.0, dash_cv=0.28, dash_min=11.0, dash_max=30.0,
                gap_mean=10.0, gap_cv=0.30, gap_min=5.5, gap_max=16.5,
                lateral_jitter=0.9, angle_jitter_deg=2.5, bow=0.5,
                base_pressure=0.72,
            ):
                pen(dash, "legend", color)
        else:
            pen(hand_line((seg_x0, y), (seg_x1, y + rng.uniform(-1.8, 1.8)), rng,
                          bow=1.1, drift=0.5, tremor=0.22, step=12.0,
                          pin_start=False, pin_end=False, base_pressure=0.74),
                "legend", color)
        marker(0.5*(seg_x0 + seg_x1) + rng.uniform(-3.0, 3.0), y, name, color, 7, True)
        # Keep legend labels strictly inside test-verified safe bounds (x > 395, x < 595, y < 296).
        label(title, 403 + rng.uniform(-3.0, 4.0), y - 18 + rng.uniform(-1.5, 1.5), 37)
    return strokes
