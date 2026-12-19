"""Decode DiffInk 5D online trajectories and reconstruct physical pen pressure for Stage 4."""

from math import acos, hypot, isfinite, pi


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def decode_diffink_5d(sequence, *, is_delta: bool = False) -> list[list[list[float]]]:
    """Decode DiffInk (x, y, p_down, p_up, p_end) sequence into stroke polylines [[x, y], ...].

    Also accepts already-segmented strokes of the form [[[x, y], ...], ...].
    """
    if not sequence:
        return []
    first = sequence[0]
    # Already segmented into stroke list: [[[x, y], ...], ...]
    if isinstance(first, (list, tuple)) and first and isinstance(first[0], (list, tuple)):
        strokes = []
        for path in sequence:
            pts = []
            for pt in path:
                if len(pt) >= 2 and isfinite(pt[0]) and isfinite(pt[1]):
                    pts.append([float(pt[0]), float(pt[1])])
            if len(pts) >= 2:
                strokes.append(pts)
        return strokes

    strokes = []
    current = []
    cx, cy = 0.0, 0.0
    for row in sequence:
        if len(row) < 5:
            continue
        rx, ry, p_down, p_up, p_end = (float(row[i]) for i in range(5))
        if not (isfinite(rx) and isfinite(ry)):
            continue
        if is_delta:
            cx += rx
            cy += ry
        else:
            cx, cy = rx, ry

        # Pen state: argmax among (p_down, p_up, p_end)
        if p_end >= p_down and p_end >= p_up and p_end > 0.5:
            if len(current) >= 2:
                strokes.append(current)
            current = []
            break
        current.append([cx, cy])
        if p_up > p_down:
            if len(current) >= 2:
                strokes.append(current)
            current = []

    if len(current) >= 2:
        strokes.append(current)
    return strokes


def _resample_xy(points: list[list[float]], spacing: float) -> list[tuple[float, float, float]]:
    """Resample a 2D polyline to near-uniform arc length steps, returning (x, y, arc_s)."""
    if len(points) < 2:
        return [(points[0][0], points[0][1], 0.0)] if points else []
    step = max(0.5, float(spacing))
    out = [(float(points[0][0]), float(points[0][1]), 0.0)]
    dist = 0.0
    target = step
    px, py = float(points[0][0]), float(points[0][1])
    for pt in points[1:]:
        ux, uy = float(pt[0]), float(pt[1])
        seg = hypot(ux - px, uy - py)
        if seg < 1e-6:
            continue
        while target < dist + seg:
            t = (target - dist) / seg
            out.append((px + t * (ux - px), py + t * (uy - py), target))
            target += step
        dist += seg
        px, py = ux, uy
    if dist > 0.0 and hypot(px - out[-1][0], py - out[-1][1]) > 1e-4:
        out.append((px, py, dist))
    return out


def _turn_angle(a, b, c) -> float:
    """Interior turning angle in radians [0, pi] at vertex b."""
    v1x, v1y = b[0] - a[0], b[1] - a[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1, n2 = hypot(v1x, v1y), hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_t = _clamp((v1x * v2x + v1y * v2y) / (n1 * n2), -1.0, 1.0)
    return acos(cos_t)


def recover_stroke_pressure(
    points: list[list[float]],
    *,
    em: float = 54.0,
    pressure_bias: float = 0.0,
    is_ligature: bool = False,
) -> list[list[float]]:
    """Reconstruct realistic gel/fountain-pen pressure from stroke geometry (entry, turn, exit).

    DiffInk outputs (x, y, pen_state) without pen pressure. We synthesize physically plausible
    pressure in [0.18, 0.96] from arc-length progression and local turning curvature:
    - Entry dwell: soft touch rising quickly to steady stroke pressure.
    - Corners / pauses: sharper turns briefly increase pressure (顿笔).
    - Exit lift: smooth taper at stroke tail (收笔).
    """
    if not points:
        return []
    if len(points) == 1:
        p0 = _clamp(0.72 + pressure_bias, 0.20, 0.95)
        return [[round(float(points[0][0]), 3), round(float(points[0][1]), 3), round(p0, 4)]]

    spacing = max(0.8, 0.035 * float(em))
    samples = _resample_xy(points, spacing)
    total_len = samples[-1][2] if samples else 0.0
    if total_len < 1e-4:
        p0 = _clamp(0.72 + pressure_bias, 0.20, 0.95)
        return [[round(x, 3), round(y, 3), round(p0, 4)] for x, y, _ in samples]

    base = 0.34 if is_ligature else 0.72
    entry_span = min(0.18 * total_len, 0.14 * float(em))
    exit_span = min(0.28 * total_len, 0.22 * float(em))

    raw_p = []
    n = len(samples)
    for i, (x, y, s) in enumerate(samples):
        # Smooth entry ramp and exit lift.
        entry_factor = 0.80 + 0.20 * min(1.0, s / max(1e-4, entry_span)) if entry_span > 0 else 1.0
        rem = total_len - s
        exit_factor = 0.56 + 0.44 * min(1.0, rem / max(1e-4, exit_span)) if exit_span > 0 else 1.0
        turn_boost = 0.0
        if 0 < i < n - 1:
            ang = _turn_angle(samples[i - 1], samples[i], samples[i + 1])
            turn_boost = 0.13 * min(1.0, ang / (0.65 * pi))
        p = base * entry_factor * exit_factor + turn_boost + 0.5 * pressure_bias
        raw_p.append(_clamp(p, 0.18, 0.96))

    # 3-point moving average keeps pressure transitions smooth along the nib path.
    result = []
    for i, (x, y, _) in enumerate(samples):
        if 0 < i < n - 1:
            p = 0.25 * raw_p[i - 1] + 0.50 * raw_p[i] + 0.25 * raw_p[i + 1]
        else:
            p = raw_p[i]
        result.append([round(x, 3), round(y, 3), round(_clamp(p, 0.18, 0.96), 4)])
    return result
