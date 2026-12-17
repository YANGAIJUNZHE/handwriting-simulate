"""Multi-scale organic hand-drawn line and dashed-line stroke primitives."""

from math import ceil, cos, exp, hypot, pi, radians, sin, sqrt, tan


def _smooth_knots(rng, count, scale, *, pin_start=False, pin_end=False):
    values = [rng.gauss(0, scale) for _ in range(max(2, count))]
    if pin_start:
        values[0] = 0.0
    if pin_end:
        values[-1] = 0.0
    return values


def _sample_knots(knots, t):
    if len(knots) < 2:
        return knots[0] if knots else 0.0
    pos = min(max(t, 0.0), 1.0) * (len(knots) - 1)
    idx = min(int(pos), len(knots) - 2)
    frac = pos - idx
    # Cosine interpolation gives C1 smooth hand drift without sharp kinks.
    w = 0.5 - 0.5 * cos(pi * frac)
    return knots[idx] * (1.0 - w) + knots[idx + 1] * w


def _bounded_lognormal(rng, mean, cv, low, high):
    sigma = sqrt(max(1e-6, cv * cv))
    # Approximate lognormal around mean with bounded tails.
    val = mean * exp(rng.gauss(-0.5 * sigma * sigma, sigma))
    return min(high, max(low, val))


def shared_curve_field(rng, amplitude=1.4, knots_count=6):
    """Return a smooth low-frequency normal offset field pinned at endpoints."""
    knots = _smooth_knots(rng, knots_count, amplitude * 0.65, pin_start=True, pin_end=True)
    arch = rng.uniform(-amplitude, amplitude) * 0.65

    def field(t):
        return arch * sin(pi * t) + _sample_knots(knots, t)

    return field


def hand_line(
    a,
    b,
    rng,
    *,
    bow=2.0,
    drift=1.0,
    tremor=0.32,
    step=14.0,
    pin_start=True,
    pin_end=True,
    overshoot_start=0.0,
    overshoot_end=0.0,
    base_pressure=0.76,
    pressure_var=0.06,
    shared_field=None,
    max_offset=None,
):
    """Generate a single organic [x, y, p] stroke from a to b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = hypot(dx, dy)
    if length < 1e-6:
        return [(a[0], a[1], base_pressure), (b[0], b[1], base_pressure)]

    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux

    # Optional slight natural start/end overshoot along the stroke direction.
    s0 = -overshoot_start
    s1 = length + overshoot_end
    span = s1 - s0
    steps = max(3, ceil(span / max(4.0, step)))

    # Scale bow gently for very short strokes so short ticks don't curl.
    length_factor = min(1.0, length / 180.0)
    bow1 = rng.uniform(-bow, bow) * (0.35 + 0.65 * length_factor)
    bow2 = rng.uniform(-0.42 * bow, 0.42 * bow) * length_factor

    drift_knots = _smooth_knots(
        rng,
        max(3, int(length / 150) + 2),
        drift * (0.4 + 0.6 * length_factor),
        pin_start=pin_start,
        pin_end=pin_end,
    )
    tremor_knots = _smooth_knots(
        rng,
        max(4, int(length / 44) + 2),
        tremor,
        pin_start=pin_start,
        pin_end=pin_end,
    )
    p_knots = _smooth_knots(rng, max(3, int(length / 120) + 2), pressure_var)
    p_base = base_pressure + rng.uniform(-0.035, 0.035)
    start_dip = rng.uniform(0.05, 0.11)
    end_lift = rng.uniform(0.08, 0.16)

    points = []
    for i in range(steps + 1):
        u = i / steps
        s = s0 + u * span
        t = min(1.0, max(0.0, s / length))
        envelope = sin(pi * t) if (pin_start and pin_end) else (
            sin(0.5 * pi * t) if pin_start else (sin(0.5 * pi * (1.0 - t)) if pin_end else 1.0)
        )
        local_offset = (
            bow1 * sin(pi * t)
            + bow2 * sin(2.0 * pi * t) * envelope
            + _sample_knots(drift_knots, t)
            + _sample_knots(tremor_knots, t)
        )
        if max_offset is not None:
            local_offset = max(-max_offset, min(max_offset, local_offset))
        total_offset = local_offset + (shared_field(t) if shared_field is not None else 0.0)

        px = a[0] + s * ux + total_offset * nx
        py = a[1] + s * uy + total_offset * ny

        # Realistic pen-down dwell and pen-lift taper along the stroke.
        p = p_base + _sample_knots(p_knots, u)
        if u < 0.08:
            p -= start_dip * (1.0 - u / 0.08)
        if u > 0.88:
            p -= end_lift * ((u - 0.88) / 0.12)
        p = min(0.91, max(0.40, p))
        points.append((px, py, p))
    return points


def hand_dashed_line(
    a,
    b,
    rng,
    *,
    dash_mean=21.5,
    dash_cv=0.25,
    dash_min=11.0,
    dash_max=34.0,
    gap_mean=11.0,
    gap_cv=0.28,
    gap_min=5.5,
    gap_max=19.0,
    lateral_jitter=1.1,
    angle_jitter_deg=2.4,
    bow=0.6,
    max_offset=None,
    shared_field=None,
    base_pressure=0.74,
    pressure_var=0.065,
):
    """Generate independent hand-drawn dash strokes with non-uniform rhythm and per-dash pose."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = hypot(dx, dy)
    if length < 1e-6:
        return []

    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux

    # Low-frequency guide drift so dashes follow a human hand's curved path.
    guide_knots = _smooth_knots(
        rng, max(3, int(length / 140) + 2), lateral_jitter * 0.75, pin_start=True, pin_end=True
    )

    # First sample dash intervals using an AR(1) tempo walk so consecutive
    # dashes feel written by a real hand whose rhythm ebbs and flows.
    tempo = rng.uniform(0.88, 1.12)
    intervals = []
    cursor = 0.0
    while cursor < length:
        tempo = 0.70 * tempo + 0.30 * rng.uniform(0.70, 1.32)
        dash_len = _bounded_lognormal(rng, dash_mean * tempo, dash_cv, dash_min, dash_max)
        gap_len = _bounded_lognormal(rng, gap_mean * tempo, gap_cv, gap_min, gap_max)
        end = cursor + dash_len
        if end >= length:
            rem = length - cursor
            if rem < dash_min * 0.55 and intervals:
                # Extend the previous dash slightly instead of leaving a stray dot.
                prev_s, prev_e = intervals[-1]
                intervals[-1] = (prev_s, min(length, prev_e + rem * 0.45))
            else:
                intervals.append((cursor, length))
            break
        intervals.append((cursor, end))
        cursor = end + gap_len
        if length - cursor < dash_min * 0.50:
            break

    strokes = []
    for s0, s1 in intervals:
        dlen = max(1.0, s1 - s0)
        mid_t = min(1.0, max(0.0, 0.5 * (s0 + s1) / length))
        guide = _sample_knots(guide_knots, mid_t)
        # Each dash has its own hand placement offset, slight angle error and arch.
        base_lat = guide + rng.gauss(0, lateral_jitter * 0.55)
        slope = tan(radians(rng.gauss(0, angle_jitter_deg)))
        arch = rng.uniform(-bow, bow) * min(1.0, dlen / 22.0)

        p0 = base_pressure + rng.uniform(-pressure_var, pressure_var)
        p_start = max(0.42, p0 - rng.uniform(0.05, 0.12))
        p_mid = min(0.90, p0 + rng.uniform(-0.02, 0.06))
        p_end = max(0.38, p0 - rng.uniform(0.08, 0.17))

        steps = max(3, ceil(dlen / 7.5))
        pts = []
        for i in range(steps + 1):
            u = i / steps
            s = s0 + u * dlen
            t = min(1.0, max(0.0, s / length))
            local_off = base_lat + (u - 0.5) * dlen * slope + arch * sin(pi * u)
            if max_offset is not None:
                local_off = max(-max_offset, min(max_offset, local_off))
            total_off = local_off + (shared_field(t) if shared_field is not None else 0.0)

            px = a[0] + s * ux + total_off * nx
            py = a[1] + s * uy + total_off * ny
            if u < 0.45:
                p = p_start + (p_mid - p_start) * (u / 0.45)
            else:
                p = p_mid + (p_end - p_mid) * ((u - 0.45) / 0.55)
            pts.append((px, py, min(0.91, max(0.36, p))))
        strokes.append(pts)
    return strokes
