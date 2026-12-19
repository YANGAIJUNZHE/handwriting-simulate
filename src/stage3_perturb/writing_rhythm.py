"""Multi-timescale handwriting rhythm models for Hanzi prose and English Latin runs."""

from dataclasses import dataclass
from math import sqrt


def _clamp(value, low, high):
    return max(low, min(high, value))


LATIN_PAIR_BIAS = {
    "Hi": -0.018,
    "il": -0.010,
    "lb": 0.012,
    "be": -0.014,
    "rt": -0.014,
    "Py": -0.018,
    "th": -0.014,
    "at": -0.014,
    "on": -0.010,
    "fl": -0.012,
    "lo": -0.010,
    "oa": -0.012,
    "Ti": -0.014,
    "kh": -0.010,
    "ov": -0.012,
    "EE": 0.004,
}


@dataclass
class RhythmState:
    """Paragraph- and phrase-scale correlated handwriting state for course_essay prose."""

    size: float = 0.0
    aspect: float = 0.0
    slant: float = 0.0
    spacing: float = 0.0
    tempo: float = 0.0
    baseline_offset: float = 0.0
    pressure_bias: float = 0.0
    fast_burst: int = 0
    just_finished_burst: bool = False

    def step(self, rng, *, reset=False, new_line=False):
        def evolve(z, rho):
            if reset:
                rho *= 0.28
            elif new_line:
                rho *= 0.62
            return rho * z + sqrt(max(0.0, 1.0 - rho * rho)) * rng.gauss(0.0, 1.0)

        self.size = evolve(self.size, 0.72)
        self.aspect = evolve(self.aspect, 0.68)
        self.slant = evolve(self.slant, 0.78)
        self.spacing = evolve(self.spacing, 0.64)
        self.tempo = evolve(self.tempo, 0.84)
        self.baseline_offset = evolve(self.baseline_offset, 0.80)
        self.pressure_bias = evolve(self.pressure_bias, 0.74)

        was_burst = self.fast_burst > 0
        self.just_finished_burst = False
        if reset:
            self.fast_burst = 0
        elif self.fast_burst > 0:
            self.fast_burst -= 1
            if self.fast_burst == 0 and was_burst:
                self.just_finished_burst = True
        elif rng.random() < 0.16:
            self.fast_burst = rng.randint(3, 6)


def wrist_curve(x_start, x_end, em, rng, *, amp_px=4.5):
    """Build a C1-smooth wrist vertical-drift curve across a prose line using 4.5-7.5 em spans."""
    span = max(1.0, float(x_end) - float(x_start))
    step_em = max(1.0, float(em))
    knots_x = [float(x_start)]
    cursor = float(x_start)
    while cursor < x_end:
        cursor += rng.uniform(4.5, 7.5) * step_em
        knots_x.append(min(float(x_end), cursor))
    if len(knots_x) < 2:
        knots_x.append(float(x_end) + step_em)

    # Correlated wrist heights across pivots, zero-centered so the line stays inside its band.
    raw_y = []
    z = rng.gauss(0.0, 0.85)
    for _ in knots_x:
        z = 0.58 * z + sqrt(1.0 - 0.58 * 0.58) * rng.gauss(0.0, 1.0)
        raw_y.append(_clamp(z * 0.55 * amp_px, -amp_px, amp_px))
    mean_y = sum(raw_y) / len(raw_y)
    knots_y = [_clamp(v - mean_y, -amp_px, amp_px) for v in raw_y]

    def evaluate(x):
        if x <= knots_x[0]:
            return knots_y[0]
        if x >= knots_x[-1]:
            return knots_y[-1]
        for i in range(len(knots_x) - 1):
            x0, x1 = knots_x[i], knots_x[i + 1]
            if x <= x1:
                t = (x - x0) / max(1e-6, x1 - x0)
                s = t * t * (3.0 - 2.0 * t)
                return knots_y[i] + (knots_y[i + 1] - knots_y[i]) * s
        return knots_y[-1]

    return evaluate


def sample_hanzi_step(glyph, prev_g, next_g, state, rng, style, unit, printed, *, local_normal_h=None):
    """Sample organic size, aspect, tilt, baseline bounce, and inter-character spacing."""
    em = glyph.get("font_size_px", 54.0 * unit)
    cap_ang = style.prose_angle_cap_deg
    angle = _clamp(
        0.95 * state.slant + rng.gauss(0.0, 0.82),
        -cap_ang, cap_ang,
    )
    shear = _clamp(-0.022 * state.slant + rng.gauss(0.0, 0.014), -0.068, 0.048)
    pressure_bias = _clamp(0.036 * state.pressure_bias + rng.gauss(0.0, 0.010), -0.085, 0.090)

    common = style.prose_size_sigma * _clamp(state.size, -2.0, 2.0)
    h_raw = 1.0 + common + rng.gauss(0.0, style.prose_height_noise)
    # Damp excessive upward height on naturally tall-stemmed Hanzi (e.g. '却', '即', '部')
    # so individual characters never tower unnaturally above neighbors.
    if style.contextual_hanzi_height and glyph["kind"] == "hanzi" and glyph["h"] > 0.96 * em:
        h_raw = min(h_raw, 0.99)
    h_factor = _clamp(h_raw, 0.90, 1.065)
    w_factor = _clamp(
        1.0 + 0.72 * common + style.prose_aspect_sigma * _clamp(state.aspect, -2.0, 2.0)
        + rng.gauss(0.0, style.prose_width_noise),
        0.88, 1.11,
    )
    if glyph["kind"] == "hanzi":
        base_h_mult = 1.19 if printed else 1.09
        # Prevent tall-box SDT Hanzi from overshooting typical optical body height (~55–60 px),
        # combining an absolute safety cap with a soft contextual cap relative to neighbors.
        if printed and style.contextual_hanzi_height:
            abs_cap = 1.14 * em
            ctx_cap = min(abs_cap, 1.13 * local_normal_h) if local_normal_h else abs_cap
            # Blend softly when a character exceeds contextual cap so height variation remains organic.
            pred_h = glyph["h"] * h_factor * base_h_mult
            if pred_h > ctx_cap:
                target_h = ctx_cap + 0.25 * min(abs_cap - ctx_cap, pred_h - ctx_cap)
                h_factor = min(h_factor, min(abs_cap, target_h) / max(1.0, glyph["h"] * base_h_mult))
        scale = h_factor * base_h_mult
        width_scale = w_factor * 0.99
    elif printed and glyph["text"] in "（）":
        scale = h_factor * 1.11
        width_scale = w_factor * 1.11
    else:
        scale = h_factor
        width_scale = w_factor

    # Baseline bounce (combined correlated state + local hand bounce, safely bounded).
    b_cap = style.prose_baseline_cap_px * unit
    baseline_dy = _clamp(
        2.05 * unit * state.baseline_offset + rng.gauss(0.0, 1.05 * unit),
        -b_cap, b_cap,
    )

    # Inter-character spacing delta: correlated rhythm + fast-phrase crowding + punctuation breath.
    gap_delta = em * (
        style.prose_spacing_sigma_em * _clamp(state.spacing, -2.0, 2.0)
        + style.prose_local_spacing_sigma_em * rng.gauss(0.0, 1.0)
        - style.prose_tempo_gain_em * _clamp(state.tempo, -1.8, 1.8)
    )
    if glyph["kind"] == "hanzi" and state.fast_burst > 0:
        gap_delta -= rng.uniform(1.5, 3.2) * unit

    if style.continuous_prose and glyph["kind"] == "hanzi":
        speed = 0.45 * _clamp(state.tempo, -1.8, 1.8) + (0.45 if state.fast_burst > 0 else 0.0)
        if next_g is not None and next_g.get("text", "") in "，、；：。！？":
            speed -= 0.35
        speed = _clamp(speed, -1.0, 1.25)
        glyph["writing_speed"] = round(speed, 4)
        # Phrase-speed coupling: faster writing tightens width, leans slightly forward, and lightens pressure.
        width_scale = _clamp(width_scale * (1.0 - 0.024 * speed), 0.85, 1.13)
        angle = _clamp(angle + 0.55 * speed, -cap_ang - 0.6, cap_ang + 0.6)
        shear = _clamp(shear - 0.011 * speed, -0.082, 0.055)
        pressure_bias = _clamp(pressure_bias - 0.019 * speed, -0.095, 0.095)
        if state.just_finished_burst:
            gap_delta += rng.uniform(1.4, 3.0) * unit
        if next_g is not None and next_g.get("text", "") in "，、；：。！？":
            gap_delta += rng.uniform(0.6, 1.8) * unit

    # Pause breath after clause punctuation or across script boundaries.
    txt = glyph["text"]
    if txt in "，、；：":
        gap_delta += rng.uniform(2.0, 5.8) * unit
    elif txt in "。！？":
        gap_delta += rng.uniform(4.5, 9.2) * unit
    if next_g is not None and not next_g.get("eq_id"):
        if glyph["kind"] == "hanzi" and next_g["kind"] in ("latin", "digit"):
            gap_delta += rng.uniform(2.2, 5.2) * unit
    gap_delta = _clamp(gap_delta, -8.8 * unit, 10.8 * unit)
    return scale, width_scale, angle, shear, baseline_dy, gap_delta, pressure_bias


@dataclass
class LatinRunState:
    """Shared word-level handwriting state for a contiguous prose Latin/alphanumeric word."""

    word_tempo: float
    word_slant: float
    word_scale: float
    pair_state: float = 0.0


def new_latin_run(rng):
    return LatinRunState(
        word_tempo=rng.gauss(0.0, 1.0),
        word_slant=rng.gauss(0.0, 0.85),
        word_scale=rng.gauss(0.0, 0.032),
        pair_state=rng.gauss(0.0, 0.6),
    )


def sample_latin_glyph(glyph, next_g, run_state, rng, style, unit):
    """Sample natural letter-to-letter irregularity inside a prose Latin/number word."""
    ch = glyph["symbol_id"]
    em = glyph.get("font_size_px", 50.0 * unit)
    narrow = ch in "ilI1"
    ang_cap = 1.9 if narrow else style.latin_angle_cap_deg
    angle = _clamp(run_state.word_slant * 0.72 + rng.gauss(0.0, 0.95), -ang_cap, ang_cap)
    shear = _clamp(-0.022 - 0.016 * run_state.word_slant + rng.gauss(0.0, 0.015), -0.075, 0.045)
    pressure_bias = _clamp(rng.gauss(0.0, 0.026), -0.065, 0.070)

    h_noise = style.latin_height_noise
    scale = _clamp(1.0 + run_state.word_scale + rng.gauss(0.0, h_noise), 0.90, 1.11)
    width_scale = _clamp(1.0 + 0.70 * run_state.word_scale + rng.gauss(0.0, 0.028), 0.91, 1.10)
    baseline_dy = _clamp(rng.gauss(0.0, style.latin_baseline_sigma_px * unit), -2.6 * unit, 2.6 * unit)

    run_state.pair_state = 0.55 * run_state.pair_state + 0.835 * rng.gauss(0.0, 1.0)
    same_word = (
        next_g is not None
        and not next_g.get("eq_id")
        and not next_g.get("space_before")
        and next_g["kind"] in ("latin", "digit")
    )
    if same_word:
        pair_bias = LATIN_PAIR_BIAS.get(ch + next_g["symbol_id"], 0.0)
        gap_delta = em * (
            style.latin_word_spacing_sigma_em * _clamp(run_state.word_tempo, -1.8, 1.8)
            + style.latin_pair_spacing_sigma_em * (0.55 * run_state.pair_state + 0.83 * rng.gauss(0.0, 1.0))
            + pair_bias
        )
        gap_delta = _clamp(gap_delta, -0.068 * em, 0.075 * em)
    elif next_g is not None and not next_g.get("eq_id") and next_g["kind"] == "hanzi":
        gap_delta = rng.uniform(2.2, 5.2) * unit
    else:
        gap_delta = _clamp(rng.gauss(0.0, 1.6 * unit), -1.5 * unit, 3.5 * unit)
    return scale, width_scale, angle, shear, baseline_dy, gap_delta, pressure_bias
