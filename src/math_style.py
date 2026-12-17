"""Calibrated mathematical handwriting style parameters distilled from real quiz samples."""

from dataclasses import dataclass
from math import atan2, degrees
from random import Random


def clamp(val, lo, hi):
    return lo if val < lo else hi if val > hi else val


@dataclass(frozen=True)
class MathHandStyle:
    """Style constants at 300 dpi (scale spatial quantities by unit = width_px / 2480)."""

    angle_cap_deg: float = 2.2
    size_sigma: float = .042
    width_sigma: float = .018
    baseline_sigma_em: float = .026
    baseline_cap_em: float = .058
    spacing_sigma_em: float = .020
    spacing_local_sigma_em: float = .011

    pressure_sigma: float = .038
    body_weight: float = 1.09
    short_horizontal_weight: float = 1.14
    thin_vertical_weight: float = 1.07
    script_weight_boost: float = 1.05
    small_weight_boost: float = 1.035

    frac_angle_mean: float = -1.85
    frac_angle_sigma: float = 1.05
    frac_max_rise_px: float = 5.8
    frac_weight: float = 1.15

    sum_height_ratio: float = 1.55
    sum_width_ratio: float = .74
    sum_weight: float = 1.15

    int_height_ratio: float = 2.15
    int_width_ratio: float = .29
    int_weight: float = 1.11

    hat_apex_mean: float = .62
    hat_apex_sigma: float = .055
    hat_weight: float = 1.10
    delim_weight: float = 1.10


DEFAULT_MATH_STYLE = MathHandStyle()


def make_math_rng(seed, page_index, item_id, channel):
    """Isolated deterministic RNG so math style variation never disturbs Hanzi/figure RNG."""
    return Random(f"math-v5:{seed}:{page_index}:{item_id}:{channel}")


def sample_fraction_angle(rng, width, unit, style=DEFAULT_MATH_STYLE):
    """Sample upward-right fraction bar tilt (negative deg = rises left-to-right)."""
    if rng.random() < .16:
        angle = rng.gauss(.15, .55)
    else:
        angle = rng.gauss(style.frac_angle_mean, style.frac_angle_sigma)
    angle = clamp(angle, -4.0, 1.2)
    max_rise = min(style.frac_max_rise_px * unit, .072 * max(width, 1.0))
    limit = degrees(atan2(max_rise, max(width, 1.0)))
    return clamp(angle, -limit, limit)


def sample_math_pose(glyph, state, rng, style=DEFAULT_MATH_STYLE):
    """Sample natural right-leaning shear and lively angle for a formula glyph."""
    key = glyph["symbol_id"]
    z = clamp(state.slant, -2.0, 2.0)
    if key == "1":
        mu, sigma, rot, cap = 0.0, .008, .62, 1.5
    elif key == "‖":
        mu, sigma, rot, cap = -.008, .012, .65, 1.5
    elif key in "()":
        mu, sigma, rot, cap = -.024, .024, 1.10, style.angle_cap_deg
    elif key in "-−=":
        mu, sigma, rot, cap = 0.0, .010, .95, style.angle_cap_deg
    elif key.isdigit():
        mu, sigma, rot, cap = -.012, .018, .95, style.angle_cap_deg
    elif key.isupper():
        mu, sigma, rot, cap = -.022, .022, 1.05, style.angle_cap_deg
    else:
        mu, sigma, rot, cap = -.032, .025, 1.15, style.angle_cap_deg

    shear = mu - sigma * (.78 * z + .62 * rng.gauss(0, 1))
    angle = rot * (.55 * z + .835 * rng.gauss(0, 1))
    # Horizontal operators (=, -) inherit the writer's subtle upward-right stroke tilt.
    if key in "-−=":
        angle -= rng.uniform(0.2, 1.1)
    return clamp(angle, -cap, cap), clamp(shear, -.105, .055)
