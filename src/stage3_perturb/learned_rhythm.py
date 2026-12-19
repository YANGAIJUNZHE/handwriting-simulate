"""Optional CASIA handwriting rhythm for the existing perturbation pipeline."""

import json
import math
import os
from functools import lru_cache
from pathlib import Path
from random import Random

from ..config import USER_SAMPLES_DIR


MODEL_NAME = "casia_layout_model.json"

REQUIRED_CORRELATIONS = (
    "rho_gap",
    "rho_h",
    "rho_w",
    "rho_y",
    "rho_drift",
    "rho_bounce",
    "rho_tilt",
)

REQUIRED_DISTRIBUTIONS = (
    "gap",
    "w",
    "h",
    "drift",
    "bounce",
    "tilt",
)


def clamp(value, low, high):
    return max(low, min(high, value))


def enabled():
    return os.environ.get(
        "HANDWRITING_PLANB", ""
    ).strip().lower() in {"1", "true", "yes", "on"}


def finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def validate_model(model):
    if not isinstance(model, dict):
        raise ValueError("CASIA model must be a JSON object")

    if model.get("schema") != "casia_layout_v1":
        raise ValueError("Unsupported CASIA model schema")

    correlations = model.get("correlations", {})
    distributions = model.get("distributions", {})

    if not isinstance(correlations, dict):
        raise ValueError("Invalid correlations")

    if not isinstance(distributions, dict):
        raise ValueError("Invalid distributions")

    for name in REQUIRED_CORRELATIONS:
        value = correlations.get(name)

        if not finite_number(value) or abs(value) >= 1:
            raise ValueError(f"Invalid correlation: {name}")

    for name, value in correlations.items():
        if not finite_number(value) or abs(value) >= 1:
            raise ValueError(f"Invalid correlation: {name}")

    for name in REQUIRED_DISTRIBUTIONS:
        item = distributions.get(name)

        if not isinstance(item, dict):
            raise ValueError(f"Missing distribution: {name}")

        for field in ("mean", "std", "q50"):
            if not finite_number(item.get(field)):
                raise ValueError(f"Invalid {name}.{field}")

        if item["std"] < 0:
            raise ValueError(f"Negative standard deviation: {name}")

    biases = model.get("char_bias", {})

    if not isinstance(biases, dict):
        raise ValueError("Invalid character bias table")

    for ch, item in biases.items():
        if len(ch) != 1 or not isinstance(item, dict):
            raise ValueError(f"Invalid character entry: {ch}")

        for key in ("w", "h", "gap"):
            if not finite_number(item.get(key, 0.0)):
                raise ValueError(f"Invalid character bias: {ch}.{key}")

    return model


@lru_cache(maxsize=8)
def _read_cached(filename, mtime_ns, size):
    del mtime_ns, size
    path = Path(filename)
    return validate_model(json.loads(path.read_bytes()))


def load_model(path=None, *, strict=False):
    if path is None:
        if not enabled():
            return None

        path = Path(USER_SAMPLES_DIR) / MODEL_NAME

    path = Path(path)

    try:
        stat = path.stat()

        return _read_cached(
            str(path.resolve()),
            stat.st_mtime_ns,
            stat.st_size,
        )

    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        json.JSONDecodeError,
    ):
        if strict:
            raise

        return None


def ar1(previous, rho, rng, *, reset=False):
    rho = clamp(float(rho), -0.95, 0.95)

    if reset:
        return rng.gauss(0.0, 1.0)

    return (
        rho * previous
        + math.sqrt(max(0.0, 1.0 - rho * rho))
        * rng.gauss(0.0, 1.0)
    )


def character_bias(model, ch):
    entry = model.get("char_bias", {}).get(ch, {})

    return {
        "w": clamp(float(entry.get("w", 0.0)), -0.30, 0.30),
        "h": clamp(float(entry.get("h", 0.0)), -0.25, 0.25),
        "gap": clamp(float(entry.get("gap", 0.0)), -0.15, 0.15),
    }


class LearnedRhythm:
    """One independent correlated sampler per rendered page."""

    def __init__(self, model, seed=0):
        self.model = validate_model(model)
        self.rng = Random(f"casia-planb:{seed}")
        self.correlations = model["correlations"]
        self.distributions = model["distributions"]

        self.state = {
            "gap": 0.0,
            "w": 0.0,
            "h": 0.0,
            "tilt": 0.0,
            "drift": 0.0,
            "bounce": 0.0,
            "y": 0.0,
        }

        self.first = True
        self.line_number = 0
        self.vertical_position = 0.0

    def sigma(self, name, default, low, high):
        value = self.distributions.get(name, {}).get("std", default)

        if not finite_number(value):
            value = default

        return clamp(float(value), low, high)

    def rho(self, name):
        return clamp(
            float(self.correlations.get("rho_" + name, 0.0)),
            -0.95,
            0.95,
        )

    def new_line(self):
        self.first = True
        self.line_number += 1
        self.vertical_position = 0.0

    def step(self, *, reset=False):
        initialize = self.first or reset

        for name in self.state:
            self.state[name] = ar1(
                self.state[name],
                self.rho(name),
                self.rng,
                reset=initialize,
            )

        if initialize:
            self.vertical_position = 0.0

        self.vertical_position = clamp(
            0.72 * self.vertical_position
            + 0.28 * self.state["y"],
            -2.0,
            2.0,
        )

        self.first = False
        return dict(self.state)

    def line_offset(self, original_dx, unit, line_comp=0.0):
        if not self.model.get("line_start_observable", False):
            return original_dx

        sigma = self.sigma("line_start", 0.05, 0.01, 0.12)
        cap = (3.0 if line_comp > 0.25 else 7.0) * unit

        sampled = self.rng.gauss(0.0, sigma * 54.0 * unit)

        return clamp(
            0.55 * original_dx + 0.45 * sampled,
            -cap,
            cap,
        )

    def wrist_amplitude(self, original_amp, em):
        sigma = self.sigma("drift", 0.04, 0.01, 0.09)
        learned = clamp(1.65 * sigma * em, 0.025 * em, 0.10 * em)

        return 0.35 * original_amp + 0.65 * learned

    def adjust(
        self,
        glyph,
        values,
        style,
        unit,
        *,
        reset=False,
        next_g=None,
    ):
        if glyph.get("kind") != "hanzi":
            return values

        if glyph.get("eq_id"):
            return values

        if glyph.get("block_kind") not in {
            "paragraph",
            "list_item",
        }:
            return values

        scale, width, angle, shear, dy, gap, pressure = values

        z = self.step(reset=reset)
        bias = character_bias(self.model, glyph["text"])
        em = float(glyph.get("font_size_px", 54.0 * unit))

        sigma_h = self.sigma("h", 0.09, 0.015, 0.16)
        sigma_w = self.sigma("w", 0.13, 0.025, 0.22)
        sigma_gap = self.sigma("gap", 0.10, 0.020, 0.18)
        sigma_tilt = self.sigma("tilt", 4.0, 0.30, 10.0)
        sigma_bounce = self.sigma("bounce", 0.06, 0.01, 0.10)
        sigma_step = self.sigma("y_step", 0.08, 0.01, 0.14)

        zh = clamp(z["h"], -2.0, 2.0)
        zw = clamp(z["w"], -2.0, 2.0)
        zg = clamp(z["gap"], -2.0, 2.0)
        zt = clamp(z["tilt"], -2.0, 2.0)

        h_delta = clamp(
            0.26 * sigma_h * zh
            + 0.24 * bias["h"],
            -0.065,
            0.055,
        )

        w_delta = clamp(
            0.28 * sigma_w * zw
            + 0.12 * sigma_h * zh
            + 0.42 * bias["w"],
            -0.115,
            0.085,
        )

        scale *= 1.0 + h_delta
        width = clamp(
            1.0 + 0.50 * (width - 1.0) + w_delta,
            0.84,
            1.13,
        )

        if getattr(style, "contextual_hanzi_height", False):
            box_h = max(float(glyph.get("h", em)), 1.0)
            scale = min(scale, 1.15 * em / box_h)

        cap = float(getattr(style, "prose_angle_cap_deg", 2.2))

        angle = clamp(
            0.55 * angle + 0.16 * sigma_tilt * zt,
            -cap,
            cap,
        )

        shear = clamp(
            0.55 * shear
            - 0.23 * math.tan(math.radians(sigma_tilt * zt)),
            -0.075,
            0.055,
        )

        baseline = em * (
            0.42 * sigma_bounce * clamp(z["bounce"], -2.0, 2.0)
            + 0.14 * sigma_step * self.vertical_position
            + 0.012 * clamp(z["drift"], -2.0, 2.0)
        )

        cap_y = float(
            getattr(style, "prose_baseline_cap_px", 4.5)
        ) * unit

        dy = clamp(
            0.42 * dy + baseline,
            -cap_y,
            cap_y,
        )

        if (
            next_g is not None
            and next_g.get("kind") == "hanzi"
            and not next_g.get("eq_id")
        ):
            learned_gap = em * (
                0.36 * sigma_gap * zg
                + 0.42 * bias["gap"]
            )

            gap = clamp(
                0.48 * gap + learned_gap,
                -7.0 * unit,
                9.0 * unit,
            )

        speed = float(glyph.get("writing_speed", 0.0))

        glyph["writing_speed"] = round(
            clamp(0.82 * speed - 0.12 * zg, -1.0, 1.25),
            4,
        )

        pen = self.model.get("pen", {})
        rate = pen.get("short_jump_rate", 0.20)

        if finite_number(rate):
            glyph["casia_short_jump_rate"] = round(
                clamp(float(rate), 0.0, 1.0),
                6,
            )

        return scale, width, angle, shear, dy, gap, pressure


def create_sampler(seed=0):
    model = load_model()

    if model is None:
        return None

    return LearnedRhythm(model, seed=seed)
