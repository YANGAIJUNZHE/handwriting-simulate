"""Deposit a variable-width nib into small supersampled tiles, then texture the ink."""

from dataclasses import dataclass
from functools import lru_cache
from math import ceil, cos, floor, hypot, radians, sin, sqrt
from pathlib import Path
from random import Random

import cv2
import numpy as np
from PIL import Image, ImageFont

from ..stage2_strokes import PageStrokePlan


INK = {"blue-black": (25, 36, 59), "black": (30, 33, 40)}
PLOT = {"red": (159, 36, 40), "blue": (30, 82, 146), "gray": (63, 70, 82)}


@dataclass
class InkLayers:
    albedo: Image.Image  # straight alpha, sRGB
    bump: Image.Image | None = None  # 128 is the undisturbed sheet
    roughness: Image.Image | None = None

    def flat(self):
        paper = Image.new("RGB", self.albedo.size, "white")
        paper.paste(self.albedo, mask=self.albedo.getchannel("A"))
        return paper


def resolve_font(path=None):
    candidates = [Path(path)] if path else [
        Path("C:/Windows/Fonts") / f for f in ("STKAITI.TTF", "simkai.ttf", "STXINGKA.TTF")
    ] + [Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"),
         Path("/usr/share/fonts/truetype/arphic/ukai.ttc")]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Missing CJK font {path or 'STKAITI.TTF'}. Set --fallback-font PATH.")


@lru_cache(maxsize=4)
def _font(path):
    return ImageFont.truetype(str(path), 160)


@lru_cache(maxsize=1024)
def _glyph(path, char):
    mask = _font(path).getmask(char, mode="L")
    left, top, right, bottom = mask.getbbox() or (0, 0, *mask.size)
    return np.asarray(mask, np.uint8).reshape(mask.size[::-1])[top:bottom, left:right].copy()


def _font_tile(g, font, rng, nib):
    src = _glyph(font, g["char"])
    # DOM bounds are tight ink rectangles. Stage 3 has already scaled them.
    w, h = g["w"], g["h"]
    a = radians(g.get("angle", 0) + rng.uniform(-1.15, 1.15))
    shear = g.get("shear", 0) + rng.uniform(-.031, .031)
    sx = w * rng.uniform(.93, .995) / src.shape[1]
    sy = h * rng.uniform(.94, 1.01) / src.shape[0]
    matrix = np.array([[cos(a)*sx, (cos(a)*shear - sin(a))*sy, 0],
                       [sin(a)*sx, (sin(a)*shear + cos(a))*sy, 0]])
    x, y = floor(g["x"] - .12*h - 3), floor(g["y"] - .12*w - 3)
    size = ceil(w + .24*h + 8), ceil(h + .24*w + 8)
    matrix[:, 2] = (g["x"] + w/2 - x, g["y"] + h/2 - y) - matrix[:, :2] @ np.array(src.shape[::-1])/2
    tile = cv2.warpAffine(src, 2*matrix, (2*size[0], 2*size[1]))
    # Area divided by half the outline length estimates average stroke width.
    # Blend a fractional erosion instead of shaving a full pixel off thin hooks.
    edges = cv2.morphologyEx(tile, cv2.MORPH_GRADIENT, None)
    width = 2.4 * cv2.sumElems(tile)[0] / max(1, cv2.sumElems(edges)[0])
    target = nib * (1.12 if g.get("bold") else .91)
    amount = min(.7, max(0, (width - target)*.68))
    if amount:
        tile = cv2.addWeighted(tile, 1-amount, cv2.erode(tile, None), amount, 0)
    return x, y, cv2.resize(tile, size, interpolation=cv2.INTER_AREA)


def _moving_points(points):
    """Collapse stationary stylus reports to one contact at peak pressure."""
    prev = points[0]
    for point in points[1:]:
        if point[0] == prev[0] and point[1] == prev[1]:
            if point[2] > prev[2]:
                prev = point
        else:
            yield prev
            prev = point
    yield prev


def _family(source):
    if source.startswith("figure_"):
        return "figure"
    if source in {"frac_bar", "delim", "accent_hat", "big_int", "big_sum", "sqrt", "table_line"}:
        return "structure"
    return source


def pressure_profiles(strokes):
    """Integrate p and p² along segments under linear pressure interpolation.

    Measure in output pixels. A stationary tap contributes no travel, and
    adding intermediate samples cannot change the source's calibration.
    """
    moments = {}
    for item in strokes:
        if item.get("is_flight"):
            continue
        family = _family(item["source"])
        # CASIA_PLANB_RASTERIZER
        if family not in {"sdt", "hanzi_override", "math_symbols", "structure", "figure", "diffink", "casia"} or not item["points"]:
            continue
        length, first, second = moments.get(family, (0., 0., 0.))
        points = _moving_points(item["points"])
        x, y, p = next(points)
        for u, v, q in points:
            ds = hypot(u-x, v-y)
            length += ds
            first += ds*(p+q)/2
            second += ds*(p*p+p*q+q*q)/3
            x, y, p = u, v, q
        moments[family] = length, first, second

    profiles = {}
    for family, (length, first, second) in moments.items():
        if length:
            mean = first/length
            sigma = sqrt(max(0, second/length - mean**2))
            # Limit gain for sources with nearly constant pressure.
            profiles[family] = mean, min(1.35, .095/max(.001, sigma))
    return profiles


def _resample(points, spacing=.45):
    """Equal arc steps across segment boundaries, including the exact end."""
    if spacing <= 0:
        raise ValueError("Arc spacing must be positive")
    moving = _moving_points(points)
    x, y, p = next(moving)
    distance = 0.
    yield x, y, p, distance
    target = spacing
    for u, v, q in moving:
        length = hypot(u-x, v-y)
        while target < distance + length:
            t = (target-distance)/length
            yield x+t*(u-x), y+t*(v-y), p+t*(q-p), target
            target += spacing
        distance += length
        x, y, p = u, v, q
    if distance > 0 and distance-(target-spacing) > 1e-9:
        yield x, y, p, distance


def _stroke_tile(stroke, nib, rng, profiles=None):
    points = stroke["points"]
    width = nib * stroke.get("width_scale", 1) * rng.uniform(.955, 1.045)
    xs, ys, _ = zip(*points)
    pad = ceil(width) + 1
    x, y = floor(min(xs))-pad, floor(min(ys))-pad
    w, h = ceil(max(xs))-x+pad+1, ceil(max(ys))-y+pad+1
    scale = 5
    tile = np.zeros((h*scale, w*scale), np.uint8)
    samples = list(_resample(points))
    length = samples[-1][3]
    phase = rng.random()*6.28
    profile = (profiles or {}).get(_family(stroke["source"]))
    bias = stroke.get("pressure_bias", 0)
    # At 300 dpi the nib dwells for ~2.5 px and lifts over the last 5 px.
    # Scale with the physical nib at lower resolutions. Keep taps solid.
    if stroke.get("nib_profile") == "comma_flick":
        entry, exit_length, lift_strength = 0, length * .55, .75
    elif stroke.get("nib_profile") == "flight":
        entry, exit_length, lift_strength = 0, 0, 0
    elif stroke.get("nib_profile") == "math_short_horizontal":
        entry, exit_length, lift_strength = .75 * nib, min(1.2 * nib, length * .20), .42
    else:
        entry, exit_length, lift_strength = .9 * nib, min(1.8 * nib, length * .27), .62
    for i, (px, py, pressure, distance) in enumerate(samples):
        if profile and not stroke.get("is_flight"):
            mean, gain = profile
            gain *= stroke.get("pressure_gain", 1.0)
            pressure = min(1., max(.18, .70 + (pressure-mean)*gain + bias))
        elif stroke.get("is_flight"):
            pressure = min(.35, max(.14, pressure))
        if 0 < i < len(samples)-1:
            # A local smoothing kernel on *equidistant* points rounds sharp
            # bends consistently for sparse SDT and dense tablet paths.
            a, b = samples[i-1], samples[i+1]
            px = (a[0]+2*px+b[0])/4
            py = (a[1]+2*py+b[1])/4
        dwell = 1 + .13*max(0, 1-distance/entry) if entry else 1
        lift = 1 - lift_strength*max(0, 1-(length-distance)/exit_length) if exit_length and length > nib else 1
        diameter = width*(.44 + .76*pressure)*dwell*lift
        r = max(1, round((diameter*scale*(1 + .036*sin(distance*.66+phase)) - .7)/2))
        cv2.circle(tile, (round((px-x)*scale), round((py-y)*scale)), r, 255, -1)
    return x, y, cv2.resize(tile, (w, h), interpolation=cv2.INTER_AREA)


def _deposit(alpha, colors, tile, color):
    x, y, mask = tile
    h, w = alpha.shape
    a, b = max(0, -x), max(0, -y)
    mask = mask[b:h-y, a:w-x]
    if not mask.size or x >= w or y >= h:
        return
    area = np.s_[y+b:y+b+mask.shape[0], x+a:x+a+mask.shape[1]]
    if color or colors[area].any():
        colors[area][mask > alpha[area]//2] = color
    cv2.max(alpha[area], mask, dst=alpha[area])


def _texture(alpha, colors, palette, rng):
    # Work only at ink pixels and the one-pixel fibre fringe. Low-frequency
    # correlated absorption changes smoothly along even very long strokes.
    h, w = alpha.shape
    soft = cv2.GaussianBlur(alpha, (3, 3), .52)
    rgba = np.zeros((h, w, 4), np.uint8)
    coords = cv2.findNonZero(soft)
    if coords is None:
        return rgba
    x, y = coords.reshape(-1, 2).T
    noise = np.random.default_rng(rng.getrandbits(64))
    field = noise.standard_normal((h//8+2, w//8+2), dtype=np.float32)
    density = cv2.resize(field, (w, h), interpolation=cv2.INTER_CUBIC)[y, x]
    fiber = noise.standard_normal(len(x), dtype=np.float32)
    coverage = alpha[y, x].astype(np.float32)
    edge = soft[y, x] - coverage
    coverage += edge * np.clip(.41 + .42*fiber, -.15, 1.6)
    coverage += 13*fiber * (1 - np.abs(coverage/128-1))
    coverage *= np.clip(.967 + .022*density + .012*fiber, .86, 1)
    # Carry the ink's hue into the translucent fringe as well.
    ids = np.where(alpha[y, x] > 0, colors[y, x], cv2.dilate(colors, None)[y, x])
    rgb = np.array(palette, np.float32)[ids] - (3.1*density + 1.9*fiber)[:, None]
    rgba[y, x, :3] = np.clip(rgb, 1, 255)
    rgba[y, x, 3] = np.clip(coverage, 0, 255)
    return rgba


def rasterize_page(plan: PageStrokePlan, *, seed=42, ink_style="blue-black",
                   fallback_font=None, export_pbr=False) -> InkLayers:
    rng = Random(f"ink:{seed}:{plan['page_index']}")
    w, h = plan["width_px"], plan["height_px"]
    nib = max(1.35, 2.85*w/2480)
    palette = {"ink": INK[ink_style], **PLOT}
    indices = {k: i for i, k in enumerate(palette)}
    alpha = np.zeros((h, w), np.uint8)
    colors = np.zeros_like(alpha)
    profiles = pressure_profiles(plan["strokes"])
    for item in plan["strokes"]:
        if item["points"]:
            _deposit(alpha, colors, _stroke_tile(item, nib, rng, profiles), indices[item["color"]])
    if plan["fallback_glyphs"]:
        font = resolve_font(fallback_font)
        for g in plan["fallback_glyphs"]:
            _deposit(alpha, colors, _font_tile(g, font, rng, nib), indices[g.get("color", "ink")])
    rgba = _texture(alpha, colors, list(palette.values()), rng)
    result = InkLayers(Image.fromarray(rgba))
    if export_pbr:
        groove = cv2.GaussianBlur(alpha, (0, 0), max(.55, .32*nib))
        result.bump = Image.fromarray(cv2.convertScaleAbs(groove, alpha=-.095, beta=128))
        result.roughness = Image.fromarray(cv2.convertScaleAbs(rgba[:, :, 3], alpha=-.23, beta=201))
    return result
