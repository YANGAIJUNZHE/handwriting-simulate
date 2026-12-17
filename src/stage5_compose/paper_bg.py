"""Real sheet calibration and procedural, lamp-lit paper and wood textures.

All arrays are RGB. Sidecar corners are pixel coordinates on the EXIF-oriented
photo, clockwise from top left, either a list of pairs or {"corners": [...]}.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..config import PAPER_PHOTOS_DIR
from ..storage import read_json


def paper_photos(directory=PAPER_PHOTOS_DIR):
    folder = Path(directory)
    if not folder.is_dir():
        return []
    return sorted((p for p in folder.iterdir() if p.is_file() and
                   p.suffix.lower() in {".jpg", ".jpeg", ".png"}), key=lambda p: p.name.casefold())


def _order(points):
    delta = points - points.mean(axis=0)
    points = points[np.argsort(np.arctan2(delta[:, 1], delta[:, 0]))]
    return np.roll(points, -points.sum(axis=1).argmin(), axis=0)


def _inset(w, h):
    # Preserve A4 proportions even if the desk photo is landscape.
    half = .47 * min(w-1, (h-1)*210/297)
    return np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * np.float32(
        [half, half*297/210]) + np.float32([(w-1)/2, (h-1)/2])


def detect_paper_quad(image, *, return_method=False):
    """Prefer a large bright, approximately rectangular region with a darker rim."""
    rgb = np.asarray(image)
    h, w = rgb.shape[:2]
    scale = min(1, 1100/max(w, h))
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    sh, sw = gray.shape
    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((7, 7), np.uint8)
    best, quad = 0, None
    for edges in (bright, cv2.Canny(gray, 26, 78)):
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:12]:
            area = cv2.contourArea(contour)/(sh*sw)
            if not .12 < area < .985:
                continue
            perimeter = cv2.arcLength(contour, True)
            for tolerance in (.012, .024, .04):
                poly = cv2.approxPolyDP(contour, tolerance*perimeter, True)
                if len(poly) == 4:
                    break
            if len(poly) != 4 or not cv2.isContourConvex(poly):
                continue
            pts = _order(poly.reshape(4, 2).astype(np.float32))
            sides = np.roll(pts, -1, axis=0) - pts
            lengths = np.linalg.norm(sides, axis=1)
            directions = sides/lengths[:, None]
            skew = abs((directions * np.roll(directions, 1, axis=0)).sum(axis=1)).max()
            ratio = lengths[::2].sum()/lengths[1::2].sum()
            if skew > .64 or not .32 < ratio < 1.65:
                continue
            mask = cv2.fillConvexPoly(np.zeros_like(gray), poly, 255)
            rim = cv2.dilate(mask, kernel, iterations=3) - mask
            light = cv2.mean(gray, mask)[0]
            contrast = light - cv2.mean(gray, rim)[0]
            if contrast < 6 or not cv2.countNonZero(rim):
                continue
            score = area*(1-skew*.6)*(light+contrast)/(1+abs(ratio-.707))
            if score > best:
                best, quad = score, pts / np.float32([sw/w, sh/h])
    method = "contour" if quad is not None else "inset"
    if quad is None:
        quad = _inset(w, h)
    return (quad, method) if return_method else quad


def read_photo(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def load_photo(path):
    path = Path(path)
    rgb = read_photo(path)
    sidecar = path.with_suffix(".corners.json")
    if not sidecar.is_file():
        return rgb, *detect_paper_quad(rgb, return_method=True)
    raw = read_json(sidecar)
    quad = np.asarray(raw.get("corners") if isinstance(raw, dict) else raw, np.float32)
    h, w = rgb.shape[:2]
    if (quad.shape != (4, 2) or not np.isfinite(quad).all() or (quad < 0).any()
            or (quad > (w-1, h-1)).any() or not cv2.isContourConvex(quad)
            or cv2.contourArea(quad, oriented=True) <= 1):
        raise ValueError(f"{sidecar}: expected four clockwise [x,y] pixel pairs starting at top left")
    return rgb, quad, "sidecar"


def camera_quad(w, h, rng):
    angle = rng.uniform(-.039, .039)
    c, s = np.cos(angle), np.sin(angle)
    corners = np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    corners *= rng.uniform(.435, .454) * np.float32([w, h])
    corners[:2, 0] *= rng.uniform(.954, .99)
    corners = corners @ np.float32([[c, s], [-s, c]])
    corners += [w*rng.uniform(.488, .512), h*rng.uniform(.49, .51)]
    corners += rng.uniform(-.007, .007, (4, 2)) * [w, h]
    return corners


def _noise(rng, size, rows, cols):
    return cv2.resize(rng.standard_normal((rows, cols), dtype=np.float32),
                      size, interpolation=cv2.INTER_CUBIC)


def _rgb(base, luminance):
    return cv2.merge([cv2.convertScaleAbs(luminance, beta=b) for b in base])


def paper_texture(w, h, rules, rng):
    """Shade the page in UV space, with a slightly lifted, brighter right edge."""
    y, x = np.mgrid[0:1:180j, 0:1:144j].astype(np.float32)
    lamp = rng.uniform(.13, .41)
    light = 3 - 17*((x-lamp)**2 + .74*(y-.18)**2)
    light += 2.1*np.sin(9*x+1.7*y+rng.uniform(0, 6.28)) + 1.3*np.cos(12*y-3*x)
    light += (6*np.exp(-55*(1-x)) - 3.5*np.exp(-17*(1-x))) * (1.4-y)
    light += 1.25*_noise(rng, (144, 180), 8, 6) + .62*_noise(rng, (144, 180), 41, 29)
    light = cv2.resize(light, (w, h), interpolation=cv2.INTER_CUBIC)
    light += 1.45*_noise(rng, (w, h), max(2, h//2), max(2, w//5))
    light += 2.3*rng.standard_normal((h, w), dtype=np.float32)
    sheet = _rgb((244, 241, 234), light)
    for y0 in rules:
        row = round(y0*16)
        cv2.line(sheet, (round(.055*w*16), row), (round(.945*w*16), row),
                 (192, 207, 213), max(1, round(w/1850)), cv2.LINE_AA, shift=4)
    return sheet


def desk_texture(w, h, mask, rng):
    """Warp earlywood/latewood bands and fine pores along a common grain."""
    size = (w, h)
    # Work at half resolution. Grain across the desk is much finer than along it.
    a, b = max(16, w//2), max(16, h//2)
    y, x = np.mgrid[0:1:complex(b), 0:1:complex(a)].astype(np.float32)
    v = y + rng.uniform(-.09, .09)*x + .012*np.sin(4*x + 7*y)
    v += .004*_noise(rng, (a, b), 10, 5)
    # Local deflection around a knot in the board.
    knot = ((x-rng.uniform(0, 1))/.24)**2 + ((y-rng.uniform(0, 1))/.075)**2
    v += .036*np.exp(-knot)
    grain = 4.8*_noise(rng, (a, b), 46, 4) + 4*_noise(rng, (a, b), b, 15)
    grain += 3.5*_noise(rng, (a, b), b, 65) + 6*_noise(rng, (a, b), 9, 3)
    grain -= 8*np.power(.5+.5*np.cos(y*790+4*np.sin(52*y)), 6)
    warped = cv2.remap(grain, x*(a-1), v*(b-1), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT)
    warped += 10 - 32*((x-.25)**2 + .7*(y-.18)**2) - 13*np.exp(-knot)
    # Broad penumbra plus a dense contact shadow just beyond the sheet.
    silhouette = cv2.resize(mask, (a, b), interpolation=cv2.INTER_AREA)
    for radius, offset, intensity in ((.008, .006, .19), (.0018, .001, .32)):
        d = a*offset
        shade = cv2.warpAffine(silhouette, np.float32([[1, 0, d], [0, 1, 1.65*d]]), (a, b))
        warped -= intensity*cv2.GaussianBlur(shade, (0, 0), max(.6, a*radius))
    return _rgb((164, 124, 89), cv2.resize(warped, size, interpolation=cv2.INTER_CUBIC))
