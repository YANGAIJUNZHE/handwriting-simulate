"""Measure printed rules in the oriented photograph, in fractions of its frame."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .paper_bg import paper_photos, read_photo


@dataclass(frozen=True)
class StationeryGeometry:
    """Centre heights, plus sampled (x, y) curves including both thick bars."""

    full_bleed: bool
    top_bar_y_frac: float
    bottom_bar_y_frac: float
    left_x_frac: float
    right_x_frac: float
    rule_lines_y_frac: tuple[float, ...]  # thin rules only
    profiles: tuple[tuple[tuple[float, float], ...], ...]
    top_bar_height_frac: float
    bottom_bar_height_frac: float
    page_num_x_frac: float | None = None
    page_num_y_frac: float | None = None
    page_num_height_frac: float | None = None
    page_num_width_frac: float | None = None

    @property
    def writing_rows(self):
        return len(self.rule_lines_y_frac) + 1

    @property
    def rule_spacing_mm(self):
        return 297 * (self.bottom_bar_y_frac - self.top_bar_y_frac) / self.writing_rows


def _full_bleed(bgr):
    # Ignore individual dark corners and isolated marks on a bright sheet.
    gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (96, 128),
                      interpolation=cv2.INTER_AREA)
    limit = max(95, .72 * np.median(gray))
    return all(np.median(edge) >= limit for edge in
               (gray[:3], gray[-3:], gray[:, :3], gray[:, -3:]))


@dataclass(frozen=True)
class _Rule:
    left: int
    right: int
    thickness: float
    profile: tuple

    @property
    def y(self):
        return self.profile[len(self.profile)//2][1]


def _rules(mask):
    # Close short JPEG dropouts along the stroke. Connected pixels follow
    # local tilt and curvature even when a global row projection has no peak.
    h, w = mask.shape
    kernel = np.ones((h//2000*2+1, w//140*2+1), np.uint8)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    rules = []
    for label, (x, y, width, height, _) in enumerate(stats[1:], 1):
        if width < .48*w or height > .065*h:
            continue
        area = np.s_[y:y+height, x:x+width]
        ink = (labels[area] == label) & (mask[area] > 0)
        counts = ink.sum(axis=0)
        if np.count_nonzero(counts) < .78*width:
            continue
        # Local column centroids keep thickness independent of the tilt.
        mids = (np.arange(height) @ ink) / np.maximum(counts, 1) + y
        chunks = np.array_split(np.flatnonzero(counts), 31)
        points = tuple((float(x + col.mean()), float(np.median(mids[col]))) for col in chunks)
        if np.max(np.abs(np.diff([p[1] for p in points]))) > max(3, width*.004):
            continue
        rules.append(_Rule(int(x), int(x+width), float(np.median(counts)), points))
    return sorted(rules, key=lambda rule: rule.y)


def _footer(mask, bar, pitch):
    """Pair similarly sized character clusters immediately under the lower bar."""
    h, w = mask.shape
    xs, ys = zip(*bar.profile)
    start = int(min(ys))
    region = mask[start:int(max(ys) + 1.15*pitch)].copy()
    bottom = np.interp(np.arange(w), xs, ys) + bar.thickness/2
    region[np.arange(len(region))[:, None] + start <= bottom + .025*pitch] = 0
    gap = round(.04*pitch)*2 + 1
    joined = cv2.morphologyEx(region, cv2.MORPH_CLOSE, np.ones((gap, gap), np.uint8))
    stats = cv2.connectedComponentsWithStats(joined)[2]
    chars = sorted((int(x), int(y)+start, int(dx), int(dy))
                   for x, y, dx, dy, _ in stats[1:]
                   if .12*pitch < dx < .85*pitch and .14*pitch < dy < .85*pitch)
    pairs = []
    for (x, y, dx, dy), (u, v, du, dv) in zip(chars, chars[1:]):
        space = u - x - dx
        size = (dy + dv)/2
        if (.5*size < space < 7*size and abs(y-v) < .4*size
                and abs(dy-dv) < .4*size and abs(dx-du) < .55*size):
            score = (abs(y-v) + abs(dy-dv) + abs(dx-du))/size
            pairs.append((score, ((x+dx+u)/2/w, (y+v+size)/2/h, size/h, space/w)))
    return min(pairs)[1] if pairs else ()


def analyze_stationery(photo: str | Path | np.ndarray) -> StationeryGeometry | None:
    """Accept a path or OpenCV BGR image. Require two bars and a regular grid."""
    if isinstance(photo, (str, Path)):
        photo = cv2.cvtColor(read_photo(photo), cv2.COLOR_RGB2BGR)
    h, w = photo.shape[:2]
    if min(h, w) < 80:
        return None
    blue, green, red = cv2.split(photo)
    for primary, other in ((red, blue), (blue, red)):
        contrast = cv2.subtract(primary, cv2.max(green, other))
        mask = cv2.threshold(contrast, 16, 1, cv2.THRESH_BINARY)[1]
        if cv2.countNonZero(mask) < 5*w:
            continue
        rules = _rules(mask)
        if len(rules) < 5:
            continue
        thin = np.median([line.thickness for line in rules])
        bars = [i for i, line in enumerate(rules) if line.thickness >= thin*1.65]
        if len(bars) < 2:
            continue
        grid = rules[bars[0]:bars[-1]+1]
        top, bottom = grid[0], grid[-1]
        pitch = (bottom.y-top.y)/(len(grid)-1)
        if (len(grid) < 5 or bottom.y-top.y < .4*h or
                np.max(np.abs(np.diff([line.y for line in grid]) - pitch)) > .22*pitch):
            continue
        profiles = tuple(tuple((x/w, y/h) for x, y in line.profile) for line in grid)
        return StationeryGeometry(
            _full_bleed(photo), top.y/h, bottom.y/h, top.left/w, top.right/w,
            tuple(line.y/h for line in grid[1:-1]), profiles,
            top.thickness/h, bottom.thickness/h, *_footer(mask, bottom, pitch))
    return None


def find_stationery(directory):
    """Pin one calibration and its matching photo for the entire document."""
    for path in paper_photos(directory):
        geometry = analyze_stationery(path)
        if geometry is not None:
            return path, geometry
    return None
