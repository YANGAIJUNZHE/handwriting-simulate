"""Track D: Continuous prose-run trajectory loader & geometric adapter for DiffInk."""

from math import isfinite

from .geometry import stroke
from .pressure_recovery import decode_diffink_5d, recover_stroke_pressure


def _extract_candidates(entry) -> list[list[list[list[float]]]]:
    """Normalize cached DiffInk entries into a list of candidate stroke lists."""
    if not entry:
        return []
    if isinstance(entry, dict):
        if "candidates" in entry:
            raw_list = entry["candidates"]
        elif "strokes" in entry:
            raw_list = [entry["strokes"]]
        elif "sequence" in entry:
            raw_list = [decode_diffink_5d(entry["sequence"], is_delta=bool(entry.get("is_delta")))]
        else:
            return []
    elif isinstance(entry, list):
        raw_list = entry
    else:
        return []

    out = []
    for cand in raw_list:
        if isinstance(cand, dict):
            if "strokes" in cand:
                paths = decode_diffink_5d(cand["strokes"])
            elif "sequence" in cand:
                paths = decode_diffink_5d(cand["sequence"], is_delta=bool(cand.get("is_delta")))
            else:
                paths = []
        else:
            paths = decode_diffink_5d(cand)
        if paths:
            out.append(paths)
    return out


def validate_prose_strokes(strokes: list[list[list[float]]], *, min_points: int = 4) -> bool:
    """Reject empty, non-finite, or collapsed trajectories."""
    if not strokes:
        return False
    xs, ys = [], []
    for path in strokes:
        if len(path) < 2:
            continue
        for pt in path:
            if len(pt) < 2 or not (isfinite(pt[0]) and isfinite(pt[1])):
                return False
            xs.append(float(pt[0]))
            ys.append(float(pt[1]))
    if len(xs) < min_points:
        return False
    dx = max(xs) - min(xs)
    dy = max(ys) - min(ys)
    return dx > 1e-4 and dy > 1e-4


def fit_prose_run_strokes(
    raw_strokes: list[list[list[float]]],
    run: dict,
    *,
    rng=None,
    pressure_bias: float | None = None,
    max_aspect_distortion: float = 0.22,
) -> list[dict]:
    """Fit an entire DiffInk prose-run trajectory into run bounds without slicing into single boxes.

    Preserves internal inter-character spacing, ligatures, size variation, and baseline drift.
    Returns [] if the trajectory's natural width diverges too far from the target run box so
    the caller can select another candidate or fall back cleanly to SDT.
    """
    if not validate_prose_strokes(raw_strokes):
        return []

    xs = [float(pt[0]) for path in raw_strokes for pt in path]
    ys = [float(pt[1]) for path in raw_strokes for pt in path]
    gx0, gx1 = min(xs), max(xs)
    gy0, gy1 = min(ys), max(ys)
    gw, gh = gx1 - gx0, gy1 - gy0

    tw, th = float(run["w"]), float(run["h"])
    if tw <= 1.0 or th <= 1.0:
        return []

    # Anchor scale by vertical height first, then inspect natural width ratio W_t / W_g.
    sy = th / gh
    nat_w = gw * sy
    width_ratio = tw / max(1e-6, nat_w)
    if abs(width_ratio - 1.0) > max_aspect_distortion:
        return []

    # Gentle horizontal adaptation: exact fit within <=5%, soft clamped fit up to max_aspect_distortion.
    if abs(width_ratio - 1.0) <= 0.05:
        sx = sy * width_ratio
    else:
        sx = sy * max(0.86, min(1.14, width_ratio))

    scaled_w = gw * sx
    # Center slightly within target box (keeping left edge anchored when narrower).
    x_offset = float(run["x"]) + max(0.0, 0.35 * (tw - scaled_w))
    y_offset = float(run["y"])
    em = float(run.get("em", 54.0))
    pb = float(run.get("pressure_bias", 0.0) if pressure_bias is None else pressure_bias)

    fitted = []
    for path in raw_strokes:
        mapped = [[x_offset + (float(pt[0]) - gx0) * sx, y_offset + (float(pt[1]) - gy0) * sy] for pt in path]
        pts_with_p = recover_stroke_pressure(mapped, em=em, pressure_bias=pb)
        if len(pts_with_p) >= 2:
            st = stroke(pts_with_p, "diffink", color="ink", width_scale=1.0)
            st["pressure_bias"] = pb
            st["run_key"] = run["run_key"]
            fitted.append(st)
    return fitted


def diffink_run_strokes(run: dict, cache: dict, rng, *, recent: dict | None = None):
    """Resolve a ProseRun against cached DiffInk outputs; return ('diffink', strokes) or (None, [])."""
    if not cache:
        return None, []
    entry = cache.get(run["run_key"]) or cache.get(run["text"])
    candidates = _extract_candidates(entry)
    if not candidates:
        return None, []

    indices = list(range(len(candidates)))
    key = ("diffink", run["text"])
    if recent is not None and len(indices) > 1 and key in recent:
        prev_idx = recent[key]
        if prev_idx in indices:
            indices.remove(prev_idx)
    rng.shuffle(indices)

    for idx in indices:
        paths = fit_prose_run_strokes(candidates[idx], run, rng=rng)
        if paths:
            if recent is not None:
                recent[key] = idx
            for p in paths:
                p["variant"] = idx
            return "diffink", paths
    return None, []
