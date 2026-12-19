"""CASIA Plan B: extract real handwriting and learn line dynamics."""

import json
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ["PYTHONUTF8"] = "1"

WORK = Path("/content")
ASSETS = WORK / "casia_planb_assets"
ASSETS.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(WORK))

subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "gdown>=5.2.0",
        "h5py",
        "Pillow",
    ],
    check=True,
)

import gdown
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pressure_recovery import recover_stroke_pressure


FILES = {
    "All_zi.json": "1yQpL0oxC5dv8yXTdWuHsdkaZpAI4XYeQ",
    "selected_400_100.json": "1V7g1tTXQzuuri28mVQfSY8o2lbZRF9a3",
    "val.h5": "1ZOgUD6UBUWpb154VeXkGvPt9EZ7t1QRg",
    "train_original.h5": "1mEysSsafpLMqrD5hl-eqdJ2eD8RoeaQc",
}

INVENTORY = WORK / "inventory.json"
MODEL_OUT = WORK / "casia_layout_model.json"
STROKES_OUT = WORK / "casia_hanzi_strokes.json"
QA_OUT = WORK / "casia_writer_qa.png"

TOP_K = 8
MAX_VARIANTS = 3
MIN_WRITER_SAMPLES = 60
MAX_MODEL_LINES = 50000

COMMON = set("的了 一在是有与为可得不这中对和从其于也将把到个".replace(" ", ""))

FIELDS = {
    "writer": ("writer_id", "writer", "writerID", "wid"),
    "points": ("point_seq", "points", "sequence", "strokes"),
    "ends": ("char_points_idx", "ends", "char_ends", "char_indices"),
    "text": ("line_text", "text", "label", "transcription"),
}


def log(*args):
    print(*args, flush=True)


def dump(path, obj):
    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    log("Saved", path, path.stat().st_size, "bytes")


def is_hanzi(ch):
    return len(ch) == 1 and (
        "\u3400" <= ch <= "\u4dbf"
        or "\u4e00" <= ch <= "\u9fff"
        or "\uf900" <= ch <= "\ufaff"
    )


def load_inventory():
    obj = json.loads(INVENTORY.read_bytes())
    entries = obj.get("hanzi", []) if isinstance(obj, dict) else obj
    counts = Counter()

    for entry in entries:
        if isinstance(entry, str):
            ch = entry
            count = 1
        else:
            ch = entry.get("glyph", entry.get("id", ""))
            count = int(entry.get("count", 1))

        if is_hanzi(ch):
            counts[ch] += max(1, count)

    if not counts:
        raise ValueError("No Hanzi found in inventory.json")

    log("Target Hanzi:", len(counts), "occurrences:", sum(counts.values()))
    return counts


def download_assets():
    for name, file_id in FILES.items():
        target = ASSETS / name

        if target.exists() and target.stat().st_size > 0:
            log("Cached:", target)
            continue

        partial = ASSETS / (name + ".part")
        log("Downloading", name)

        result = gdown.download(
            id=file_id,
            output=str(partial),
            quiet=False,
        )

        if not result or not partial.is_file():
            raise RuntimeError(f"Download failed: {name}")

        if name.endswith(".h5"):
            if not h5py.is_hdf5(str(partial)):
                raise ValueError(f"Invalid HDF5 download: {name}")
        else:
            json.loads(partial.read_bytes())

        partial.replace(target)
        log(name, target.stat().st_size, "bytes")

    vocab = json.loads((ASSETS / "All_zi.json").read_bytes())
    writers = json.loads((ASSETS / "selected_400_100.json").read_bytes())

    log("Vocabulary entries:", len(vocab))
    if isinstance(writers, dict):
        log(
            "Writer metadata:",
            {
                k: len(v)
                for k, v in writers.items()
                if isinstance(v, (list, dict))
            },
        )


def decode_string(value):
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise ValueError("Expected scalar string")
        value = value.reshape(-1)[0]

    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")

    return str(value)


def resolve_fields(group):
    result = {}

    for semantic, aliases in FIELDS.items():
        key = next((name for name in aliases if name in group), None)

        if key is None:
            raise KeyError(
                f"Missing {semantic}, available fields={list(group.keys())}"
            )

        result[semantic] = key

    return result


def inspect_h5(path):
    with h5py.File(path, "r") as hf:
        if len(hf) == 0:
            raise ValueError(f"Empty dataset: {path}")

        first = next(iter(hf.keys()))
        group = hf[first]
        log("\n=== HDF5 SCHEMA ===")
        log("File:", path.name)
        log("Root entries:", len(hf))
        log("First key:", first)

        if not isinstance(group, h5py.Group):
            raise ValueError(
                f"Expected line groups, got {type(group).__name__}"
            )

        for name, obj in group.items():
            log(
                " ",
                name,
                "shape=", getattr(obj, "shape", None),
                "dtype=", getattr(obj, "dtype", None),
            )

        fields = resolve_fields(group)

        seq = np.asarray(group[fields["points"]][:])
        ends = np.asarray(group[fields["ends"]][:]).reshape(-1)
        text = decode_string(group[fields["text"]][()])

        log("Fields:", fields)
        log("Text:", repr(text[:80]))
        log("Text length:", len(text))
        log("Sequence shape:", seq.shape)
        log("First points:", seq[:4].tolist())
        log("First ends:", ends[:15].tolist())
        log("Last ends:", ends[-5:].tolist())

        if seq.ndim != 2 or seq.shape[1] != 5:
            raise ValueError(f"Expected Nx5 trajectories, got {seq.shape}")

        log("State sums:", seq[:, 2:5].sum(axis=0).tolist())
        log("Coordinate range:", np.ptp(seq[:, :2], axis=0).tolist())

        return fields


def decode_ends(raw, text, seq):
    """Return exclusive end indices, rejecting ambiguous segmentation."""

    n = len(seq)
    m = len(text)

    raw = np.asarray(raw).reshape(-1)

    if not m or not n or not np.isfinite(raw).all():
        raise ValueError("empty_or_invalid_ends")

    if not np.equal(raw, np.floor(raw)).all():
        raise ValueError("non_integer_ends")

    a = raw.astype(np.int64)

    candidates = []

    if len(a) == m:
        candidates.append(("exclusive", a))
        candidates.append(("inclusive", a + 1))

        if a[0] == 0:
            candidates.append(
                ("starts", np.concatenate((a[1:], [n])))
            )

    if len(a) == m + 1 and a[0] == 0:
        candidates.append(("leading_zero", a[1:]))

    if len(a) == m - 1:
        candidates.append(
            ("implicit_last", np.concatenate((a, [n])))
        )
        candidates.append(
            ("implicit_last_inclusive", np.concatenate((a + 1, [n])))
        )

    marks = np.flatnonzero(seq[:, 4] > 0.5) + 1
    scored = {}

    for mode, ends in candidates:
        if len(ends) != m:
            continue

        if ends[-1] != n:
            continue

        if np.any(np.diff(np.concatenate(([0], ends))) <= 0):
            continue

        key = tuple(int(v) for v in ends)
        boundaries = ends[:-1]
        score = 0.0

        if len(boundaries):
            score = float(
                np.mean(
                    np.maximum(
                        seq[boundaries - 1, 3],
                        seq[boundaries - 1, 4],
                    ) > 0.5
                )
            )

            if len(marks) >= max(2, m // 2):
                score += float(np.mean(np.isin(boundaries, marks)))

        if key not in scored or scored[key][0] < score:
            scored[key] = (score, mode, ends)

    if not scored:
        raise ValueError("unrecognized_end_convention")

    ordered = sorted(scored.values(), key=lambda x: -x[0])
    score, mode, ends = ordered[0]

    if len(ordered) > 1 and abs(score - ordered[1][0]) < 1e-9:
        raise ValueError("ambiguous_end_convention")

    if m >= 5:
        end_state = np.maximum(
            seq[ends[:-1] - 1, 3],
            seq[ends[:-1] - 1, 4],
        )

        if float(np.mean(end_state > 0.5)) < 0.75:
            raise ValueError("end_state_mismatch")

        if len(marks) in (m - 1, m):
            overlap = float(np.mean(np.isin(ends[:-1], marks)))

            if overlap < 0.90:
                raise ValueError("character_marker_mismatch")

    return ends, mode


def iter_lines(path, fields, diagnostics):
    with h5py.File(path, "r") as hf:
        for index, key in enumerate(hf):
            if index and index % 5000 == 0:
                log(path.name, index, "/", len(hf))

            group = hf[key]

            try:
                writer = decode_string(group[fields["writer"]][()])
                text = decode_string(group[fields["text"]][()])
                seq = np.asarray(
                    group[fields["points"]][:],
                    dtype=np.float64,
                )

                if not writer or not text:
                    raise ValueError("missing_identity")

                if seq.ndim != 2 or seq.shape[1] != 5:
                    raise ValueError("bad_shape")

                if not np.isfinite(seq).all():
                    raise ValueError("nonfinite")

                if len(seq) < 10:
                    raise ValueError("short_sequence")

                states = seq[:, 2:5]

                if not np.allclose(
                    states.sum(axis=1),
                    1.0,
                    atol=0.03,
                ):
                    raise ValueError("invalid_pen_state")

                if np.any(states < -0.03) or np.any(states > 1.03):
                    raise ValueError("invalid_pen_state_range")

                ends, mode = decode_ends(
                    group[fields["ends"]][:],
                    text,
                    seq,
                )

                seq[:, 1] *= -1.0

                starts = np.concatenate(([0], ends[:-1]))
                chars = [
                    seq[int(a):int(b)]
                    for a, b in zip(starts, ends)
                ]

                diagnostics["accepted"] += 1
                diagnostics["ends_" + mode] += 1

                yield writer, text, chars, key

            except (ValueError, KeyError, UnicodeError, IndexError) as exc:
                reason = str(exc)[:100]
                diagnostics["rejected_" + reason] += 1

                if diagnostics["rejected_" + reason] <= 2:
                    log("Rejected:", path.name, key, reason)


def split_paths(segment):
    stops = np.flatnonzero(
        (segment[:, 3] > 0.5) | (segment[:, 4] > 0.5)
    ) + 1

    if len(stops) == 0 or stops[-1] != len(segment):
        stops = np.concatenate((stops, [len(segment)]))

    paths = []
    start = 0

    for stop in stops:
        p = segment[start:int(stop), :2]
        start = int(stop)

        if len(p):
            paths.append(p.copy())

    return paths


def box_of(segment):
    xy = segment[:, :2]
    lo = np.min(xy, axis=0)
    hi = np.max(xy, axis=0)

    return (
        float(lo[0]),
        float(lo[1]),
        float(hi[0]),
        float(hi[1]),
    )


def estimated_tilt(paths):
    """Estimate vertical-stroke inclination, in degrees."""

    angles = []
    weights = []

    for path in paths:
        if len(path) < 2:
            continue

        delta = np.diff(path, axis=0)

        for dx, dy in delta:
            if abs(dy) < 1e-8 or abs(dy) < 1.8 * abs(dx):
                continue

            angle = math.degrees(math.atan(dx / dy))

            if abs(angle) <= 26:
                angles.append(angle)
                weights.append(abs(dy))

    if not angles:
        return None

    return float(np.average(angles, weights=weights))


def describe_char(ch, segment, em):
    x0, y0, x1, y1 = box_of(segment)
    w = x1 - x0
    h = y1 - y0

    if em <= 0 or w <= 1e-7:
        return None

    if not 0.10 <= w / em <= 2.0:
        return None

    if h / em > 1.85:
        return None

    if h / em < 0.12 and ch not in "一二三":
        return None

    paths = split_paths(segment)

    if not paths or len(paths) > 45:
        return None

    if len(segment) < 3 or len(segment) > 600:
        return None

    length = 0.0
    jumps = []

    for path in paths:
        if len(path) > 1:
            length += float(
                np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            )

    for prev, nxt in zip(paths, paths[1:]):
        jumps.append(
            float(np.linalg.norm(nxt[0] - prev[-1]) / em)
        )

    density = length / em

    if not 0.20 <= density <= 40.0:
        return None

    aspect = w / max(h, 0.10 * em)

    if ch not in "一二三" and not 0.13 <= aspect <= 3.0:
        return None

    tilt = estimated_tilt(paths)

    return {
        "ch": ch,
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "w": w,
        "h": h,
        "aspect": aspect,
        "density": density,
        "tilt": tilt,
        "jumps": jumps,
        "n_strokes": len(paths),
    }


def finite_values(values):
    a = np.asarray(values, dtype=np.float64)
    return a[np.isfinite(a)]


def robust_summary(values):
    a = finite_values(values)

    if not len(a):
        return {
            "n": 0,
            "mean": 0.0,
            "std": 0.0,
            "q05": 0.0,
            "q50": 0.0,
            "q95": 0.0,
        }

    q01, q05, q50, q95, q99 = np.quantile(
        a,
        [0.01, 0.05, 0.50, 0.95, 0.99],
    )

    clipped = np.clip(a, q01, q99)

    return {
        "n": int(len(a)),
        "mean": round(float(clipped.mean()), 7),
        "std": round(float(clipped.std()), 7),
        "q05": round(float(q05), 7),
        "q50": round(float(q50), 7),
        "q95": round(float(q95), 7),
    }


def estimate_rho(pairs):
    if len(pairs) < 30:
        return 0.0

    a = np.asarray(pairs, dtype=np.float64)
    mask = np.isfinite(a).all(axis=1)
    a = a[mask]

    if len(a) < 30:
        return 0.0

    lo, hi = np.quantile(a.reshape(-1), [0.01, 0.99])
    a = np.clip(a, lo, hi)

    if min(a[:, 0].std(), a[:, 1].std()) < 1e-8:
        return 0.0

    rho = float(np.corrcoef(a[:, 0], a[:, 1])[0, 1])

    if not math.isfinite(rho):
        return 0.0

    return round(float(np.clip(rho, -0.95, 0.95)), 6)


class MotionLearner:
    def __init__(self):
        self.values = defaultdict(list)
        self.pairs = defaultdict(list)
        self.by_char = defaultdict(lambda: defaultdict(list))
        self.lines = 0

    def add_series(self, name, series):
        previous = None

        for value in series:
            if value is None or not math.isfinite(value):
                previous = None
                continue

            value = float(value)
            self.values[name].append(value)

            if previous is not None:
                self.pairs[name].append((previous, value))

            previous = value

    def add_line(self, records, em):
        valid = [
            r for r in records
            if r and r["ch"] not in "一二三"
        ]

        if len(valid) < 5:
            return

        wm = float(np.median([r["w"] for r in valid]))
        bottom = float(np.median([r["y1"] for r in valid]))

        if wm <= 0:
            return

        gap = []
        widths = []
        heights = []
        aspects = []
        baseline = []
        tilts = []
        ratios = []

        for i, r in enumerate(records):
            if r is None:
                for array in (
                    gap, widths, heights, aspects,
                    baseline, tilts, ratios,
                ):
                    array.append(None)
                continue

            ch = r["ch"]
            w = r["w"] / wm
            h = r["h"] / em
            b = (r["y1"] - bottom) / em

            widths.append(w)
            heights.append(h if ch not in "一二三" else None)
            aspects.append(
                r["aspect"] if ch not in "一二三" else None
            )
            baseline.append(
                b if ch not in "一二三" else None
            )
            tilts.append(r["tilt"])

            self.by_char[ch]["w"].append(w)

            if ch not in "一二三":
                self.by_char[ch]["h"].append(h)

            self.values["pen_jump"].extend(r["jumps"])
            self.values["density"].append(r["density"])

            nxt = records[i + 1] if i + 1 < len(records) else None

            if nxt is None:
                gap.append(None)
                ratios.append(None)
                continue

            g = (nxt["x0"] - r["x1"]) / em
            wr = nxt["w"] / max(r["w"], 1e-8)

            if -0.45 <= g <= 1.0:
                gap.append(g)
                self.by_char[ch]["gap"].append(g)
            else:
                gap.append(None)

            ratios.append(wr if 0.25 <= wr <= 4 else None)

        self.add_series("gap", gap)
        self.add_series("w", widths)
        self.add_series("h", heights)
        self.add_series("aspect", aspects)
        self.add_series("width_ratio", ratios)
        self.add_series("baseline", baseline)
        self.add_series("tilt", tilts)

        drift = []
        residual = []
        steps = []

        for i, b in enumerate(baseline):
            if b is None:
                drift.append(None)
                residual.append(None)
                steps.append(None)
                continue

            window = [
                v for v in baseline[max(0, i - 3):i + 4]
                if v is not None
            ]

            smooth = float(np.mean(window))
            drift.append(smooth)
            residual.append(b - smooth)

            prev = baseline[i - 1] if i else None
            steps.append(b - prev if prev is not None else None)

        self.add_series("drift", drift)
        self.add_series("bounce", residual)
        self.add_series("y_step", steps)

        if records[0] is not None:
            self.values["line_start"].append(records[0]["x0"] / em)

        self.lines += 1

    def export(self):
        names = (
            "gap", "h", "w", "aspect", "width_ratio",
            "baseline", "drift", "bounce", "y_step",
            "tilt", "pen_jump", "density", "line_start",
        )

        distributions = {
            name: robust_summary(self.values[name])
            for name in names
        }

        correlations = {
            "rho_gap": estimate_rho(self.pairs["gap"]),
            "rho_h": estimate_rho(self.pairs["h"]),
            "rho_w": estimate_rho(self.pairs["w"]),
            "rho_aspect": estimate_rho(self.pairs["aspect"]),
            "rho_y": estimate_rho(self.pairs["y_step"]),
            "rho_baseline": estimate_rho(self.pairs["baseline"]),
            "rho_drift": estimate_rho(self.pairs["drift"]),
            "rho_bounce": estimate_rho(self.pairs["bounce"]),
            "rho_tilt": estimate_rho(self.pairs["tilt"]),
        }

        bias = {}

        for ch, attrs in self.by_char.items():
            n = len(attrs["w"])

            if n < 10 and ch not in COMMON:
                continue

            item = {"n": n}

            for name in ("w", "h", "gap"):
                values = attrs[name]
                global_median = distributions[name]["q50"]

                if not values:
                    item[name] = 0.0
                    continue

                shrink = len(values) / (len(values) + 25.0)
                delta = (float(np.median(values)) - global_median) * shrink

                bound = 0.30 if name != "gap" else 0.15
                item[name] = round(float(np.clip(delta, -bound, bound)), 6)

            bias[ch] = item

        jumps = finite_values(self.values["pen_jump"])

        short_jump_rate = (
            float(np.mean((jumps >= 0.045) & (jumps <= 0.24)))
            if len(jumps)
            else 0.0
        )

        start = distributions["line_start"]

        return {
            "schema": "casia_layout_v1",
            "lines": self.lines,
            "normalization": "line_median_hanzi_height",
            "distributions": distributions,
            "correlations": correlations,
            **correlations,
            "char_bias": bias,
            "pen": {
                "short_jump_rate": round(short_jump_rate, 6),
                "short_jump_min_em": 0.045,
                "short_jump_max_em": 0.24,
                "observations": int(len(jumps)),
                "measurement": "pen_up_endpoint_distance_proxy",
            },
            "line_start_observable": bool(
                start["n"] >= 100 and start["std"] > 1e-5
            ),
        }


class WriterStats:
    def __init__(self):
        self.total = 0
        self.accepted = 0
        self.chars = Counter()
        self.aspects = []
        self.densities = []
        self.tilts = []
        self.stroke_counts = []
        self.jump_medians = []
        self.candidates = defaultdict(list)

    def add(self, r, segment, em, target, source, key, index):
        self.accepted += 1
        ch = r["ch"]

        self.chars[ch] += 1

        if ch not in "一二三":
            self.aspects.append(r["aspect"])

        self.densities.append(r["density"])
        self.stroke_counts.append(r["n_strokes"])

        if r["tilt"] is not None:
            self.tilts.append(r["tilt"])

        if r["jumps"]:
            self.jump_medians.append(float(np.median(r["jumps"])))

        if ch not in target:
            return

        density = r["density"]
        aspect = r["aspect"]

        score = (
            abs(math.log(max(density, 0.1) / 5.5)) * 0.22
            + abs(r["h"] / em - 1.0) * 0.35
            + abs(r["w"] / em - 0.90) * 0.20
        )

        if ch not in "一二三":
            score += abs(math.log(max(aspect, 0.05))) * 0.25

        if r["tilt"] is not None:
            score += abs(r["tilt"]) * 0.004

        existing = self.candidates[ch]

        if len(existing) >= MAX_VARIANTS and score >= existing[-1][0]:
            return

        record = (
            float(score),
            source,
            key,
            int(index),
            segment.astype(np.float32, copy=True),
        )

        existing.append(record)
        existing.sort(key=lambda x: x[0])
        del existing[MAX_VARIANTS:]

    def feature(self):
        def median_or(values, fallback):
            return float(np.median(values)) if values else fallback

        def mad(values):
            if not values:
                return 0.0

            a = np.asarray(values)
            return float(np.median(np.abs(a - np.median(a))))

        return np.asarray(
            [
                median_or(self.aspects, 1.0),
                mad(self.aspects),
                median_or(self.densities, 5.0),
                mad(self.densities),
                median_or(self.tilts, 0.0),
                median_or(self.stroke_counts, 6.0),
                median_or(self.jump_medians, 0.30),
            ],
            dtype=np.float64,
        )

    def ranking(self, target):
        covered = set(self.candidates)
        unique = len(covered) / len(target)

        weighted = (
            sum(target[ch] for ch in covered)
            / max(1, sum(target.values()))
        )

        f = self.feature()

        stability = math.exp(-1.6 * f[1])
        density_stability = math.exp(-0.20 * f[3])
        acceptance = self.accepted / max(1, self.total)
        density_quality = math.exp(-0.22 * abs(f[2] - 5.5))

        score = (
            0.32 * unique
            + 0.28 * weighted
            + 0.13 * stability
            + 0.10 * density_stability
            + 0.10 * acceptance
            + 0.07 * density_quality
        )

        return {
            "score": round(float(score), 6),
            "unique_coverage": round(unique, 6),
            "weighted_coverage": round(weighted, 6),
            "covered": len(covered),
            "accepted": self.accepted,
            "total": self.total,
            "features": [round(float(v), 6) for v in f],
        }


def select_writers(writers, target):
    eligible = {
        wid: stats
        for wid, stats in writers.items()
        if stats.accepted >= MIN_WRITER_SAMPLES
        and stats.candidates
    }

    if not eligible:
        raise RuntimeError("No writer passed sample and coverage thresholds")

    ranking = {
        wid: stats.ranking(target)
        for wid, stats in eligible.items()
    }

    primary = max(
        eligible,
        key=lambda wid: (
            ranking[wid]["score"],
            ranking[wid]["covered"],
            wid,
        ),
    )

    features = np.vstack([s.feature() for s in eligible.values()])
    center = np.median(features, axis=0)

    scale = np.maximum(
        np.median(np.abs(features - center), axis=0) * 1.4826,
        np.asarray([0.05, 0.03, 0.3, 0.2, 1.0, 0.5, 0.03]),
    )

    ref = eligible[primary].feature()

    def distance(wid):
        v = (eligible[wid].feature() - ref) / scale
        return float(np.sqrt(np.mean(v * v)))

    remaining = set(eligible) - {primary}
    selected = [primary]
    covered = set(eligible[primary].candidates)

    while remaining and len(selected) <= TOP_K:
        def utility(wid):
            gain = set(eligible[wid].candidates) - covered
            weighted_gain = sum(target[c] for c in gain)
            similarity = 1.0 / (1.0 + distance(wid))

            return (
                0.55 * similarity
                + 0.25 * len(gain) / max(1, len(target) - len(covered))
                + 0.12 * weighted_gain / max(
                    1,
                    sum(target[c] for c in target if c not in covered),
                )
                + 0.08 * ranking[wid]["score"]
            )

        best = max(
            sorted(remaining),
            key=lambda wid: utility(wid),
        )

        selected.append(best)
        covered.update(eligible[best].candidates)
        remaining.remove(best)

        if len(covered) == len(target):
            break

    metadata = []

    for wid in selected:
        metadata.append(
            {
                "writer_id": wid,
                "distance": round(distance(wid), 6),
                **ranking[wid],
            }
        )

    log("\n=== SELECTED WRITERS ===")

    for row in metadata:
        log(json.dumps(row, ensure_ascii=False))

    return selected, metadata


def normalize_variant(segment):
    paths = split_paths(segment)

    if not paths:
        raise ValueError("Empty handwriting candidate")

    xy = np.vstack(paths)
    lo = xy.min(axis=0)
    hi = xy.max(axis=0)
    span = float(np.max(hi - lo))

    if span <= 1e-8:
        raise ValueError("Degenerate handwriting candidate")

    result = []

    for path in paths:
        local = (path - lo) * (100.0 / span)
        pressure = recover_stroke_pressure(
            local.tolist(),
            em=100.0,
        )

        normalized = [
            [
                round(float(np.clip(x / 100.0, 0, 1)), 6),
                round(float(np.clip(y / 100.0, 0, 1)), 6),
                round(float(p), 4),
            ]
            for x, y, p in pressure
        ]

        if len(normalized) == 1:
            x, y, p = normalized[0]
            y2 = y + 0.012 if y <= 0.988 else y - 0.012
            normalized.append([x, round(y2, 6), p])

        if len(normalized) >= 2:
            result.append(normalized)

    if not result:
        raise ValueError("No pressure-recovered paths")

    return result


def make_database(writers, selected, target):
    result = {}
    origins = Counter()

    for ch in target:
        for wid in selected:
            records = writers[wid].candidates.get(ch, [])

            if not records:
                continue

            variants = []
            seen = set()

            for score, source, key, index, segment in records:
                try:
                    paths = normalize_variant(segment)
                except ValueError:
                    continue

                signature = json.dumps(paths, separators=(",", ":"))

                if signature in seen:
                    continue

                seen.add(signature)

                variants.append(
                    {
                        "strokes": paths,
                        "writer_id": wid,
                        "quality_cost": round(score, 6),
                        "source_file": source,
                        "line_key": str(key),
                        "char_index": index,
                    }
                )

            if variants:
                result[ch] = {
                    "writer_id": wid,
                    "variants": variants,
                }
                origins[wid] += 1
                break

    return result, dict(origins)


def get_font(size):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]

    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)

    return ImageFont.load_default()


def make_qa(database, selected, target):
    ordered = sorted(database, key=lambda ch: (-target[ch], ch))
    cells = []

    for ch in ordered:
        for index, entry in enumerate(database[ch]["variants"]):
            cells.append((ch, index, entry))

    if not cells:
        raise ValueError("No QA samples")

    cols = 12
    cell_w = 132
    cell_h = 154
    header = 84
    rows = math.ceil(len(cells) / cols)

    image = Image.new(
        "RGB",
        (cols * cell_w + 24, header + rows * cell_h + 24),
        (249, 248, 244),
    )

    draw = ImageDraw.Draw(image)
    title_font = get_font(23)
    small_font = get_font(13)

    draw.text(
        (16, 12),
        f"CASIA Plan B | primary writer: {selected[0]}",
        fill=(25, 36, 52),
        font=title_font,
    )

    draw.text(
        (16, 48),
        "Blue = primary | Brown = supplementary | labels: Unicode / variant",
        fill=(70, 77, 90),
        font=small_font,
    )

    for k, (ch, variant, entry) in enumerate(cells):
        row, col = divmod(k, cols)
        x = 12 + col * cell_w
        y = header + row * cell_h

        draw.rectangle(
            (x, y, x + cell_w - 5, y + cell_h - 5),
            outline=(219, 219, 214),
        )

        color = (
            (30, 51, 82)
            if entry["writer_id"] == selected[0]
            else (103, 62, 41)
        )

        paths = entry["strokes"]
        all_points = [p for path in paths for p in path]

        min_x = min(p[0] for p in all_points)
        max_x = max(p[0] for p in all_points)
        min_y = min(p[1] for p in all_points)
        max_y = max(p[1] for p in all_points)

        offset_x = x + 63 - 49 * (min_x + max_x)
        offset_y = y + 58 - 49 * (min_y + max_y)

        for path in paths:
            for p, q in zip(path, path[1:]):
                width = max(1, round(3.3 * (p[2] + q[2]) / 2))

                draw.line(
                    (
                        offset_x + p[0] * 98,
                        offset_y + p[1] * 98,
                        offset_x + q[0] * 98,
                        offset_y + q[1] * 98,
                    ),
                    fill=color,
                    width=width,
                )

        draw.text(
            (x + 5, y + 114),
            f"U+{ord(ch):04X}  v{variant + 1}",
            fill=color,
            font=small_font,
        )

        draw.text(
            (x + 5, y + 130),
            str(entry["writer_id"])[:16],
            fill=(95, 98, 104),
            font=small_font,
        )

    image.save(QA_OUT, optimize=True)
    log("Saved QA:", QA_OUT, image.size)


def main():
    target = load_inventory()
    download_assets()

    writers = defaultdict(WriterStats)
    learner = MotionLearner()
    diagnostics = {}
    usable_lines = 0

    for name in ("val.h5", "train_original.h5"):
        path = ASSETS / name
        fields = inspect_h5(path)
        counts = Counter()

        for writer, text, segments, key in iter_lines(path, fields, counts):
            heights = []

            for ch, segment in zip(text, segments):
                if not is_hanzi(ch) or ch in "一二三":
                    continue

                x0, y0, x1, y1 = box_of(segment)

                if y1 > y0 and x1 > x0:
                    heights.append(y1 - y0)

            if len(heights) < 3:
                counts["insufficient_hanzi"] += 1
                continue

            em = float(np.median(heights))

            if em < 1e-7:
                counts["degenerate_height"] += 1
                continue

            records = []
            stats = writers[writer]

            for index, (ch, segment) in enumerate(zip(text, segments)):
                if not is_hanzi(ch):
                    records.append(None)
                    continue

                stats.total += 1
                record = describe_char(ch, segment, em)
                records.append(record)

                if record is None:
                    counts["rejected_geometry"] += 1
                    continue

                stats.add(
                    record,
                    segment,
                    em,
                    target,
                    name,
                    key,
                    index,
                )

            centers = [
                0.5 * (r["x0"] + r["x1"])
                for r in records if r
            ]

            if len(centers) >= 5:
                forward = float(np.mean(np.diff(centers) > 0))

                if forward >= 0.80:
                    if learner.lines < MAX_MODEL_LINES:
                        learner.add_line(records, em)
                    usable_lines += 1
                else:
                    counts["non_horizontal_line"] += 1

        diagnostics[name] = dict(counts)
        log("Diagnostics:", name, dict(counts))

        rejected = sum(
            value
            for key, value in counts.items()
            if key.startswith("rejected_")
            and key != "rejected_geometry"
        )

        if counts["accepted"] == 0:
            raise RuntimeError(f"No decodable lines in {name}")

        if rejected > counts["accepted"]:
            raise RuntimeError(
                f"More than half the lines failed decoding in {name}. "
                "Inspect the printed HDF5 schema and endpoint convention."
            )

    log("Writers:", len(writers))
    log("Usable horizontal lines:", usable_lines)

    if learner.lines < 100:
        raise RuntimeError(
            f"Insufficient motion samples: {learner.lines}"
        )

    selected, metadata = select_writers(writers, target)
    database, origins = make_database(writers, selected, target)
    model = learner.export()

    if not database:
        raise RuntimeError("Empty extracted handwriting database")

    if model["distributions"]["gap"]["n"] < 500:
        raise RuntimeError("Insufficient valid inter-character gaps")

    missing = sorted(set(target) - set(database))

    model["writer_selection"] = {
        "primary": selected[0],
        "supplementary": selected[1:],
        "ranking": metadata,
        "origins": origins,
    }

    model["coverage"] = {
        "target_unique": len(target),
        "casia_unique": len(database),
        "target_occurrences": sum(target.values()),
        "casia_occurrences": sum(target[c] for c in database),
        "missing": missing,
    }

    model["diagnostics"] = diagnostics
    model["data_files"] = list(FILES)

    log("\n=== MODEL ===")
    log(json.dumps(model["correlations"], indent=2))
    log(json.dumps(model["distributions"], indent=2))
    log(
        "Common-character bias:",
        json.dumps(
            {ch: model["char_bias"].get(ch) for ch in sorted(COMMON)},
            ensure_ascii=False,
            indent=2,
        ),
    )
    log("Coverage:", json.dumps(model["coverage"], ensure_ascii=False))
    log("Writer origins:", origins)

    dump(MODEL_OUT, model)
    dump(STROKES_OUT, database)
    make_qa(database, selected, target)

    log("\nCASIA_PLANB_SUCCESS")


main()
