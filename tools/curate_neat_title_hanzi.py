"""Mine and visually curate neat, cohesive CASIA title Hanzi variants.

Usage:
    python -X utf8 tools/curate_neat_title_hanzi.py --explore
    python -X utf8 tools/curate_neat_title_hanzi.py --export
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stage2_strokes.pressure_recovery import recover_stroke_pressure

TITLE_TEXT = "矩阵条件数与数值计算的稳定性"
TITLE_CHARS = list(dict.fromkeys(TITLE_TEXT))

POT_ARCHIVES = [
    ROOT / "data" / "casia_pot_filtered" / "Pot1.0Train.zip",
    ROOT / "data" / "casia_pot_filtered" / "Pot1.1Train.zip",
]
CASIA_PATH = ROOT / "data" / "user_samples" / "casia_hanzi_strokes.json"
OUT_TITLE_JSON = ROOT / "data" / "user_samples" / "casia_title_hanzi_strokes.json"
QA_DIR = ROOT / "output" / "rendered_planb_v14"

KAITI_CANDIDATES = [
    Path("C:/Windows/Fonts/simkai.ttf"),
    Path("C:/Windows/Fonts/STKAITI.TTF"),
]

# Visually curated from title_writers_qa.png & title_chars_qa.png:
# Anchored on a cohesive trio of neat, well-proportioned CASIA hands
# (Pot1.0Train_103 primary, paired with Pot1.0Train_008 & Pot1.0Train_065)
# whose stroke geometry and pen flow match the body writer (Pot1.1Train_1109)
# while looking noticeably cleaner and more standard for a carefully written title.
CURATED_PICKS: dict[str, list[str]] = {
    "矩": ["Pot1.0Train_103", "Pot1.0Train_008"],
    "阵": ["Pot1.0Train_103", "Pot1.0Train_008"],
    "条": ["Pot1.0Train_103", "Pot1.0Train_008"],
    "件": ["Pot1.0Train_103", "Pot1.0Train_008"],
    "数": ["Pot1.0Train_103", "Pot1.0Train_065"],
    "与": ["Pot1.0Train_103", "Pot1.0Train_008"],
    "值": ["Pot1.0Train_103", "Pot1.0Train_008"],
    "计": ["Pot1.0Train_103", "Pot1.0Train_008"],
    "算": ["Pot1.0Train_008", "Pot1.0Train_065"],
    "的": ["Pot1.0Train_103", "Pot1.0Train_065"],
    "稳": ["Pot1.0Train_103", "Pot1.0Train_065"],
    "定": ["Pot1.0Train_103", "Pot1.0Train_008"],
    "性": ["Pot1.0Train_103", "Pot1.0Train_008"],
}


def _resolve_kaiti() -> str:
    for p in KAITI_CANDIDATES:
        if p.exists():
            return str(p)
    raise FileNotFoundError("Could not find KaiTi font (simkai.ttf / STKAITI.TTF)")


def iter_pot_records(data: bytes, codes: dict[int, str]):
    i = 0
    while i < len(data):
        if i + 8 > len(data):
            break
        size, tag, n = struct.unpack_from("<HIH", data, i)
        end = i + size
        if size < 16 or end > len(data) or size % 4:
            break
        start, i = i + 8, end
        c = codes.get(tag)
        if c is None or data[end - 4 : end] != b"\xff" * 4:
            continue
        paths, p = [], []
        for xy in struct.iter_unpack("<hh", memoryview(data)[start : end - 4]):
            if xy == (-1, 0):
                if not p:
                    break
                paths.append(p)
                p = []
            elif -1 in xy:
                break
            elif not p or p[-1] != xy:
                p.append(xy)
        else:
            if p:
                paths.append(p)
            if len(paths) == n and n:
                yield c, paths


def normalize_unit(paths) -> list[np.ndarray]:
    arr = np.vstack(paths).astype(np.float32)[:, :2]
    low = arr.min(0)
    span = arr.max(0) - low
    arr = (arr - low - span / 2.0) * (0.90 / max(float(span.max()), 1e-7)) + 0.5
    return np.split(arr, np.cumsum([len(p) for p in paths])[:-1])


def smooth_curve(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float32)[:, :2]
    if len(p) == 1:
        p = np.vstack((p, p + [0.007, 0.010]))
    q = p.copy()
    if len(q) >= 3:
        q[1:-1] = 0.14 * p[:-2] + 0.72 * p[1:-1] + 0.14 * p[2:]
    for _ in range(2):
        u, v = q[:-1], q[1:]
        step = np.linalg.norm(v - u, axis=1, keepdims=True)
        d = (v - u) * np.minimum(0.24, 0.012 / (step + 1e-8))
        q = np.vstack((
            q[0],
            np.stack((u + d, v - d), axis=1).reshape(-1, 2),
            q[-1],
        ))
    return q


def with_pressure(ps: list[np.ndarray]) -> list[list[list[float]]]:
    out = []
    for p in ps:
        q = smooth_curve(p)
        points = recover_stroke_pressure(
            (q * 100.0).tolist(),
            em=36.0,
            pressure_bias=0.0,
            is_ligature=False,
        )
        path = [
            [
                round(float(x) / 100.0, 5),
                round(float(y) / 100.0, 5),
                round(float(v), 4),
            ]
            for x, y, v in points
        ]
        if len(path) < 2:
            raise ValueError("Degenerate pressure path")
        out.append(path)
    return out


def render_stroke_mask(ps: list[np.ndarray], size: int = 64, width: int = 2) -> np.ndarray:
    a = np.zeros((size, size), np.uint8)
    lines = [np.rint(p[:, :2] * (size - 1)).astype(np.int32) for p in ps]
    cv2.polylines(a, lines, False, 255, width, cv2.LINE_AA)
    for p in lines:
        if len(p) == 1:
            cv2.circle(a, tuple(p[0]), max(1, width // 2), 255, -1)
    return a


def render_kaiti_mask(ch: str, font_path: str, size: int = 64) -> np.ndarray:
    big = 192
    img = Image.new("L", (big, big), 0)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, 148)
    bbox = draw.textbbox((0, 0), ch, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((big - tw) / 2 - bbox[0], (big - th) / 2 - bbox[1]), ch, fill=255, font=font)
    arr = np.asarray(img)
    ys, xs = np.where(arr > 40)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    crop = arr[y0 : y1 + 1, x0 : x1 + 1]
    ch_h, ch_w = crop.shape
    span = max(ch_w, ch_h)
    target = int(round(size * 0.90))
    scale = target / max(span, 1)
    nw = max(1, int(round(ch_w * scale)))
    nh = max(1, int(round(ch_h * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size), np.uint8)
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    # Thin slightly to match pen stroke thickness
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    eroded = cv2.erode(canvas, kernel, iterations=1)
    return eroded if (eroded > 80).sum() > 40 else canvas


def kaiti_similarity(ps: list[np.ndarray], kaiti_bin: np.ndarray) -> float:
    a = render_stroke_mask(ps, 64, 2) > 80
    b = kaiti_bin > 80

    def near(x, y):
        d = cv2.distanceTransform((~y).astype("uint8"), cv2.DIST_L2, 5)[x]
        if d.size == 0 or d.max() > 16 or (d > 8).mean() > 0.16:
            return 0.0
        return float(np.exp(-d * d / 26.0).mean())

    return min(near(a, b), near(b, a))


def style_features(ps: list[np.ndarray]) -> np.ndarray:
    arr = np.vstack(ps)[:, :2]
    span = np.ptp(arr, axis=0)
    segs = [np.diff(p[:, :2], axis=0) for p in ps if len(p) >= 2]
    if not segs:
        return np.zeros(4, np.float32)
    d = np.vstack(segs)
    v = d[np.abs(d[:, 1]) > 2.0 * np.abs(d[:, 0])]
    h = d[np.abs(d[:, 0]) > 2.0 * np.abs(d[:, 1])]
    tilt = float(np.median(v[:, 0] / v[:, 1])) if len(v) else 0.0
    slope = float(np.median(h[:, 1] / h[:, 0])) if len(h) else 0.0
    aspect = float(np.log((span[0] + 0.1) / (span[1] + 0.1)))
    total_len = float(np.linalg.norm(d, axis=1).sum())
    return np.array([aspect, tilt, slope, total_len], dtype=np.float32)


def smoothness_score(ps: list[np.ndarray]) -> float:
    """Penalize jagged zigzags and collapsed/tiny stray strokes."""
    sharp_turns = 0
    total_segs = 0
    for p in ps:
        if len(p) < 3:
            continue
        v = np.diff(p[:, :2], axis=0)
        lens = np.linalg.norm(v, axis=1)
        keep = lens > 1e-4
        v = v[keep]
        lens = lens[keep]
        if len(v) < 2:
            continue
        u = v / lens[:, None]
        dots = (u[:-1] * u[1:]).sum(axis=1)
        # Sharp reversals that aren't standard corners (>140 deg bend)
        sharp_turns += int((dots < -0.78).sum())
        total_segs += len(dots)
    if total_segs == 0:
        return 0.8
    return max(0.0, 1.0 - 2.2 * (sharp_turns / total_segs))


def load_all_title_candidates():
    codes = {int.from_bytes(c.encode("gbk"), "big"): c for c in TITLE_CHARS}
    writers: dict[str, dict[str, list[np.ndarray]]] = {}
    for archive in POT_ARCHIVES:
        with zipfile.ZipFile(archive) as z:
            names = sorted(x for x in z.namelist() if x.lower().endswith(".pot"))
            for name in names:
                wid = f"{archive.stem}_{Path(name).stem}"
                entries = {}
                for c, raw in iter_pot_records(z.read(name), codes):
                    if c in entries:
                        continue
                    coords = np.vstack(raw)
                    if len(coords) >= 2 and np.ptp(coords, axis=0).max() > 0:
                        entries[c] = normalize_unit(raw)
                if entries:
                    writers[wid] = entries
    return writers


def draw_glyph_on_canvas(canvas: np.ndarray, ps: list[np.ndarray], x0: int, y0: int, box: int, color=(32, 38, 48), thickness: int = 2):
    pad = int(box * 0.08)
    inner = box - 2 * pad
    for p in ps:
        q = smooth_curve(p) if len(p) < 18 else np.asarray(p, dtype=np.float32)[:, :2]
        pts = np.column_stack((
            np.rint(x0 + pad + q[:, 0] * inner),
            np.rint(y0 + pad + q[:, 1] * inner),
        )).astype(np.int32)
        if len(pts) >= 2:
            cv2.polylines(canvas, [pts], False, color, thickness, cv2.LINE_AA)
        elif len(pts) == 1:
            cv2.circle(canvas, tuple(pts[0]), max(1, thickness // 2), color, -1)


def explore():
    casia = json.loads(CASIA_PATH.read_text(encoding="utf-8"))
    ref_counts = {c: int(casia[c]["variants"][0]["reference_strokes"]) for c in TITLE_CHARS}
    font_path = _resolve_kaiti()
    kaiti_masks = {c: render_kaiti_mask(c, font_path, 64) for c in TITLE_CHARS}

    # Compute target body writer style signature from Pot1.1Train_1109 across all its chars in casia
    body_feats = []
    for ch, rec in casia.items():
        for v in rec.get("variants", [])[:1]:
            if v.get("writer_id") == "Pot1.1Train_1109":
                ps = [np.asarray(s, np.float32)[:, :2] for s in v["strokes"]]
                body_feats.append(style_features(ps))
    body_med = np.median(np.vstack(body_feats), axis=0)
    print(f"Body writer Pot1.1Train_1109 median features (aspect, tilt, slope, len): {np.round(body_med, 4)}")

    writers = load_all_title_candidates()
    complete_wids = [wid for wid, entries in writers.items() if len(entries) == len(TITLE_CHARS)]
    print(f"Loaded {len(writers)} writers total, {len(complete_wids)} have all {len(TITLE_CHARS)} title chars.")

    # Score every (writer, char)
    char_scores: dict[str, dict[str, dict]] = {c: {} for c in TITLE_CHARS}
    writer_rows = []

    for wid in complete_wids:
        entries = writers[wid]
        per_char = []
        w_feats = []
        for c in TITLE_CHARS:
            ps = entries[c]
            n_ref = ref_counts[c]
            n_act = len(ps)
            sim = kaiti_similarity(ps, kaiti_masks[c])
            # Prefer exact stroke count or at most 1 stroke merged/split
            stroke_diff = abs(n_act - n_ref)
            if stroke_diff == 0:
                stroke_bonus = 1.00
            elif stroke_diff == 1:
                stroke_bonus = 0.94
            elif stroke_diff == 2 and n_ref >= 10:
                stroke_bonus = 0.84
            else:
                stroke_bonus = 0.65
            sm = smoothness_score(ps)
            feat = style_features(ps)
            w_feats.append(feat)
            # Aspect sanity: penalize overly squashed/stretched characters
            aspect_pen = 1.0 - min(0.25, max(0.0, abs(float(feat[0])) - 0.30) * 0.5)
            score = sim * stroke_bonus * (0.85 + 0.15 * sm) * aspect_pen
            info = {
                "score": score,
                "sim": sim,
                "n_act": n_act,
                "n_ref": n_ref,
                "smooth": sm,
                "tilt": float(feat[1]),
                "slope": float(feat[2]),
            }
            char_scores[c][wid] = info
            per_char.append(score)

        w_med = np.median(np.vstack(w_feats), axis=0)
        # Compatibility with body writer (tilt & horizontal slope):
        # Neat title can be slightly more upright than body, so gentle penalty.
        tilt_diff = abs(float(w_med[1]) - float(body_med[1]))
        slope_diff = abs(float(w_med[2]) - float(body_med[2]))
        # Also penalize excessive slant (|tilt| > 0.14) or drooping horizontals (slope > 0.05)
        upright_pen = max(0.0, abs(float(w_med[1])) - 0.11) * 0.9 + max(0.0, float(w_med[2]) - 0.02) * 1.2
        compat_pen = 0.40 * tilt_diff + 0.50 * slope_diff + upright_pen

        mean_s = float(np.mean(per_char))
        min_s = float(np.min(per_char))
        exact_cnt = sum(1 for c in TITLE_CHARS if char_scores[c][wid]["n_act"] == ref_counts[c])
        total = 0.65 * mean_s + 0.35 * min_s + 0.008 * exact_cnt - 0.18 * compat_pen
        writer_rows.append((total, mean_s, min_s, exact_cnt, float(w_med[1]), float(w_med[2]), wid))

    writer_rows.sort(reverse=True)
    print("\nTop 20 single-writer full titles:")
    for rank, row in enumerate(writer_rows[:20], 1):
        tot, mn, mi, ex, ti, sl, wid = row
        print(f"  {rank:2d}. {wid:20s} total={tot:.3f} mean={mn:.3f} min={mi:.3f} exact={ex:2d}/13 tilt={ti:+.3f} slope={sl:+.3f}")

    # Render QA Sheet 1: Full title comparison (BEFORE + Top 18 single writers)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    top_n = 18
    cell = 78
    label_w = 270
    row_h = cell + 14
    margin = 16
    img_w = margin * 2 + label_w + len(TITLE_TEXT) * cell
    img_h = margin * 2 + (top_n + 1) * row_h
    sheet = np.full((img_h, img_w, 3), 248, np.uint8)

    # Row 0: BEFORE (current casia_hanzi_strokes.json)
    y0 = margin
    cv2.putText(sheet, "00 BEFORE (current)", (margin, y0 + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (30, 30, 190), 1, cv2.LINE_AA)
    seen_cnt = {}
    for idx, ch in enumerate(TITLE_TEXT):
        vi = seen_cnt.get(ch, 0)
        seen_cnt[ch] = vi + 1
        vs = casia[ch]["variants"]
        ps = [np.asarray(s, np.float32)[:, :2] for s in vs[vi % len(vs)]["strokes"]]
        draw_glyph_on_canvas(sheet, ps, margin + label_w + idx * cell, y0, cell, color=(35, 35, 195), thickness=2)
    cv2.line(sheet, (margin, y0 + row_h - 4), (img_w - margin, y0 + row_h - 4), (210, 210, 210), 1)

    for rank, row in enumerate(writer_rows[:top_n], 1):
        tot, mn, mi, ex, ti, sl, wid = row
        y = margin + rank * row_h
        lbl = f"{rank:02d} {wid} ({tot:.2f}, {ex}/13)"
        cv2.putText(sheet, lbl, (margin, y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (40, 40, 40), 1, cv2.LINE_AA)
        for idx, ch in enumerate(TITLE_TEXT):
            ps = writers[wid][ch]
            draw_glyph_on_canvas(sheet, ps, margin + label_w + idx * cell, y, cell, color=(32, 38, 48), thickness=2)
        cv2.line(sheet, (margin, y + row_h - 4), (img_w - margin, y + row_h - 4), (232, 232, 232), 1)

    out_writers = QA_DIR / "title_writers_qa.png"
    cv2.imwrite(str(out_writers), sheet)
    print(f"Saved {out_writers}")

    # Render QA Sheet 2: Per-character top 12 candidates from top 60 compatible writers
    pool_wids = [r[6] for r in writer_rows[:60]]
    cols = 13  # BEFORE + 12 candidates
    c_cell = 88
    c_row_h = c_cell + 26
    c_label_w = 90
    cw = margin * 2 + c_label_w + cols * c_cell
    ch_h = margin * 2 + len(TITLE_CHARS) * c_row_h
    csheet = np.full((ch_h, cw, 3), 248, np.uint8)

    for r_idx, ch in enumerate(TITLE_CHARS):
        y = margin + r_idx * c_row_h
        # Draw KaiTi reference tiny in label column
        km = kaiti_masks[ch]
        km_bgr = np.full((64, 64, 3), 248, np.uint8)
        km_bgr[km > 60] = (140, 140, 140)
        csheet[y + 12 : y + 76, margin + 8 : margin + 72] = km_bgr

        # Col 0: current BEFORE
        ps_cur = [np.asarray(s, np.float32)[:, :2] for s in casia[ch]["variants"][0]["strokes"]]
        draw_glyph_on_canvas(csheet, ps_cur, margin + c_label_w, y, c_cell, color=(35, 35, 195), thickness=2)
        cv2.putText(csheet, "BEFORE", (margin + c_label_w + 14, y + c_cell + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (35, 35, 195), 1, cv2.LINE_AA)

        ranked = sorted(pool_wids, key=lambda w: char_scores[ch][w]["score"], reverse=True)[:12]
        for j, wid in enumerate(ranked, 1):
            x = margin + c_label_w + j * c_cell
            draw_glyph_on_canvas(csheet, writers[wid][ch], x, y, c_cell, color=(30, 36, 46), thickness=2)
            short_wid = wid.replace("Pot1.0Train_", "0_").replace("Pot1.1Train_", "1_")
            info = char_scores[ch][wid]
            txt = f"{short_wid} {info['n_act']}/{info['n_ref']}"
            cv2.putText(csheet, txt, (x + 4, y + c_cell + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (60, 60, 60), 1, cv2.LINE_AA)
        cv2.line(csheet, (margin, y + c_row_h - 4), (cw - margin, y + c_row_h - 4), (225, 225, 225), 1)

    out_chars = QA_DIR / "title_chars_qa.png"
    cv2.imwrite(str(out_chars), csheet)
    print(f"Saved {out_chars}")


def export_curated():
    if not CURATED_PICKS:
        raise RuntimeError("CURATED_PICKS is empty; inspect QA sheets and populate CURATED_PICKS first.")
    missing = [c for c in TITLE_CHARS if c not in CURATED_PICKS or len(CURATED_PICKS[c]) < 2]
    if missing:
        raise RuntimeError(f"Missing >=2 curated picks for: {missing}")

    casia = json.loads(CASIA_PATH.read_text(encoding="utf-8"))
    ref_counts = {c: int(casia[c]["variants"][0]["reference_strokes"]) for c in TITLE_CHARS}
    font_path = _resolve_kaiti()
    kaiti_masks = {c: render_kaiti_mask(c, font_path, 64) for c in TITLE_CHARS}
    writers = load_all_title_candidates()

    out = {}
    for ch in TITLE_CHARS:
        wids = CURATED_PICKS[ch]
        variants_out = []
        for idx, wid in enumerate(wids):
            if wid not in writers or ch not in writers[wid]:
                raise KeyError(f"Writer {wid!r} missing char {ch!r}")
            ps = writers[wid][ch]
            sim = kaiti_similarity(ps, kaiti_masks[ch])
            variants_out.append({
                "writer_id": wid,
                "variant_id": f"title_{idx}",
                "strokes": with_pressure(ps),
                "template_similarity": round(sim, 4),
                "reference_strokes": ref_counts[ch],
                "actual_strokes": len(ps),
            })
        out[ch] = {
            "glyph": ch,
            "source": "casia_title_curated",
            "variants": variants_out,
        }

    OUT_TITLE_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_TITLE_JSON} ({len(out)} title chars, {sum(len(v['variants']) for v in out.values())} variants)")

    # Render Before vs After comparison QA strip
    cell = 92
    label_w = 220
    margin = 20
    img_w = margin * 2 + label_w + len(TITLE_TEXT) * cell
    img_h = margin * 2 + 3 * (cell + 16)
    strip = np.full((img_h, img_w, 3), 248, np.uint8)

    # Row 0: BEFORE
    y0 = margin
    cv2.putText(strip, "BEFORE (body CASIA)", (margin, y0 + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (35, 35, 195), 1, cv2.LINE_AA)
    seen = {}
    for idx, ch in enumerate(TITLE_TEXT):
        vi = seen.get(ch, 0)
        seen[ch] = vi + 1
        vs = casia[ch]["variants"]
        ps = [np.asarray(s, np.float32)[:, :2] for s in vs[vi % len(vs)]["strokes"]]
        draw_glyph_on_canvas(strip, ps, margin + label_w + idx * cell, y0, cell, color=(35, 35, 195), thickness=2)

    # Row 1: AFTER (variant 0, with variant 1 for 2nd '数')
    y1 = margin + (cell + 16)
    cv2.putText(strip, "AFTER (neat title v0)", (margin, y1 + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (25, 95, 35), 1, cv2.LINE_AA)
    seen = {}
    for idx, ch in enumerate(TITLE_TEXT):
        vi = seen.get(ch, 0)
        seen[ch] = vi + 1
        vs = out[ch]["variants"]
        ps = [np.asarray(s, np.float32)[:, :2] for s in vs[vi % len(vs)]["strokes"]]
        draw_glyph_on_canvas(strip, ps, margin + label_w + idx * cell, y1, cell, color=(28, 34, 44), thickness=2)

    # Row 2: AFTER (alt variant 1)
    y2 = margin + 2 * (cell + 16)
    cv2.putText(strip, "AFTER (neat title v1)", (margin, y2 + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 60, 20), 1, cv2.LINE_AA)
    for idx, ch in enumerate(TITLE_TEXT):
        vs = out[ch]["variants"]
        ps = [np.asarray(s, np.float32)[:, :2] for s in vs[1 % len(vs)]["strokes"]]
        draw_glyph_on_canvas(strip, ps, margin + label_w + idx * cell, y2, cell, color=(50, 50, 65), thickness=2)

    out_qa = QA_DIR / "title_curated_qa.png"
    cv2.imwrite(str(out_qa), strip)
    print(f"Saved {out_qa}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--explore", action="store_true")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.export:
        export_curated()
    else:
        explore()


if __name__ == "__main__":
    main()
