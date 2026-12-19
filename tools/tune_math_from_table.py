"""Calibrate captured digits and Latin letters from the user's continuous handwritten table.

Reads:
  - data/user_samples/table_samples.json (continuous natural handwriting reference)
  - data/user_samples/math_symbols.json  (original isolated box captures; never overwritten)

Writes:
  - data/user_samples/math_symbols_table_tuned.json (table-calibrated variants for planb_v14)
  - optional QA contact sheet comparing original (red) vs calibrated (blue)
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw

from src.config import USER_SAMPLES_DIR
from src.storage import write_json
from tools.capture_app.samples import normalize


# Verified stroke-index groups from table_samples.json ("Hilbert计算结果", 417 strokes).
# Main-row digits and clean letters are extracted directly; tiny squished superscripts
# are filtered out by height / geometry gates below.
TABLE_EXTRACTS: dict[str, list[list[int]]] = {
    "H": [[0, 1, 2]],
    "i": [[3, 4]],
    "l": [[5]],
    "b": [[6, 7]],
    "e": [[8]],
    "r": [[9]],
    "t": [[10, 11]],
    "n": [[72]],
    "κ": [[73, 74]],
    "0": [
        [203], [214], [225], [227], [231], [235], [246], [256], [266], [276],
        [286], [305], [316], [324], [329], [334], [343], [348], [354], [358],
        [363], [373], [383], [395], [406], [414],
    ],
    "1": [
        [202], [204], [213], [217], [224], [226], [228], [234], [236], [238],
        [245], [247], [251], [255], [265], [272], [275], [285], [301], [304],
        [312], [315], [319], [323], [333], [342], [346], [353], [356], [362],
        [372], [382], [385], [394], [405], [413], [416],
    ],
    "2": [[75], [205], [262], [297], [355], [386], [391], [410]],
    "3": [[221], [237], [252], [307], [336], [345], [375], [379]],
    "4": [
        [206, 207], [241, 242], [299, 300], [310, 311],
        [325, 326], [338, 339], [349, 350], [400, 401],
    ],
    "5": [
        [199, 200], [215, 216], [219, 220], [279, 280],
        [364, 365], [377, 378], [387, 388], [408, 409],
    ],
    "6": [[230], [240], [248], [259], [269], [308], [317], [327], [368], [390], [398]],
    "7": [[209], [210], [249], [271], [335], [374]],
    "8": [[201], [261], [330], [359], [369], [397]],
    "9": [[258], [268], [278], [282], [288], [320], [366], [402]],
    "×": [
        [211, 212], [222, 223], [232, 233], [243, 244], [253, 254],
        [263, 264], [273, 274], [283, 284], [302, 303], [313, 314],
        [321, 322], [331, 332], [340, 341], [351, 352], [360, 361],
        [370, 371], [380, 381], [392, 393], [403, 404], [411, 412],
    ],
}

NARROW_LATIN = frozenset("Iiljf")


def stroke_stats(strokes: list) -> dict:
    xs = [p[0] for s in strokes for p in s]
    ys = [p[1] for s in strokes for p in s]
    ps = [p[2] for s in strokes for p in s]
    w = max(xs) - min(xs)
    h = max(ys) - min(ys)
    ymid = (min(ys) + max(ys)) / 2
    top_x = [p[0] for s in strokes for p in s if p[1] < ymid]
    bot_x = [p[0] for s in strokes for p in s if p[1] >= ymid]
    slant_tan = (
        (sum(top_x) / len(top_x) - sum(bot_x) / len(bot_x)) / max(1e-6, h / 2)
        if (top_x and bot_x and h > 1e-6)
        else 0.0
    )
    return {
        "w": w,
        "h": h,
        "y_center": ymid,
        "aspect": w / max(h, 1e-6),
        "slant_tan": slant_tan,
        "slant_deg": math.degrees(math.atan(slant_tan)),
        "mean_p": sum(ps) / max(1, len(ps)),
        "points": len(xs),
    }


def _rezero_time(strokes: list) -> list:
    t0 = min(p[3] for s in strokes for p in s)
    return [[[p[0], p[1], min(1.0, max(0.0, float(p[2]))), max(0.0, float(p[3] - t0))] for p in s] for s in strokes]


def _make_variant(raw_strokes: list, tag: str) -> dict:
    record = normalize(_rezero_time(raw_strokes))
    record["variant_id"] = hashlib.md5(tag.encode("utf-8")).hexdigest()
    record["source_tag"] = tag
    record["created_at"] = datetime.now(timezone.utc).isoformat()
    return record


def _select_clean_table_variants(ch: str, raw_groups: list[list[list]], limit: int = 6) -> list[tuple[int, list]]:
    """Filter out tiny superscript outliers and keep the cleanest, most representative variants."""
    scored = []
    for idx, strokes in enumerate(raw_groups):
        st = stroke_stats(strokes)
        # Main-line digits sit in the lower half of each 100px band (y_center % 100 >= 15);
        # tiny superscripts are shorter (< 18px).
        if ch.isdigit() and st["h"] < 18.0:
            continue
        if ch == "×" and (st["h"] < 17.0 or st["w"] < 12.0):
            continue
        if ch == "0" and len(strokes) == 1:
            # Keep cleanly closed oval '0's so isolated zeros (e.g. b != 0, 20.0%) never read like 'U'.
            pts = strokes[0]
            gap = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
            if gap > 0.44 * max(st["w"], 1.0) or gap > 0.22 * max(st["h"], 1.0):
                continue
        if ch == "5" and len(strokes) == 2:
            # Ensure top horizontal bar has natural width and connects neatly near upper-left of body stroke.
            b0, b1 = strokes[0], strokes[1]
            y0_top = min(p[1] for p in b0)
            y1_mid = sum(p[1] for p in b1) / len(b1)
            x0_left = min(p[0] for p in b0)
            x1_left = min(p[0] for p in b1)
            w1 = max(p[0] for p in b1) - x1_left
            if w1 < 8.0 or abs(y1_mid - y0_top) > 10.0 or (x1_left - x0_left) > 6.5:
                continue
        if ch == "×" and len(strokes) == 2:
            # Ensure both diagonals overlap in x and y (crisp cross).
            x0a, x1a = min(p[0] for p in strokes[0]), max(p[0] for p in strokes[0])
            x0b, x1b = min(p[0] for p in strokes[1]), max(p[0] for p in strokes[1])
            if min(x1a, x1b) - max(x0a, x0b) < 4.5:
                continue
        scored.append((idx, strokes, st))

    if not scored:
        scored = [(idx, strokes, stroke_stats(strokes)) for idx, strokes in enumerate(raw_groups)]

    med_h = median(x[2]["h"] for x in scored)
    med_ar = median(x[2]["aspect"] for x in scored)
    med_p = median(x[2]["mean_p"] for x in scored)

    # Prefer full-height, clean-aspect variants closest to the user's natural median.
    def rank(item):
        _, _, st = item
        ar_dev = abs(st["aspect"] - med_ar) / max(0.12, med_ar)
        h_bonus = -0.35 * min(1.3, st["h"] / max(1.0, med_h))
        p_dev = abs(st["mean_p"] - med_p) / max(0.08, med_p)
        return ar_dev + 0.35 * p_dev + h_bonus

    scored.sort(key=rank)
    picked = scored[:limit]
    return [(idx, strokes) for idx, strokes, _ in picked]


def _calibrate_variant(variant: dict, *, sx_scale: float, shear_delta: float, p_scale: float, tag: str) -> dict:
    """Apply gentle horizontal slenderness, slant balance, and pressure calibration."""
    strokes = variant["strokes"]
    xs = [p[0] for s in strokes for p in s]
    ys = [p[1] for s in strokes for p in s]
    cx = (min(xs) + max(xs)) / 2
    cy = (min(ys) + max(ys)) / 2

    transformed = []
    for s in strokes:
        pts = []
        for x, y, p, t in s:
            dx = (x - cx) * sx_scale
            dy = y - cy
            # Positive shear_delta tilts top slightly right; negative straightens forward lean.
            nx = cx + dx - shear_delta * dy
            ny = cy + dy
            np_ = min(0.95, max(0.04, float(p) * p_scale))
            pts.append([nx, ny, round(np_, 5), t])
        transformed.append(pts)

    record = normalize(transformed)
    # Preserve original raw_bbox scale proportionally so downstream diagnostics stay sensible.
    orig_bb = variant.get("raw_bbox")
    if isinstance(orig_bb, dict):
        new_w = float(orig_bb.get("width", 100.0)) * sx_scale
        new_h = float(orig_bb.get("height", 100.0))
        record["raw_bbox"] = {
            "x_min": float(orig_bb.get("x_min", 0.0)),
            "y_min": float(orig_bb.get("y_min", 0.0)),
            "x_max": float(orig_bb.get("x_min", 0.0)) + new_w,
            "y_max": float(orig_bb.get("y_min", 0.0)) + new_h,
            "width": new_w,
            "height": new_h,
        }
    record["variant_id"] = hashlib.md5(f"{variant.get('variant_id', '')}:{tag}".encode("utf-8")).hexdigest()
    record["source_tag"] = tag
    record["created_at"] = datetime.now(timezone.utc).isoformat()
    return record


def build_tuned_math_samples(
    table_path: Path = USER_SAMPLES_DIR / "table_samples.json",
    math_path: Path = USER_SAMPLES_DIR / "math_symbols.json",
    out_path: Path = USER_SAMPLES_DIR / "math_symbols_table_tuned.json",
    qa_path: Path | None = None,
) -> dict:
    table_doc = json.loads(table_path.read_text(encoding="utf-8"))
    math_doc = json.loads(math_path.read_text(encoding="utf-8"))

    captures = table_doc.get("captures") or []
    if not captures:
        raise ValueError(f"No captures found in {table_path}")
    raw_strokes = captures[0]["strokes"]

    # Compute target pressure & slenderness from overlapping Latin letters in the table.
    latin_table_keys = [k for k in ("H", "b", "e", "r", "t", "n") if k in TABLE_EXTRACTS and k in math_doc]
    table_p_samples = []
    table_ar_ratios = []
    for ch in latin_table_keys:
        t_st = stroke_stats([raw_strokes[i] for i in TABLE_EXTRACTS[ch][0]])
        old_sts = [stroke_stats(v["strokes"]) for v in math_doc[ch] if v.get("strokes")]
        old_ar = sum(s["aspect"] for s in old_sts) / len(old_sts)
        table_p_samples.append(t_st["mean_p"])
        table_ar_ratios.append(t_st["aspect"] / max(1e-4, old_ar))
    target_latin_p = median(table_p_samples)  # ~0.32
    global_latin_ar_ratio = median(table_ar_ratios)  # ~0.73

    tuned = deepcopy(math_doc)
    summary = {"direct_digits": {}, "table_latin": {}, "calibrated_latin": {}}

    # 1. Digits 0-9 and '×': curate genuine continuous-writing variants directly from table_samples.json.
    #    For '0', supplement the cleanest closed table zeros with table-calibrated closed originals
    #    so standalone zeros (e.g. 'b != 0', '20.0%') always stay cleanly closed and diverse.
    for ch in list("0123456789") + ["×"]:
        raw_groups = [[raw_strokes[i] for i in ids] for ids in TABLE_EXTRACTS[ch]]
        picked = _select_clean_table_variants(ch, raw_groups, limit=6)
        variants_out = [_make_variant(st, f"table:{ch}:{idx}") for idx, st in picked]
        if ch == "0":
            t_ar = median(stroke_stats(st)["aspect"] for _, st in picked)
            t_p = median(stroke_stats(st)["mean_p"] for _, st in picked)
            for vi, v in enumerate(math_doc.get("0", [])):
                o_st = stroke_stats(v["strokes"])
                sx_scale = max(0.76, min(0.95, t_ar / max(0.1, o_st["aspect"])))
                p_scale = max(0.72, min(1.0, t_p / max(0.08, o_st["mean_p"])))
                variants_out.append(
                    _calibrate_variant(
                        v,
                        sx_scale=sx_scale,
                        shear_delta=0.0,
                        p_scale=p_scale,
                        tag=f"cal_table:0:{vi}",
                    )
                )
        tuned[ch] = variants_out
        summary["direct_digits"][ch] = len(tuned[ch])

    # 2. Latin letters appearing in the table (H, i, l, b, e, r, t, n) + κ:
    #    Use the genuine table extract PLUS style-matched calibrated old variants so
    #    each letter keeps 4 diverse yet visually unified variants.
    for ch in ("H", "i", "l", "b", "e", "r", "t", "n", "κ"):
        t_raw = [raw_strokes[i] for i in TABLE_EXTRACTS[ch][0]]
        t_st = stroke_stats(t_raw)
        t_var = _make_variant(t_raw, f"table:{ch}:0")
        old_vars = math_doc.get(ch, [])
        cal_vars = []
        for vi, v in enumerate(old_vars):
            o_st = stroke_stats(v["strokes"])
            if ch in NARROW_LATIN:
                sx_scale = max(0.88, min(1.06, 1.0 + 0.45 * (t_st["aspect"] / max(0.05, o_st["aspect"]) - 1.0)))
            else:
                # Pull 70% of the way toward the user's exact table aspect ratio for this letter.
                desired = t_st["aspect"] / max(0.08, o_st["aspect"])
                sx_scale = max(0.70, min(1.06, 1.0 + 0.70 * (desired - 1.0)))
            # Gentle slant alignment (conservative cap so strokes never distort).
            d_tan = t_st["slant_tan"] - o_st["slant_tan"]
            shear_delta = max(-0.09, min(0.07, 0.40 * d_tan))
            # Match table pen pressure smoothly.
            p_ratio = t_st["mean_p"] / max(0.08, o_st["mean_p"])
            p_scale = max(0.74, min(1.04, 1.0 + 0.72 * (p_ratio - 1.0)))
            cal_vars.append(
                _calibrate_variant(
                    v,
                    sx_scale=sx_scale,
                    shear_delta=shear_delta,
                    p_scale=p_scale,
                    tag=f"cal_table:{ch}:{vi}",
                )
            )
        tuned[ch] = [t_var, *cal_vars]
        summary["table_latin"][ch] = len(tuned[ch])

    # 3. Remaining Latin letters in math_symbols.json (not written in the table):
    #    Apply measured global continuous-writing calibration (slenderness, upright balance, crisp pressure).
    already = set(("H", "i", "l", "b", "e", "r", "t", "n", "κ"))
    for ch in sorted(math_doc.keys()):
        if not (ch.isascii() and ch.isalpha()) or ch in already:
            continue
        old_vars = math_doc[ch]
        cal_vars = []
        for vi, v in enumerate(old_vars):
            o_st = stroke_stats(v["strokes"])
            if ch in NARROW_LATIN:
                sx_scale = 0.94
            else:
                # Apply ~55% of the measured continuous-writing slenderness factor, stronger on wide glyphs.
                blend = 0.62 if o_st["aspect"] >= 0.68 else 0.46
                sx_scale = max(0.76, min(0.95, 1.0 + blend * (global_latin_ar_ratio - 1.0)))
            # Gently reign in extreme isolated-box lean (> 12 deg) toward natural +5 deg hand slant.
            if abs(o_st["slant_deg"]) > 12.0:
                target_tan = math.tan(math.radians(5.0 if o_st["slant_deg"] > 0 else -4.0))
                shear_delta = max(-0.08, min(0.08, 0.35 * (target_tan - o_st["slant_tan"])))
            else:
                shear_delta = 0.0
            # Pull heavy isolated-box pressure smoothly toward the user's continuous table median (~0.32).
            if o_st["mean_p"] > target_latin_p:
                p_ratio = target_latin_p / o_st["mean_p"]
                p_scale = max(0.75, min(1.0, 1.0 + 0.68 * (p_ratio - 1.0)))
            else:
                p_scale = 1.0
            cal_vars.append(
                _calibrate_variant(
                    v,
                    sx_scale=sx_scale,
                    shear_delta=shear_delta,
                    p_scale=p_scale,
                    tag=f"cal_global:{ch}:{vi}",
                )
            )
        tuned[ch] = cal_vars
        summary["calibrated_latin"][ch] = {
            "count": len(cal_vars),
            "old_ar": round(sum(stroke_stats(v["strokes"])["aspect"] for v in old_vars) / len(old_vars), 3),
            "new_ar": round(sum(stroke_stats(v["strokes"])["aspect"] for v in cal_vars) / len(cal_vars), 3),
            "old_p": round(sum(stroke_stats(v["strokes"])["mean_p"] for v in old_vars) / len(old_vars), 3),
            "new_p": round(sum(stroke_stats(v["strokes"])["mean_p"] for v in cal_vars) / len(cal_vars), 3),
        }

    write_json(out_path, tuned, pretty=False)

    if qa_path is not None:
        _render_qa_sheet(math_doc, tuned, qa_path)

    return summary


def _render_qa_sheet(old_doc: dict, new_doc: dict, qa_path: Path) -> None:
    chars = list("0123456789×") + [k for k in sorted(old_doc.keys()) if k.isascii() and k.isalpha()]
    cell_w, cell_h = 74, 74
    cols = 9  # 3 old (red) + 6 new (blue)
    img = Image.new("RGB", (56 + cols * cell_w, len(chars) * cell_h + 24), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    def draw_glyph(strokes, bx, by, bw, bh, color):
        xs = [p[0] for s in strokes for p in s]
        ys = [p[1] for s in strokes for p in s]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        dx, dy = max(x1 - x0, 1e-4), max(y1 - y0, 1e-4)
        sc = min((bw - 16) / dx, (bh - 16) / dy)
        ox = bx + bw / 2 - (x0 + x1) / 2 * sc
        oy = by + bh / 2 - (y0 + y1) / 2 * sc
        for s in strokes:
            pts = [(ox + p[0] * sc, oy + p[1] * sc) for p in s]
            if len(pts) >= 2:
                mean_p = sum(p[2] for p in s) / len(s)
                w_px = max(1, min(3, round(1.0 + 3.2 * mean_p)))
                draw.line(pts, fill=color, width=w_px)
            elif pts:
                x, y = pts[0]
                draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=color)

    for ri, ch in enumerate(chars):
        y = 12 + ri * cell_h
        draw.text((16, y + 28), ch, fill=(20, 20, 20))
        draw.line((0, y + cell_h, img.width, y + cell_h), fill=(238, 238, 238), width=1)
        for ci, v in enumerate(old_doc.get(ch, [])[:3]):
            draw_glyph(v["strokes"], 56 + ci * cell_w, y, cell_w, cell_h, (185, 45, 45))
        draw.line((56 + 3 * cell_w, y, 56 + 3 * cell_w, y + cell_h), fill=(170, 185, 215), width=2)
        for ci, v in enumerate(new_doc.get(ch, [])[:6]):
            draw_glyph(v["strokes"], 56 + (3 + ci) * cell_w, y, cell_w, cell_h, (20, 62, 145))

    qa_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(qa_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=USER_SAMPLES_DIR / "table_samples.json")
    parser.add_argument("--math", type=Path, default=USER_SAMPLES_DIR / "math_symbols.json")
    parser.add_argument("--output", type=Path, default=USER_SAMPLES_DIR / "math_symbols_table_tuned.json")
    parser.add_argument("--qa", type=Path, default=Path("output/rendered_planb_v14/math_tuning_qa.png"))
    args = parser.parse_args()
    summary = build_tuned_math_samples(args.table, args.math, args.output, args.qa)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
