"""Portable contact sheet and unit-square stroke checks, also embedded in Colab."""

from math import ceil, hypot, isfinite
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def stroke_variants(entry):
    """Accept the record, list of records, paths and list of paths in hanzi_track."""
    if isinstance(entry, dict):
        entry = entry.get("variants", entry.get("strokes"))
    if not isinstance(entry, list) or not entry:
        return [[]]
    if isinstance(entry[0], dict):
        return [item.get("strokes", []) if isinstance(item, dict) else [] for item in entry]
    try:
        if isinstance(entry[0][0][0], (list, tuple)):
            return entry
    except (IndexError, TypeError, KeyError):
        return [[]]
    return [entry]


def stroke_issue(char, strokes):
    if not isinstance(strokes, list) or not strokes or not all(strokes):
        return "empty"
    length, xs, ys = 0., [], []
    try:
        for path in strokes:
            last = None
            for point in path:
                if len(point) < 2 or not all(isfinite(v) for v in point):
                    return "nonfinite"
                x, y = point[:2]
                if last is not None:
                    length += hypot(x-last[0], y-last[1])
                xs.append(x)
                ys.append(y)
                last = (x, y)
    except (TypeError, ValueError, IndexError, KeyError, OverflowError):
        return "invalid"
    if not xs:
        return "empty"
    w, h = max(xs)-min(xs), max(ys)-min(ys)
    if max(w, h) < .14 or (min(w, h) < .025 and char not in "一丨") or length < .1:
        return "collapsed"
    if max(w, h) > 1.15 or min(min(xs), min(ys)) < -.1 or max(max(xs), max(ys)) > 1.1:
        return "exploded"
    if length > 32 or len(xs) > 1200 or len(strokes) > 55:
        return "runaway"
    return None


def contact_sheet(samples, output, font_path, prior_flags=()):
    """Draw each variant beside a typeset reference. Return plain Tab 3 IDs."""
    if not isinstance(samples, dict) or any(not isinstance(k, str) or len(k) != 1 for k in samples):
        raise ValueError("Expected a JSON object keyed by single characters")
    rows = [(ch, stroke_variants(entry)) for ch, entry in samples.items()]
    n = max((len(paths) for _, paths in rows), default=1)
    columns = min(6, max(1, len(rows)))
    width, height = 76 + 86*n, 104
    out = Image.new("RGB", (max(350, columns*width), 52 + height*max(1, ceil(len(rows)/columns))), "#eef1f5")
    draw = ImageDraw.Draw(out)
    label = ImageFont.truetype(str(font_path), 32)
    small = ImageFont.load_default(size=13)
    ink, alert = "#19243b", "#a02c34"
    flagged = []
    for i, (ch, variants) in enumerate(rows):
        x, y = (i % columns)*width, 52 + (i//columns)*height
        issues = [stroke_issue(ch, paths) for paths in variants]
        bad = any(issues) or ch in prior_flags
        if bad:
            flagged.append(ch)
        draw.rectangle((x+3, y+3, x+width-3, y+height-3), fill="white",
                       outline=alert if bad else "#d8dfe8", width=2 if bad else 1)
        draw.text((x+36, y+40), ch, fill=alert if bad else ink, anchor="mm", font=label)
        draw.text((x+36, y+77), f"U+{ord(ch):04X}", fill="#52617b", anchor="mm", font=small)
        for j, (paths, issue) in enumerate(zip(variants, issues)):
            u = x+76+86*j
            if issue:
                draw.text((u+40, y+50), issue, fill=alert, anchor="mm", font=small)
                continue
            tile = Image.new("RGB", (168, 168), "white")
            pen = ImageDraw.Draw(tile)
            for path in paths:
                pts = [(15+138*p[0], 15+138*p[1]) for p in path]
                if len(pts) == 1:
                    px, py = pts[0]
                    pen.ellipse((px-3, py-3, px+3, py+3), fill=ink)
                else:
                    pen.line(pts, fill=ink, width=5, joint="curve")
            out.paste(tile.resize((84, 84), Image.Resampling.LANCZOS), (u, y+10))
    draw.text((16, 26), f"SDT    /    {len(rows)} characters    /    {len(flagged)} flagged",
              fill=ink, font=ImageFont.load_default(size=16), anchor="lm")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    out.save(output)
    return flagged
