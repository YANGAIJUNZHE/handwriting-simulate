"""Stroke processing and file-backed capture data for one server process."""

import base64
import binascii
import math
import re
import threading
import uuid
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw

from src.config import INVENTORY_PATH, PAPER_PHOTOS_DIR, QA_FLAGGED_PATH, USER_SAMPLES_DIR
from src.inventory import is_hanzi
from src.storage import atomic_write, read_json, write_json


class InvalidSample(ValueError):
    """Input that can be corrected by the client."""


def normalize(strokes: list) -> dict:
    """Fit the whole glyph into a unit square. Keep pressure and time in ms."""
    if not isinstance(strokes, list) or not 1 <= len(strokes) <= 512:
        raise InvalidSample("需要 1 到 512 条笔画")
    left = top = math.inf
    right = bottom = -math.inf
    n = 0
    for stroke in strokes:
        if not isinstance(stroke, list) or not stroke:
            raise InvalidSample("笔画不能为空")
        n += len(stroke)
        if n > 50000:
            raise InvalidSample("单字采样点过多")
        for point in stroke:
            if not (isinstance(point, list) and len(point) == 4 and
                    all(type(v) in (int, float) and -1e16 <= v <= 1e16 for v in point)):
                raise InvalidSample("采样点应为四个有限数值 [x, y, pressure, t]")
            x, y, pressure, t = point
            if not (0 <= pressure <= 1 and t >= 0):
                raise InvalidSample("笔压应在 0 到 1 之间，时间不能为负")
            left, right = min(left, x), max(right, x)
            top, bottom = min(top, y), max(bottom, y)

    width, height = right - left, bottom - top
    size = max(width, height) or 1  # A tap (e.g. a decimal point) belongs at the centre.

    def unit(offset, span):
        return round(min(1, max(0, offset / size + (1 - span / size) / 2)), 7)

    return {
        "strokes": [[[unit(x - left, width), unit(y - top, height), p, t]
                     for x, y, p, t in stroke] for stroke in strokes],
        "raw_bbox": {"x_min": left, "y_min": top, "x_max": right, "y_max": bottom,
                     "width": width, "height": height},
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def render_reference(strokes: list) -> bytes:
    """Render normalized strokes with tapered segments and round joins at 4x."""
    scale = 4
    image = Image.new("L", (256 * scale, 256 * scale), 255)
    draw = ImageDraw.Draw(image)
    for stroke in strokes:
        previous = None
        for x, y, pressure, _ in stroke:
            x, y = (42 + x * 172) * scale, (42 + y * 172) * scale
            radius = (1.3 + 3.2 * pressure) * scale
            if previous:
                px, py, r = previous
                length = math.hypot(x - px, y - py)
                if length:
                    nx, ny = (py - y) / length, (x - px) / length
                    draw.polygon([(px + nx*r, py + ny*r), (x + nx*radius, y + ny*radius),
                                  (x - nx*radius, y - ny*radius), (px - nx*r, py - ny*r)], 12)
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), 12)
            previous = x, y, radius
    output = BytesIO()
    image.resize((256, 256), Image.Resampling.LANCZOS).save(output, "PNG")
    return output.getvalue()


PHOTO_EXT = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}
PHOTO_NAME = re.compile(r"[0-9]{8}T[0-9]{12}Z_[0-9a-f]{12}\.(?:jpg|png|webp)")


def decode_photo(encoded: str) -> tuple[bytes, str]:
    if not isinstance(encoded, str):
        raise InvalidSample("缺少照片数据")
    if encoded.startswith("data:"):
        encoded = encoded.partition(",")[2]
    try:
        raw = base64.b64decode(encoded, validate=True)
        # Validate the original bytes, keeping camera detail and orientation metadata.
        with Image.open(BytesIO(raw), formats=list(PHOTO_EXT)) as image:
            if image.width * image.height > 50_000_000 or getattr(image, "is_animated", False):
                raise InvalidSample("请使用不超过 5000 万像素的静态照片")
            ext = PHOTO_EXT[image.format]
            image.verify()
        with Image.open(BytesIO(raw), formats=list(PHOTO_EXT)) as image:
            image.load()
    except InvalidSample:
        raise
    except (binascii.Error, ValueError, OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise InvalidSample("请上传有效的 JPEG、PNG 或 WebP 照片") from error
    return raw, ext


def flagged_hanzi(value) -> list[str]:
    """Accept a QA list of strings or {char, ...} records, or a character map."""
    if isinstance(value, dict):
        value = value.get("flagged_hanzi", value.get("hanzi", list(value)))
    if not isinstance(value, list):
        raise ValueError("qa_flagged_hanzi.json must contain a list or character map")
    result = {}
    for row in value:
        ch = row.get("char", row.get("glyph")) if isinstance(row, dict) else row
        if isinstance(ch, str) and is_hanzi(ch):
            result[ch] = None
    return list(result)


class SampleStore:
    def __init__(self, data_dir: Path):
        self.samples = data_dir / USER_SAMPLES_DIR.name
        self.photos = data_dir / PAPER_PHOTOS_DIR.name
        self.symbols = self.samples / "math_symbols.json"
        self.refs = self.samples / "sdt_refs" / "manifest.json"
        self.overrides = self.samples / "hanzi_override.json"
        self.qa = data_dir / QA_FLAGGED_PATH.name
        inventory_path = data_dir / INVENTORY_PATH.name
        if not inventory_path.exists():
            inventory_path = INVENTORY_PATH
        self.inventory = read_json(inventory_path)
        if self.inventory is None:
            raise FileNotFoundError("Run python -m src.inventory first")
        self.symbol_ids = {row["id"] for key in ("math_symbols", "punctuation")
                           for row in self.inventory[key]}
        self.reference_chars = {row["glyph"] for row in self.inventory["sdt_reference_hanzi"]}
        # Atomic replacement prevents torn files. The lock prevents lost updates
        # between the read and replace steps of concurrent HTTP requests.
        self.lock = threading.Lock()
        self.samples.mkdir(parents=True, exist_ok=True)
        self.photos.mkdir(parents=True, exist_ok=True)

    def get_inventory(self):
        return {**self.inventory, "qa_flagged_hanzi": flagged_hanzi(read_json(self.qa, default=[]))}

    def get_samples(self):
        with self.lock:
            return {"math_symbols": read_json(self.symbols, default={}),
                    "sdt_refs": read_json(self.refs, default={}),
                    "hanzi_override": read_json(self.overrides, default={})}

    def save_symbol(self, body):
        symbol = body.get("symbol_id")
        if not isinstance(symbol, str) or symbol not in self.symbol_ids:
            raise InvalidSample("符号不在采集清单中")
        sample = normalize(body.get("strokes"))
        sample["variant_id"] = uuid.uuid4().hex
        with self.lock:
            symbols = read_json(self.symbols, default={})
            variants = symbols.setdefault(symbol, [])
            variants.append(sample)
            write_json(self.symbols, symbols)
        return {"variants": variants}

    def delete_symbol_variant(self, body):
        symbol = body.get("symbol_id")
        if not isinstance(symbol, str):
            raise InvalidSample("缺少符号")
        with self.lock:
            symbols = read_json(self.symbols, default={})
            variants = symbols.get(symbol, [])
            # Browser clients delete by stable ID, even if a second tab just deleted a sample.
            index = body.get("variant_index", body.get("index"))
            if "variant_id" in body:
                index = next((i for i, v in enumerate(variants)
                              if v["variant_id"] == body["variant_id"]), None)
            if type(index) is not int or not 0 <= index < len(variants):
                raise InvalidSample("样本不存在，请刷新后重试")
            variants.pop(index)
            if not variants:
                del symbols[symbol]
            write_json(self.symbols, symbols)
        return {"variants": variants}

    def save_hanzi(self, body, *, reference):
        char = body.get("char")
        if not isinstance(char, str) or not is_hanzi(char):
            raise InvalidSample("请输入一个汉字")
        if reference and char not in self.reference_chars:
            raise InvalidSample("请从 SDT 参考字中选择")
        sample = normalize(body.get("strokes"))
        path = self.refs if reference else self.overrides
        if reference:
            sample["png"] = f"{ord(char):04X}_{char}.png"
            png = render_reference(sample["strokes"])
        with self.lock:
            manifest = read_json(path, default={})
            manifest[char] = sample
            if reference:
                image_path = path.parent / sample["png"]
                previous = image_path.read_bytes() if image_path.exists() else None
                atomic_write(image_path, png)
            try:
                write_json(path, manifest)
            except OSError:
                # An unavailable manifest must not leave a replacement image
                # paired with the previous strokes.
                if reference:
                    if previous is None:
                        image_path.unlink(missing_ok=True)
                    else:
                        atomic_write(image_path, previous)
                raise
        return {"sample": sample}

    def upload_photo(self, body):
        raw, ext = decode_photo(body.get("image_base64"))
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        name = f"{stamp}_{uuid.uuid4().hex[:12]}.{ext}"
        atomic_write(self.photos / name, raw)
        return {"filename": name, "url": f"/paper_photos/{name}"}

    def photo_path(self, name):
        if PHOTO_NAME.fullmatch(name):
            path = self.photos / name
            if path.is_file() and not path.is_symlink():
                return path
        return None

    def get_photos(self):
        return [{"filename": path.name, "url": f"/paper_photos/{path.name}"}
                for path in sorted(self.photos.iterdir(), reverse=True)
                if self.photo_path(path.name)]
