"""Exercise the real paper and a local HTTP server, without touching user samples."""

import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request

from PIL import Image, ImageOps

from src.config import INVENTORY_PATH, PAPER_MD, PageLayout, ProjectConfig
from src.inventory import build_inventory, count_document, is_hanzi
from src.storage import read_json, write_json
from tools.capture_app.server import Handler, create_server


def frequencies(rows, key="glyph"):
    return {row[key]: row["count"] for row in rows}


class InventoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = build_inventory()
        cls.full = build_inventory(True)

    def test_layout_and_generated_file(self):
        self.assertEqual(PageLayout().size_px, (2480, 3508))
        self.assertEqual(PageLayout(scale=0.5, ruled_paper=True).size_px, (1240, 1754))
        self.assertFalse(ProjectConfig().include_appendix)
        saved = read_json(INVENTORY_PATH)
        self.assertEqual(saved, self.full if saved["include_appendix"] else self.body)
        self.assertFalse(self.body["include_appendix"])
        self.assertTrue(self.full["include_appendix"])
        self.assertEqual(self.body["counts"], self.full["counts"])

    def test_real_paper_hanzi_and_reference_set(self):
        source = PAPER_MD.read_text(encoding="utf-8-sig")
        for doc, text, expected in [(self.body, source.split("## 附：")[0], (384, 2189)),
                                     (self.full, source, (390, 2198))]:
            counts = Counter(ch for ch in text if is_hanzi(ch))
            self.assertEqual((len(counts), counts.total()), expected)
            self.assertEqual(frequencies(doc["hanzi"]), counts)
            self.assertEqual([r["count"] for r in doc["hanzi"]], sorted(counts.values(), reverse=True))
            refs = doc["sdt_reference_hanzi"]
            self.assertEqual(len({r["glyph"] for r in refs}), 20)
            self.assertEqual(len({r["structure"] for r in refs}), 5)
            for r in refs:
                self.assertIn(r["glyph"], counts)
                self.assertEqual(r["count"], counts[r["glyph"]])

    def test_exact_glyph_sets_and_counts(self):
        expected_math = "%()*+,-./0123456789<=>ABEHILPQRTU[]abcdefhijklmnortuvxy{}·×αδεκλσ–‖…ℝ∈≈≠≤≥≫"
        expected_punct = "%()*+,-./<=>[]{}·×–‖“”…∈≈≠≤≥≫、。（），：；"
        for doc, label, total in [(self.body, "without_appendix", 84), (self.full, "with_appendix", 93)]:
            with_code = doc["include_appendix"]
            math = frequencies(doc["math_symbols"])
            punct = frequencies(doc["punctuation"])
            self.assertEqual(set(math), set(expected_math + ("Npgs" if with_code else "")))
            self.assertEqual(set(punct), set(expected_punct + ('":@_|' if with_code else "")))
            self.assertEqual(len(set(math) | set(punct)), total)
            self.assertEqual(doc["counts"][label]["capture_symbols"]["unique"], total)
            for key in ("hanzi", "math_symbols", "punctuation", "sdt_reference_hanzi"):
                rows = doc[key]
                self.assertEqual(len({r["id"] for r in rows}), len(rows))
                self.assertTrue(all(len(r["id"]) == 1 and r["id"] == r["glyph"] and
                                    r["label"] and r["count"] > 0 for r in rows))
                self.assertEqual(doc["counts"][label][key]["occurrences"], sum(r["count"] for r in rows))
            self.assertEqual([math[ch] for ch in "‖κλδεσαℝ"], [174, 29, 15, 44, 2, 4, 2, 1])
            self.assertEqual(punct.get("|", 0), 5 if with_code else 0)  # Python print string only
            self.assertEqual(frequencies(doc["procedural_structures"], "command"),
                             {r"\frac": 26, r"\sqrt": 0, r"\int": 1, r"\sum": 3,
                              r"\left": 4, r"\right": 4, r"\hat": 13})

    def test_markdown_and_math_boundaries(self):
        doc = count_document(r"""**甲** $x_1^{*} \hat{x} \|\cdot\| + \mathbb{R}$

| 乙 | 丙 |
| --- | --- |
| $\lVert x\rVert$ | $\frac{\alpha}{\sigma}$ |
""")
        self.assertEqual(frequencies(doc["math_symbols"]), Counter("x1*x‖·‖+ℝ‖x‖ασ"))
        self.assertEqual(frequencies(doc["punctuation"]), Counter("*‖·‖+‖‖"))
        self.assertEqual(frequencies(doc["hanzi"]), Counter("甲乙丙"))


STROKES = [[[12, 20, 0.1, 0], [92, 20, 0.9, 12]], [[12, 60, 0.5, 21], [92, 60, 0.5, 36]]]


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(Handler, "log_request"))
        temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.samples = self.root / "user_samples"
        server = create_server("127.0.0.1", 0, data_dir=self.root)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}"

    def request(self, path, body=None, status=200):
        request = Request(self.url + path)
        if body is not None:
            request.data = json.dumps(body).encode()
            request.add_header("Content-Type", "application/json")
        try:
            response = build_opener(ProxyHandler({})).open(request, timeout=8)
        except HTTPError as error:
            response = error
        with response:
            data = response.read()
            self.assertEqual(response.status, status, data[:200])
            if response.headers.get_content_type() == "application/json":
                result = json.loads(data)
                if status != 200:
                    self.assertIn("error", result)
                elif body is not None:
                    self.assertTrue(result["ok"])
                return result
            return data

    def test_get_inventory_ui_and_qa(self):
        html = self.request("/").decode()
        for text in ("数学符号与标点", "SDT", "汉字补录", "空白纸", "canvas"):
            self.assertIn(text, html)
        self.assertIn(b"touch-action: none", self.request("/style.css"))
        self.assertIn(b"pointerdown", self.request("/ink.js"))
        self.assertIn(b"save_symbol", self.request("/app.js"))
        self.assertEqual(self.request("/api/inventory")["qa_flagged_hanzi"], [])
        write_json(self.root / "qa_flagged_hanzi.json", ["繁", {"char": "體"}, "繁", "xy"])
        inventory = self.request("/api/inventory")
        self.assertEqual(inventory.pop("qa_flagged_hanzi"), ["繁", "體"])
        self.assertEqual(inventory, read_json(INVENTORY_PATH))
        self.assertEqual(self.request("/api/samples"), {"math_symbols": {}, "sdt_refs": {}, "hanzi_override": {}})
        self.assertEqual(self.request("/api/paper_photos"), {"photos": []})
        self.request("/src/config.py", status=404)

    def test_variant_lifecycle_and_geometry(self):
        body = {"symbol_id": "κ", "strokes": STROKES}
        sample = self.request("/api/save_symbol", body)["variants"][0]
        self.assertIsNotNone(datetime.fromisoformat(sample["created_at"]).tzinfo)
        self.assertEqual(sample["raw_bbox"], {"x_min": 12, "x_max": 92, "y_min": 20,
                                               "y_max": 60, "width": 80, "height": 40})
        self.assertEqual(sample["strokes"], [[[0, 0.25, 0.1, 0], [1, 0.25, 0.9, 12]],
                                              [[0, 0.75, 0.5, 21], [1, 0.75, 0.5, 36]]])
        self.assertEqual(read_json(self.samples / "math_symbols.json"), {"κ": [sample]})
        self.request("/api/save_symbol", body)
        delete = {"symbol_id": "κ", "variant_id": sample["variant_id"]}
        remaining = self.request("/api/delete_symbol_variant", delete)["variants"]
        self.assertEqual(len(remaining), 1)
        self.assertNotEqual(remaining[0]["variant_id"], sample["variant_id"])
        self.request("/api/delete_symbol_variant", delete, 400)
        self.request("/api/delete_symbol_variant", {"symbol_id": "κ", "variant_index": 0})
        self.assertEqual(self.request("/api/samples")["math_symbols"], {})
        dot = self.request("/api/save_symbol", {"symbol_id": "。", "strokes": [[[92, 2, 0.4, 5]]]})
        self.assertEqual(dot["variants"][0]["strokes"], [[[0.5, 0.5, 0.4, 5]]])

    def test_parallel_saves(self):
        def save(i):
            return self.request("/api/save_symbol", {"symbol_id": "A", "strokes": [[[0, 0, 0.6, i]]]})

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(save, range(8)))
        variants = self.request("/api/samples")["math_symbols"]["A"]
        self.assertEqual(sorted(row["strokes"][0][0][3] for row in variants), list(range(8)))

    def test_reference_png_and_override(self):
        stroke = [STROKES[0]]
        result = self.request("/api/save_sdt_ref", {"char": "一", "strokes": stroke})["sample"]
        folder = self.samples / "sdt_refs"
        self.assertEqual(read_json(folder / "manifest.json"), {"一": result})
        self.assertEqual(result["png"], "4E00_一.png")
        self.assertEqual(result["strokes"][0][0], [0, 0.5, 0.1, 0])
        with Image.open(folder / result["png"]) as image:
            self.assertEqual((image.format, image.size, image.mode), ("PNG", (256, 256), "L"))
            self.assertEqual(image.getpixel((0, 0)), 255)
            self.assertLess(image.getpixel((128, 128)), 32)
            left, top, right, bottom = ImageOps.invert(image).getbbox()
            self.assertTrue(32 <= left <= 43 and 32 <= 256 - right <= 43)
            self.assertLess(abs(top + bottom - 256), 4)
            self.assertGreater(sum(image.getpixel((203, y)) < 128 for y in range(256)),
                               sum(image.getpixel((52, y)) < 128 for y in range(256)))
        self.request("/api/save_hanzi_override", {"char": "龘", "strokes": stroke})
        replaced = self.request("/api/save_hanzi_override", {"char": "龘", "strokes": STROKES})["sample"]
        saved = self.request("/api/samples")
        self.assertEqual(saved["sdt_refs"], {"一": result})
        self.assertEqual(saved["hanzi_override"], {"龘": replaced})
        self.assertEqual(read_json(self.samples / "hanzi_override.json"), {"龘": replaced})

    def test_photo_roundtrip_and_filename_safety(self):
        image = BytesIO()
        Image.new("RGB", (45, 62), "ivory").save(image, "PNG")
        data = base64.b64encode(image.getvalue()).decode()
        saved = self.request("/api/upload_paper_photo",
                             {"image_base64": "data:image/jpeg;base64," + data, "filename": "../x.jpg"})
        self.assertRegex(saved["filename"], r"^\d{8}T\d{12}Z_[a-f0-9]{12}\.png$")
        self.assertEqual(self.request(saved["url"]), image.getvalue())
        self.assertEqual((self.root / "paper_photos" / saved["filename"]).read_bytes(), image.getvalue())
        self.assertEqual(self.request("/api/paper_photos")["photos"][0]["url"], saved["url"])
        self.request("/paper_photos/../inventory.json", status=404)
        self.request("/paper_photos/%2e%2e%2fuser_samples%2fmath_symbols.json", status=404)
        for bad in ("%%%", data[:36], base64.b64encode(b"hello").decode()):
            self.request("/api/upload_paper_photo", {"image_base64": bad}, 400)
        self.assertEqual(len(list((self.root / "paper_photos").iterdir())), 1)

    def test_sdt_manifest_failure_restores_previous_png(self):
        original = self.request("/api/save_sdt_ref", {"char": "一", "strokes": [STROKES[0]]})["sample"]
        path = self.samples / "sdt_refs" / original["png"]
        original_bytes = path.read_bytes()
        with patch("tools.capture_app.samples.write_json", side_effect=OSError("locked")), \
                patch.object(Handler, "log_error"):
            self.request("/api/save_sdt_ref", {"char": "一", "strokes": STROKES}, 500)
        self.assertEqual(path.read_bytes(), original_bytes)
        self.assertEqual(self.request("/api/samples")["sdt_refs"], {"一": original})

    def test_invalid_input_and_atomic_replace_failure(self):
        for strokes in ([], [[]], [[[1, 2, 3]]], [[[1, 2, 1.2, 3]]], [[[float("nan"), 2, 1, 0]]]):
            self.request("/api/save_symbol", {"symbol_id": "1", "strokes": strokes}, 400)
        self.request("/api/save_symbol", {"symbol_id": r"\frac", "strokes": STROKES}, 400)
        self.request("/api/save_sdt_ref", {"char": "龘", "strokes": STROKES}, 400)
        self.request("/api/save_hanzi_override", {"char": "ab", "strokes": STROKES}, 400)
        self.assertEqual(list(self.samples.iterdir()), [])
        path = self.samples / "sentinel.json"
        write_json(path, {"旧": 1})
        with patch("src.storage.os.replace", side_effect=OSError("replacement failed")):
            with self.assertRaises(OSError):
                write_json(path, {"新": 2})
        self.assertEqual(read_json(path), {"旧": 1})
        self.assertEqual(list(self.samples.iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
