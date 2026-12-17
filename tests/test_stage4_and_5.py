"""CPU integration tests. All simulated tablet inputs stay in temporary folders."""

from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src import cli
from src.config import INVENTORY_PATH, PROJECT_ROOT
from src.stage2_strokes import PageStrokePlan, StrokePlanner
from src.stage2_strokes.geometry import stroke
from src.stage4_ink import rasterize_page, resolve_font
from src.stage4_ink.qa import stroke_issue
from src.stage5_compose import compose_page, detect_paper_quad
from src.storage import read_json, write_json
from tools.capture_app.samples import SampleStore


def small_plan():
    paths = [stroke([(25, y, p), (280, y, p)], "sample", color, 2.4)
             for y, p, color in ((40, .12, "ink"), (84, .96, "ink"), (124, .8, "red"),
                                  (164, .8, "blue"), (204, .8, "gray"))]
    paths.append(stroke([(10, 300), (40, 246), (75, 297), (100, 249)], "sample"))
    paths.append(stroke([(0, 0)], "tap"))
    glyph = dict(char="矩", color="ink", x=133, y=243, w=60, h=58, angle=1, shear=.02)
    return PageStrokePlan(page_index=0, width_px=320, height_px=440, rule_lines_y=[90, 150],
                          strokes=paths, fallback_glyphs=[glyph], coverage_stats={})


class InkTests(unittest.TestCase):
    def test_pressure_color_and_materials(self):
        plan = small_plan()
        layers = rasterize_page(plan, export_pbr=True)
        self.assertEqual(layers.albedo.mode, "RGBA")
        self.assertEqual(layers.albedo.size, (320, 440))
        pixels = np.asarray(layers.albedo)
        alpha = pixels[:, :, 3]
        self.assertEqual(alpha[380, 240], 0)
        self.assertGreater(alpha[76:92].sum(), 1.6*alpha[32:48].sum())
        self.assertGreater(alpha[76:92, 240:245].sum(), alpha[76:92, 276:281].sum())
        self.assertTrue(np.any((alpha > 0) & (alpha < 180)))
        for y, color in [(84, (25, 36, 59)), (124, (159, 36, 40)),
                         (164, (30, 82, 146)), (204, (63, 70, 82))]:
            band = pixels[y, 40:260]
            self.assertTrue(np.allclose(band[:, :3].mean(axis=0), color, atol=5))
            self.assertGreater(band[:, 0].std(), 1)
        glyph = pixels[240:315, 130:200]
        self.assertGreater((glyph[:, :, 3] > 160).sum(), 80)
        self.assertTrue(np.allclose(glyph[glyph[:, :, 3] > 160, :3].mean(0), [25, 36, 59], atol=5))
        self.assertEqual(layers.flat().getpixel((111, 411)), (255, 255, 255))
        for material in (layers.bump, layers.roughness):
            self.assertEqual((material.mode, material.size), ("L", layers.albedo.size))
            self.assertLess(material.getpixel((99, 84)), material.getpixel((99, 380)))

    def test_deterministic_and_black(self):
        plan = small_plan()
        a = rasterize_page(plan)
        b = rasterize_page(plan, seed=42, fallback_font=resolve_font())
        self.assertIsNone(a.bump)
        self.assertIsNone(a.roughness)
        self.assertEqual(a.albedo.tobytes(), b.albedo.tobytes())
        self.assertNotEqual(a.albedo.tobytes(), rasterize_page(plan, seed=9).albedo.tobytes())
        black = np.asarray(rasterize_page(plan, ink_style="black").albedo)
        self.assertTrue(np.allclose(black[84, 40:260, :3].mean(0), [30, 33, 40], atol=5))
        with self.assertRaises(FileNotFoundError):
            rasterize_page(plan, fallback_font="missing_font.ttf")


class IsolatedTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=Path(__file__).parent)))


class PhotoTests(IsolatedTests):
    def setUp(self):
        super().setUp()
        self.blank = Image.new("RGBA", (320, 440))
        self.ink = self.blank.copy()
        ImageDraw.Draw(self.ink).rectangle((70, 100, 90, 120), fill=(25, 36, 59, 255))

    def test_synthetic_seed_rules_and_ink(self):
        kwargs = dict(seed=3, paper_photos_dir=self.root)
        a, info = compose_page(self.blank, return_info=True, **kwargs)
        self.assertEqual(info["mode"], "synthetic")
        self.assertEqual(a.size, self.blank.size)
        self.assertEqual(a.tobytes(), compose_page(self.blank, synthetic_bg=True, **kwargs).tobytes())
        self.assertNotEqual(a.tobytes(), compose_page(self.blank, page_index=1, **kwargs).tobytes())
        self.assertGreater(np.asarray(a)[120:360, 110:230, 0].std(), 1.5)
        self.assertGreater(a.getpixel((160, 220))[2], a.getpixel((0, 0))[2]+60)
        ruled = compose_page(self.blank, rule_lines_y=[220], **kwargs)
        delta = cv2.absdiff(np.asarray(a), np.asarray(ruled))[:, :, 0]
        self.assertGreater(delta[190:250].max(), 15)
        self.assertEqual(delta[:150].max(), 0)
        ink = compose_page(self.ink, **kwargs)
        self.assertGreater(cv2.absdiff(np.asarray(a), np.asarray(ink)).max(), 145)

    def test_real_jpeg_quad_and_homography(self):
        corners = np.int32([[78, 46], [422, 74], [396, 567], [53, 532]])
        desk = np.full((600, 490, 3), (57, 41, 22), np.uint8)
        cv2.fillConvexPoly(desk, corners, (241, 233, 220))
        path = self.root / "桌面.JPG"
        Image.fromarray(desk).save(path, quality=90)
        with Image.open(path) as photo:
            self.assertTrue(np.allclose(detect_paper_quad(photo), corners, atol=4))
        out, info = compose_page(self.ink, paper_photos_dir=self.root, return_info=True)
        self.assertEqual((info["mode"], info["detection"], out.size), ("photo", "contour", (490, 600)))
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [319, 0], [319, 439], [0, 439]]),
                                        corners.astype(np.float32))
        x, y = np.rint(cv2.perspectiveTransform(np.float32([[[80, 110]]]), H)[0, 0]).astype(int)
        self.assertLess(out.getpixel((int(x), int(y)))[0], 65)
        self.assertGreater(out.getpixel((80, 110))[0], 210)
        self.assertTrue(np.allclose(out.getpixel((12, 8)), (57, 41, 22), atol=10))
        # A calibrated sidecar wins over contours. Page selection cycles on original index.
        override = [[82, 55], [415, 76], [390, 548], [62, 525]]
        write_json(path.with_suffix(".corners.json"), {"corners": override})
        Image.new("RGB", (315, 440), "ivory").save(self.root/"zz.png")
        for i, method in enumerate(("inset", "sidecar", "inset", "sidecar")):
            _, meta = compose_page(self.blank, page_index=i, paper_photos_dir=self.root, return_info=True)
            self.assertEqual(meta["detection"], method)
            if method == "sidecar":
                self.assertEqual(meta["corners"], override)
        self.assertEqual(compose_page(self.ink, synthetic_bg=True, paper_photos_dir=self.root).size,
                         self.ink.size)
        write_json(path.with_suffix(".corners.json"), [[0, 0]]*4)
        with self.assertRaisesRegex(ValueError, "corners.json"):
            compose_page(self.blank, page_index=1, paper_photos_dir=self.root)


class CliTests(IsolatedTests):
    def test_qa_and_capture_tab(self):
        good = [[[0, 0, .7], [1, 1, .8]], [[1, 0], [0, 1]]]
        records = {"字": [{"strokes": good}]*3, "水": {"variants": [good, good]},
                   "一": [[[0, .5], [1, .5]]], "空": [], "缩": [[[.1, .1], [.11, .11]]],
                   "爆": [[[0, 0], [8, 10]]], "长": [good[0]*40],
                   "非": [{"strokes": good}, {"strokes": [[[0, 0], [float("nan"), 1]]]}]}
        path = self.root / "strokes.json"
        path.write_text(json.dumps(records), encoding="utf-8")
        sheet = self.root / "sheet.png"
        flagged = self.root / "qa_flagged_hanzi.json"
        cli.main(["qa-contact-sheet", "--strokes-json", str(path), "--output", str(sheet),
                  "--flagged-out", str(flagged)])
        self.assertEqual(read_json(flagged), list("空缩爆长非"))
        self.assertEqual(SampleStore(self.root).get_inventory()["qa_flagged_hanzi"], list("空缩爆长非"))
        with Image.open(sheet) as image:
            self.assertEqual(image.mode, "RGB")
            self.assertGreater(image.width, 500)
            self.assertLess(image.getextrema()[0][0], 60)

    def test_inventory_capture_and_selection(self):
        with patch.object(cli, "INVENTORY_PATH", self.root/"inventory.json"):
            cli.main(["inventory", "--include-appendix"])
        self.assertEqual(len(read_json(self.root/"inventory.json")["hanzi"]), 390)
        with patch("tools.capture_app.server.create_server") as factory:
            server = factory.return_value.__enter__.return_value
            server.server_address = "127.0.0.1", 8765
            cli.main(["capture", "--host", "127.0.0.1"])
            factory.assert_called_once_with("127.0.0.1", 8765)
            server.serve_forever.assert_called_once_with()
        self.assertEqual(cli._page_numbers("3,1,1"), {1, 3})
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            cli.main(["render", "--pages", "0"])

    def test_render_module(self):
        result = subprocess.run([sys.executable, "-m", "src.cli", "render", "--pages", "2", "--ruled",
                                 "--seed", "15", "--ink-style", "black", "--synthetic-bg", "--export-pbr",
                                 "--output-dir", str(self.root)], cwd=PROJECT_ROOT, capture_output=True,
                                timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = read_json(self.root / "report.json")
        self.assertEqual(report["page_count"], 1)
        self.assertGreater(report["timings_seconds"]["total"], 0)
        self.assertEqual(report["pages"][0]["page"], 2)
        self.assertGreater(report["coverage_stats"]["total_glyphs"], 0)
        for key, mode in (("flat", "RGB"), ("ink_rgba", "RGBA"), ("photo", "RGB"),
                          ("bump", "L"), ("roughness", "L")):
            path = Path(report["pages"][0]["paths"][key])
            self.assertEqual(path.stem, key + "_page_02")
            with Image.open(path) as image:
                self.assertEqual((image.mode, image.size), (mode, (2480, 3508)))
                image.verify()


class NotebookTests(IsolatedTests):
    @classmethod
    def setUpClass(cls):
        cls.notebook = read_json(PROJECT_ROOT/"colab/sdt_hanzi_generator.ipynb")
        cls.code = {cell["id"]: "".join(cell["source"]) for cell in cls.notebook["cells"]
                    if cell["cell_type"] == "code"}

    def test_format_and_cell_syntax(self):
        import nbformat

        nbformat.validate(self.notebook)
        self.assertEqual(self.notebook["nbformat"], 4)
        self.assertEqual(self.notebook["metadata"]["accelerator"], "GPU")
        for name, code in self.code.items():
            compile(code, name, "exec")
        self.assertEqual(self.code["qa"].strip(),
                         (PROJECT_ROOT/"src/stage4_ink/qa.py").read_text(encoding="utf-8").strip())

    def test_colab_input_decoder_and_round_trip(self):
        # Execute the portable cells unmodified, replacing only external I/O and the GPU.
        inventory = read_json(INVENTORY_PATH)
        uploaded = BytesIO()
        with zipfile.ZipFile(uploaded, "w") as z:
            z.writestr("inventory.json", INVENTORY_PATH.read_bytes())
            ref = Image.new("L", (256, 256), 255)
            ImageDraw.Draw(ref).line((14, 28, 197, 220), 0, width=7)
            png = BytesIO()
            ref.save(png, "PNG")
            for row in inventory["sdt_reference_hanzi"]:
                ch = row["glyph"]
                z.writestr(f"sdt_refs/{ord(ch):04X}_{ch}.png", png.getvalue())

        class Upload:
            @staticmethod
            def upload():
                return {"input.zip": uploaded.getvalue()}

        import io
        env = dict(np=np, json=json, zipfile=zipfile, io=io, files=Upload, INPUT_DIR="")
        with redirect_stdout(StringIO()):
            for cell in ("qa", "input", "decode", "generate", "package"):
                exec(self.code[cell], env)
        chars = env["chars"]
        self.assertEqual(len(chars), 390 if inventory["include_appendix"] else 384)
        self.assertEqual(env["reference_pixels"].shape, (20, 1, 64, 64))
        decode = env["decode_sequence"]
        eos = [0, 0, 0, 0, 1]
        for sequence, issue in [([eos], "empty"), ([[float("nan"), 0, 1, 0, 0], eos], "nonfinite"),
                                ([[.01, .01, 0, 1, 0], eos], "collapsed"),
                                ([[10, 100, 0, 1, 0], eos], "exploded"),
                                ([[1, 1, 1, 0, 0]], "missing-eos")]:
            self.assertEqual(decode(sequence, "字")[1], issue)
        self.assertEqual(stroke_issue("字", [[[0, 0], [1, 1]]*40]), "runaway")
        serial = 0

        def predict(indices):
            nonlocal serial
            sequences = []
            for _ in indices:
                serial += 1
                if serial == 1:
                    sequences.append([eos])
                else:
                    sequences.append([[1, serial/10000, 0, 1, 0], [-1, 1, 1, 0, 0],
                                      [1, 0, 0, 1, 0], eos, [200, 300, 0, 1, 0]])
            return sequences

        with redirect_stdout(StringIO()):
            samples, defects = env["generate"](chars, 24, predict)
        self.assertEqual(defects, {chars[0]: ["empty"]})
        self.assertTrue(all(len(variants) == 3 for variants in samples.values()))
        paths = samples[chars[0]][0]["strokes"]
        self.assertEqual([len(path) for path in paths], [2, 2])
        self.assertTrue(all(0 <= v <= 1 for path in paths for pt in path for v in pt))
        archive, sheet, flagged = env["package_results"](self.root, samples, defects, resolve_font(), {})
        self.assertEqual(flagged, [])
        self.assertTrue(sheet.is_file())
        with zipfile.ZipFile(archive) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(json.loads(z.read("data/qa_flagged_hanzi.json")), [])
            name = "data/user_samples/hanzi_strokes.json"
            z.extract(name, self.root)
        glyph = {"symbol_id": chars[0], "kind": "hanzi", "w": 50, "h": 50,
                 "font_size_px": 54, "x": 10, "y": 10}
        plan = StrokePlanner(self.root/"data/user_samples").plan_page(
            dict(page_index=0, width_px=100, height_px=100, glyphs=[glyph], structures=[]))
        self.assertEqual(plan["coverage_stats"]["sdt"], 1)
        self.assertEqual(len(plan["strokes"]), 2)


if __name__ == "__main__":
    unittest.main()
