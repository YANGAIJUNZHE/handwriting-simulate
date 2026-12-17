"""Measured paper, line placement, footer strokes and registered camera exposure."""

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.config import PAPER_PHOTOS_DIR, USER_SAMPLES_DIR
from src.stage1_layout.extractor import extract_layout
from src.stage2_strokes import StrokePlanner
from src.stage3_perturb import perturb_layout
from src.stage4_ink import rasterize_page
from src.stage5_compose import analyze_stationery, compose_page, find_stationery
from src.storage import read_json, write_json


REAL = PAPER_PHOTOS_DIR / "20261213T145857009746Z_0deb16bafb4c.jpg"


def stationery(angle=0, *, footer=True, blue=False):
    frame = np.full((1140, 800, 3), 232, np.uint8)
    color = (180, 65, 30) if blue else (42, 55, 190)
    cv2.circle(frame, (220, 92), 44, color, 3)
    for i in range(23):
        y = 160 + 40*i
        cv2.line(frame, (80, y), (720, y), color, 7 if i in (0, 22) else 1, cv2.LINE_AA)
    if footer:
        for x in (585, 650):
            cv2.rectangle(frame, (x, 1053), (x+13, 1067), color, 2)
    transform = cv2.getRotationMatrix2D((400, 570), angle, 1)
    return cv2.warpAffine(frame, transform, (800, 1140), borderMode=cv2.BORDER_REPLICATE)


class DetectionTests(unittest.TestCase):
    def test_coloured_grid_at_both_tilts(self):
        for angle in (-2, 0, 2):
            with self.subTest(angle=angle):
                geom = analyze_stationery(stationery(angle, blue=angle < 0))
                self.assertTrue(geom.full_bleed)
                self.assertEqual(geom.writing_rows, 22)
                self.assertEqual(len(geom.rule_lines_y_frac), 21)
                self.assertAlmostEqual(geom.top_bar_y_frac*1140, 160, delta=2)
                self.assertAlmostEqual(geom.bottom_bar_y_frac*1140, 1040, delta=2)
                np.testing.assert_allclose(np.array(geom.rule_lines_y_frac)*1140,
                                           np.arange(200, 1040, 40), atol=2)
                transform = cv2.getRotationMatrix2D((400, 570), angle, 1)
                self.assertAlmostEqual(geom.left_x_frac*800, (transform @ [80, 160, 1])[0], delta=6)
                self.assertAlmostEqual(geom.right_x_frac*800, (transform @ [720, 160, 1])[0], delta=6)
                np.testing.assert_allclose([geom.page_num_x_frac*800, geom.page_num_y_frac*1140],
                                           transform @ [624, 1060, 1], atol=2)
                self.assertAlmostEqual(geom.page_num_height_frac*1140, 17, delta=3)

    def test_plain_desk_and_missing_slot(self):
        blank = np.full((1140, 800, 3), 239, np.uint8)
        self.assertIsNone(analyze_stationery(blank))
        for y in range(160, 1041, 40):
            cv2.line(blank, (80, y), (720, y), (0, 0, 200))
        self.assertIsNone(analyze_stationery(blank))
        desk = cv2.copyMakeBorder(stationery(footer=False), 50, 50, 50, 50,
                                  cv2.BORDER_CONSTANT, value=(40, 50, 60))
        geom = analyze_stationery(desk)
        self.assertFalse(geom.full_bleed)
        self.assertIsNone(geom.page_num_x_frac)

    @unittest.skipUnless(REAL.is_file(), "SCU photo is optional")
    def test_scu_photo(self):
        geom = analyze_stationery(REAL)
        self.assertTrue(geom.full_bleed)
        self.assertEqual(geom.writing_rows, 22)
        self.assertEqual(len(geom.rule_lines_y_frac), 21)
        self.assertAlmostEqual(geom.top_bar_y_frac*3380, 523, delta=3)
        self.assertAlmostEqual(geom.bottom_bar_y_frac*3380, 3101, delta=3)
        self.assertAlmostEqual(geom.left_x_frac*2392, 251, delta=4)
        self.assertAlmostEqual(geom.right_x_frac*2392, 2135, delta=4)
        self.assertAlmostEqual(geom.rule_spacing_mm, 10.28, delta=.04)
        self.assertAlmostEqual(geom.page_num_x_frac*2392, 1866, delta=3)
        self.assertAlmostEqual(geom.page_num_y_frac*3380, 3153, delta=3)
        self.assertAlmostEqual(geom.page_num_height_frac*3380, 41, delta=4)
        # Verify actual red pixels at each sampled point, including the bends.
        with Image.open(REAL) as im:
            red, green, blue = np.asarray(im.convert("RGB"), np.int16).transpose(2, 0, 1)
        chroma = red - np.maximum(green, blue)
        for curve in geom.profiles[1:-1]:
            for x, y in curve:
                u, v = round(x*2392), round(y*3380)
                self.assertGreater(chroma[v-2:v+3, u-4:u+5].max(), 16)


class GridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geom = analyze_stationery(REAL if REAL.is_file() else stationery())
        cls.doc = extract_layout(stationery=cls.geom)
        cls.changed = perturb_layout(cls.doc, seed=42)

    def test_body_and_number_bounds(self):
        g = self.geom
        for doc in (self.doc, self.changed):
            total = 0
            for page in doc["pages"]:
                h, w = page["height_px"], page["width_px"]
                digits = []
                for obj in page["glyphs"] + page["structures"] + page["equations"]:
                    if obj.get("block_kind") == "page_number":
                        digits.append(obj["text"])
                        self.assertLess(abs((obj["x"]+obj["w"]/2)/w-g.page_num_x_frac),
                                        g.page_num_width_frac/2)
                        self.assertAlmostEqual((obj["y"]+obj["h"]/2)/h, g.page_num_y_frac)
                        continue
                    self.assertGreater(obj["y"]/h, max(y for x, y in g.profiles[0])+g.top_bar_height_frac/2)
                    self.assertLess((obj["y"]+obj["h"])/h,
                                    min(y for x, y in g.profiles[-1])-g.bottom_bar_height_frac/2)
                total += len(page["glyphs"]) - len(digits)
                self.assertEqual("".join(digits), str(page["page_index"]+1))
            self.assertEqual(total, 3983)

    def test_prose_tracks_local_rule_and_lines_clear_each_other(self):
        errors, kinds = [], set()
        for page in self.changed["pages"]:
            active = []
            for obj in sorted(page["glyphs"], key=lambda o: o["y"]):
                active = [a for a in active if a["y"]+a["h"] > obj["y"]]
                for a in active:
                    if a["line_id"] != obj["line_id"]:
                        self.assertFalse(a["x"] < obj["x"]+obj["w"] and obj["x"] < a["x"]+a["w"],
                                         (a["id"], obj["id"]))
                active.append(obj)
                if obj["ast_role"] != "none" or obj["block_kind"] in ("page_number", "table_cell"):
                    continue
                kinds.add(obj["block_kind"])
                x = obj["x"] + obj["w"]/2
                y = obj["baseline_y"]
                rules = [np.interp(x, *zip(*curve)) for curve in page["stationery_profiles"]]
                errors.append(min(rules, key=lambda ry: abs(ry-y)) - y)
        self.assertTrue({"title", "h2", "h3", "paragraph", "list_item", "caption"} <= kinds)
        self.assertGreater(min(errors), 2)
        self.assertTrue(5 <= np.mean(errors) <= 14)
        self.assertLess(np.percentile(errors, 95), 16)

    def test_raster_has_no_stray_ink_in_header_or_footer(self):
        planner = StrokePlanner(seed=42)
        g = self.geom
        for page in self.changed["pages"]:
            plan = planner.plan_page(page)
            ink = np.asarray(rasterize_page(plan, seed=42).albedo)[:, :, 3]
            h, w = ink.shape
            top = max(y for x, y in g.profiles[0])+g.top_bar_height_frac/2
            bottom = min(y for x, y in g.profiles[-1])-g.bottom_bar_height_frac/2
            self.assertFalse(ink[:int(np.ceil(h*top))].any())
            y0 = int(h*bottom)
            ys, xs = np.nonzero(ink[y0:])
            self.assertGreater(len(xs), 20)
            self.assertLess(np.max(abs(xs/w-g.page_num_x_frac)), g.page_num_width_frac/2)
            self.assertLess(np.max(abs((ys+y0)/h-g.page_num_y_frac)), g.page_num_height_frac/2+.001)

    def test_number_uses_capture_then_builtin_fallback(self):
        page = self.changed["pages"][0]
        footer = [o for o in page["glyphs"] if o["block_kind"] == "page_number"]
        single = dict(page, glyphs=footer, structures=[])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            plan = StrokePlanner(path).plan_page(single)
            self.assertEqual({s["source"] for s in plan["strokes"]}, {"builtin_math"})
            real = read_json(USER_SAMPLES_DIR / "math_symbols.json", default={})
            fallback = [{"strokes": [[[.3, .2, .5], [.5, .7, .9]]]}]
            write_json(path/"math_symbols.json", {"1": real.get("1", fallback)})
            plan = StrokePlanner(path).plan_page(single)
            self.assertEqual({s["source"] for s in plan["strokes"]}, {"math_symbols"})


class ExposureTests(unittest.TestCase):
    def test_registration_blending_and_variation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (800, 1140), "ivory").save(root/"blank.jpg")
            Image.fromarray(stationery()[:, :, ::-1]).save(root/"grid.png")
            path, geometry = find_stationery(root)
            self.assertEqual(path.name, "grid.png")
            ink = Image.new("RGBA", (800, 1140))
            ImageDraw.Draw(ink).rectangle((376, 374, 424, 426), fill=(25, 36, 59, 255))
            opts = dict(photo_path=path, stationery=geometry, paper_photos_dir=root)
            photo, info = compose_page(ink, return_info=True, **opts)
            self.assertEqual(info["mode"], "stationery")
            self.assertEqual(info["corners"], [[0, 0], [800, 0], [800, 1140], [0, 1140]])
            self.assertEqual(photo.tobytes(), compose_page(ink, **opts).tobytes())
            self.assertNotEqual(photo.tobytes(), compose_page(ink, page_index=1, **opts).tobytes())
            pixels = np.asarray(photo)
            self.assertGreater(pixels[[0, -1]].min(), 195)
            self.assertGreater(pixels[:, [0, -1]].min(), 195)
            self.assertLess(pixels[390:410, 398:402].max(), 65)
            # A red rule crossing the ink still absorbs more blue light.
            self.assertLess(pixels[393:407, 400, 2].min(), pixels[412, 400, 2]-15)
            _, info = compose_page(ink, photo_path=path, stationery_fit=False, return_info=True)
            self.assertEqual(info["mode"], "photo")
