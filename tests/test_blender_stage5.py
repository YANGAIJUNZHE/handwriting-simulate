"""Blender bridge tests. Set RUN_BLENDER_TESTS=1 for a real CPU render."""

from contextlib import redirect_stderr
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from src import cli
from src.config import COURSE_ESSAY_MD, PAPER_PHOTOS_DIR
from src.stage5_compose import analyze_stationery, blender
from src.storage import read_json, write_json
from tests.test_stationery import stationery


class MaterialTests(unittest.TestCase):
    def test_lamp_removed_without_shifting_print_or_losing_paper_detail(self):
        image = stationery(angle=.6)[:, :, ::-1]
        # Two calibrated bars, a footer, nonuniform illumination and a dark rim.
        image[410:412, 40:45] = 208
        lamp = np.linspace(1.04, .69, len(image))[:, None, None]
        lit = (image*lamp).astype(np.uint8)
        lit[:6, :2] = 0
        recovered = np.asarray(blender.stationery_albedo(lit))
        self.assertEqual(recovered.shape, lit.shape)
        self.assertGreater(lit[40, 400, 1].item() - lit[-40, 400, 1].item(), 60)
        self.assertLess(abs(int(recovered[40, 400, 1])-int(recovered[-40, 400, 1])), 7)
        self.assertGreater(recovered[0, 0, 1], 215)
        self.assertGreater(int(recovered[408, 42, 1])-int(recovered[410, 42, 1]), 15)
        self.assertLess(recovered[160, 400, 1], 70)
        self.assertGreater(recovered[160, 400, 0], 170)
        before = analyze_stationery(lit[:, :, ::-1])
        after = analyze_stationery(recovered[:, :, ::-1])
        self.assertEqual(after.writing_rows, 22)
        np.testing.assert_allclose(after.rule_lines_y_frac, before.rule_lines_y_frac, atol=.001)
        self.assertAlmostEqual(after.page_num_x_frac, before.page_num_x_frac, delta=.002)
        with self.assertRaisesRegex(ValueError, "neutral paper"):
            blender.stationery_albedo(np.zeros_like(lit))

    def test_wood_grain_is_directional_and_repeatable(self):
        grain = np.asarray(blender.desk_grain(17, 400, 500))
        np.testing.assert_array_equal(grain, blender.desk_grain(17, 400, 500))
        self.assertFalse(np.array_equal(grain, blender.desk_grain(18, 400, 500)))
        vertical, horizontal = np.gradient(grain.astype(float))
        self.assertGreater(vertical.std(), horizontal.std()*1.5)


class BridgeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.root = Path(self.enterContext(temp)) / "稿纸 测试"
        self.root.mkdir()
        self.source = self.root / blender.SCU_PHOTO
        Image.fromarray(stationery()[:, :, ::-1]).save(self.source, quality=98)
        self.arguments = ["render", "--renderer", "blender", "--style", "course_essay",
                          "--paper-photos", str(self.root), "--output-dir", str(self.root),
                          "--blender-bin", sys.executable]

    def test_source_pinned_and_desk_photo_rejected(self):
        Image.fromarray(stationery()[:, :, ::-1]).save(self.root / "0.png")
        self.assertEqual(blender.blender_stationery(self.root)[0], self.source)
        bordered = cv2.copyMakeBorder(stationery(), 64, 64, 64, 64, cv2.BORDER_CONSTANT)
        Image.fromarray(bordered[:, :, ::-1]).save(self.source)
        with self.assertRaisesRegex(ValueError, "full-bleed"):
            blender.blender_stationery(self.root)

    def test_invalid_options_and_missing_executable_fail_early(self):
        for flags in (["--synthetic-bg"], ["--no-stationery-fit"], ["--samples", "0"],
                      ["--photo-height", "-1"], ["--blender-bin", str(self.root/"missing")]):
            with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                cli.main(self.arguments + flags)
        with patch.dict(os.environ, BLENDER_BIN=sys.executable):
            self.assertEqual(blender.resolve_blender(), Path(sys.executable).resolve())
            with self.assertRaisesRegex(FileNotFoundError, "--blender-bin"):
                blender.resolve_blender(self.root / "missing")

    def test_cli_automatic_pbr_and_nonconsecutive_batch(self):
        def fake_run(command, *, cwd, **kwargs):
            self.assertEqual(command[1:5], ["--background", "--factory-startup", "--python-exit-code", "1"])
            self.assertEqual(Path(command[-3]), blender.SCENE_SCRIPT.resolve())
            manifest = read_json(Path(command[-1]))
            self.assertEqual([page["number"] for page in manifest["pages"]], [1, 3])
            self.assertEqual((manifest["seed"], manifest["device"], manifest["samples"],
                              manifest["height"]), (19, "cpu", 2, 512))
            for name in ("stationery", "wood"):
                self.assertTrue(Path(manifest[name]).is_file())
            metadata = {}
            for page in manifest["pages"]:
                for key, mode in [("ink_rgba", "RGBA"), ("bump", "L"), ("roughness", "L")]:
                    path = Path(page[key])
                    self.assertTrue(path.is_absolute())
                    with Image.open(path) as image:
                        self.assertEqual((image.size, image.mode), ((320, 448), mode))
                n = page["number"]
                Image.new("RGB", (362, 512), "ivory").save(cwd / f"{n}.png")
                metadata[n] = dict(size_px=[362, 512], render_seconds=.1)
            self.assertTrue(manifest["save_blend"])
            (cwd/"scene.blend").write_bytes(b"packed")
            write_json(cwd/"result.json", dict(version="4.5", device="CPU", pages=metadata))
            return subprocess.CompletedProcess(command, 0, stdout=b"")

        pages = [dict(page_index=i, width_px=320, height_px=448, rule_lines_y=[],
                      strokes=[], fallback_glyphs=[], coverage_stats={"structures": {}})
                 for i in range(3)]
        doc = dict(pages=pages, layout={"ruled_paper": True})
        with (patch("src.stage1_layout.extractor.extract_layout", return_value=doc) as layout,
              patch("src.stage3_perturb.perturb_layout", return_value=doc),
              patch("src.stage2_strokes.StrokePlanner") as planner,
              patch("src.stage5_compose.compose_page", side_effect=AssertionError("2D path")),
              patch.object(blender, "desk_grain", return_value=Image.new("L", (128, 160))),
              patch.object(subprocess, "run", side_effect=fake_run) as launch):
            planner.return_value.plan_page.side_effect = lambda page: page
            cli.main(self.arguments + ["--pages", "3,1", "--seed", "19", "--samples", "2",
                                       "--photo-height", "512", "--device", "cpu", "--save-blend"])
        launch.assert_called_once()
        self.assertEqual(layout.call_args.kwargs["stationery"].writing_rows, 22)
        self.assertEqual(planner.return_value.plan_page.call_count, 3)
        report = read_json(self.root/"report.json")
        self.assertTrue(report["export_pbr"])
        self.assertEqual(report["renderer"], "blender")
        self.assertEqual([p["page"] for p in report["pages"]], [1, 3])
        self.assertEqual(Path(report["blender"]["blend"]).read_bytes(), b"packed")
        self.assertTrue((self.root/"overview.jpg").is_file())
        self.assertFalse(list(self.root.glob(".cycles-*")))
        for page in report["pages"]:
            self.assertEqual(page["background"]["mode"], "blender")
            with Image.open(page["paths"]["photo"]) as photo:
                self.assertEqual((photo.format, photo.size), ("JPEG", (362, 512)))

    def test_blender_failure_cannot_pass_using_old_output(self):
        old = self.root/"photo_page_01.jpg"
        old.write_bytes(b"previous")
        page = {"page": 1, "paths": dict.fromkeys(("ink_rgba", "bump", "roughness"), "sample.png")}
        with (patch.object(blender, "desk_grain", return_value=Image.new("L", (4, 4))),
              patch.object(subprocess, "run", return_value=subprocess.CompletedProcess(
                  [], 1, stderr=b"Cycles device unavailable")),
              self.assertRaisesRegex(OSError, "Cycles device unavailable")):
            blender.render_document([page], self.root, source=self.source, executable=sys.executable,
                                    seed=0, samples=1, height=512, device="optix", save_blend=False)
        self.assertEqual(old.read_bytes(), b"previous")
        self.assertFalse(list(self.root.glob(".cycles-*")))

    @unittest.skipUnless(os.environ.get("RUN_BLENDER_TESTS") == "1", "opt-in Blender integration")
    def test_real_course_essay_cpu(self):
        cli.main(["render", "--renderer", "blender", "--paper", str(COURSE_ESSAY_MD),
                  "--style", "course_essay", "--ruled", "--ink-style", "blue-black",
                  "--device", "cpu", "--samples", "3", "--photo-height", "800", "--pages", "2",
                  "--output-dir", str(self.root), "--save-blend"])
        report = read_json(self.root/"report.json")
        self.assertEqual(report["blender"]["device"], "CPU")
        self.assertGreater((self.root/"page_02.blend").stat().st_size, 1000000)
        info = report["pages"][0]["background"]
        self.assertEqual(Path(info["source"]), PAPER_PHOTOS_DIR / blender.SCU_PHOTO)
        corners = np.array(info["corners"], np.float32)
        self.assertTrue(((corners > 0) & (corners < info["size_px"])).all())
        self.assertGreater(cv2.contourArea(corners)/np.prod(info["size_px"]), .8)
        with Image.open(self.root/"photo_page_02.jpg") as image:
            self.assertEqual(list(image.size), info["size_px"])
            rgb = np.asarray(image).astype(float)
        self.assertGreater((rgb[:9, :, 0]-rgb[:9, :, 2]).mean(), 35)  # warm wood
        self.assertGreater(rgb[230:610, 90:470].mean(), 160)
        self.assertGreater((rgb[230:610, 90:470, 0] < 135).sum(), 500)  # handwriting
        red = rgb[:, :, 0]-rgb[:, :, 1] > 95
        self.assertGreater(red[60:175].sum(), 500)  # logo
        self.assertGreater(red[680:760].sum(), 200)  # lower bar
