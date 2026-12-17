"""Run against the Java export, with a fake USB device and isolated desktop data."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image

from src import adb_bridge as bridge, cli
from src.config import INVENTORY_PATH, PROJECT_ROOT
from src.stage2_strokes.planner import StrokePlanner
from src.stage3_perturb import perturb_layout
from src.stage4_ink.rasterizer import rasterize_page
from src.stage5_compose import compose_page
from src.storage import atomic_write, read_json, write_json
from tools.capture_app.samples import SampleStore, normalize

ANDROID = PROJECT_ROOT / "android_capture"
UID = "10246"
READY = (UID,) * 4
BOOT = ["shell", "am", "start", "-W", "-n", "com.handwriting.capture/.MainActivity"]
LAUNCH = ["shell", "am", "start", "-n", "com.handwriting.capture/.MainActivity"]
STOP = ["shell", "am", "force-stop", "com.handwriting.capture"]
POINTS = [[[12, 20, .1, 0], [92, 20, .9, 12]], [[12, 60, .5, 21], [92, 60, .5, 36]]]


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


class AdbTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.data = self.root / "desktop"
        self.tablet = self.root / "device"
        self.data.mkdir()
        self.tablet.mkdir()
        shutil.copyfile(INVENTORY_PATH, self.data / "inventory.json")
        self.samples = self.data / "user_samples"
        self.source = self.tablet / "user_samples"
        self.photos = self.tablet / "paper_photos"
        self.photos.mkdir()
        self.devices = "tablet\tdevice\n"
        self.commands = []
        self.pushes = {}
        self.stamps = {}
        self.apk = self.root / "debug.apk"
        self.apk.touch()
        self.directory_states = [READY]
        self.remote_files = []
        self.enterContext(patch.object(bridge, "DATA_DIR", self.data))
        self.run_mock = self.enterContext(patch.object(subprocess, "run", side_effect=self.fake_adb))
        self.log = self.enterContext(redirect_stdout(io.StringIO()))

    def fake_adb(self, cmd, **options):
        self.assertEqual(cmd[0], "adb")
        self.commands.append(cmd[1:])
        out = ""
        if cmd[1] == "devices":
            out = "List of devices attached\n" + self.devices
        else:
            self.assertEqual(cmd[1:3], ["-s", "tablet"])
            if cmd[3] == "shell":
                self.assertNotIn("mkdir", " ".join(cmd[4:]))
            if cmd[3] == "pull":
                src = self.tablet / Path(cmd[4]).name
                self.assertEqual(cmd[4], f"{bridge.REMOTE}/{src.name}")
                self.assertFalse(Path(cmd[5]).exists())
                self.assertNotIn(self.data, Path(cmd[5]).parents)
                shutil.copytree(src, cmd[5])
            elif cmd[3] == "push":
                self.pushes[cmd[5]] = Path(cmd[4]).read_bytes()
            elif cmd[3] == "shell" and "stat -c %u" in cmd[4]:
                self.assertIn("cmd package list packages -U --user current com.handwriting.capture", cmd[4])
                base = bridge.REMOTE
                self.assertIn(f"for d in {base} {base}/user_samples {base}/user_samples/sdt_refs "
                              f"{base}/paper_photos; do", cmd[4])
                owners = self.directory_states[0]
                if len(self.directory_states) > 1:
                    self.directory_states.pop(0)
                out = f"package:com.handwriting.capture uid:{UID}\n" + "\n".join(owners)
            elif cmd[3] == "shell" and cmd[4].startswith("find ") and "-print0" in cmd[4]:
                out = "".join(path + "\0" for path in self.remote_files)
            elif cmd[3] == "shell" and cmd[4].startswith("if [ -f "):
                out = next((str(stamp) for name, stamp in self.stamps.items() if name in cmd[4]), "missing")
        return subprocess.CompletedProcess(cmd, 0, out, "")

    def export(self):
        # Prefer this build's export. A checked-in JVM snapshot also supports Python-only machines.
        generated = ANDROID / "app/build/test-exports/user_samples"
        if generated.is_dir():
            shutil.copytree(generated, self.source)
        else:
            with zipfile.ZipFile(ANDROID / "fixtures/jvm-export.zip") as z:
                z.extractall(self.tablet)
        Image.new("RGB", (320, 440), "ivory").save(self.photos / "paper.jpg")

    def test_devices_and_authorization(self):
        for listing, error in [("", "No Android"), ("tablet\tunauthorized", "unauthorized"),
                               ("tablet\toffline", "offline"), ("a\tdevice\nb\tdevice", "--serial")]:
            self.devices = listing
            with self.subTest(listing=listing), self.assertRaisesRegex(OSError, error):
                bridge.device()
        self.devices = "tablet\tdevice"
        self.assertEqual(bridge.device(), "tablet")
        self.devices += "\nemulator-5554\tdevice"
        self.assertEqual(bridge.device("tablet"), "tablet")
        with self.assertRaisesRegex(OSError, "not found"):
            bridge.device("other")
        self.run_mock.side_effect = FileNotFoundError()
        with self.assertRaisesRegex(OSError, "platform-tools"):
            bridge.device()

    def test_install_launch_and_reverse_cli(self):
        apk = self.root / "capture build.apk"
        apk.write_bytes(b"mock")
        self.devices += "emulator\tdevice\n"
        write_json(self.data / "qa_flagged_hanzi.json", {"flagged_hanzi": ["甲", {"char": "乙"}]})
        cli.main(["adb-install", "--serial", "tablet", "--apk", str(apk)])
        commands = [row[2:] for row in self.commands[1:]]
        self.assertEqual(commands[0], ["install", "-r", str(apk)])
        self.assertIn("stat -c %u", commands[1][1])
        self.assertEqual(commands[2], STOP)
        self.assertEqual(commands[3][0], "push")
        self.assertNotIn(BOOT, commands)
        for name in ("inventory.json", "qa_flagged_hanzi.json"):
            remote = bridge.REMOTE + "/" + name
            self.assertIn(["push", str(self.data / name), remote + ".tmp"], commands)
            self.assertIn(["shell", f"mv -f {remote}.tmp {remote}"], commands)
        self.assertEqual(commands[-1], LAUNCH)
        cli.main(["adb-reverse", "--serial", "tablet", "--port", "8888"])
        self.assertEqual(self.commands[-1], ["-s", "tablet", "reverse", "tcp:8888", "tcp:8888"])
        self.assertIn("http://127.0.0.1:8888/", self.log.getvalue())

    def test_fresh_install_waits_for_app_dirs_before_seeding_samples(self):
        self.directory_states = [("missing",) * 4, (UID, UID, "missing", UID), READY]
        web = SampleStore(self.data)
        web.save_symbol({"symbol_id": "=", "strokes": POINTS})
        web.save_hanzi({"char": "一", "strokes": [POINTS[1]]}, reference=True)
        with patch.object(bridge.time, "sleep") as sleep:
            bridge.install(self.apk)
        commands = [row[2:] for row in self.commands[1:]]
        check = commands[1]
        self.assertIn("stat -c %u", check[1])
        self.assertEqual(commands[:6], [["install", "-r", str(self.apk)], check, BOOT, check, check, STOP])
        sleep.assert_called_once()
        self.assertEqual(commands[6][0], "push")
        self.assertEqual(commands[-1], LAUNCH)
        for name in ("inventory.json", "user_samples/math_symbols.json", "user_samples/sdt_refs/4E00_一.png",
                     "user_samples/sdt_refs/manifest.json"):
            self.assertIn(f"{bridge.REMOTE}/{name}.tmp", self.pushes)

    def test_install_repairs_empty_shell_dirs_even_with_no_launch(self):
        self.directory_states = [("2000",) * 4, READY]
        self.remote_files = [f"{bridge.REMOTE}/inventory.json", f"{bridge.REMOTE}/qa_flagged_hanzi.json"]
        bridge.install(self.apk, no_launch=True)
        commands = [row[2:] for row in self.commands[1:]]
        self.assertEqual(commands[2:8], [
            ["shell", f"find {bridge.REMOTE} ! -type d -print0"],
            ["shell", "rm", "-f", *self.remote_files],
            ["shell", f"find {bridge.REMOTE} -depth -type d -exec rmdir {{}} +"],
            BOOT, commands[1], STOP,
        ])
        self.assertEqual(commands[8][0], "push")
        self.assertNotIn(LAUNCH, commands)

    def test_install_repairs_only_shell_owned_subtree(self):
        self.directory_states = [(UID, UID, "2000", UID), READY]
        bridge.install(self.apk)
        refs = f"{bridge.REMOTE}/user_samples/sdt_refs"
        commands = [row[2:] for row in self.commands[1:]]
        self.assertEqual(commands[2:5], [
            ["shell", f"find {refs} ! -type d -print0"],
            ["shell", f"find {refs} -depth -type d -exec rmdir {{}} +"],
            BOOT,
        ])

    def test_install_refuses_to_remove_shell_dirs_containing_any_capture(self):
        for name in ("user_samples/math_symbols.json", "user_samples/sdt_refs/4E00_一.png",
                     "paper_photos/paper.jpg", "user_samples/.pending.tmp", "user_samples/inventory.json"):
            with self.subTest(name=name):
                self.commands.clear()
                self.directory_states = [("2000",) * 4]
                self.remote_files = [f"{bridge.REMOTE}/inventory.json", f"{bridge.REMOTE}/{name}"]
                with self.assertRaisesRegex(OSError, "shell-owned.*adb pull") as error:
                    bridge.install(self.apk)
                self.assertIn(name, str(error.exception))
                self.assertEqual(self.commands[3:], [
                    ["-s", "tablet", "shell", f"find {bridge.REMOTE} ! -type d -print0"]])
                self.assertFalse(self.pushes)

    def test_install_checks_both_shell_subtrees_before_removing_either(self):
        self.directory_states = [(UID, "2000", "2000", "2000")]
        self.remote_files = [f"{bridge.REMOTE}/paper_photos/paper.jpg"]
        with self.assertRaisesRegex(OSError, "paper.jpg"):
            bridge.install(self.apk)
        roots = f"{bridge.REMOTE}/user_samples {bridge.REMOTE}/paper_photos"
        self.assertEqual(self.commands[3:], [["-s", "tablet", "shell", f"find {roots} ! -type d -print0"]])

    def test_install_stops_after_bootstrap_timeout_without_pushing(self):
        self.directory_states = [(UID, UID, UID, "missing"), (UID, UID, UID, "2000")]
        with patch.object(bridge, "time") as clock:
            clock.monotonic.side_effect = [0, 0, 4, 5]
            with self.assertRaisesRegex(OSError, "Timed out.*paper_photos"):
                bridge.install(self.apk)
        timeouts = [call.kwargs["timeout"] for call in self.run_mock.call_args_list
                    if "stat -c %u" in call.args[0][-1]]
        self.assertEqual(timeouts[1:], [5, 1])
        self.assertEqual([row[2:] for row in self.commands if "am" in row], [BOOT, STOP])
        self.assertFalse(self.pushes)

    def test_install_refuses_unrelated_app_uid(self):
        self.directory_states = [(UID, "10247", UID, UID)]
        with self.assertRaisesRegex(OSError, "user_samples.*10247"):
            bridge.install(self.apk)
        self.assertEqual(len(self.commands), 3)
        self.assertFalse(self.pushes)

    def test_install_protects_newer_tablet_samples(self):
        self.export()
        shutil.copytree(self.source, self.samples)
        self.stamps = {"math_symbols.json": 9999999999, "manifest.json": 9999999999,
                       "hanzi_override.json": 1}
        cli.main(["adb-install", "--apk", str(self.apk), "--no-launch"])
        self.assertEqual([row[2:] for row in self.commands if "am" in row], [STOP])
        pushed = [Path(cmd[3]).name for cmd in self.commands if "push" in cmd]
        self.assertEqual(pushed, ["inventory.json", "hanzi_override.json"])

    def test_install_merges_independent_edits_even_if_tablet_file_is_older(self):
        self.export()
        web = SampleStore(self.data)
        web.save_symbol({"symbol_id": "=", "strokes": POINTS})
        before = snapshot(self.data)
        self.stamps = {"math_symbols.json": 1}
        bridge.install(self.apk)
        payload = json.loads(self.pushes[bridge.REMOTE + "/user_samples/math_symbols.json.tmp"])
        self.assertEqual(payload["="], read_json(self.source / bridge.MATH)["="] +
                         read_json(self.samples / bridge.MATH)["="])
        self.assertEqual(snapshot(self.data), before)

    def test_reference_png_and_manifest_follow_same_timestamp(self):
        self.export()
        web = SampleStore(self.data)
        web.save_hanzi({"char": "一", "strokes": [POINTS[1]]}, reference=True)
        image = self.samples / "sdt_refs/4E00_一.png"
        tablet = self.source / "sdt_refs/4E00_一.png"
        old = image.read_bytes()
        self.assertNotEqual(old, tablet.read_bytes())
        manifest = read_json(web.refs)
        manifest["一"]["created_at"] = "2070-01-01T00:00:00+00:00"
        write_json(web.refs, manifest)
        bridge.sync()
        self.assertEqual(image.read_bytes(), old)
        merged = read_json(web.refs)
        self.assertEqual(merged["一"], manifest["一"])
        merged["一"]["created_at"] = "2000-01-01T00:00:00+00:00"
        write_json(web.refs, merged)
        bridge.sync()
        self.assertEqual(image.read_bytes(), tablet.read_bytes())
        self.assertEqual(read_json(web.refs), read_json(self.source / bridge.MANIFEST))

    def test_dry_run_and_idempotent_merge(self):
        self.export()
        store = SampleStore(self.data)
        old = store.save_symbol({"symbol_id": "=", "strokes": POINTS})["variants"][0]
        store.save_hanzi({"char": "甲", "strokes": POINTS}, reference=False)
        local = read_json(self.source / "hanzi_override.json")["矩"]
        local["created_at"] = "2070-01-01T00:00:00+00:00"
        write_json(store.overrides, {"甲": local, "矩": local})
        model = {"甲": [{"strokes": [[[0, .5, .8], [1, .5, .7]]]}]}
        write_json(self.samples / "hanzi_strokes.json", model)
        write_json(self.source / "hanzi_strokes.json", {"甲": [], "乙": []})
        before = snapshot(self.data)
        cli.main(["adb-sync", "--dry-run"])
        self.assertEqual(snapshot(self.data), before)
        self.assertIn("Math symbols 1/84, variants 2, SDT refs 20/20, overrides 2, paper photos 1",
                      self.log.getvalue())
        self.assertIn("python -m src.cli render --seed 42", self.log.getvalue())
        self.assertFalse(Path(self.commands[-1][-1]).exists())
        counts = bridge.sync()
        after = snapshot(self.data)
        self.assertEqual(counts, dict(math_symbols=1, variants=2, sdt_refs=20, overrides=2, paper_photos=1))
        self.assertEqual(read_json(store.symbols)["="][0], old)
        self.assertEqual(read_json(store.overrides)["矩"], local)
        self.assertEqual(read_json(self.samples / "hanzi_strokes.json"), {**model, "乙": []})
        self.assertEqual(bridge.sync(), counts)
        self.assertEqual(snapshot(self.data), after)
        self.assertIn("Updated 0 files", self.log.getvalue())

    def test_java_export_through_pipeline_and_colab_reader(self):
        self.export()
        self.assertEqual((ANDROID / "app/src/main/assets/inventory.json").read_bytes(),
                         INVENTORY_PATH.read_bytes())
        bridge.sync()
        saved = SampleStore(self.data).get_samples()
        variant = saved["math_symbols"]["="][0]
        expected = normalize(POINTS)
        for key in ("strokes", "raw_bbox"):
            self.assertEqual(variant[key], expected[key])
        self.assertEqual(set(variant), set(expected) | {"variant_id"})
        self.assertEqual(set(saved["hanzi_override"]["矩"]), set(expected))
        self.assertEqual(set(saved["sdt_refs"]["一"]), set(expected) | {"png"})
        self.assertEqual(saved["sdt_refs"]["一"]["png"], "4E00_一.png")
        self.assertEqual(snapshot(self.source), snapshot(self.samples))
        with Image.open(self.samples / "sdt_refs/4E00_一.png") as im:
            self.assertEqual((im.mode, im.size), ("L", (256, 256)))
            pixels = np.asarray(im)
            self.assertLess(pixels[128, 128], 32)
            self.assertGreater((pixels[:, 203] < 128).sum(), (pixels[:, 52] < 128).sum())
            self.assertTrue(32 <= np.nonzero(pixels < 255)[1].min() <= 43)
        glyphs = [dict(kind=kind, text=ch, symbol_id=ch, x=x, y=40, w=72, h=68,
                       font_size_px=84, id=ch, ast_role="none", line_id=0, block_kind="paragraph",
                       baseline_y=108, eq_id=None) for kind, ch, x in [("math", "=", 20), ("hanzi", "矩", 140)]]
        page = dict(page_index=0, width_px=248, height_px=350, glyphs=glyphs, structures=[])
        page = perturb_layout({"pages": [page]}, seed=42)["pages"][0]
        plan = StrokePlanner(self.samples).plan_page(page)
        self.assertEqual(plan["coverage_stats"]["user_samples"], 2)
        self.assertEqual(plan["fallback_glyphs"], [])
        self.assertEqual([row["source"] for row in plan["strokes"]], ["math_symbols"]*2 + ["hanzi_override"]*2)
        self.assertEqual([p[2] for p in plan["strokes"][0]["points"]], [.1, .9])
        ink = rasterize_page(plan).albedo
        self.assertIsNotNone(ink.crop((0, 0, 120, 350)).getbbox())
        self.assertIsNotNone(ink.crop((120, 0, 248, 350)).getbbox())
        photo, info = compose_page(ink, paper_photos_dir=self.data / "paper_photos", return_info=True)
        self.assertEqual((photo.size, info["mode"]), ((320, 440), "photo"))
        notebook = read_json(PROJECT_ROOT / "colab/sdt_hanzi_generator.ipynb")
        source = next(c["source"] for c in notebook["cells"] if c["id"] == "input")
        env = dict(np=np, Image=Image, io=io, json=json, Path=Path, zipfile=zipfile, INPUT_DIR=str(self.data))
        exec("".join(source), env)
        self.assertEqual(env["reference_pixels"].shape, (20, 1, 64, 64))

    def test_invalid_json_or_capture_never_commits(self):
        self.export()
        valid = read_json(self.source / bridge.MATH)["="][0]
        bad_records = [dict(valid, strokes=[[[0, 0, .5]]]), dict(valid, created_at="yesterday"),
                       dict(valid, raw_bbox={}), dict(valid, strokes=[[[0, .5, 1.1, 0]]]),
                       dict(valid, strokes=[[[0, 1.1, .5, 0]]]), dict(valid, variant_id="x")]
        cases = [(bridge.MATH, {"=": [bad]}) for bad in bad_records]
        cases += [(bridge.OVERRIDES, {"ab": valid}), (bridge.MANIFEST, {"一": dict(valid, png="../test.png")}),
                  (bridge.GENERATED, {"矩": [{"strokes": [[]]}]}), ("unknown.json", {}), (bridge.MATH, None)]
        before = snapshot(self.data)
        for name, value in cases:
            path = self.source / name
            old = path.read_bytes() if path.exists() else None
            if value is None:
                path.write_text('{"=":', encoding="utf8")
            else:
                write_json(path, value)
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                bridge.sync()
            self.assertEqual(snapshot(self.data), before)
            if old is None:
                path.unlink()
            else:
                path.write_bytes(old)

    def test_png_and_photo_validation_before_commit(self):
        self.export()
        path = self.source / "sdt_refs/4E00_一.png"
        good = path.read_bytes()
        before = snapshot(self.data)
        for image in (None, Image.new("L", (32, 32)), Image.new("RGB", (256, 256)),
                      Image.new("L", (256, 256), 255)):
            if image is None:
                path.write_bytes(good[:64])
            else:
                image.save(path)
            with self.assertRaisesRegex(ValueError, "Invalid image"):
                bridge.sync()
            self.assertEqual(snapshot(self.data), before)
        path.write_bytes(good)
        (self.photos / "paper.jpg").write_bytes(b"not a JPEG")
        with self.assertRaisesRegex(ValueError, "Invalid image"):
            bridge.sync()
        self.assertEqual(snapshot(self.data), before)

    def test_id_conflict_and_write_failure_leave_original_files(self):
        self.export()
        old = read_json(self.source / bridge.MATH)
        conflict = deepcopy(old)
        conflict["="][0]["strokes"][0][0][2] = .5
        write_json(self.samples / bridge.MATH, conflict)
        before = snapshot(self.data)
        with self.assertRaisesRegex(ValueError, "Conflicting variant_id"):
            bridge.sync()
        self.assertEqual(snapshot(self.data), before)
        conflict["="][0]["variant_id"] = "1" * 32
        write_json(self.samples / bridge.MATH, conflict)
        before = snapshot(self.data)

        def fail_manifest(path, content):
            if path.name == "manifest.json":
                raise OSError("disk full")
            atomic_write(path, content)

        with patch.object(bridge, "atomic_write", side_effect=fail_manifest), self.assertRaises(OSError):
            bridge.sync()
        self.assertEqual(snapshot(self.data), before)


if __name__ == "__main__":
    unittest.main()
