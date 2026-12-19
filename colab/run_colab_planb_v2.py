"""Windows host runner for Plan B V2."""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import run_colab_planb as old

from PIL import Image
from src.stage3_perturb.learned_rhythm import validate_model

CLI = old.CLI
CACHE = old.CACHE
PAPER = old.PAPER
INVENTORY = old.INVENTORY
PRESSURE = old.PRESSURE

REMOTE = HERE / "run_planb_v2_remote.py"
RESULTS = HERE / "planb_v2_results"
OUT = ROOT / "output/rendered_planb_v2"

LAYOUT = CACHE / "casia_layout_model.json"

DB = "casia_hanzi_strokes.json"
QA = "casia_v2_qa_grid.png"
ALL_QA = "casia_v2_all_glyphs.png"
REPORT = "casia_v2_report.json"
BUNDLE = "planb_v2_result.zip"

ENV = dict(
    os.environ,
    PYTHONUTF8="1",
    HANDWRITING_PLANB="1",
)

ZERO_MESSAGE = "No active sessions found on server."

def log(*args):
    print(*args, flush=True)

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)

    return h.hexdigest()

def cli(*args, timeout=180, capture=False):
    return old.cli(
        *args,
        timeout=timeout,
        capture=capture,
    )

def preflight(require_remote=True):
    required = [
        INVENTORY,
        PAPER,
        PRESSURE,
        LAYOUT,
        ROOT / "src/stage2_strokes/hanzi_track.py",
        ROOT / "src/stage2_strokes/planner.py",
        ROOT / "src/stage3_perturb/learned_rhythm.py",
        ROOT / "src/stage4_ink/rasterizer.py",
    ]

    if require_remote:
        required.extend([Path(CLI), REMOTE])

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

        if path.suffix == ".py":
            compile(path.read_bytes(), str(path), "exec")

    model = read(LAYOUT)
    validate_model(model)

    if model.get("lines", 0) < 100:
        raise RuntimeError("Invalid existing layout model")

    inventory = old.load_inventory()

    if len(inventory) != 384:
        raise RuntimeError(
            f"Expected 384 target Hanzi, got {len(inventory)}"
        )

    marks = {
        "src/stage2_strokes/hanzi_track.py":
            "CASIA_PLANB_HANZI",
        "src/stage2_strokes/planner.py":
            "CASIA_PLANB_PLANNER",
        "src/stage4_ink/rasterizer.py":
            "CASIA_PLANB_RASTERIZER",
    }

    for name, marker in marks.items():
        if marker not in (ROOT / name).read_text(encoding="utf-8"):
            raise RuntimeError(f"Missing Plan B hook in {name}")

    log("Layout lines", model.get("lines"))
    log("Target Hanzi", len(inventory))
    log("Occurrences", sum(inventory.values()))
    log("Layout SHA256", sha(LAYOUT))
    log("Preflight passed")

    return inventory

def confirm_zero():
    output = cli("sessions", capture=True, timeout=120)

    return any(
        line.strip() in {
            ZERO_MESSAGE,
            "[colab] " + ZERO_MESSAGE,
        }
        for line in output.splitlines()
    )

def stop_and_confirm(session):
    last = None

    for attempt in range(5):
        try:
            cli("stop", "-s", session, timeout=180)
        except (
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            OSError,
        ) as exc:
            last = exc
            log("Stop returned", repr(exc))

        try:
            if confirm_zero():
                log("CONFIRMED: 0 active Colab sessions")
                return
        except (
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            OSError,
        ) as exc:
            last = exc
            log("Session query failed", repr(exc))

        time.sleep(3 + attempt * 2)

    raise RuntimeError(
        "Unable to confirm zero active Colab sessions. "
        f"Check with {CLI} sessions and {CLI} stop -s {session}"
    ) from last

def unpack_result(path, directory):
    allowed = {DB, QA, ALL_QA, REPORT}

    with zipfile.ZipFile(path) as z:
        names = z.namelist()

        if len(names) != len(set(names)):
            raise RuntimeError("Duplicate ZIP entries")

        if REPORT not in names:
            raise RuntimeError("Missing remote report")

        if set(names) - allowed:
            raise RuntimeError("Unexpected result files")

        if any(
            x.file_size > 250 * 1024 * 1024
            for x in z.infolist()
        ):
            raise RuntimeError("Result file too large")

        for name in names:
            (directory / name).write_bytes(z.read(name))

    report = read(directory / REPORT)

    for name, expected in report.get("files", {}).items():
        if name not in allowed:
            raise RuntimeError("Unexpected checksum entry")

        if sha(directory / name) != expected:
            raise RuntimeError("Checksum failure " + name)

    return report

def obtain(gpu, pot_dir=None):
    if not confirm_zero():
        raise RuntimeError(
            "Existing active Colab session detected. "
            "No additional session allocated."
        )

    session = "planbv2-" + uuid.uuid4().hex[:10]

    directory = HERE / (
        "planb_v2_download_" + uuid.uuid4().hex[:10]
    )
    directory.mkdir(parents=True, exist_ok=False)

    log("Session", session)
    log("Emergency cleanup", CLI, "stop -s", session)

    try:
        cli(
            "new", "-s", session,
            "--gpu", gpu,
            timeout=600,
        )

        uploads = [
            (INVENTORY, "inventory.json"),
            (PRESSURE, "pressure_recovery.py"),
        ]

        if pot_dir:
            for version in ("1.0", "1.1"):
                name = f"Pot{version}Train.zip"
                source = pot_dir / name

                if not source.is_file():
                    raise FileNotFoundError(source)

                if not zipfile.is_zipfile(source):
                    raise RuntimeError("Invalid POT archive " + name)

                uploads.append((source, name))

        for local, name in uploads:
            cli(
                "upload",
                "-s", session,
                local,
                "/content/" + name,
                timeout=1800,
            )

        cli(
            "exec",
            "-s", session,
            "--timeout", "5400",
            "-f", REMOTE,
            timeout=10800,
        )

        cli(
            "download",
            "-s", session,
            "/content/" + BUNDLE,
            directory / BUNDLE,
            timeout=1800,
        )

    finally:
        stop_and_confirm(session)

    report = unpack_result(directory / BUNDLE, directory)

    log("Remote report")
    log(json.dumps(report, ensure_ascii=False, indent=2))

    if not report.get("success"):
        failed = HERE / (
            "planb_v2_failed_"
            + time.strftime("%Y%m%d_%H%M%S")
            + "_" + uuid.uuid4().hex[:6]
        )

        directory.replace(failed)

        raise RuntimeError(
            f"Remote QA failed: {report.get('error')}. "
            f"Diagnostics saved in {failed}"
        )

    validate(directory)

    if RESULTS.exists():
        previous = HERE / (
            "planb_v2_previous_" + uuid.uuid4().hex[:10]
        )
        RESULTS.replace(previous)

    directory.replace(RESULTS)
    log("Results saved", RESULTS)

def validate(directory):
    inventory = old.load_inventory()
    report = read(directory / REPORT)

    if report.get("schema") != "casia_planb_v2":
        raise RuntimeError("Unknown report schema")

    if not report.get("success"):
        raise RuntimeError("Remote report rejected the database")

    if report.get("missing"):
        raise RuntimeError("Remote report contains missing glyphs")

    if report["target_unique"] != len(inventory):
        raise RuntimeError("Target inventory changed")

    if report["accepted_unique"] != len(inventory):
        raise RuntimeError("Incomplete CASIA coverage")

    if report.get("ocr_validation_accuracy", 0) < .90:
        raise RuntimeError("OCR validation gate failed")

    for name in (DB, QA, ALL_QA):
        path = directory / name

        if not path.is_file():
            raise FileNotFoundError(path)

        if sha(path) != report["files"][name]:
            raise RuntimeError("Checksum mismatch " + name)

    database = read(directory / DB)

    old.validate_finite_tree(database)
    stats = old.validate_database(database, inventory)

    if set(database) != set(inventory):
        raise RuntimeError(
            "Database differs from current inventory"
        )

    variants = 0

    for c, entry in database.items():
        if entry.get("source") != "CASIA_OLHWDB_POT_V2":
            raise RuntimeError(f"Unexpected character origin {c}")

        if entry["variants"][0].get("variant_id") != 0:
            raise RuntimeError(f"Missing original variant {c}")

        for v in entry["variants"]:
            paths = v["strokes"]
            n = v["reference_strokes"]

            if not isinstance(n, int) or n < 1:
                raise RuntimeError(f"Invalid template count {c}")

            if c != "一" and len(paths) < 2:
                raise RuntimeError(f"One-stroke collapse {c}")

            if len(paths) != v["actual_strokes"]:
                raise RuntimeError(f"Stroke metadata mismatch {c}")

            if not math.ceil(.75*n) <= len(paths) <= n + int(n >= 5):
                raise RuntimeError(f"Stroke gate failure {c}")

            if v["ocr_text"] != c:
                raise RuntimeError(f"OCR mismatch {c}")

            if not .82 <= v["ocr_confidence"] <= 1:
                raise RuntimeError(f"OCR confidence failure {c}")

            if not .55 <= v["ocr_margin"] <= 1:
                raise RuntimeError(f"OCR margin failure {c}")

            if not .545 <= v["template_similarity"] <= 1:
                raise RuntimeError(f"Template failure {c}")

            for path in paths:
                length = sum(
                    math.hypot(b[0]-a[0], b[1]-a[1])
                    for a, b in zip(path, path[1:])
                )

                if length > 1.94:
                    raise RuntimeError(f"Abnormal long stroke {c}")

                if any(
                    math.hypot(b[0]-a[0], b[1]-a[1]) > .025
                    for a, b in zip(path, path[1:])
                ):
                    raise RuntimeError(f"Sparse final path {c}")

            variants += 1

    if variants != report["variants"]:
        raise RuntimeError("Incorrect variant total")

    for name in (QA, ALL_QA):
        with Image.open(directory / name) as im:
            if im.format != "PNG":
                raise RuntimeError("Invalid QA image")

            if im.width < 1800 or im.height < 1200:
                raise RuntimeError("QA image too small")

            im.verify()

    validate_model(read(LAYOUT))

    log("Database validation passed")
    log(json.dumps(stats, ensure_ascii=False, indent=2))
    log("Primary writer", report["primary_writer"])
    log(
        "Primary occurrence share",
        f"{report['primary_occurrence_fraction']:.2%}",
    )
    log(
        "Independent OCR accuracy",
        f"{report['ocr_validation_accuracy']:.2%}",
    )

    return report

def render(all_pages):
    OUT.mkdir(parents=True, exist_ok=True)

    report_path = OUT / "report.json"

    if report_path.exists():
        report_path.replace(
            OUT / (
                "report_previous_" + uuid.uuid4().hex[:8] + ".json"
            )
        )

    # Runtime-only guard. Avoid modifying the shared Stage 2 source.
    # CASIA trajectories already passed QA with physical pen lifts.
    bootstrap = """
import runpy
from src.stage2_strokes import hanzi_track as ht

original = ht._carry_pen

def guarded(paths, glyph, **kwargs):
    if paths and paths[0].get("source") == "casia":
        return paths
    return original(paths, glyph, **kwargs)

ht._carry_pen = guarded
runpy.run_module("src.cli", run_name="__main__")
"""

    cmd = [
        sys.executable,
        "-c",
        bootstrap,
        "render",
        "--paper", str(PAPER),
        "--style", "course_essay",
        "--ruled",
        "--seed", "42",
        "--pages", "1,2,3" if all_pages else "1",
        "--output-dir", str(OUT),
    ]

    log("Rendering", "all pages" if all_pages else "page 1")

    subprocess.run(
        cmd,
        cwd=ROOT,
        env=ENV,
        check=True,
        timeout=3600,
    )

    if not report_path.is_file():
        raise RuntimeError("Renderer did not generate report.json")

    report = read(report_path)

    expected = [1, 2, 3] if all_pages else [1]

    if report["document_page_count"] != 3:
        raise RuntimeError("Unexpected document page count")

    if [p["page"] for p in report["pages"]] != expected:
        raise RuntimeError("Incorrect rendered page selection")

    forbidden = (
        "diffink",
        "sdt",
        "hanzi_override",
        "font_fallback",
        "builtin_math",
        "builtin_label",
    )

    for page in report["pages"]:
        stats = page["coverage_stats"]

        if stats.get("casia", 0) <= 0:
            raise RuntimeError("CASIA did not render")

        bad = {
            k: stats.get(k, 0)
            for k in forbidden if stats.get(k, 0)
        }

        if bad:
            raise RuntimeError(
                f"Unexpected renderer fallback {bad}"
            )

        path = OUT / f"photo_page_{page['page']:02d}.jpg"

        with Image.open(path) as im:
            if im.width < 1000 or im.height < 1000:
                raise RuntimeError("Unexpected output dimensions")
            im.verify()

    for name in (QA, ALL_QA, REPORT):
        shutil.copy2(RESULTS / name, OUT / name)

    log("Render coverage")
    log(json.dumps(
        report["coverage_stats"],
        ensure_ascii=False,
        indent=2,
    ))

    log("Rendered output", OUT)

def install_and_render(all_pages):
    report = validate(RESULTS)

    backup = ROOT / "output" / (
        "planb_v2_backup_"
        + time.strftime("%Y%m%d_%H%M%S")
        + "_" + uuid.uuid4().hex[:6]
    )

    backup.mkdir(parents=True, exist_ok=False)
    CACHE.mkdir(parents=True, exist_ok=True)

    before_layout = sha(LAYOUT)
    names = (DB, QA, ALL_QA, REPORT)

    previous = {}
    temp = {}

    for name in names:
        destination = CACHE / name
        previous[name] = destination.is_file()

        if previous[name]:
            shutil.copy2(destination, backup / name)

        staged = CACHE / (
            name + "." + uuid.uuid4().hex + ".part"
        )

        shutil.copy2(RESULTS / name, staged)
        temp[name] = staged

    try:
        for name in names:
            temp[name].replace(CACHE / name)

        validate(CACHE)

        if sha(LAYOUT) != before_layout:
            raise RuntimeError("Layout model unexpectedly changed")

        render(all_pages)

        if sha(LAYOUT) != before_layout:
            raise RuntimeError("Layout changed during rendering")

    except BaseException:
        log("Install/render failed. Restoring previous handwriting data.")

        for name in names:
            destination = CACHE / name

            if previous[name]:
                shutil.copy2(backup / name, destination)
            else:
                destination.unlink(missing_ok=True)

        raise

    finally:
        for path in temp.values():
            path.unlink(missing_ok=True)

    log("Installation successful")
    log("Previous handwriting backup", backup)
    log("QA grid", OUT / QA)
    log("Full grid", OUT / ALL_QA)
    log("Photo", OUT / "photo_page_01.jpg")
    log("Accepted Hanzi", report["accepted_unique"])
    log("PLANB_V2_HOST_SUCCESS")

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gpu",
        choices=["T4", "L4", "A100"],
        default="L4",
    )

    parser.add_argument(
        "--all-pages",
        action="store_true",
    )

    parser.add_argument(
        "--pot-dir",
        type=Path,
        help="Optional local official POT ZIP directory",
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument("--check", action="store_true")
    group.add_argument("--install", action="store_true")
    group.add_argument("--render-only", action="store_true")

    args = parser.parse_args()

    preflight(
        require_remote=not (
            args.install or args.render_only
        )
    )

    if args.check:
        return

    if args.render_only:
        validate(CACHE)
        validate(RESULTS)

        if sha(CACHE / DB) != sha(RESULTS / DB):
            raise RuntimeError(
                "Installed database differs from validated results"
            )

        render(args.all_pages)
        return

    if not args.install:
        obtain(
            args.gpu,
            args.pot_dir.resolve() if args.pot_dir else None,
        )

    install_and_render(args.all_pages)


if __name__ == "__main__":
    main()
