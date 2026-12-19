"""One-command Windows host runner for CASIA Plan B."""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

sys.path.insert(0, str(ROOT))

CLI = r"D:\miniconda\Scripts\colab.exe"

REMOTE = HERE / "run_casia_planb_remote.py"

HOOKS = ROOT / "tools/install_planb_hooks.py"

PRESSURE = ROOT / "src/stage2_strokes/pressure_recovery.py"

INVENTORY = ROOT / "data/inventory.json"

PAPER = (
    ROOT
    / "论文"
    / "矩阵条件数与数值计算的稳定性_课堂小论文版.md"
)

CACHE = ROOT / "data/user_samples"

RESULTS = HERE / "planb_results"

OUT = ROOT / "output/rendered_planb_v1"

NAMES = (
    "casia_layout_model.json",
    "casia_hanzi_strokes.json",
    "casia_writer_qa.png",
)

ENV = dict(os.environ, PYTHONUTF8="1")


def log(*args):
    print(*args, flush=True)


def cli(*args, timeout=180, capture=False):
    command = [CLI, *map(str, args)]
    log(">", subprocess.list2cmdline(command))

    result = subprocess.run(
        command,
        cwd=ROOT,
        env=ENV,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
        timeout=timeout,
        check=True,
    )

    if capture:
        print(result.stdout, flush=True)
        return result.stdout

    return None


def python_run(*args, planb=False):
    env = dict(ENV)
    env["HANDWRITING_PLANB"] = "1" if planb else "0"

    command = [sys.executable, *map(str, args)]

    log(">", subprocess.list2cmdline(command))

    subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        check=True,
    )


def load_json(path):
    return json.loads(path.read_bytes())


def validate_finite_tree(value, path="root"):
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite number at {path}")

    elif isinstance(value, dict):
        for key, child in value.items():
            validate_finite_tree(child, f"{path}.{key}")

    elif isinstance(value, list):
        for index, child in enumerate(value):
            validate_finite_tree(child, f"{path}[{index}]")


def load_inventory():
    data = load_json(INVENTORY)
    entries = data["hanzi"]

    chars = {}

    for entry in entries:
        if isinstance(entry, str):
            key = entry
            count = 1
        else:
            key = entry.get("glyph", entry.get("id"))
            count = int(entry.get("count", 1))

        if not isinstance(key, str) or len(key) != 1:
            raise ValueError(f"Invalid inventory entry: {entry}")

        chars[key] = chars.get(key, 0) + max(1, count)

    if not chars:
        raise ValueError("Empty Hanzi inventory")

    return chars


def validate_database(database, inventory):
    if not isinstance(database, dict) or not database:
        raise ValueError("Empty CASIA handwriting database")

    n_variants = 0
    n_strokes = 0
    n_points = 0

    for ch, entry in database.items():
        if ch not in inventory:
            raise ValueError(f"Unexpected character: {ch!r}")

        if not isinstance(entry, dict):
            raise ValueError(f"Invalid database entry: {ch}")

        writer = entry.get("writer_id")
        variants = entry.get("variants")

        if not isinstance(writer, str) or not writer:
            raise ValueError(f"Missing writer ID: {ch}")

        if not isinstance(variants, list) or not 1 <= len(variants) <= 3:
            raise ValueError(f"Invalid variants: {ch}")

        for variant in variants:
            if variant.get("writer_id") != writer:
                raise ValueError(f"Inconsistent writer ID: {ch}")

            paths = variant.get("strokes")

            if not isinstance(paths, list) or not paths:
                raise ValueError(f"Empty variant: {ch}")

            all_xy = []

            for path in paths:
                if not isinstance(path, list) or len(path) < 2:
                    raise ValueError(f"Invalid stroke: {ch}")

                for point in path:
                    if not isinstance(point, list) or len(point) != 3:
                        raise ValueError(f"Invalid point: {ch}")

                    if not all(
                        isinstance(v, (int, float))
                        and not isinstance(v, bool)
                        and math.isfinite(v)
                        for v in point
                    ):
                        raise ValueError(f"Non-finite coordinate: {ch}")

                    x, y, pressure = point

                    if not 0 <= x <= 1 or not 0 <= y <= 1:
                        raise ValueError(f"Coordinate outside unit box: {ch}")

                    if not 0 < pressure <= 1:
                        raise ValueError(f"Invalid pressure: {ch}")

                    all_xy.append((x, y))
                    n_points += 1

                n_strokes += 1

            xs, ys = zip(*all_xy)

            if max(max(xs) - min(xs), max(ys) - min(ys)) < 0.05:
                raise ValueError(f"Degenerate variant: {ch}")

            n_variants += 1

    return {
        "characters": len(database),
        "variants": n_variants,
        "strokes": n_strokes,
        "points": n_points,
    }


def validate_combined_coverage(inventory, database):
    from src.stage2_strokes.hanzi_track import variants

    override_path = CACHE / "hanzi_override.json"
    sdt_path = CACHE / "hanzi_strokes.json"

    overrides = load_json(override_path) if override_path.exists() else {}
    sdt = load_json(sdt_path) if sdt_path.exists() else {}

    sources = {
        "casia": [],
        "hanzi_override": [],
        "sdt": [],
        "missing": [],
    }

    for ch in inventory:
        if ch in database:
            sources["casia"].append(ch)
        elif variants(overrides.get(ch)):
            sources["hanzi_override"].append(ch)
        elif variants(sdt.get(ch)):
            sources["sdt"].append(ch)
        else:
            sources["missing"].append(ch)

    summary = {}

    for source, chars in sources.items():
        summary[source] = {
            "unique": len(chars),
            "occurrences": sum(inventory[ch] for ch in chars),
        }

    log("Combined coverage:")
    log(json.dumps(summary, ensure_ascii=False, indent=2))

    if sources["missing"]:
        raise RuntimeError(
            "Missing Hanzi across CASIA, override and SDT: "
            + "".join(sources["missing"])
        )

    return summary


def validate_results(directory):
    from PIL import Image

    from src.stage3_perturb.learned_rhythm import validate_model

    for name in NAMES:
        path = directory / name

        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)

    inventory = load_inventory()
    model = load_json(directory / NAMES[0])
    database = load_json(directory / NAMES[1])

    validate_finite_tree(model)
    validate_model(model)

    if model.get("lines", 0) < 100:
        raise ValueError("CASIA model has too few lines")

    if model["distributions"]["gap"].get("n", 0) < 500:
        raise ValueError("CASIA model has too few gaps")

    stats = validate_database(database, inventory)

    coverage = model.get("coverage", {})

    if coverage.get("target_unique") != len(inventory):
        raise ValueError("Inventory and remote target count disagree")

    if coverage.get("casia_unique") != len(database):
        raise ValueError("Database and model coverage disagree")

    if set(coverage.get("missing", [])) != set(inventory) - set(database):
        raise ValueError("Remote missing-character list mismatch")

    qa = directory / NAMES[2]

    with Image.open(qa) as image:
        if image.format != "PNG":
            raise ValueError("QA image is not PNG")

        if image.width < 100 or image.height < 100:
            raise ValueError("QA image is unexpectedly small")

        image.verify()

    combined = validate_combined_coverage(inventory, database)

    log("Validated handwriting assets:")
    log(json.dumps(stats, ensure_ascii=False, indent=2))

    log("Motion correlations:")
    log(json.dumps(model["correlations"], indent=2))

    log("Primary writer:", model["writer_selection"]["primary"])
    log("Missing from CASIA:", "".join(coverage["missing"]))

    return {
        "database": stats,
        "coverage": combined,
        "motion": model["correlations"],
        "primary_writer": model["writer_selection"]["primary"],
    }


def stop_session(session):
    last_error = None

    for attempt in range(3):
        try:
            cli("stop", *session, timeout=180)
        except (
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            OSError,
        ) as exc:
            last_error = exc
            log("Stop attempt failed:", exc)

        try:
            sessions = cli("sessions", capture=True, timeout=180)

            if session[1] not in sessions:
                log("Confirmed closed:", session[1])
                return

        except (
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            OSError,
        ) as exc:
            last_error = exc
            log("Session verification failed:", exc)

        if attempt < 2:
            time.sleep(4)

    raise RuntimeError(
        "Could not confirm Colab session termination. "
        f"Emergency command: {CLI} stop -s {session[1]}"
    ) from last_error


def run_remote(gpu):
    if not Path(CLI).is_file():
        raise FileNotFoundError(CLI)

    sessions = cli("sessions", capture=True)
    cli("usage")

    if "No active sessions found on server." not in sessions:
        raise RuntimeError(
            "An active Colab session already exists. "
            "Refusing to allocate a duplicate VM."
        )

    session = ("-s", "planb-" + uuid.uuid4().hex[:8])
    staging = HERE / ("planb_download_" + uuid.uuid4().hex[:8])
    staging.mkdir(parents=True, exist_ok=False)

    log("Emergency cleanup:", CLI, "stop", *session)

    try:
        cli("new", *session, "--gpu", gpu, timeout=480)

        cli(
            "upload",
            *session,
            str(INVENTORY),
            "/content/inventory.json",
            timeout=180,
        )

        cli(
            "upload",
            *session,
            str(PRESSURE),
            "/content/pressure_recovery.py",
            timeout=180,
        )

        cli(
            "exec",
            *session,
            "--timeout",
            "5400",
            "-f",
            str(REMOTE),
            timeout=5700,
        )

        for name in NAMES:
            cli(
                "download",
                *session,
                "/content/" + name,
                str(staging / name),
                timeout=900,
            )

    finally:
        stop_session(session)

    cli("usage")

    validate_results(staging)

    RESULTS.mkdir(parents=True, exist_ok=True)

    for name in NAMES:
        (staging / name).replace(RESULTS / name)

    staging.rmdir()

    log("Downloaded and validated:", RESULTS)


def install():
    summary = validate_results(RESULTS)

    CACHE.mkdir(parents=True, exist_ok=True)

    backup = (
        ROOT
        / "output"
        / "planb_asset_backup"
        / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])
    )

    backup.mkdir(parents=True, exist_ok=False)

    originals = {}
    temporary = {}

    for name in NAMES:
        destination = CACHE / name
        originals[name] = destination.exists()

        if destination.exists():
            shutil.copy2(destination, backup / name)

        temp = CACHE / (name + ".planb.part")
        shutil.copy2(RESULTS / name, temp)
        temporary[name] = temp

    try:
        for name in NAMES:
            temporary[name].replace(CACHE / name)

        validate_results(CACHE)

    except BaseException:
        for name in NAMES:
            destination = CACHE / name

            if originals[name]:
                shutil.copy2(backup / name, destination)
            elif destination.exists():
                destination.unlink()

        raise

    (RESULTS / "installation_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    log("Installed:", CACHE)
    log("Previous assets backed up:", backup)


def render():
    OUT.mkdir(parents=True, exist_ok=True)

    report_path = OUT / "report.json"

    if report_path.exists():
        previous = OUT / (
            "report_previous_" + uuid.uuid4().hex[:8] + ".json"
        )
        report_path.replace(previous)

    python_run(
        "-m",
        "src.cli",
        "render",
        "--paper",
        PAPER,
        "--style",
        "course_essay",
        "--ruled",
        "--seed",
        "42",
        "--pages",
        "1",
        "--output-dir",
        OUT,
        planb=True,
    )

    if not report_path.is_file():
        raise RuntimeError("Renderer did not produce a report")

    report = load_json(report_path)
    stats = report["coverage_stats"]

    log("\n=== PLAN B PAGE 1 COVERAGE ===")
    log(json.dumps(stats, ensure_ascii=False, indent=2))

    if stats.get("diffink", 0):
        raise RuntimeError("DiffInk still intercepted the Plan B render")

    if stats.get("casia", 0) <= 0:
        raise RuntimeError("No CASIA glyph was rendered")

    if stats.get("font_fallback", 0):
        raise RuntimeError("Font fallback detected")

    if stats.get("builtin_math", 0) or stats.get("builtin_label", 0):
        raise RuntimeError("Built-in math or label fallback detected")

    hanzi_total = sum(
        stats.get(key, 0)
        for key in ("casia", "hanzi_override", "sdt")
    )

    if not hanzi_total:
        raise RuntimeError("No Hanzi rendered")

    log(
        "CASIA occurrence coverage:",
        f"{stats['casia']}/{hanzi_total}",
        f"({stats['casia'] / hanzi_total:.2%})",
    )

    log("QA sheet:", CACHE / NAMES[2])
    log("Rendered output:", OUT)
    log("CASIA_PLANB_HOST_SUCCESS")


def preflight():
    for path in (
        REMOTE,
        HOOKS,
        PRESSURE,
        INVENTORY,
        PAPER,
        ROOT / "src/stage3_perturb/learned_rhythm.py",
        ROOT / "tests/test_planb_learned_rhythm.py",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

        if path.suffix == ".py":
            compile(path.read_bytes(), str(path), "exec")

    inventory = load_inventory()
    log("Hanzi types:", len(inventory))
    log("Hanzi occurrences:", sum(inventory.values()))

    python_run(HOOKS, "--check")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gpu",
        default="T4",
        choices=["T4", "L4"],
    )

    parser.add_argument("--check", action="store_true")
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")

    args = parser.parse_args()

    preflight()

    if args.check:
        log("Plan B preflight passed")
        return

    python_run(HOOKS)

    if not args.skip_tests:
        python_run(
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
            "-v",
        )

    if args.render_only:
        validate_results(CACHE)
        render()
        return

    if not args.install:
        run_remote(args.gpu)

    install()
    render()


if __name__ == "__main__":
    main()
