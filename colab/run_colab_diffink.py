import argparse
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

CLI = r"D:\miniconda\Scripts\colab.exe"

REMOTE = HERE / "run_diffink_remote.py"
MANIFEST = ROOT / "data/diffink_prose_manifest.json"
RESULT = HERE / "diffink_prose_strokes.json"
CACHE = ROOT / "data/user_samples/diffink_prose_strokes.json"
OUT = ROOT / "output/rendered_diffink_v1"

PAPER = ROOT / "论文/矩阵条件数与数值计算的稳定性_课堂小论文版.md"

sys.path.insert(0, str(ROOT))

from src.stage2_strokes.diffink_track import validate_prose_strokes


def cli(*args, timeout=180, capture=False):
    p = subprocess.run(
        [CLI, *args],
        cwd=ROOT,
        env=dict(os.environ, PYTHONUTF8="1"),
        encoding="utf-8",
        stdout=subprocess.PIPE if capture else None,
        timeout=timeout,
        check=True,
    )
    if capture:
        print(p.stdout, flush=True)
        return p.stdout


def run(gpu):
    sessions = cli("sessions", capture=True)
    cli("usage")

    if "No active sessions found on server." not in sessions:
        raise RuntimeError("Active Colab session detected; aborting to avoid duplicate VM.")

    session = ("-s", "diffink-" + uuid.uuid4().hex[:8])
    print("Emergency cleanup:", CLI, "stop", *session, flush=True)
    part = RESULT.with_suffix(".json.part")

    try:
        cli("new", *session, "--gpu", gpu, timeout=480)
        cli("upload", *session, str(MANIFEST), "/content/diffink_prose_manifest.json")
        cli("exec", *session, "--timeout", "3600", "-f", str(REMOTE), timeout=3900)
        cli("download", *session, "/content/diffink_prose_strokes.json", str(part), timeout=600)
        part.replace(RESULT)
    finally:
        try:
            cli("stop", *session, timeout=180)
        finally:
            remaining = cli("sessions", capture=True)
            if session[1] in remaining:
                raise RuntimeError(f"GPU session still active; please stop manually: {session[1]}")

    cli("usage")


def install():
    manifest = json.loads(MANIFEST.read_bytes())
    runs = manifest["runs"]
    runs_by_key = {r["run_key"]: r for r in runs}

    result = json.loads(RESULT.read_bytes())
    if not result:
        raise ValueError("Empty DiffInk result JSON")

    valid_out = {}
    for key, entry in result.items():
        if key not in runs_by_key:
            continue
        run_meta = runs_by_key[key]
        if entry.get("text") != run_meta["text"]:
            raise ValueError(f"Text mismatch for {key}")
        good_cands = []
        for candidate in entry.get("candidates", []):
            paths = candidate.get("strokes", [])
            if (
                validate_prose_strokes(paths)
                and all(len(path) >= 2 and all(len(p) == 2 for p in path) for path in paths)
            ):
                good_cands.append({"strokes": paths})
        if good_cands:
            valid_out[key] = {"text": run_meta["text"], "candidates": good_cands}

    if not valid_out:
        raise ValueError("No valid DiffInk trajectories passed validation")

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    temp = CACHE.with_suffix(".json.part")
    temp.write_text(json.dumps(valid_out, ensure_ascii=False), encoding="utf-8")
    temp.replace(CACHE)

    print(f"Installed: {CACHE}")
    print(f"Validated runs: {len(valid_out)}/{len(runs)} ({len(valid_out) / len(runs):.1%})")


def render():
    subprocess.run(
        [
            sys.executable, "-m", "src.cli", "render",
            "--paper", str(PAPER),
            "--style", "course_essay",
            "--ruled",
            "--seed", "42",
            "--pages", "1",
            "--output-dir", str(OUT),
        ],
        cwd=ROOT,
        check=True,
    )

    report = json.loads((OUT / "report.json").read_bytes())
    stats = report["coverage_stats"]
    used = stats.get("diffink", 0)
    total = stats["total_glyphs"]
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"DiffInk coverage: {used}/{total} = {used / total:.2%}")
    if used == 0:
        raise RuntimeError("DiffInk coverage is 0; check trajectory aspect/key matching")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", choices=["L4", "T4"], default="L4")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()

    compile(REMOTE.read_bytes(), str(REMOTE), "exec")
    runs = json.loads(MANIFEST.read_bytes())["runs"]
    if not runs or len({r["run_key"] for r in runs}) != len(runs):
        raise ValueError("Invalid manifest run keys")
    if not PAPER.is_file():
        raise FileNotFoundError(PAPER)

    print("Manifest runs:", len(runs))
    print("Page 1 runs:", sum(r["page_index"] == 0 for r in runs))

    if not args.check:
        if not args.install:
            run(args.gpu)
        install()
        render()
