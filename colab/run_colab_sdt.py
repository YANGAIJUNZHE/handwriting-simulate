r"""Run with D:\miniconda\python.exe. Use --check for offline preflight."""
import ast
import io
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys
import time
import zipfile

import numpy as np
from PIL import Image

ROOT = Path(r"D:\vscode\handwriting_simulate")
OUT = Path(__file__).resolve().parent
REMOTE = OUT / "run_sdt_remote.py"
INPUT = ROOT / "data/colab_sdt_input.zip"
RESULT = OUT / "sdt_outputs.zip"
CLI = r"D:\miniconda\Scripts\colab.exe"
SESSION = ("-s", "sdt-hanzi")
REV = "ba1da572c5c9947a192672e7de639987b878603f"
sys.path.insert(0, str(ROOT))
from src.stage2_strokes.hanzi_track import choose_paths
from src.stage4_ink.qa import stroke_issue

def require(condition, msg):
    if not condition:
        raise ValueError(msg)

def preflight():
    code = REMOTE.read_text(encoding="utf8")
    compile(code, str(REMOTE), "exec")
    tree = ast.parse(code)
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "read_inputs"]
    ns = dict(globals())
    exec(compile(tree, str(REMOTE), "exec"), ns)
    chars, refs = ns["read_inputs"]([(INPUT.name, INPUT.read_bytes())])
    require(len(chars) == 384 and refs.shape == (20, 1, 64, 64), "Input dimensions")
    with zipfile.ZipFile(INPUT) as z:
        require(z.testzip() is None, "Corrupt input")
        for name in z.namelist():
            if name.endswith(".png"):
                require(z.read(name) == (ROOT/"data/user_samples/sdt_refs"/Path(name).name).read_bytes(), name)
        require(json.loads(z.read("inventory.json")) == json.loads((ROOT/"data/inventory.json").read_bytes()), "Inventory differs")
    print(len(chars), "unique Hanzi, references", refs.shape, flush=True)
    return chars

def cli(*args, timeout=180, capture=False):
    p = subprocess.run([CLI, *args], cwd=ROOT, check=True, timeout=timeout,
                       env=dict(os.environ, PYTHONUTF8="1"), encoding="utf8",
                       stdout=subprocess.PIPE if capture else None)
    if capture:
        print(p.stdout, flush=True)
        return p.stdout

def idle():
    return "No active sessions found on server." in cli("sessions", capture=True)

def cleanup():
    for delay in (0, 4, 12):
        time.sleep(delay)
        try:
            cli("stop", *SESSION, timeout=90)
        except subprocess.SubprocessError as exc:
            print(exc, file=sys.stderr)
        try:
            if idle():
                return
        except subprocess.SubprocessError as exc:
            print(exc, file=sys.stderr)
    raise RuntimeError("Could not verify zero active Colab sessions")

def run():
    require(idle(), "Existing sessions detected. No VM created.")
    part = OUT / "sdt_outputs.zip.part"
    try:
        cli("new", *SESSION, "--gpu", "T4", timeout=480)
        cli("upload", *SESSION, str(INPUT), "/content/colab_sdt_input.zip")
        cli("exec", *SESSION, "--timeout", "900", "-f", str(REMOTE), timeout=3600)
        cli("download", *SESSION, "/content/sdt_outputs.zip", str(part), timeout=420)
    finally:
        cleanup()
    part.replace(RESULT)
    try:
        cli("usage")
    except subprocess.SubprocessError as exc:
        print("Balance unavailable", exc)

def install(chars, result=RESULT, root=ROOT, out=OUT):
    names = ["data/user_samples/hanzi_strokes.json", "data/qa_flagged_hanzi.json",
             "output/sdt_contact_sheet.png", "output/sdt_qa.json"]
    with zipfile.ZipFile(result) as z:
        require(z.testzip() is None, "Corrupt results")
        blobs = [z.read(n) for n in names]
    samples, flags, report = (json.loads(blobs[i]) for i in (0, 1, 3))
    with Image.open(io.BytesIO(blobs[2])) as im:
        require(im.format == "PNG", "Invalid sheet")
        im.verify()
    require(report["revision"] == REV and report["seed"] == 42, "Unexpected model or seed")
    require(set(samples) == set(chars), "Character inventory mismatch")
    rng = Random(42)
    for ch, variants in samples.items():
        require(isinstance(variants, list) and len(variants) <= 3, ch)
        require(len(set(map(str, variants))) == len(variants), "Duplicate " + ch)
        for v in variants:
            paths = choose_paths([v], rng)
            require(not stroke_issue(ch, paths), ch)
            require(all(len(p) == 3 and all(0 <= x <= 1 for x in p) for path in paths for p in path), ch)
    count = sum(bool(v) for v in samples.values())
    total = sum(map(len, samples.values()))
    require(report["variants"] == total, "Count mismatch")
    require(flags == [ch for ch in chars if len(samples[ch]) != 3], "Flag mismatch")
    print(f"SDT {count}/{len(chars)} ({count/len(chars):.6%}), {total} variants, {len(flags)} flagged", flags)
    for name, blob in zip(names, blobs):
        (out/Path(name).name).write_bytes(blob)
    for name, blob in zip(names, blobs):
        target = root/name
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(target.suffix + ".sdt-part")
        temp.write_bytes(blob)
        temp.replace(target)
        print(target)

if __name__ == "__main__":
    chars = preflight()
    if sys.argv[1:] == ["--check"]:
        sys.exit(0)
    if not sys.argv[1:]:
        run()
    elif sys.argv[1:] != ["--install"]:
        sys.exit("Use --check, --install or no arguments")
    install(chars)
    subprocess.run([sys.executable, "-m", "src.cli", "render", "--seed", "42",
                    "--output-dir", "output/rendered_final"], cwd=ROOT, check=True)
    stats = json.loads((ROOT/"output/rendered_final/report.json").read_bytes())["coverage_stats"]
    print(stats, "SDT / all glyphs", stats["sdt"]/stats["total_glyphs"])

