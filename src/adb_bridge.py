"""USB installation and non-destructive import of native tablet captures."""

import json
import math
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

from .config import DATA_DIR, INVENTORY_PATH, PROJECT_ROOT
from .inventory import is_hanzi
from .storage import atomic_write, read_json, write_json

PACKAGE = "com.handwriting.capture"
REMOTE = f"/sdcard/Android/data/{PACKAGE}/files/handwriting_capture"
CAPTURE_DIRS = (REMOTE, f"{REMOTE}/user_samples", f"{REMOTE}/user_samples/sdt_refs",
                f"{REMOTE}/paper_photos")
SHELL_UID = "2000"
DEFAULT_APK = PROJECT_ROOT / "android_capture/app/build/outputs/apk/debug/app-debug.apk"
MATH = "math_symbols.json"
OVERRIDES = "hanzi_override.json"
MANIFEST = "sdt_refs/manifest.json"
GENERATED = "hanzi_strokes.json"
TABLES = "table_samples.json"
SAMPLE_FILES = (MATH, OVERRIDES, MANIFEST, GENERATED, TABLES)


def _adb(*args, timeout=300):
    try:
        result = subprocess.run(["adb", *args], capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=timeout)
    except FileNotFoundError:
        raise OSError("adb not found. Add Android SDK platform-tools to PATH.") from None
    except subprocess.TimeoutExpired:
        raise OSError("adb timed out. Check the USB connection and unlock the tablet.") from None
    if result.returncode:
        raise OSError(f"adb {' '.join(args)} failed: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout.strip()


def device(serial=None):
    states = {}
    for line in _adb("devices").splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0] not in ("List", "*"):
            states[fields[0]] = fields[1]
    if not states:
        raise OSError("No Android devices. Connect the tablet by USB and enable USB debugging.")
    if serial is None:
        if len(states) > 1:
            raise OSError("Multiple devices. Choose --serial DEVICE from: " + ", ".join(states))
        serial = next(iter(states))
    if serial not in states:
        raise OSError(f"Device {serial} not found. Run adb devices.")
    if states[serial] == "unauthorized":
        raise OSError(f"{serial} unauthorized. Unlock the tablet and accept the USB debugging prompt.")
    if states[serial] != "device":
        raise OSError(f"{serial} is {states[serial]}. Reconnect it and check adb devices.")
    return serial


def reverse(port=8765, serial=None):
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535")
    endpoint = f"tcp:{port}"
    _adb("-s", device(serial), "reverse", endpoint, endpoint)
    print(f"USB forwarding ready. Run python -m src.cli capture --port {port}")
    print(f"Open http://127.0.0.1:{port}/ on the tablet.")


def _targets(data):
    inventory = data / "inventory.json"
    doc = read_json(inventory if inventory.exists() else INVENTORY_PATH)
    try:
        symbols = {row["id"] for key in ("math_symbols", "punctuation") for row in doc[key]}
        refs = {row["glyph"] for row in doc["sdt_reference_hanzi"]}
        if not symbols or not refs or not all(is_hanzi(ch) for ch in refs):
            raise ValueError
        for key in ("math_symbols", "punctuation", "sdt_reference_hanzi"):
            for row in doc[key]:
                if not (row["id"] == row["glyph"] and len(row["id"]) == 1 and row["label"]):
                    raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError("Invalid inventory.json capture targets") from None
    return symbols, refs


def _validate_flags(path):
    rows = read_json(path)
    if isinstance(rows, dict):
        rows = rows.get("flagged_hanzi", rows.get("hanzi", list(rows)))
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected QA list or character map")
    for row in rows:
        ch = row.get("char", row.get("glyph")) if isinstance(row, dict) else row
        if not isinstance(ch, str) or not is_hanzi(ch):
            raise ValueError(f"{path}: expected single Hanzi")


def _number(x):
    return type(x) in (int, float) and -1e16 <= x <= 1e16


def _paths(paths, *, generated=False):
    if not isinstance(paths, list) or not 1 <= len(paths) <= 512:
        raise ValueError("expected 1..512 strokes")
    n = 0
    for line in paths:
        if not isinstance(line, list) or not line:
            raise ValueError("empty or invalid stroke")
        n += len(line)
        if n > 50_000:
            raise ValueError("too many points")
        for p in line:
            if not (isinstance(p, list) and len(p) == (3 if generated else 4)
                    and all(_number(v) for v in p) and all(0 <= v <= 1 for v in p[:3])
                    and (generated or p[3] >= 0)):
                raise ValueError("invalid normalized coordinates, pressure or time")


def _time(record):
    timestamp = record.get("created_at")
    if not isinstance(timestamp, str):
        raise ValueError("missing created_at")
    result = datetime.fromisoformat(timestamp)
    if result.tzinfo is None:
        raise ValueError("created_at must include a timezone")
    return result


def _capture(record):
    if not isinstance(record, dict):
        raise ValueError("expected capture record")
    _paths(record.get("strokes"))
    _time(record)
    box = record.get("raw_bbox")
    if not isinstance(box, dict) or not all(_number(box.get(k)) for k in
            ("x_min", "y_min", "x_max", "y_max", "width", "height")):
        raise ValueError("invalid raw_bbox")
    for axis, span in (("x", "width"), ("y", "height")):
        delta = box[axis + "_max"] - box[axis + "_min"]
        if delta < 0 or not math.isclose(box[span], delta, abs_tol=1e-7):
            raise ValueError("inconsistent raw_bbox")


def _image(path, reference=False):
    try:
        with Image.open(path) as im:
            if reference:
                if (im.format, im.size, im.mode) != ("PNG", (256, 256), "L"):
                    raise ValueError("expected a 256x256 grayscale PNG")
            elif im.format != "JPEG" or im.width * im.height > 50_000_000:
                raise ValueError("expected a JPEG of at most 50 megapixels")
            im.verify()
        with Image.open(path) as im:
            im.load()
            if reference:
                low, high = im.getextrema()
                if high - low < 20 or im.getpixel((0, 0)) != 255:
                    raise ValueError("blank reference or missing white background")
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Invalid image {path.name}: {exc}") from exc


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key {key}")
        obj[key] = value
    return obj


def _invalid_number(token):
    raise ValueError(f"non-finite JSON number: {token}")


def _table_doc(doc):
    if not isinstance(doc, dict):
        raise ValueError("expected table_samples object")
    cw, ch = doc.get("canvas_width"), doc.get("canvas_height")
    if not (_number(cw) and _number(ch) and 100 <= cw <= 10000 and 100 <= ch <= 10000):
        raise ValueError("invalid table canvas dimensions")
    rules = doc.get("rule_lines_y")
    if not isinstance(rules, list) or not all(_number(y) and 0 <= y <= ch for y in rules):
        raise ValueError("invalid table rule_lines_y")
    captures = doc.get("captures")
    if not isinstance(captures, list):
        raise ValueError("expected table captures list")
    seen = set()
    for item in captures:
        if not isinstance(item, dict):
            raise ValueError("expected table capture object")
        cid = item.get("id")
        if not isinstance(cid, str) or not re.fullmatch("[0-9a-f]{32}", cid) or cid in seen:
            raise ValueError(f"invalid or duplicate table capture id: {cid!r}")
        seen.add(cid)
        ts = item.get("timestamp")
        if not isinstance(ts, str):
            raise ValueError("missing table capture timestamp")
        parsed = datetime.fromisoformat(ts)
        if parsed.tzinfo is None:
            raise ValueError("table capture timestamp must include timezone")
        strokes = item.get("strokes")
        if not isinstance(strokes, list) or not 1 <= len(strokes) <= 2048:
            raise ValueError("expected 1..2048 table strokes")
        n = 0
        for line in strokes:
            if not isinstance(line, list) or not line:
                raise ValueError("empty or invalid table stroke")
            n += len(line)
            if n > 200_000:
                raise ValueError("too many table points")
            for p in line:
                if not (isinstance(p, list) and len(p) == 4 and all(_number(v) for v in p)
                        and 0 <= p[0] <= cw and 0 <= p[1] <= ch and 0 <= p[2] <= 1 and p[3] >= 0):
                    raise ValueError("invalid table stroke point")


def _load_samples(folder, targets, *, incoming=False):
    symbols, refs = targets
    result, ids, images = {}, set(), set()
    for name in SAMPLE_FILES:
        path = folder / name
        result[name] = {}
        if not path.exists():
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique,
                             parse_constant=_invalid_number)
            if name == TABLES:
                _table_doc(doc)
                result[name] = doc
                continue
            if not isinstance(doc, dict):
                raise ValueError("expected an object keyed by glyph")
            for ch, entry in doc.items():
                if name == MATH:
                    if ch not in symbols or not isinstance(entry, list) or not entry:
                        raise ValueError(f"invalid math symbol or variants {ch!r}")
                    for variant in entry:
                        _capture(variant)
                        key = variant.get("variant_id")
                        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key) or key in ids:
                            raise ValueError(f"invalid or duplicate variant_id for {ch}")
                        ids.add(key)
                elif not is_hanzi(ch):
                    raise ValueError(f"expected a single Hanzi, got {ch!r}")
                elif name == GENERATED:
                    # Colab emits zero to three accepted variants, without timestamps.
                    if not isinstance(entry, list):
                        raise ValueError("expected a list of SDT variants")
                    for variant in entry:
                        if not isinstance(variant, dict):
                            raise ValueError("invalid SDT variant")
                        _paths(variant.get("strokes"), generated=True)
                else:
                    _capture(entry)
                    if name == MANIFEST:
                        png = f"{ord(ch):04X}_{ch}.png"
                        if ch not in refs or entry.get("png") != png:
                            raise ValueError(f"invalid reference name for {ch}")
                        _image(path.parent / png, reference=True)
                        images.add(f"sdt_refs/{png}")
            result[name] = doc
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    if incoming:
        for path in folder.rglob("*"):
            rel = path.relative_to(folder).as_posix()
            if (path.is_file() and rel not in SAMPLE_FILES and rel not in images and
                    path.suffix.lower() in (".json", ".png")):
                raise ValueError(f"Unexpected sample file or orphan reference: {rel}")
    return result


def _remote_time(serial, name):
    path = shlex.quote(f"{REMOTE}/{name}")
    value = _adb("-s", serial, "shell", f"if [ -f {path} ]; then stat -c %Y {path}; else echo missing; fi")
    return None if value == "missing" else int(value)


def _push(serial, local, name):
    remote = f"{REMOTE}/{name}"
    temp = remote + ".tmp"
    _adb("-s", serial, "push", str(local), temp)
    _adb("-s", serial, "shell", f"mv -f {shlex.quote(temp)} {shlex.quote(remote)}")


def _check_capture_dirs(serial, *, timeout=5):
    """Check all four paths against the installed app's UID in one shell call."""
    check = (f"cmd package list packages -U --user current {PACKAGE} && "
             f"for d in {shlex.join(CAPTURE_DIRS)}; do "
             'if [ -L "$d" ]; then echo invalid; '
             'elif [ -d "$d" ]; then stat -c %u "$d" || exit 1; '
             'elif [ -e "$d" ]; then echo invalid; else echo missing; fi; done')
    output = _adb("-s", serial, "shell", check, timeout=timeout)
    uid = re.search(rf"^package:{re.escape(PACKAGE)} uid:(\d+)$", output, re.MULTILINE)
    owners = output.splitlines()[-len(CAPTURE_DIRS):]
    if not uid or len(owners) != len(CAPTURE_DIRS):
        raise OSError(f"Cannot verify {PACKAGE} storage ownership. Unlock the tablet and retry.")
    missing, shell_dirs = [], []
    for path, owner in zip(CAPTURE_DIRS, owners):
        if owner == "missing":
            missing.append(path)
        elif owner == SHELL_UID:
            shell_dirs.append(path)
        elif owner != uid.group(1):
            raise OSError(f"Unexpected owner or invalid directory at {path}: {owner}. "
                          f"Expected app UID {uid.group(1)}. Back up the tablet files and check permissions.")
    return missing, shell_dirs


def _remove_shell_dirs(serial, shell_dirs):
    # Inspect each affected subtree once, including hidden files, before changing anything.
    roots = shlex.join(path for path in shell_dirs
                       if not any(path.startswith(parent + "/") for parent in shell_dirs))
    entries = _adb("-s", serial, "shell", f"find {roots} ! -type d -print0")
    files = set(entries.split("\0")) - {""}
    unexpected = files - {f"{REMOTE}/inventory.json", f"{REMOTE}/qa_flagged_hanzi.json"}
    if unexpected:
        raise OSError(f"Refusing to remove shell-owned capture directories containing {min(unexpected)}. "
                      f"Back up {REMOTE} with adb pull, verify the backup, then move the files "
                      "out of the affected directories and retry adb-install.")
    if files:
        _adb("-s", serial, "shell", "rm", "-f", *sorted(files))
    # rmdir cannot delete data, even if a file appears after the scan.
    _adb("-s", serial, "shell", f"find {roots} -depth -type d -exec rmdir {{}} +")


def _prepare_capture_dirs(serial):
    # On Android FUSE the creator owns the directory. Only the app may create these.
    missing, shell_dirs = _check_capture_dirs(serial)
    if shell_dirs:
        _remove_shell_dirs(serial, shell_dirs)
    try:
        if not missing and not shell_dirs:
            return
        _adb("-s", serial, "shell", "am", "start", "-W", "-n", PACKAGE + "/.MainActivity")
        deadline = time.monotonic() + 5
        while (remaining := deadline - time.monotonic()) > 0:
            missing, shell_dirs = _check_capture_dirs(serial, timeout=remaining)
            if not missing and not shell_dirs:
                return
            time.sleep(min(0.2, remaining))
        raise OSError(f"Timed out waiting for {PACKAGE} to own {', '.join(missing + shell_dirs)}. "
                      "Unlock the tablet, open the capture app and check for storage errors.")
    finally:
        # Stop before pushing, including on --no-launch and after a failed bootstrap.
        _adb("-s", serial, "shell", "am", "force-stop", PACKAGE)


def install(apk=DEFAULT_APK, serial=None, no_launch=False, *, data_dir=None):
    serial = device(serial)
    data = Path(data_dir or DATA_DIR)
    if not Path(apk).is_file():
        raise ValueError(f"Missing APK {apk}. Build it with android_capture\\build.ps1 --offline assembleDebug")
    if not (data / "inventory.json").is_file():
        raise ValueError("Missing data/inventory.json. Run python -m src.cli inventory")
    qa = data / "qa_flagged_hanzi.json"
    if qa.exists():
        _validate_flags(qa)
    folder = data / "user_samples"
    targets = _targets(data)
    desktop = _load_samples(folder, targets)
    samples = [p for p in folder.rglob("*") if p.is_file() and not p.is_symlink()
               and not p.name.endswith(".tmp")
               and (p.relative_to(folder).as_posix() in SAMPLE_FILES
                    or p.relative_to(folder).as_posix().startswith("sdt_refs/"))]
    _adb("-s", serial, "install", "-r", str(apk))
    _prepare_capture_dirs(serial)
    _push(serial, data / "inventory.json", "inventory.json")
    if qa.exists():
        _push(serial, qa, qa.name)

    # The reference set is a unit: never mix a skipped manifest with replaced PNGs.
    pending, protected, existing = [], set(), set()
    for path in samples:
        name = path.relative_to(data).as_posix()
        stamp = _remote_time(serial, name)
        group = "references" if name.startswith("user_samples/sdt_refs/") else name
        if stamp is not None:
            existing.add(group)
            if stamp >= int(path.stat().st_mtime):
                protected.add(group)
        pending.append((name, path, group))
    with tempfile.TemporaryDirectory(prefix="handwriting-install-") as temp:
        # A newer desktop file may still lack variants drawn independently on the tablet.
        # Seed from the union in staging, without changing the desktop during install.
        if existing - protected:
            snapshot = Path(temp) / "user_samples"
            _adb("-s", serial, "pull", f"{REMOTE}/user_samples", str(snapshot))
            if not snapshot.is_dir() or (snapshot / "sdt_refs/.pending.tmp").exists():
                raise ValueError("Incomplete tablet snapshot. Open the app to recover before installing.")
            tablet = _load_samples(snapshot, targets)
            merged, images = _merge(tablet, desktop)
        else:
            merged, images = desktop, None
        for name, path, group in sorted(pending, key=lambda row: row[0].endswith(MANIFEST)):
            if group in protected:
                print(f"Kept tablet copy: {name}")
                continue
            relative = path.relative_to(folder).as_posix()
            if relative in (MATH, OVERRIDES, MANIFEST, TABLES) and merged[relative] != desktop[relative]:
                path = Path(temp) / "merged" / relative
                write_json(path, merged[relative])
            elif group == "references" and relative != MANIFEST and images is not None and relative not in images:
                continue
            _push(serial, path, name)
    if not no_launch:
        _adb("-s", serial, "shell", "am", "start", "-n", PACKAGE + "/.MainActivity")
    print(f"Installed {PACKAGE} on {serial}. Samples: {REMOTE}")


def _merge(local, tablet):
    """Union stable math IDs. A reference image follows its winning manifest record."""
    merged = {name: doc.copy() for name, doc in local.items()}
    ids = {v["variant_id"]: (ch, v) for ch, rows in local[MATH].items() for v in rows}
    for ch, rows in tablet[MATH].items():
        result = list(local[MATH].get(ch, ()))
        for row in rows:
            existing = ids.get(row["variant_id"])
            if existing is None:
                result.append(row)
            elif existing != (ch, row):
                raise ValueError(f"Conflicting variant_id for {ch}: {row['variant_id']}")
        merged[MATH][ch] = result

    images = []
    for name in (OVERRIDES, MANIFEST):
        for ch, row in tablet[name].items():
            old = local[name].get(ch)
            if old is not None:
                if _time(row) == _time(old) and row != old:
                    raise ValueError(f"Conflicting {name} timestamps for {ch}")
                if _time(row) <= _time(old):
                    continue
            merged[name][ch] = row
            if name == MANIFEST:
                images.append("sdt_refs/" + row["png"])
    # Model output is owned by the PC. A previous install may have seeded an older copy.
    for ch, rows in tablet[GENERATED].items():
        if ch not in local[GENERATED]:
            merged[GENERATED][ch] = rows
    # Union table captures by stable id.
    local_tbl, tablet_tbl = local.get(TABLES) or {}, tablet.get(TABLES) or {}
    if tablet_tbl:
        if not local_tbl:
            merged[TABLES] = tablet_tbl
        else:
            out_caps = list(local_tbl.get("captures", ()))
            by_id = {c["id"]: c for c in out_caps}
            for item in tablet_tbl.get("captures", ()):
                prev = by_id.get(item["id"])
                if prev is None:
                    out_caps.append(item)
                    by_id[item["id"]] = item
                elif prev != item:
                    raise ValueError(f"Conflicting table capture id: {item['id']}")
            merged[TABLES] = {**local_tbl, "captures": out_caps}
    return merged, images


def _commit(changes, backup):
    """All inputs have passed validation. Roll back previous replacements on I/O failure."""
    undo = []
    try:
        for path, content in changes.items():
            saved = None
            if path.exists():
                saved = backup / str(len(undo))
                shutil.copyfile(path, saved)
            if isinstance(content, Path):
                atomic_write(path, content.read_bytes())
            else:
                write_json(path, content)
            undo.append((path, saved))
    except (OSError, ValueError):
        for path, saved in reversed(undo):
            if saved is None:
                path.unlink(missing_ok=True)
            else:
                atomic_write(path, saved.read_bytes())
        raise


def _stage(serial, root):
    for name in ("user_samples", "paper_photos"):
        dest = root / name  # adb pull creates the directory; precreating it would nest it.
        try:
            _adb("-s", serial, "pull", f"{REMOTE}/{name}", str(dest))
        except OSError as error:
            if "does not exist" in str(error) and not dest.exists():
                continue
            raise
        if not dest.is_dir():
            raise ValueError(f"adb pull did not create {dest}")
    if not any(root.iterdir()):
        raise ValueError("Capture directories missing. Install and open the capture app first.")
    for path in root.rglob("*"):
        if path.is_symlink() or path.name == ".pending.tmp":
            raise ValueError(f"Unsafe or incomplete capture: {path.name}. Reopen the app and retry.")


def sync(serial=None, dry_run=False, *, data_dir=None):
    serial = device(serial)
    data = Path(data_dir or DATA_DIR)
    samples, photos = data / "user_samples", data / "paper_photos"
    targets = _targets(data)
    with tempfile.TemporaryDirectory(prefix="handwriting-") as temp:
        staged = Path(temp)
        _stage(serial, staged)
        incoming = staged / "user_samples"
        tablet = _load_samples(incoming, targets, incoming=True)
        local = _load_samples(samples, targets)
        merged, images = _merge(local, tablet)
        changes = {samples / name: incoming / name for name in images}
        for name, doc in merged.items():
            if doc != local[name]:
                # Keep the original UTF-8 bytes whenever no record-level merge is needed.
                changes[samples / name] = incoming / name if doc == tablet[name] else doc
        photo_names = {p.name for p in photos.glob("*") if p.is_file()
                       and p.suffix.lower() in (".jpg", ".jpeg", ".png")}
        for path in (staged / "paper_photos").glob("*"):
            if path.name.endswith(".tmp"):
                continue
            if not path.is_file() or path.suffix.lower() not in (".jpg", ".jpeg"):
                raise ValueError(f"Unexpected paper photo: {path.name}")
            _image(path)
            target = photos / path.name
            if target.exists():
                if target.read_bytes() != path.read_bytes():
                    raise ValueError(f"Paper photo name conflict: {path.name}")
            else:
                changes[target] = path
            photo_names.add(path.name)
        if not dry_run:
            _commit(changes, staged)

    counts = dict(math_symbols=len(merged[MATH]), variants=sum(map(len, merged[MATH].values())),
                  sdt_refs=len(merged[MANIFEST]), overrides=len(merged[OVERRIDES]),
                  paper_photos=len(photo_names))
    print(f"{'Dry run, would update' if dry_run else 'Updated'} {len(changes)} files from {serial}.")
    print(f"Math symbols {counts['math_symbols']}/{len(targets[0])}, variants {counts['variants']}, "
          f"SDT refs {counts['sdt_refs']}/{len(targets[1])}, overrides {counts['overrides']}, "
          f"paper photos {counts['paper_photos']}")
    print("Next: python -m src.cli render --seed 42")
    return counts
