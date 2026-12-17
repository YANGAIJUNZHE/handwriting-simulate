"""Replace complete files atomically, including on Windows."""

import json
import os
import tempfile
from pathlib import Path


def read_json(path: Path, *, default=None):
    """Use the default only for missing files. Never silently reset corrupt data."""
    try:
        with path.open(encoding="utf-8-sig") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return default


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(handle.name, path)
    finally:
        Path(handle.name).unlink(missing_ok=True)


def write_json(path: Path, value, *, pretty: bool = False) -> None:
    options = {"indent": 2} if pretty else {"separators": (",", ":")}
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, **options)
    atomic_write(path, (encoded + "\n").encode("utf-8"))
