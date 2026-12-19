"""Host side of Stage 5. Only the background Blender process imports bpy."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from ..storage import read_json, write_json
from .paper_bg import paper_photos, read_photo
from .stationery import analyze_stationery


SCU_PHOTO = "20261213T145857009746Z_0deb16bafb4c.jpg"
SCENE_SCRIPT = Path(__file__).with_name("cycles_scene.py")


def resolve_blender(path=None):
    """An explicit executable takes precedence over discovery, even if missing."""
    requested = path or os.environ.get("BLENDER_BIN")
    binary = shutil.which(str(requested or "blender"))
    if not binary and not requested and os.name == "nt":
        binary = shutil.which(r"D:\Blender\blender.exe")
    if not binary:
        raise FileNotFoundError(f"Cannot run {requested or 'Blender'}. Set --blender-bin PATH.")
    return Path(binary).resolve()


def blender_stationery(directory):
    """Use the same full-frame calibration for layout and all four UV textures."""
    source = Path(directory) / SCU_PHOTO
    for path in ([source] if source.is_file() else paper_photos(directory)):
        geometry = analyze_stationery(path)
        if geometry and geometry.full_bleed:
            return path, geometry
    raise ValueError(f"Blender requires a full-bleed ruled stationery photo in {directory}")


def stationery_albedo(rgb):
    """Divide out a smooth RGB illuminant estimated only on unprinted stock.

    Keep the original pixel grid, including the slight bends in the rules.
    Normalized convolution excludes coloured print and dark specks from both
    the local sum and its weight, avoiding bright halos around the letterhead.
    """
    h, w = rgb.shape[:2]
    # The source scan includes a few pixels of black table at two corners.
    # Reflect a narrow unprinted rim without shifting any interior pixels.
    rim = max(1, round(.004 * min(w, h)))
    rgb = cv2.copyMakeBorder(rgb[rim:-rim, rim:-rim], rim, rim, rim, rim, cv2.BORDER_REFLECT)
    lo, hi = rgb.min(axis=2), rgb.max(axis=2)
    blank = ((hi-lo < 20) & (lo > 100)).astype(np.uint8)
    blank = cv2.erode(blank, None, iterations=max(1, rim//3))
    if blank.mean() < .25:
        raise ValueError("Too little unprinted neutral paper to estimate lighting")

    def smooth(values):
        small = cv2.resize(values.astype(np.float32), (96, 136), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(small, (0, 0), 4.0)

    weights = smooth(blank)
    # Ratios in the power-law part of sRGB, including its 0.055 offset.
    lamp = smooth(rgb * blank[:, :, None]) / np.maximum(weights[:, :, None], 1e-5)
    lamp = cv2.resize(lamp, (w, h), interpolation=cv2.INTER_CUBIC)
    offset = .055 * 255
    stock = np.float32([234, 233, 229])
    result = (rgb.astype(np.float32) + offset) * (stock + offset) / (lamp + offset) - offset
    return Image.fromarray(np.clip(result + .5, 0, 255).astype(np.uint8))


def desk_grain(seed, width=3200, height=4000):
    """A 320 x 400 mm slice through growth rings, with long open pores.

    This scalar field drives both the colour and relief of the wood in Cycles.
    It contains no illumination, shadows or camera effects.
    """
    rng = np.random.default_rng(seed % 2**64)
    size = width, height
    x = np.linspace(-160, 160, width, dtype=np.float32)[None, :]
    y = np.linspace(-200, 200, height, dtype=np.float32)[:, None]

    def noise(rows, cols):
        return cv2.resize(rng.standard_normal((rows, cols), dtype=np.float32),
                          size, interpolation=cv2.INTER_CUBIC)

    # Warp all scales of grain together. Slow changes in cutting depth give
    # curved arches near the heart and straighter lines farther away.
    across = y + .055*x + 2.7*noise(9, 3) + .28*noise(32, 6)
    radius = np.hypot(across + 86, 48 + .055*x + 2*noise(4, 3))
    rings = radius * 1.65 + .75*np.sin(radius*.47) + .16*noise(240, 24)
    latewood = (.5 + .5*np.sin(rings))**9
    fibres = noise(height, 16)*8 + noise(height, 75)*6 + noise(280, 6)*7
    fibres -= np.maximum(noise(height, 120)-1.25, 0)*48
    fibres = cv2.remap(fibres, np.broadcast_to(np.arange(width, dtype=np.float32), across.shape),
                       (across+200)*((height-1)/400), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT)
    grain = 141 + fibres + noise(16, 3)*10 - latewood*44 + np.sin(rings)*6
    return Image.fromarray(np.clip(grain, 0, 255).astype(np.uint8))


def _finish(frame, destination, seed, number):
    """Apply mild lens falloff, sharpening and sensor grain before 4:4:4 JPEG."""
    rng = np.random.default_rng([seed % 2**64, number])
    rgb = read_photo(frame)
    soft = cv2.GaussianBlur(rgb, (0, 0), .85)
    sharp = cv2.addWeighted(rgb, 1.33, soft, -.33, 0)
    y, x = np.mgrid[-1:1:75j, -1:1:53j].astype(np.float32)
    vignette = cv2.resize(1 - .024*(.5*x*x + y*y)**1.5, rgb.shape[1::-1])
    sharp = cv2.multiply(sharp, cv2.cvtColor(vignette, cv2.COLOR_GRAY2RGB), dtype=cv2.CV_8U)
    noise = rng.standard_normal(rgb.shape[:2], dtype=np.float32)
    grain = cv2.convertScaleAbs(noise, alpha=1.15, beta=12)
    final = cv2.addWeighted(sharp, 1, cv2.cvtColor(grain, cv2.COLOR_GRAY2RGB), 1, -12)
    Image.fromarray(final).save(destination, quality=96, subsampling=0)


def render_document(pages, root, *, source, executable, seed, samples, height, device, save_blend):
    """Send one document to Cycles, then attach photos and camera data to the report."""
    albedo = root / "stationery_albedo.png"
    stationery_albedo(read_photo(source)).save(albedo, compress_level=2)
    with TemporaryDirectory(dir=root.resolve(), prefix=".cycles-") as folder:
        work = Path(folder)
        wood = work / "wood.png"
        desk_grain(seed).save(wood, compress_level=1)
        job = dict(seed=seed, samples=samples, height=height, device=device,
                   stationery=str(albedo.resolve()), wood=str(wood), save_blend=save_blend, pages=[])
        for page in pages:
            textures = {key: str(Path(page["paths"][key]).resolve())
                        for key in ("ink_rgba", "bump", "roughness")}
            job["pages"].append(dict(number=page["page"], **textures))
        manifest = work / "job.json"
        write_json(manifest, job)
        command = [str(executable), "--background", "--factory-startup", "--python-exit-code", "1", "--quiet",
                   "--python", str(SCENE_SCRIPT.resolve()), "--", str(manifest)]
        print(f"Cycles: {len(pages)} page(s), {height}px high, {samples} samples", flush=True)
        # Inherit stdout for the Blender script's per-page progress messages.
        process = subprocess.run(command, cwd=work, stderr=subprocess.PIPE)
        result = read_json(work / "result.json")
        if process.returncode or not result:
            log = process.stderr.decode("utf-8", errors="replace")
            raise OSError(f"Blender failed (exit {process.returncode}):\n{log[-3000:]}")
        for page in pages:
            number = page["page"]
            info = result["pages"][str(number)]
            photo = root / f"photo_page_{number:02d}.jpg"
            _finish(work / f"{number}.png", photo, seed, number)
            page["paths"]["photo"] = str(photo)
            page["seconds"] = round(page["seconds"] + info["render_seconds"], 3)
            page["background"] = dict(mode="blender", source=str(source), detection="full_bleed",
                                      **info)
            print(f"Page {number}  {result['device']}  {page['seconds']:.2f}s  {photo}", flush=True)
        settings = dict(version=result["version"], device=result["device"], samples=samples,
                        stationery_albedo=str(albedo))
        if save_blend:
            settings["blends"] = []
            multi = result.get("multi_blend", False)

            # Retain compatibility with existing single-scene jobs.
            for page in (pages if multi else pages[:1]):
                n = page["page"]
                dst = root / f"page_{n:02d}.blend"
                src = work / (
                    f"{n}.blend" if multi else "scene.blend"
                )

                src.replace(dst)
                settings["blends"].append(str(dst))

            settings["blend"] = settings["blends"][0]
        return settings
