"""Run in a fresh Colab GPU runtime."""
import sys, subprocess, json, hashlib, zipfile, io
from pathlib import Path

SEED, BATCH = 42, 24
CHECKPOINT = CHECKPOINT_SHA256 = CONTENT_PKL = ""
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=True)
WORK = Path("/content/hanzi-sdt")
WORK.mkdir(exist_ok=True)
REPO = WORK / "SDT"
REVISION = "ba1da572c5c9947a192672e7de639987b878603f"
OFFICIAL = "https://drive.google.com/drive/folders/1LendizOwcNXlyY946ThS8HQ4wJX--YL7"


def pip_install(*packages):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)

# Test in a separate interpreter before importing torch here.
probe = "import torch, torchvision; print(torch.__version__, torchvision.__version__); torch.ones(1, device='cuda').item()"
if subprocess.run([sys.executable, "-c", probe]).returncode:
    pip_install("--force-reinstall", "torch==2.8.0", "torchvision==0.23.0",
                "--index-url", "https://download.pytorch.org/whl/cu126")
pip_install("einops==0.8.1", "PyYAML>=6.0.2", "gdown>=6.5.2", "Pillow>=10.1", "numpy>=1.26")
FONT = Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc")
if not FONT.is_file():
    subprocess.run(["apt-get", "update", "-qq"], check=True)
    subprocess.run(["apt-get", "install", "-y", "-qq", "fonts-noto-cjk"], check=True)
if not REPO.exists():
    subprocess.run(["git", "clone", "https://github.com/dailenson/SDT.git", str(REPO)], check=True)
subprocess.run(["git", "-C", str(REPO), "checkout", "--detach", REVISION], check=True)
sys.path.insert(0, str(REPO))

import numpy as np
import torch, torchvision, gdown, yaml
from PIL import Image, ImageDraw, ImageFont
from models import model as sdt
if not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU runtime, then run all cells again.")
print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0))
torch.manual_seed(SEED)


def read_inputs(items):
    inventory, refs = None, {}
    def add(filename, data):
        nonlocal inventory
        name = Path(filename).name
        if name == "inventory.json":
            inventory = json.loads(data.decode("utf-8-sig"))
        elif name.lower().endswith(".png") and not name.startswith("._"):
            with Image.open(io.BytesIO(data)) as im:
                if im.size != (256, 256):
                    raise ValueError(f"Expected a 256x256 reference: {name}")
                gray = im.convert("L")
                if gray.getextrema()[1] - gray.getextrema()[0] < 20:
                    raise ValueError(f"Blank reference: {name}")
                refs[name] = np.asarray(gray.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.float32)/255
    for name, data in items:
        if name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                for item in archive.infolist():
                    if item.filename.lower().endswith(("inventory.json", ".png")) and item.file_size < 5_000_000:
                        add(item.filename, archive.read(item))
        else:
            add(name, data)
    if inventory is None or len(refs) != 20:
        raise ValueError(f"Supply inventory.json and 20 distinct reference PNGs (found {len(refs)})")
    names = {r["glyph"] for r in inventory["sdt_reference_hanzi"]}
    if all("_" in p and len(Path(p).stem.split("_")[-1]) == 1 for p in refs):
        if {Path(p).stem.split("_")[-1] for p in refs} != names:
            raise ValueError("Reference characters do not match inventory.json")
    chars = list(dict.fromkeys(r["glyph"] for r in inventory["hanzi"]))
    if not chars or any(len(c) != 1 for c in chars):
        raise ValueError("Invalid inventory.hanzi")
    return chars, np.stack([refs[k] for k in sorted(refs)])[:, None, :, :]

archive_path = Path("/content/colab_sdt_input.zip")
chars, reference_pixels = read_inputs([(archive_path.name, archive_path.read_bytes())])
if len(chars) != 384:
    raise ValueError(f"Expected 384 characters, found {len(chars)}")
print(len(chars), reference_pixels.shape, flush=True)


from unittest.mock import patch

def fetch_checkpoint(source):
    if source and not source.startswith("https://"):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    target = WORK / "chinese-generator.pth"
    if source:
        gdown.download(url=source, output=str(target), quiet=False)
    else:
        listing = gdown.download_folder(url=OFFICIAL, skip_download=True, quiet=True)
        chinese = [f for f in listing if "chinese" in f.path.lower() and f.path.lower().endswith(".pth")]
        if not chinese:
            raise RuntimeError("No Chinese generator found. Supply CHECKPOINT from saved_weights/Chinese.")
        selected = max(chinese, key=lambda f: f.path)
        print(selected.path)
        gdown.download(id=selected.id, output=str(target), quiet=False)
    return target

checkpoint = fetch_checkpoint(CHECKPOINT.strip())
with checkpoint.open("rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()
if CHECKPOINT_SHA256 and digest != CHECKPOINT_SHA256.strip().lower():
    raise ValueError("Checkpoint SHA-256 mismatch")
settings = yaml.safe_load((REPO/"configs/CHINESE_USER.yml").read_text())["MODEL"]
# The state dict includes both CNNs. Skip the redundant ImageNet download.
resnet18 = torchvision.models.resnet18
with patch.object(torchvision.models, "resnet18", lambda **kw: resnet18(weights=None)):
    model = sdt.SDT_Generator(num_encoder_layers=settings["ENCODER_LAYERS"],
                              num_head_layers=settings["NUM_HEAD_LAYERS"],
                              wri_dec_layers=settings["WRI_DEC_LAYERS"],
                              gly_dec_layers=settings["GLY_DEC_LAYERS"])
state = torch.load(checkpoint, map_location="cpu", weights_only=True)
state = state.get("state_dict", state)
model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
del state
model = model.eval().cuda()
print("Generator loaded", digest)


content = {}
import pickle
dataset = "https://drive.google.com/drive/folders/17Ju2chVwlNvoX7HCKrhJOqySK-Y-hU8K"
listing = gdown.download_folder(url=dataset, skip_download=True, quiet=True)
pkl_path = WORK / "Chinese_content.pkl"
if not pkl_path.is_file():
    direct = [f for f in listing if Path(f.path).name == "Chinese_content.pkl"]
    if direct:
        gdown.download(id=direct[0].id, output=str(pkl_path), quiet=False)
    else:
        zips = [f for f in listing if "casia_chinese" in Path(f.path).name.lower() and Path(f.path).name.lower().endswith(".zip")]
        if not zips:
            raise RuntimeError(f"Could not find Chinese_content.pkl or CASIA_CHINESE.zip in {[f.path for f in listing]}")
        zip_target = WORK / "CASIA_CHINESE.zip"
        print("Downloading", zips[0].path, flush=True)
        gdown.download(id=zips[0].id, output=str(zip_target), quiet=False)
        with zipfile.ZipFile(zip_target) as zf:
            match = next((n for n in zf.namelist() if Path(n).name == "Chinese_content.pkl"), None)
            if not match:
                raise RuntimeError("Chinese_content.pkl not found inside CASIA_CHINESE.zip")
            pkl_path.write_bytes(zf.read(match))
        zip_target.unlink(missing_ok=True)
with pkl_path.open("rb") as f:
    content = pickle.load(f)
if not isinstance(content, dict) or len(content) < 3000:
    raise RuntimeError(f"Invalid Chinese_content.pkl: type={type(content)}, len={len(content) if isinstance(content, dict) else 0}")
sample_k = next(k for k in chars if k in content)
sample_arr = np.asarray(content[sample_k], dtype=np.float32)
print(f"Loaded Chinese_content.pkl: {len(content)} chars, sample '{sample_k}' shape={sample_arr.shape} min={sample_arr.min():.1f} max={sample_arr.max():.1f} mean={sample_arr.mean():.1f}", flush=True)
print(f"Style refs shape={reference_pixels.shape} min={reference_pixels.min():.3f} max={reference_pixels.max():.3f} mean={reference_pixels.mean():.3f}", flush=True)

content_font = ImageFont.truetype(str(FONT), 55, index=2)
font_chars = []
def content_image(ch):
    if ch in content:
        arr = np.asarray(content[ch], dtype=np.float32).squeeze()
        if arr.shape != (64, 64):
            raise ValueError(f"Bad content shape for {ch}: {arr.shape}")
        return arr / 255. if arr.max() > 1.5 else arr
    font_chars.append(ch)
    image = Image.new("L", (64, 64), 255)
    drawing = ImageDraw.Draw(image)
    l, t, r, b = drawing.textbbox((0, 0), ch, font=content_font)
    drawing.text(((64-l-r)/2, (64-t-b)/2), ch, font=content_font, fill=0)
    return np.asarray(image, dtype=np.float32)/255.

content_pixels = np.stack([content_image(ch) for ch in chars])[:, None]
targets = torch.from_numpy(content_pixels).cuda()
references = torch.from_numpy(reference_pixels).cuda()
print("Content", tuple(targets.shape), "from_pkl", len(chars) - len(font_chars), "from_font", len(font_chars), flush=True)



"""Portable contact sheet and unit-square stroke checks, also embedded in Colab."""

from math import ceil, hypot, isfinite
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def stroke_variants(entry):
    """Accept the record, list of records, paths and list of paths in hanzi_track."""
    if isinstance(entry, dict):
        entry = entry.get("variants", entry.get("strokes"))
    if not isinstance(entry, list) or not entry:
        return [[]]
    if isinstance(entry[0], dict):
        return [item.get("strokes", []) if isinstance(item, dict) else [] for item in entry]
    try:
        if isinstance(entry[0][0][0], (list, tuple)):
            return entry
    except (IndexError, TypeError, KeyError):
        return [[]]
    return [entry]


def stroke_issue(char, strokes):
    if not isinstance(strokes, list) or not strokes or not all(strokes):
        return "empty"
    length, xs, ys = 0., [], []
    try:
        for path in strokes:
            last = None
            for point in path:
                if len(point) < 2 or not all(isfinite(v) for v in point):
                    return "nonfinite"
                x, y = point[:2]
                if last is not None:
                    length += hypot(x-last[0], y-last[1])
                xs.append(x)
                ys.append(y)
                last = (x, y)
    except (TypeError, ValueError, IndexError, KeyError, OverflowError):
        return "invalid"
    if not xs:
        return "empty"
    w, h = max(xs)-min(xs), max(ys)-min(ys)
    if max(w, h) < .14 or (min(w, h) < .025 and char not in "一丨") or length < .1:
        return "collapsed"
    if max(w, h) > 1.15 or min(min(xs), min(ys)) < -.1 or max(max(xs), max(ys)) > 1.1:
        return "exploded"
    if length > 32 or len(xs) > 1200 or len(strokes) > 55:
        return "runaway"
    return None


def contact_sheet(samples, output, font_path, prior_flags=()):
    """Draw each variant beside a typeset reference. Return plain Tab 3 IDs."""
    if not isinstance(samples, dict) or any(not isinstance(k, str) or len(k) != 1 for k in samples):
        raise ValueError("Expected a JSON object keyed by single characters")
    rows = [(ch, stroke_variants(entry)) for ch, entry in samples.items()]
    n = max((len(paths) for _, paths in rows), default=1)
    columns = min(6, max(1, len(rows)))
    width, height = 76 + 86*n, 104
    out = Image.new("RGB", (max(350, columns*width), 52 + height*max(1, ceil(len(rows)/columns))), "#eef1f5")
    draw = ImageDraw.Draw(out)
    label = ImageFont.truetype(str(font_path), 32)
    small = ImageFont.load_default(size=13)
    ink, alert = "#19243b", "#a02c34"
    flagged = []
    for i, (ch, variants) in enumerate(rows):
        x, y = (i % columns)*width, 52 + (i//columns)*height
        issues = [stroke_issue(ch, paths) for paths in variants]
        bad = any(issues) or ch in prior_flags
        if bad:
            flagged.append(ch)
        draw.rectangle((x+3, y+3, x+width-3, y+height-3), fill="white",
                       outline=alert if bad else "#d8dfe8", width=2 if bad else 1)
        draw.text((x+36, y+40), ch, fill=alert if bad else ink, anchor="mm", font=label)
        draw.text((x+36, y+77), f"U+{ord(ch):04X}", fill="#52617b", anchor="mm", font=small)
        for j, (paths, issue) in enumerate(zip(variants, issues)):
            u = x+76+86*j
            if issue:
                draw.text((u+40, y+50), issue, fill=alert, anchor="mm", font=small)
                continue
            tile = Image.new("RGB", (168, 168), "white")
            pen = ImageDraw.Draw(tile)
            for path in paths:
                pts = [(15+138*p[0], 15+138*p[1]) for p in path]
                if len(pts) == 1:
                    px, py = pts[0]
                    pen.ellipse((px-3, py-3, px+3, py+3), fill=ink)
                else:
                    pen.line(pts, fill=ink, width=5, joint="curve")
            out.paste(tile.resize((84, 84), Image.Resampling.LANCZOS), (u, y+10))
    draw.text((16, 26), f"SDT    /    {len(rows)} characters    /    {len(flagged)} flagged",
              fill=ink, font=ImageFont.load_default(size=16), anchor="lm")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    out.save(output)
    return flagged


# Official deterministic GMM decoding (matches models/gmm.py) with optional tiny noise only if retrying duplicates.
_gmm_noise = 0.0
def sample_gmm_clean(output):
    gmm_pred = output.reshape(-1, 123)
    logits, mx, my, sx, sy, corr = gmm_pred[:, 3:].chunk(6, dim=1)
    component = logits.argmax(dim=1, keepdim=True)
    dx = mx.gather(1, component)
    dy = my.gather(1, component)
    if _gmm_noise > 0.0:
        rho = corr.gather(1, component).tanh()
        z = torch.randn_like(rho)
        other = rho * z + (1 - rho.square()).clamp_min(0).sqrt() * torch.randn_like(rho)
        dx = dx + _gmm_noise * sx.gather(1, component).clamp(max=0).exp() * z
        dy = dy + _gmm_noise * sy.gather(1, component).clamp(max=0).exp() * other
    pen = torch.nn.functional.one_hot(gmm_pred[:, :3].argmax(dim=-1), 3).to(gmm_pred)
    return torch.cat((dx, dy, pen), dim=1)


def decode_sequence(seq, char):
    points = [[0., 0.]]
    paths = []
    x = y = 0.
    for row in seq:
        if not np.isfinite(row).all():
            return [], "nonfinite"
        dx, dy, down, up, stop = row
        if stop > .5:
            break
        x += float(dx)
        y += float(dy)
        points.append([x, y])
        if up > .5:
            paths.append(points)
            points = []
    else:
        return [], "missing-eos"
    if points:
        paths.append(points)
    if sum(map(len, paths)) < 2:
        return [], "empty"
    xy = np.concatenate(paths)
    extent = np.ptp(xy, axis=0)
    size = float(extent.max())
    if size < .25:
        return [], "collapsed"
    if size > 24 or np.abs(xy).max() > 24:
        return [], "exploded"
    if sum(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in paths) > 125:
        return [], "runaway"
    center = xy.min(0) + extent/2
    strokes = []
    for path in paths:
        points = (np.asarray(path)-center)/size + .5
        speeds = np.linalg.norm(np.diff(points, axis=0, prepend=points[:1]), axis=1)
        strokes.append([[round(float(u), 6), round(float(v), 6), round(.81-min(.22, float(speed)*.64), 4)]
                        for (u, v), speed in zip(points, speeds)])
    return strokes, stroke_issue(char, strokes)


def generate(chars, batch_size, predict):
    global _gmm_noise
    samples = {ch: [] for ch in chars}
    rejected = {}
    for attempt in range(5):
        _gmm_noise = 0.0 if attempt < 2 else 0.04
        todo = [i for i, ch in enumerate(chars) for _ in range(3-len(samples[ch]))]
        if not todo:
            break
        for start in range(0, len(todo), batch_size):
            indices = todo[start:start+batch_size]
            predictions = predict(indices)
            if len(predictions) != len(indices):
                raise ValueError("Unexpected SDT batch size")
            for i, seq in zip(indices, predictions):
                char = chars[i]
                strokes, issue = decode_sequence(seq, char)
                if not issue and any(v["strokes"] == strokes for v in samples[char]):
                    issue = "duplicate"
                if issue:
                    rejected.setdefault(char, []).append(issue)
                else:
                    samples[char].append({"strokes": strokes})
            if start % (batch_size*5) == 0 or start+batch_size >= len(todo):
                print(f"Round {attempt+1} · {min(start+batch_size, len(todo))}/{len(todo)}", flush=True)
    return samples, rejected


@torch.inference_mode()
def predict(indices):
    count = settings["NUM_IMGS"]
    picks = torch.rand(len(indices), len(references), device="cuda").argsort(1)[:, :count]
    style = references[picks].contiguous()
    result = model.inference(style, targets[indices], 120)
    return result.float().cpu().numpy()

torch.manual_seed(SEED)
with patch.object(sdt, "get_seq_from_gmm", sample_gmm_clean):
    samples, rejected = generate(chars, BATCH, predict)
incomplete = [ch for ch in chars if len(samples[ch]) != 3]
print(f"{sum(map(len, samples.values()))}/{3*len(chars)} variants accepted, {len(incomplete)} characters need review")


def package_results(folder, samples, rejected, font, metadata):
    incomplete = [ch for ch, variants in samples.items() if len(variants) != 3]
    sheet = folder/"sdt_contact_sheet.png"
    flagged = contact_sheet(samples, sheet, font, prior_flags=incomplete)
    report = dict(metadata, incomplete=incomplete, rejected=rejected,
                  character_count=len(samples), variants=sum(map(len, samples.values())))
    archive = Path("/content/sdt_outputs.zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in (("data/user_samples/hanzi_strokes.json", samples),
                           ("data/qa_flagged_hanzi.json", flagged), ("output/sdt_qa.json", report)):
            z.writestr(name, json.dumps(data, allow_nan=False, ensure_ascii=False, indent=1))
        z.write(sheet, "output/sdt_contact_sheet.png")
    return archive, sheet, flagged


archive, sheet, flagged = package_results(
    WORK, samples, rejected, FONT,
    {"revision": REVISION, "checkpoint_sha256": digest, "seed": SEED, "font_content": font_chars})
print("Flagged", flagged)
print(archive, archive.stat().st_size, "bytes")
