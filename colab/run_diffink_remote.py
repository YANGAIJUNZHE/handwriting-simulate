import json
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

WORK = Path("/content")
REPO = WORK / "DiffInk"
ASSETS = WORK / "diffink_assets"

MANIFEST = WORK / "diffink_prose_manifest.json"
OUTPUT = WORK / "diffink_prose_strokes.json"

DRIVE = "https://drive.google.com/drive/folders/1h_uLmn-55WmbSBGh1ES8-rftAbDs8riB"


def run(*args):
    subprocess.run(args, check=True)


run("nvidia-smi")

if not REPO.exists():
    run("git", "clone", "--depth", "1", "https://github.com/awei669/DiffInk.git", str(REPO))

os.chdir(REPO)
sys.path.insert(0, str(REPO))
run("git", "rev-parse", "HEAD")

run(
    sys.executable, "-m", "pip", "install", "-q",
    "gdown>=5.2.0",
    "h5py",
    "PyYAML",
    "einops",
    "wandb",
    "rdp",
    "torch-optimizer",
    "x-transformers==1.42.26",
)

import gdown
import numpy as np
import torch
import yaml

from dataset.vae_dataset import ValDataset
from model.vae import VAE
from model.dit import DiT
from model.diffusion import Diffusion
from model.gmm import get_mixture_coef, sample_from_params
from utils.utils import ModelConfig, set_seed

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")

device = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name(0), flush=True)
set_seed(42)

ASSETS.mkdir(exist_ok=True)
if not any(ASSETS.iterdir()):
    gdown.download_folder(url=DRIVE, output=str(ASSETS), quiet=False, remaining_ok=True)

for archive in list(ASSETS.rglob("*.zip")):
    destination = archive.with_suffix("")
    if not destination.exists():
        destination.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(destination)

for archive in list(ASSETS.rglob("*.tar.gz")) + list(ASSETS.rglob("*.tgz")):
    destination = archive.with_suffix("")
    if not destination.exists():
        destination.mkdir(exist_ok=True)
        with tarfile.open(archive) as tf:
            tf.extractall(destination)

print("=== Downloaded assets ===", flush=True)
for path in sorted(ASSETS.rglob("*")):
    if path.is_file():
        print(path, path.stat().st_size, flush=True)


def locate(name):
    paths = list(ASSETS.rglob(name))
    if not paths:
        raise RuntimeError(f"Could not find {name} under {ASSETS}")
    return str(paths[0])


cfg = yaml.safe_load(Path("configs/dit_val_config.yaml").read_text(encoding="utf8"))
cfg["val_file"] = locate("val.h5")
cfg["text_file"] = locate("All_zi.json")
cfg["writer_file"] = locate("selected_400_100.json")
cfg["vae_model_path"] = locate("vae_epoch_100.pt")
cfg["dit_resume_ckpt"] = locate("dit_epoch_1.pt")

dataset = ValDataset(
    cfg["val_file"],
    text_file=cfg["text_file"],
    writer_file=cfg["writer_file"],
    transform=None,
)

cfg["num_text_embedding"] = len(dataset.text_cache) + 1
config = ModelConfig(cfg)

vae = VAE(config)
dit = DiT(config)


def load_weights(model, path, allow_auxiliary=False):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state_raw = checkpoint.get("model_state_dict", checkpoint)
    state = {k.removeprefix("module."): v for k, v in state_raw.items()}

    if allow_auxiliary:
        current = model.state_dict()
        compatible = {k: v for k, v in state.items() if k in current and v.shape == current[k].shape}
        missing, _ = model.load_state_dict(compatible, strict=False)
        critical = [
            k for k in missing
            if k.startswith(("encoder.", "decoder.", "conv_mu.", "conv_logvar.", "transformer_decoder."))
        ]
        if critical:
            raise RuntimeError(f"Missing critical VAE weights: {critical}")
        print("VAE auxiliary missing:", len(missing), flush=True)
    else:
        model.load_state_dict(state, strict=True)
    print("Loaded:", path, flush=True)


load_weights(vae, cfg["vae_model_path"], allow_auxiliary=True)
load_weights(dit, cfg["dit_resume_ckpt"])

vae = vae.to(device).eval()
dit = dit.to(device).eval()

diffusion = Diffusion(noise_steps=1000, schedule_type="cosine", device=device)

runs = json.loads(MANIFEST.read_bytes())["runs"]
unknown = sorted({ch for r in runs for ch in r["text"] if ch not in dataset.text_cache})
if unknown:
    print(f"WARNING: {len(unknown)} characters outside DiffInk vocab (runs containing them will fall back to SDT): {''.join(unknown)}", flush=True)


def select_reference():
    choices = []
    indices = np.linspace(0, len(dataset) - 1, min(300, len(dataset)), dtype=int)
    for i in indices:
        writer, seq, text, ends = dataset[int(i)]
        if not 8 <= len(text) <= 25 or len(ends) < 5:
            continue
        if not all("\u4e00" <= c <= "\u9fff" for c in text[:4]):
            continue
        if any(c not in dataset.text_cache for c in text[:4]):
            continue
        if not torch.isfinite(seq).all():
            continue
        end = int(ends[3])
        if not 40 <= end < len(seq):
            continue
        ref = seq[:end].clone()
        xy = ref[:, :2].numpy()
        width, height = np.ptp(xy, axis=0)
        if height <= 0:
            continue
        ratio = width / height
        if not 1.8 <= ratio <= 6.0:
            continue
        ppc = len(seq) / len(text)
        score = abs(ratio - 3.6) + abs(ppc - 50) / 100
        choices.append((score, str(writer), ref, text[:4], ppc))
    if not choices:
        raise RuntimeError("No suitable handwriting reference found in val.h5")
    return min(choices, key=lambda x: x[0])


score, writer, reference, prefix_text, points_per_char = select_reference()
print(f"Reference writer={writer}, prefix={prefix_text!r}, ppc={points_per_char:.1f}", flush=True)


def split_strokes(seq):
    paths, current = [], []
    for x, y, cont, new_stroke, new_char in seq:
        if not np.isfinite([x, y]).all():
            raise ValueError("Non-finite coordinates")
        current.append([round(float(x), 3), round(float(-y), 3)])
        if new_stroke > 0.5 or new_char > 0.5:
            if len(current) >= 2:
                paths.append(current)
            current = []
    if len(current) >= 2:
        paths.append(current)
    return paths


@torch.inference_mode()
def generate(text, length_factor, greedy=True):
    prefix_len = len(reference)
    prefix_latents = (prefix_len + 7) // 8
    prefix_boundary = prefix_latents * 8

    target_len = max(32, round(points_per_char * (len(text) + 1) * length_factor))
    total = prefix_boundary + ((target_len + 7) // 8) * 8

    data = torch.zeros((1, total, 5), device=device)
    data[:, :, 4] = 1
    data[0, :prefix_len] = reference.to(device)

    tokens = dataset.get_text_index([prefix_text + text]).to(device)
    feat = vae.encode(data.permute(0, 2, 1))[0].permute(0, 2, 1)

    latent_mask = torch.ones(feat.shape[:2], device=device)
    latent_mask[:, :prefix_latents] = 0
    padding_mask = torch.ones_like(latent_mask)

    pred = diffusion.ddim_sample(
        dit,
        1,
        feat,
        tokens,
        latent_mask,
        padding_mask,
        sampling_timesteps=20,
        eta=0.0,
        cfg_scale=1.0,
    )
    mix = pred * latent_mask.unsqueeze(-1) + feat * (1 - latent_mask.unsqueeze(-1))
    decoded = vae.decode(mix.permute(0, 2, 1))
    params = get_mixture_coef(decoded, num_mixture=20)
    sequence = sample_from_params(
        [p[0].cpu() for p in params[:7]],
        temp=0.1,
        max_seq_len=total,
        greedy=greedy,
    )

    generated = sequence[prefix_boundary:]
    ends = np.flatnonzero(generated[:, 4] > 0.5)
    if len(ends) < len(text):
        return None
    generated = generated[: int(ends[len(text) - 1]) + 1]
    paths = split_strokes(generated)
    if not paths:
        return None
    xy = np.asarray([p for path in paths for p in path])
    if len(xy) < 4:
        return None
    w, h = np.ptp(xy, axis=0)
    if min(w, h) <= 1e-4:
        return None
    return paths, float(w / h)


results = {}
skipped_vocab = 0
skipped_gen = 0

for index, item in enumerate(runs, start=1):
    text = item["text"]
    if any(ch not in dataset.text_cache for ch in text):
        skipped_vocab += 1
        continue
    target_ratio = item["w"] / item["h"]
    candidates = []

    for factor, greedy in ((1.0, True), (1.15, True), (0.9, True), (1.05, False)):
        try:
            generated = generate(text, factor, greedy=greedy)
        except Exception as exc:
            print(f"  gen error on {text!r}: {exc}", flush=True)
            generated = None
        if generated is None:
            continue
        paths, ratio = generated
        distortion = abs(target_ratio / ratio - 1.0)
        candidates.append((distortion, {"strokes": paths}))
        if distortion <= 0.14:
            break

    if not candidates:
        skipped_gen += 1
        print(f"[{index}/{len(runs)}] SKIP (no valid candidate): {text}", flush=True)
        continue

    candidates.sort(key=lambda x: x[0])
    results[item["run_key"]] = {
        "text": text,
        "candidates": [c[1] for c in candidates],
    }
    print(f"[{index}/{len(runs)}] {text} -> distortion={candidates[0][0]:.3f}", flush=True)

    if index % 10 == 0:
        OUTPUT.write_text(json.dumps(results, ensure_ascii=False, allow_nan=False), encoding="utf8")

OUTPUT.write_text(json.dumps(results, ensure_ascii=False, allow_nan=False), encoding="utf8")
print(f"Completed: {len(results)}/{len(runs)} runs (skipped_vocab={skipped_vocab}, skipped_gen={skipped_gen})", flush=True)
