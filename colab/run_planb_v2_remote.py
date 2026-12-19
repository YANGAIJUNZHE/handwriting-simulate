"""Plan B V2. CASIA POT handwriting selection and GPU OCR verification."""

import os
import sys
import io
import json
import math
import time
import random
import struct
import hashlib
import tarfile
import zipfile
import traceback
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import requests
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/content")
ROOT.mkdir(exist_ok=True)
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from pressure_recovery import recover_stroke_pressure

SEED = 20261218
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
cv2.setNumThreads(1)

DB = ROOT / "casia_hanzi_strokes.json"
QA = ROOT / "casia_v2_qa_grid.png"
ALL_QA = ROOT / "casia_v2_all_glyphs.png"
REPORT = ROOT / "casia_v2_report.json"
BUNDLE = ROOT / "planb_v2_result.zip"

TRAIN_EPOCHS = 24
BATCH = 512
OCR_MIN = 0.82
SIM_MIN = 0.545
VALIDATION_MIN = 0.90
MAX_VARIANTS = 3

FOCUS = (
    "条值稳可时数阵矩件与计算的定性解常用残差"
    "来检验靠但对病态很小并不意味着准确取阶表"
    "中扰动后相是要说明这一现象量分析误关系"
    "向范导出算子条件最奇异"
)

CONFUSABLES = (
    "则持待侍诗寺针计条杂采木未末本术禾"
    "值植直置阵陈矩距巨稳隐急可何河"
    "己已巳日目曰田由甲申口囗人入八大太天"
    "土士干于千王玉主上止正十七九刀力"
    "问间问信住往准谁性姓件牛午错借"
    "的白百自得德候侯极级及机几无元"
    "线钱浅残践浅微徽数教故读卖"
)

def log(*args):
    print(*args, flush=True)

def dump(path, obj):
    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()

def download(urls, dest, minimum=1024):
    if dest.exists() and dest.stat().st_size >= minimum:
        return dest

    last = None
    for attempt in range(3):
        for url in urls:
            part = dest.with_suffix(dest.suffix + ".part")
            try:
                log("Downloading", url)
                with requests.get(
                    url,
                    stream=True,
                    timeout=(20, 100),
                    headers={"User-Agent": "PlanB-CASIA-Research/2.0"},
                ) as r:
                    r.raise_for_status()
                    with part.open("wb") as f:
                        for chunk in r.iter_content(1024 * 1024):
                            if chunk:
                                f.write(chunk)

                if part.stat().st_size < minimum:
                    raise ValueError("Downloaded file too small")

                if dest.suffix == ".zip" and not zipfile.is_zipfile(part):
                    raise ValueError("Invalid ZIP response")

                part.replace(dest)
                log("Downloaded", dest.name, dest.stat().st_size)
                return dest

            except Exception as exc:
                last = exc
                log("Download failure", repr(exc))
                part.unlink(missing_ok=True)

        time.sleep(2 ** attempt)

    raise RuntimeError(f"Download failed for {dest.name}") from last

def get_pot(version):
    name = f"Pot{version}Train.zip"
    urls = [
        f"https://nlpr.ia.ac.cn/databases/Download/Online/CharData/{name}",
        f"https://www.nlpr.ia.ac.cn/databases/Download/Online/CharData/{name}",
    ]
    return download(urls, ROOT / name, 5_000_000)

def get_templates(chars):
    archive = ROOT / "hanzi-writer-data.tgz"

    if not archive.exists():
        r = requests.get(
            "https://registry.npmjs.org/hanzi-writer-data/latest",
            timeout=40,
        )
        r.raise_for_status()
        dist = r.json()["dist"]
        download([dist["tarball"]], archive, 100_000)

        if dist.get("shasum"):
            actual = hashlib.sha1(archive.read_bytes()).hexdigest()
            if actual != dist["shasum"]:
                raise RuntimeError("Template archive checksum mismatch")

    result = {}

    with tarfile.open(archive, "r:gz") as tf:
        for member in tf:
            c = Path(member.name).stem
            if not member.isfile() or c not in chars:
                continue
            if not member.name.endswith(".json"):
                continue

            obj = json.load(tf.extractfile(member))
            paths = [
                [[float(x), -float(y)] for x, y in p]
                for p in obj["medians"]
                if p
            ]

            if paths:
                result[c] = unit(paths)

    missing = set(chars) - set(result)
    if missing:
        raise RuntimeError("Missing template " + "".join(sorted(missing)))

    return result

def get_font():
    candidates = [
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/arphic/ukai.ttc"),
        ROOT / "qa_font.ttf",
    ]

    for path in candidates:
        if path.exists():
            return str(path)

    try:
        path = download(
            [
                "https://raw.githubusercontent.com/google/fonts/main/"
                "ofl/notosanssc/NotoSansSC%5Bwght%5D.ttf",
                "https://github.com/google/fonts/raw/refs/heads/main/"
                "ofl/notosanssc/NotoSansSC%5Bwght%5D.ttf",
            ],
            ROOT / "qa_font.ttf",
            500_000,
        )
        return str(path)
    except Exception:
        return None

def records(data, codes):
    i = 0

    while i < len(data):
        if i + 8 > len(data):
            raise ValueError(f"Truncated POT header at {i}")

        size, tag, n = struct.unpack_from("<HIH", data, i)
        end = i + size

        if size < 16 or end > len(data) or size % 4:
            raise ValueError(("Invalid POT record", i, size))

        start, i = i + 8, end
        c = codes.get(tag)

        if c is None or data[end-4:end] != b"\xff" * 4:
            continue

        paths, p = [], []

        for xy in struct.iter_unpack(
            "<hh", memoryview(data)[start:end-4]
        ):
            if xy == (-1, 0):
                if not p:
                    break
                paths.append(p)
                p = []
            elif -1 in xy:
                break
            elif not p or p[-1] != xy:
                p.append(xy)
        else:
            if p:
                paths.append(p)
            if len(paths) == n and n:
                yield c, paths

def unit(paths):
    a = np.vstack(paths).astype(np.float32)[:, :2]
    low = a.min(0)
    span = a.max(0) - low
    a = (a - low - span / 2) * (
        .90 / max(float(span.max()), 1e-7)
    ) + .5
    return np.split(a, np.cumsum(list(map(len, paths)))[:-1])

def mask(ps, size=48, width=2):
    a = np.zeros((size, size), np.uint8)

    lines = [
        np.rint(p[:, :2] * (size - 1)).astype(np.int32)
        for p in ps
    ]

    cv2.polylines(a, lines, False, 255, width, cv2.LINE_AA)

    for p in lines:
        if len(p) == 1:
            cv2.circle(
                a, tuple(p[0]), max(1, width // 2), 255, -1
            )

    return a

def curve(p):
    p = np.asarray(p, dtype=np.float32)[:, :2]

    if len(p) == 1:
        p = np.vstack((p, p + [.007, .010]))

    q = p.copy()

    q[1:-1] = (
        .14 * p[:-2] +
        .72 * p[1:-1] +
        .14 * p[2:]
    )

    for _ in range(2):
        u, v = q[:-1], q[1:]
        step = np.linalg.norm(v - u, axis=1, keepdims=True)
        d = (v - u) * np.minimum(.24, .012 / (step + 1e-8))

        q = np.vstack((
            q[0],
            np.stack((u + d, v - d), axis=1).reshape(-1, 2),
            q[-1],
        ))

    return q

def quality(c, ps, ref):
    n = len(ref)

    if not math.ceil(.75 * n) <= len(ps) <= n + int(n >= 5):
        return 0.0

    if c != "一" and len(ps) < 2:
        return 0.0

    if c == "一" and (
        len(ps) != 1 or np.ptp(ps[0][:, 1]) > .18
    ):
        return 0.0

    lengths = [
        float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        for p in ps
    ]

    if max(lengths) > 1.93 or sum(lengths) < .73:
        return 0.0

    ref_length = sum(
        float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        for p in ref
    )

    ratio = sum(lengths) / max(ref_length, .01)

    if not .60 <= ratio <= 1.53:
        return 0.0

    if sum(v < .012 for v in lengths) > max(1, n // 5):
        return 0.0

    a, b = [
        mask(t, 64, 1) > 80
        for t in (ps, ref)
    ]

    def near(x, y):
        d = cv2.distanceTransform(
            (~y).astype("uint8"),
            cv2.DIST_L2,
            5,
        )[x]

        if (
            d.size == 0
            or d.max() > 15
            or (d > 7).mean() > .15
        ):
            return 0.0

        return float(np.exp(-d * d / 32).mean())

    return min(near(a, b), near(b, a))

def features(ps, n):
    a = np.vstack(ps)
    span = np.ptp(a, axis=0)

    segments = [
        np.diff(p, axis=0)
        for p in ps if len(p) >= 2
    ]

    if not segments:
        return np.zeros(5, np.float32)

    d = np.vstack(segments)
    v = d[np.abs(d[:, 1]) > 2 * np.abs(d[:, 0])]
    h = d[np.abs(d[:, 0]) > 2 * np.abs(d[:, 1])]

    tilt = (
        np.median(v[:, 0] / v[:, 1])
        if len(v) else 0
    )

    slope = (
        np.median(h[:, 1] / h[:, 0])
        if len(h) else 0
    )

    return np.array([
        np.log((span[0] + .1) / (span[1] + .1)),
        tilt,
        slope,
        len(ps) / n,
        np.linalg.norm(d, axis=1).sum() / n,
    ], dtype=np.float32)

def read_writers(archives, codes, target):
    writers = {}

    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            names = sorted(
                x for x in z.namelist()
                if x.lower().endswith(".pot")
            )

            if not names:
                raise RuntimeError(f"No POT files in {archive}")

            for i, name in enumerate(names):
                wid = archive.stem + "_" + Path(name).stem
                entries = {}

                for c, raw in records(z.read(name), codes):
                    if c in entries:
                        continue

                    coords = np.vstack(raw)
                    if (
                        len(coords) >= 2
                        and np.ptp(coords, axis=0).max() > 0
                    ):
                        entries[c] = raw

                if len(target.intersection(entries)) >= len(target) * .70:
                    if wid in writers:
                        raise RuntimeError("Duplicate writer ID " + wid)
                    writers[wid] = entries

                if i % 40 == 0:
                    log("POT", archive.name, i, "/", len(names))

    if len(writers) < 80:
        raise RuntimeError(
            f"Too few usable writers: {len(writers)}. "
            "Check POT version, tags and archive."
        )

    return writers

def split_writers(writers):
    groups = {}

    for w in writers:
        group = w.split("_")[0]
        groups.setdefault(group, []).append(w)

    train, val, pool = [], [], []
    rng = random.Random(SEED)

    for group in sorted(groups):
        ids = sorted(groups[group])
        rng.shuffle(ids)
        n = len(ids)
        a = int(n * .50)
        b = int(n * .55)
        train.extend(ids[:a])
        val.extend(ids[a:b])
        pool.extend(ids[b:])

    if set(train) & set(pool) or set(val) & set(pool):
        raise RuntimeError("Writer split leakage")

    return train, val, pool

def tensors(writers, ids, index):
    xs, ys = [], []

    for wid in ids:
        for c, raw in writers[wid].items():
            if c not in index:
                continue

            ps = unit(raw)
            xs.append(mask(ps))
            ys.append(index[c])

    if not xs:
        raise RuntimeError("Empty OCR data")

    return (
        torch.from_numpy(np.stack(xs)).unsqueeze(1).cuda(),
        torch.tensor(ys, dtype=torch.long, device="cuda"),
    )

class OCR(nn.Module):
    def __init__(self, n):
        super().__init__()

        layers = []
        cin = 1

        for cout in (32, 64, 128, 192):
            layers.extend([
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.SiLU(),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.SiLU(),
                nn.MaxPool2d(2),
            ])
            cin = cout

        self.body = nn.Sequential(*layers)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(192 * 3 * 3, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(.20),
            nn.Linear(512, n),
        )

    def forward(self, x):
        return self.head(self.body(x))

def augment(x):
    n = len(x)
    r = torch.rand(n, 6, device=x.device) * 2 - 1

    theta = torch.zeros(n, 2, 3, device=x.device)
    theta[:, 0, 0] = 1 + .07 * r[:, 0]
    theta[:, 1, 1] = 1 + .07 * r[:, 1]
    theta[:, 0, 1] = .095 * r[:, 2]
    theta[:, 1, 0] = .055 * r[:, 3]
    theta[:, 0, 2] = .045 * r[:, 4]
    theta[:, 1, 2] = .045 * r[:, 5]

    grid = F.affine_grid(theta, x.shape, align_corners=False)

    return F.grid_sample(
        x, grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )

@torch.no_grad()
def accuracy(model, x, y):
    model.eval()
    correct = 0

    for i in range(0, len(x), BATCH):
        b = x[i:i+BATCH].float() / 255
        p = model(b).argmax(1)
        correct += int((p == y[i:i+BATCH]).sum())

    return correct / len(x)

def train_ocr(writers, train, val, labels):
    index = {c: i for i, c in enumerate(labels)}

    tx, ty = tensors(writers, train, index)
    vx, vy = tensors(writers, val, index)

    counts = torch.bincount(ty, minlength=len(labels))

    if int(counts.min()) < 10:
        raise RuntimeError("Insufficient OCR training examples")

    log("OCR samples", len(tx), "validation", len(vx))
    log("GPU", torch.cuda.get_device_name(0))

    model = OCR(len(labels)).cuda()
    model.to(memory_format=torch.channels_last)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=.0025,
        weight_decay=.0002,
    )

    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=.003,
        epochs=TRAIN_EPOCHS,
        steps_per_epoch=math.ceil(len(tx) / BATCH),
        pct_start=.12,
    )

    scaler = torch.amp.GradScaler("cuda")
    best = -1
    best_weights = None

    for epoch in range(TRAIN_EPOCHS):
        model.train()
        order = torch.randperm(len(tx), device="cuda")
        running = 0.0

        for ids in order.split(BATCH):
            if len(ids) == 1:
                ids = torch.cat([ids, order[:1]])

            x = augment(tx[ids].float() / 255)
            x = x.contiguous(memory_format=torch.channels_last)
            y = ty[ids]

            opt.zero_grad(set_to_none=True)

            with torch.autocast("cuda", dtype=torch.float16):
                pred = model(x)
                loss = F.cross_entropy(pred, y)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

            running += float(loss.detach()) * len(ids)

        score = accuracy(model, vx, vy)

        log(
            f"OCR {epoch+1:02d}/{TRAIN_EPOCHS}",
            f"loss={running/len(tx):.4f}",
            f"val={score:.3%}",
        )

        if score > best:
            best = score
            best_weights = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

    if best_weights is None or best < VALIDATION_MIN:
        raise RuntimeError(
            f"OCR validation accuracy {best:.3%} below gate"
        )

    model.load_state_dict(best_weights)
    model.eval()

    del tx, ty, vx, vy, opt, sched, best_weights
    torch.cuda.empty_cache()
    return model, best

@torch.no_grad()
def recognize(model, images, labels):
    result = []

    for start in range(0, len(images), BATCH):
        x = torch.from_numpy(
            np.stack(images[start:start+BATCH])
        ).unsqueeze(1).cuda().float() / 255

        logits = model(x)
        prob = logits.softmax(1)
        values, ids = prob.topk(2, dim=1)

        for v, k in zip(values.cpu().numpy(), ids.cpu().numpy()):
            result.append((
                labels[int(k[0])],
                float(v[0]),
                float(v[0] - v[1]),
            ))

    return result

def select_candidates(writers, pool, refs, model, labels, counts):
    accepted = {}
    styles = {}
    ranking = {}
    failures = Counter()

    for i, wid in enumerate(pool):
        current = {}
        pending = []
        images = []
        desc = []

        for c, raw in writers[wid].items():
            if c not in refs:
                continue

            ps = unit(raw)
            sim = quality(c, ps, refs[c])

            if sim < SIM_MIN:
                failures["geometry"] += 1
                continue

            pending.append((c, ps, sim))
            images.append(mask(ps))

        predictions = recognize(model, images, labels) if images else []

        for (c, ps, sim), (pred, conf, margin) in zip(
            pending, predictions
        ):
            if pred != c or conf < OCR_MIN or margin < .55:
                failures["ocr"] += 1
                continue

            n = len(refs[c])
            stroke_score = 1 - abs(len(ps)-n) / n

            q = .54 * sim + .31 * conf + .15 * stroke_score

            current[c] = {
                "ps": ps,
                "q": float(q),
                "sim": float(sim),
                "conf": float(conf),
            }

            desc.append(features(ps, n))

        if len(current) >= max(20, len(refs) * .25):
            accepted[wid] = current
            f = np.stack(desc)
            styles[wid] = np.median(f, axis=0)

            weighted = sum(
                math.sqrt(counts[c]) * data["q"]
                for c, data in current.items()
            )

            total = sum(math.sqrt(v) for v in counts.values())

            consistency = float(
                np.median(
                    np.abs(f - np.median(f, axis=0)),
                    axis=0,
                ).mean()
            )

            ranking[wid] = float(
                .48 * len(current) / len(refs)
                + .52 * weighted / total
                - .04 * consistency
            )

        if i % 10 == 0:
            log("Candidate writer", i, "/", len(pool), len(current))

    if not ranking:
        raise RuntimeError("No writer qualified")

    primary = max(ranking, key=ranking.get)
    a = np.stack(list(styles.values()))
    scale = np.maximum(a.std(0), [.05, .025, .025, .03, .02])

    distances = {
        w: float(np.sqrt(np.mean(
            ((styles[w] - styles[primary]) / scale) ** 2
        )))
        for w in styles
    }

    options = {}

    for c in refs:
        available = [
            w for w in accepted
            if c in accepted[w]
        ]

        available.sort(
            key=lambda w: (
                w == primary,
                accepted[w][c]["q"]
                + .18 * ranking[w]
                - .065 * distances[w],
            ),
            reverse=True,
        )

        options[c] = available

    return (
        accepted, options, ranking, distances,
        primary, dict(failures),
    )

def perturb(ps, k, c):
    if k == 0:
        return [p.copy() for p in ps]

    rng = random.Random(f"v2:{SEED}:{c}:{k}")
    phase = rng.uniform(0, 2 * math.pi)
    amp = .0045 if c in "一二三了" else .009
    shear = rng.uniform(-.014, .014)
    result = []

    for p in ps:
        x, y = p[:, 0], p[:, 1]

        xx = (
            x
            + shear * (y - .5)
            + amp * np.sin(4 * y + phase) * np.sin(math.pi * x)
        )

        yy = (
            y
            + amp * .7 * np.cos(4 * x + phase)
            * np.sin(math.pi * y)
        )

        result.append(
            np.column_stack((xx, yy)).clip(.012, .988)
        )

    return result

def with_pressure(ps):
    out = []

    for p in ps:
        q = curve(p)

        # Reconstruct pressure on the existing project model.
        # The larger sampling canvas keeps curve geometry dense.
        points = recover_stroke_pressure(
            (q * 100).tolist(),
            em=36.0,
            pressure_bias=0.0,
            is_ligature=False,
        )

        path = [
            [
                round(float(x) / 100, 5),
                round(float(y) / 100, 5),
                round(float(v), 4),
            ]
            for x, y, v in points
        ]

        if len(path) < 2:
            raise ValueError("Degenerate pressure path")

        if any(
            not 0 <= x <= 1
            or not 0 <= y <= 1
            or not 0 < v <= 1
            for x, y, v in path
        ):
            raise ValueError("Invalid reconstructed pressure")

        out.append(path)

    return out

def xy(strokes):
    return [
        np.asarray(p, np.float32)[:, :2]
        for p in strokes
    ]

def build_database(
    accepted, options, refs, model, labels, counts
):
    result = {}
    missing = []
    rejected = Counter()
    todo = list(refs)
    offsets = Counter()

    while todo:
        pending = []
        imgs = []
        following = []

        for c in todo:
            if offsets[c] >= len(options[c]):
                missing.append(c)
                continue

            wid = options[c][offsets[c]]
            offsets[c] += 1

            rec = accepted[wid][c]
            ps = rec["ps"]
            limit = MAX_VARIANTS if counts[c] >= 3 else 1

            candidate = []

            for k in range(limit):
                try:
                    strokes = with_pressure(perturb(ps, k, c))
                except ValueError:
                    rejected["pressure"] += 1
                    continue

                pts = xy(strokes)
                sim = quality(c, pts, refs[c])

                if sim < SIM_MIN:
                    rejected["final_geometry"] += 1
                    continue

                candidate.append((k, strokes, sim))
                imgs.append(mask(pts))

            pending.append((c, wid, candidate))

        predictions = iter(
            recognize(model, imgs, labels) if imgs else []
        )

        for c, wid, candidate in pending:
            variants = []

            for k, strokes, sim in candidate:
                pred, conf, margin = next(predictions)

                if pred != c or conf < OCR_MIN or margin < .55:
                    rejected["final_ocr"] += 1
                    continue

                variants.append({
                    "writer_id": wid,
                    "variant_id": k,
                    "strokes": strokes,
                    "ocr_text": pred,
                    "ocr_confidence": round(conf, 6),
                    "ocr_margin": round(margin, 6),
                    "template_similarity": round(sim, 6),
                    "reference_strokes": len(refs[c]),
                    "actual_strokes": len(strokes),
                })

            if variants and variants[0]["variant_id"] == 0:
                result[c] = {
                    "writer_id": wid,
                    "source": "CASIA_OLHWDB_POT_V2",
                    "variants": variants,
                }
            else:
                following.append(c)

        todo = following
        log("Final QA", len(result), "remaining", len(todo))

    return result, missing, dict(rejected)

def draw_glyph(strokes, size):
    scale = 3
    n = size * scale

    a = np.full((n, n, 3), 255, dtype=np.uint8)

    for path in strokes:
        for u, v in zip(path, path[1:]):
            p1 = (
                int(round(u[0] * (n-1))),
                int(round(u[1] * (n-1))),
            )

            p2 = (
                int(round(v[0] * (n-1))),
                int(round(v[1] * (n-1))),
            )

            pressure = (u[2] + v[2]) / 2
            width = max(
                2, round(n * (.013 + .017 * pressure))
            )

            cv2.line(
                a, p1, p2,
                (58, 41, 25),
                width, cv2.LINE_AA,
            )

    a = cv2.resize(
        a, (size, size), interpolation=cv2.INTER_AREA
    )

    return Image.fromarray(cv2.cvtColor(a, cv2.COLOR_BGR2RGB))

def grid(path, chars, database, refs, primary, font_path, cols=10):
    cell = 210
    rows = math.ceil(len(chars) / cols)
    image = Image.new("RGB", (cols * cell, rows * 246), "white")
    d = ImageDraw.Draw(image)

    if font_path:
        title = ImageFont.truetype(font_path, 25)
    else:
        title = None

    try:
        small = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15
        )
    except OSError:
        small = ImageFont.load_default()

    for i, c in enumerate(chars):
        x = (i % cols) * cell
        y = (i // cols) * 246

        d.rectangle(
            (x, y, x + cell - 1, y + 245),
            outline="#d9dfe5",
        )

        if title:
            d.text((x+9, y+1), c, fill="#b22929", font=title)
        else:
            ref_img = Image.fromarray(
                255 - mask(refs[c], 29, 1)
            ).convert("RGB")
            image.paste(ref_img, (x+7, y+4))

        if c not in database:
            d.text(
                (x+54, y+85), "REJECTED",
                fill="#c82020", font=small,
            )
            continue

        entry = database[c]
        v = entry["variants"][0]
        writer = entry["writer_id"]

        d.text(
            (x+47, y+8),
            f"{v['actual_strokes']}/{v['reference_strokes']} strokes",
            fill="#344150", font=small,
        )

        image.paste(
            draw_glyph(v["strokes"], 170),
            (x+20, y+36),
        )

        marker = "P" if writer == primary else "N"

        d.text(
            (x+9, y+211),
            (
                f"{marker} OCR {v['ocr_confidence']:.3f} "
                f"S {v['template_similarity']:.2f}"
            ),
            fill="#14643c" if marker == "P" else "#8c5311",
            font=small,
        )

        d.text(
            (x+9, y+228),
            writer[-19:],
            fill="#677587",
            font=small,
        )

    image.save(path)

def bundle(report, success):
    report["success"] = bool(success)
    report["files"] = {}

    files = [QA, ALL_QA]

    if success:
        files.append(DB)

    for p in files:
        if p.is_file():
            report["files"][p.name] = sha(p)

    dump(REPORT, report)

    with zipfile.ZipFile(
        BUNDLE,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as z:
        z.write(REPORT, REPORT.name)

        for p in files:
            if p.is_file():
                z.write(p, p.name)

def main():
    start = time.time()

    for path in (DB, QA, ALL_QA, REPORT, BUNDLE):
        path.unlink(missing_ok=True)

    report = {
        "schema": "casia_planb_v2",
        "seed": SEED,
        "thresholds": {
            "ocr": OCR_MIN,
            "similarity": SIM_MIN,
            "min_stroke_ratio": .75,
            "validation": VALIDATION_MIN,
        },
    }

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required")

        torch.set_float32_matmul_precision("high")

        inventory = json.loads(
            (ROOT / "inventory.json").read_bytes()
        )["hanzi"]

        counts = Counter()

        for entry in inventory:
            if isinstance(entry, str):
                counts[entry] += 1
            else:
                c = entry.get("glyph", entry.get("id"))
                counts[c] += max(1, int(entry.get("count", 1)))

        target = set(counts)
        report["target_unique"] = len(target)

        requested = target | set(CONFUSABLES)
        codes = {}

        for c in requested:
            try:
                b = c.encode("gbk")
            except UnicodeEncodeError:
                continue

            if len(b) == 2:
                codes[int.from_bytes(b, "big")] = c

        if target - set(codes.values()):
            raise RuntimeError("Target outside supported GBK range")

        log("Target", len(target))

        with ThreadPoolExecutor(max_workers=4) as executor:
            a = executor.submit(get_pot, "1.0")
            b = executor.submit(get_pot, "1.1")
            t = executor.submit(get_templates, target)
            f = executor.submit(get_font)

            archives = [a.result(), b.result()]
            refs = t.result()
            font_path = f.result()

        report["archives"] = {
            p.name: sha(p) for p in archives
        }

        writers = read_writers(archives, codes, target)
        train, val, pool = split_writers(writers)

        report["writers"] = {
            "total": len(writers),
            "train": len(train),
            "validation": len(val),
            "candidates": len(pool),
        }

        frequency = Counter(
            c for w in train for c in writers[w]
        )

        labels = sorted(
            c for c in requested if frequency[c] >= 10
        )

        if target - set(labels):
            raise RuntimeError(
                "Missing training labels "
                + "".join(sorted(target - set(labels)))
            )

        report["ocr_classes"] = len(labels)

        model, val_acc = train_ocr(
            writers, train, val, labels
        )

        report["ocr_validation_accuracy"] = val_acc

        (
            accepted,
            options,
            ranking,
            distances,
            primary,
            failures,
        ) = select_candidates(
            writers, pool, refs, model, labels, counts
        )

        report["primary_writer"] = primary
        report["candidate_rejections"] = failures
        report["primary_qualified_unique"] = len(accepted[primary])

        report["top_writers"] = [
            {
                "id": w,
                "score": ranking[w],
                "qualified": len(accepted[w]),
                "style_distance": distances[w],
            }
            for w in sorted(
                ranking, key=ranking.get, reverse=True
            )[:25]
        ]

        log("Primary writer", primary)
        log("Primary qualified", len(accepted[primary]))

        database, missing, rejected = build_database(
            accepted, options, refs, model, labels, counts
        )

        report["final_rejections"] = rejected
        report["missing"] = sorted(missing)
        report["accepted_unique"] = len(database)

        report["writer_distribution"] = dict(Counter(
            e["writer_id"] for e in database.values()
        ))

        report["primary_occurrence_fraction"] = (
            sum(
                counts[c] for c, e in database.items()
                if e["writer_id"] == primary
            ) / sum(counts.values())
        )

        variants = [
            v for e in database.values() for v in e["variants"]
        ]

        report["variants"] = len(variants)

        if variants:
            report["min_ocr"] = min(
                v["ocr_confidence"] for v in variants
            )

            report["mean_ocr"] = float(np.mean([
                v["ocr_confidence"] for v in variants
            ]))

            report["mean_similarity"] = float(np.mean([
                v["template_similarity"] for v in variants
            ]))

        order = list(dict.fromkeys(
            [c for c in FOCUS if c in target]
            + [c for c, _ in counts.most_common()]
        ))

        grid(
            QA, order[:60], database,
            refs, primary, font_path,
        )

        grid(
            ALL_QA, order, database,
            refs, primary, font_path, cols=12,
        )

        if set(database) != target:
            raise RuntimeError(
                "Strict QA rejected characters "
                + "".join(sorted(target - set(database)))
            )

        for c, entry in database.items():
            for v in entry["variants"]:
                if v["ocr_text"] != c:
                    raise RuntimeError(f"OCR mismatch {c}")

                if c != "一" and len(v["strokes"]) < 2:
                    raise RuntimeError(f"One-stroke failure {c}")

        dump(DB, database)
        report["elapsed_seconds"] = time.time() - start
        bundle(report, True)

        log("PLANB_V2_SUCCESS")
        log(json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ))

    except Exception as exc:
        report["error"] = repr(exc)
        report["traceback"] = traceback.format_exc()
        report["elapsed_seconds"] = time.time() - start

        bundle(report, False)

        log(report["traceback"])
        log("PLANB_V2_REJECTED")


main()
