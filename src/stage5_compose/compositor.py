"""Inverse-map a gently curled page and photograph ink under local lighting."""

import cv2
import numpy as np
from PIL import Image

from ..config import PAPER_PHOTOS_DIR
from .paper_bg import camera_quad, desk_texture, load_photo, paper_photos, paper_texture, read_photo
from .stationery import analyze_stationery


def _page_mesh(quad, page_size, frame_size, rng):
    """Evaluate the inverse homography on a coarse mesh, then bend it in UV.

    Sample the mesh at pixel centres to preserve the calibrated corner positions.
    One image resampling pass handles both perspective and paper curl.
    """
    w, h = page_size
    fw, fh = frame_size
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    inverse = cv2.getPerspectiveTransform(quad, unit)
    cols, rows = min(fw, 161), min(fh, 221)
    y, x = np.mgrid[:rows, :cols].astype(np.float32)
    grid = cv2.merge(((x+.5)*(fw/cols)-.5, (y+.5)*(fh/rows)-.5))
    uv = cv2.perspectiveTransform(grid, inverse)
    u, v = cv2.split(uv)
    phase = rng.uniform(0, 2*np.pi)
    uv[:, :, 0] = (w-1)*(u + .0016*np.sin(np.pi*v)*np.cos(4.8*u+phase+v))
    uv[:, :, 1] = (h-1)*(v + .0013*np.sin(np.pi*u)*np.sin(5.4*v+phase+2*u))
    return cv2.resize(uv, frame_size, interpolation=cv2.INTER_LINEAR)


def _absorb(paper, absorption):
    # Smooth RGB estimates incident light, the residual contains fibres and grain.
    # A small specular floor remains under dense ink, especially in bright areas.
    h, w = paper.shape[:2]
    illumination = cv2.resize(paper, (max(1, w//20), max(1, h//20)), interpolation=cv2.INTER_AREA)
    illumination = cv2.resize(illumination, (w, h))
    incident = cv2.addWeighted(paper, .72, illumination, .28, 0)
    highlights = cv2.subtract(illumination, (205, 205, 205))
    incident = cv2.addWeighted(incident, .987, highlights, -.085, 0)
    return cv2.subtract(paper, cv2.multiply(incident, absorption, scale=1/255))


def _camera(frame, rng):
    h, w = frame.shape[:2]
    # Red and blue magnifications differ by 0.42 px at a corner.
    channels = list(cv2.split(frame))
    for channel, sign in ((0, 1), (2, -1)):
        m = cv2.getRotationMatrix2D((w/2, h/2), 0, 1 + sign*.42/np.hypot(w, h))
        channels[channel] = cv2.warpAffine(channels[channel], m, (w, h),
                                          borderMode=cv2.BORDER_REPLICATE)
    frame = cv2.merge(channels)
    y, x = np.mgrid[-1:1:55j, -1:1:41j].astype(np.float32)
    falloff = cv2.resize(.04 + .135*(x*x+y*y)**2, (w, h))
    soft = cv2.GaussianBlur(frame, (5, 5), .92)
    frame = cv2.blendLinear(frame, soft, 1-falloff, falloff)
    grain = rng.standard_normal((h, w), dtype=np.float32)
    noise = cv2.convertScaleAbs(grain, alpha=1.55, beta=16)
    return cv2.addWeighted(frame, 1, cv2.cvtColor(noise, cv2.COLOR_GRAY2RGB), 1, -16)


def _stationery_photo(paper, albedo, rng):
    """Multiply transmittance first, then move the entire exposure as a unit."""
    h, w = paper.shape[:2]
    flat = Image.new("RGB", albedo.size, "white")
    flat.paste(albedo, mask=albedo.getchannel("A"))
    transmission = cv2.resize(np.asarray(flat), (w, h), interpolation=cv2.INTER_AREA)
    sheet = cv2.multiply(paper, transmission, scale=1/255)

    angle, zoom = rng.uniform(-.35, .35), rng.uniform(1.01, 1.02)
    matrix = cv2.getRotationMatrix2D((w/2, h/2), angle, zoom)
    frame = cv2.warpAffine(sheet, matrix, (w, h), flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REPLICATE)
    # Preserve the original fibres, sharp printed rules and lighting. Vary
    # the lamp's position and colour a little between exposures.
    y, x = np.mgrid[-1:1:72j, -1:1:54j].astype(np.float32)
    light = rng.uniform(-.012, .012) + rng.uniform(-.018, .018)*x + rng.uniform(-.013, .013)*y
    light += .007*np.sin(5*x + 2*y + rng.uniform(0, 2*np.pi))
    warmth = rng.uniform(.003, .015)*(1-.35*y)
    gains = cv2.merge([1+light+warmth, 1+light, 1+light-warmth])
    gains = cv2.resize(gains, (w, h), interpolation=cv2.INTER_LINEAR)
    frame = cv2.multiply(frame, gains, dtype=cv2.CV_8U)
    grain = rng.standard_normal((h, w), dtype=np.float32)
    noise = cv2.convertScaleAbs(grain, alpha=1.05, beta=12)
    frame = cv2.addWeighted(frame, 1, cv2.cvtColor(noise, cv2.COLOR_GRAY2RGB), 1, -12)
    return Image.fromarray(frame), matrix


def compose_page(albedo: Image.Image, *, page_index=0, seed=42, rule_lines_y=(),
                 paper_photos_dir=PAPER_PHOTOS_DIR, synthetic_bg=False, return_info=False,
                 stationery=None, photo_path=None, stationery_fit=True):
    """Return an RGB photo, optionally with its source and calibrated corners.

    Real photos retain their oriented camera resolution. Rule positions are
    in page pixels and only apply to procedural paper.
    """
    if albedo.mode != "RGBA":
        raise ValueError("compose_page expects straight-alpha RGBA ink")
    rng = np.random.default_rng([seed % (2**64), page_index])
    w, h = albedo.size
    path = None if synthetic_bg else photo_path
    if not synthetic_bg and path is None:
        photos = paper_photos(paper_photos_dir)
        path = photos[page_index % len(photos)] if photos else None
    if path and stationery_fit:
        geometry = stationery or analyze_stationery(path)
        if geometry is not None:
            frame = read_photo(path)
            fh, fw = frame.shape[:2]
            photo, matrix = _stationery_photo(frame, albedo, rng)
            if return_info:
                return photo, {"mode": "stationery", "source": str(path),
                               "detection": "full_bleed" if geometry.full_bleed else "rules",
                               "corners": [[0, 0], [fw, 0], [fw, fh], [0, fh]],
                               "size_px": [fw, fh], "camera_affine": matrix.tolist()}
            return photo
    if path:
        frame, quad, method = load_photo(path)
        fh, fw = frame.shape[:2]
    else:
        fw, fh = w, h
        quad, method = camera_quad(w, h, rng), "synthetic"
    mesh = _page_mesh(quad, (w, h), (fw, fh), rng)

    # White minus the composited colour gives premultiplied absorption. Warp
    # this quantity instead of interpolating RGB across fully transparent pixels.
    flat = Image.new("RGB", (w, h), "white")
    flat.paste(albedo, mask=albedo.getchannel("A"))
    absorption = cv2.bitwise_not(np.asarray(flat))
    if path:
        ink = cv2.remap(absorption, mesh, None, cv2.INTER_LINEAR)
        scene = _absorb(frame, ink)
    else:
        sheet = _absorb(paper_texture(w, h, rule_lines_y, rng), absorption)
        mask = cv2.remap(np.full((h, w), 255, np.uint8), mesh, None, cv2.INTER_LINEAR)
        desk = desk_texture(w, h, mask, rng)
        page = cv2.remap(sheet, mesh, None, cv2.INTER_LINEAR)
        # The remapped page is already antialiased against zero at its boundary.
        desk[mask == 255] = 0
        edge = (mask != 0) & (mask != 255)
        desk[edge] = desk[edge] * (1-mask[edge, None]/255)
        scene = cv2.add(desk, page)
    photo = Image.fromarray(_camera(scene, rng))
    if return_info:
        return photo, {"mode": "photo" if path else "synthetic", "source": str(path) if path else None,
                       "detection": method, "corners": quad.tolist(), "size_px": [fw, fh]}
    return photo
