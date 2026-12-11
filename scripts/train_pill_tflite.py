#!/usr/bin/env python3
"""Train a tiny TFLite classifier for the four demo pill bottles.

Classes (index order): demo-pill-a, demo-pill-b, demo-pill-c, demo-pill-d, none.

The dataset is synthetic. It augments the four Isaac wrist renders
(dist/v3/scan_[A-D].png), crops bottles and empty regions from the wider
renders (shelf.png, overview.png), and draws procedural colored cylinders with
the label art from assets/pill-station/build/v3/labels/. fisheye.png is kept
out of training and used as a small held-out real-render test.

The model is trained in PyTorch, BatchNorm is folded, and the network is
written directly as a TFLite flatbuffer (ops: CAST, CONV_2D, DEPTHWISE_CONV_2D,
MEAN, FULLY_CONNECTED, SOFTMAX) using the schema bindings shipped with
ai-edge-litert, then verified with the LiteRT interpreter. TensorFlow is not
required.

The exported model takes a uint8 RGB tensor [1, H, W, 3] named ``image`` (raw
0..255 pixels; the cast happens inside the graph and /255 is folded into the
first conv) and returns softmax probabilities [1, 5] named ``probability``.

Usage (Python 3.12 with torch, numpy, opencv-python-headless, flatbuffers,
ai-edge-litert):
    python scripts/train_pill_tflite.py --repo . \
        --out assets/pill-station/build/v3/models --per-class 800 --epochs 12
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["demo-pill-a", "demo-pill-b", "demo-pill-c", "demo-pill-d", "none"]
LETTERS = "ABCD"
# Bottle colors as RGB.
BOTTLE_RGB = {
    "A": (0xEB, 0x29, 0x20),
    "B": (0x1F, 0x8F, 0xF2),
    "C": (0xA8, 0x38, 0xDE),
    "D": (0x4D, 0xCC, 0x36),
}
# OpenCV hue ranges (0..180) for bottle segmentation in the renders.
HUE_RANGES = {"A": [(0, 8), (172, 180)], "B": [(96, 116)], "C": [(128, 156)], "D": [(40, 75)]}
TRAIN_WIDE = ["shelf.png", "overview.png"]
TEST_WIDE = ["fisheye.png"]


def detect_bottles(img, min_area=150, union=False):
    """Return {letter: (x0, y0, x1, y1)} for the largest saturated blob of each bottle hue."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    sat = (hsv[..., 1] > 110) & (hsv[..., 2] > 60)
    boxes = {}
    for l, ranges in HUE_RANGES.items():
        m = np.zeros(sat.shape, bool)
        for lo, hi in ranges:
            m |= (hsv[..., 0] >= lo) & (hsv[..., 0] < hi)
        m = (m & sat).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(m)
        if n <= 1:
            continue
        if union:  # close-ups: bottle body is split by the label card
            keep = stats[1:][stats[1:, cv2.CC_STAT_AREA] >= min_area]
            if len(keep):
                boxes[l] = (int(keep[:, 0].min()), int(keep[:, 1].min()),
                            int((keep[:, 0] + keep[:, 2]).max()), int((keep[:, 1] + keep[:, 3]).max()))
            continue
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h, a = stats[k]
        if a >= min_area:
            boxes[l] = (int(x), int(y), int(x + w), int(y + h))
    return boxes


def rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# --------------------------------------------------------------------------
# Crops


def crop_box(img, cx, cy, w, h, rng):
    """Crop an axis-aligned box (may extend beyond the image; border replicated)."""
    H, W = img.shape[:2]
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    x1, y1 = x0 + int(round(w)), y0 + int(round(h))
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, x1, y0, y1 = x0 + pad, x1 + pad, y0 + pad, y1 + pad
    return img[y0:y1, x0:x1]


def rand_aspect(rng):
    # Wide-ish crops mimic the 16:9 camera frame being squashed to a square.
    return float(np.exp(rng.uniform(math.log(0.8), math.log(1.9))))


def scan_positive(scan, box, rng):
    x0, y0, x1, y1 = box
    bcx, bcy = (x0 + x1) / 2, (y0 + y1) / 2
    if rng.random() < 0.15:
        return scan.copy()  # full frame, the deployment view
    scale = rng.uniform(0.5, 1.2)
    h = scan.shape[0] * scale
    w = h * rand_aspect(rng)
    cx = bcx + rng.uniform(-0.3, 0.3) * (x1 - x0)
    cy = bcy + rng.uniform(-0.3, 0.3) * (y1 - y0)
    return crop_box(scan, cx, cy, w, h, rng)


def boxes_overlap(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def background_crop(img, forbidden, rng, min_side=60, max_side=400, tries=50):
    H, W = img.shape[:2]
    for _ in range(tries):
        h = rng.uniform(min_side, min(max_side, H))
        w = min(W, h * rand_aspect(rng))
        x0 = rng.uniform(0, W - w)
        y0 = rng.uniform(0, H - h)
        box = (x0, y0, x0 + w, y0 + h)
        if any(boxes_overlap(box, f) for f in forbidden):
            continue
        return img[int(y0):int(y0 + h), int(x0):int(x0 + w)].copy()
    return None


def wide_positive(img, box, rng):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    side = max(bw, bh) * rng.uniform(1.15, 2.4)
    w = side * rng.uniform(0.85, 1.4)
    cx = (x0 + x1) / 2 + rng.uniform(-0.15, 0.15) * bw
    cy = (y0 + y1) / 2 + rng.uniform(-0.15, 0.15) * bh
    return crop_box(img, cx, cy, w, side, rng)


# --------------------------------------------------------------------------
# Procedural drawing


def neutral_color(rng):
    base = rng.uniform(90, 245)
    tint = rng.normal(0, 8, 3)
    return np.clip(base + tint, 0, 255)


def make_background(size, rng, real_pool):
    s = size
    kind = rng.random()
    if kind < 0.4 and real_pool:
        bg = real_pool[rng.integers(len(real_pool))]
        return cv2.resize(bg, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32)
    if kind < 0.75:
        c0, c1 = neutral_color(rng), neutral_color(rng)
        t = np.linspace(0, 1, s)[:, None, None]
        if rng.random() < 0.5:
            t = t.transpose(1, 0, 2)
        bg = c0 * (1 - t) + c1 * t
        bg = np.broadcast_to(bg, (s, s, 3)).astype(np.float32).copy()
        if rng.random() < 0.5:  # shelf edge / wall-floor seam
            y = int(rng.uniform(0.2, 0.8) * s)
            bg[y:] = np.clip(bg[y:] * rng.uniform(0.8, 1.1), 0, 255)
        return bg
    # Low-frequency texture, sometimes wood/tan like the table.
    small = rng.uniform(0, 1, (int(rng.integers(3, 12)),) * 2 + (1,)).astype(np.float32)
    tex = cv2.resize(small, (s, s), interpolation=cv2.INTER_CUBIC)[..., None]
    if rng.random() < 0.4:
        col = np.array([196, 160, 120]) + rng.normal(0, 15, 3)  # tan
    else:
        col = neutral_color(rng)
    return np.clip(col * (0.75 + 0.4 * tex), 0, 255).astype(np.float32)


def jitter_color(rgb_tuple, rng, hue_deg=6.0):
    c = np.uint8([[list(rgb_tuple)]])
    hsv = cv2.cvtColor(c, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-hue_deg, hue_deg) / 2) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.8, 1.1), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(0.75, 1.1), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32)


def draw_cylinder(canvas, color, x0, x1, y0, y1, rng, with_neck=True):
    """Draw a shaded vertical cylinder with elliptical caps."""
    s = canvas.shape[0]
    w = x1 - x0
    if w < 4 or y1 - y0 < 4:
        return
    light = rng.uniform(-0.6, 0.6)
    xs = np.arange(max(0, x0), min(s, x1))
    u = (xs - x0) / max(1, w) * 2 - 1  # -1..1 across
    shade = 0.55 + 0.5 * np.clip(np.cos((u - light) * 1.3), 0, 1)
    spec = 0.25 * np.exp(-((u - light * 0.8) ** 2) / 0.02) * rng.uniform(0, 1)
    cap_h = max(2, int(w * rng.uniform(0.12, 0.3)))
    ya, yb = max(0, y0), min(s, y1)
    if ya < yb and len(xs):
        col = color[None, :] * shade[:, None] + 255 * spec[:, None]
        canvas[ya:yb, xs[0]:xs[-1] + 1] = np.clip(col, 0, 255)[None, :, :]
    cx = (x0 + x1) // 2
    # bottom cap (darker half ellipse)
    cv2.ellipse(canvas, (cx, y1), (w // 2, cap_h // 2), 0, 0, 180,
                tuple(float(v) for v in np.clip(color * 0.6, 0, 255)), -1)
    if with_neck and rng.random() < 0.6:
        nw = int(w * rng.uniform(0.6, 0.85))
        nh = int(w * rng.uniform(0.2, 0.45))
        draw_cylinder(canvas, color * 0.95, cx - nw // 2, cx + nw // 2, y0 - nh, y0, rng,
                      with_neck=False)
        y0 = y0 - nh
        w = nw
    # top cap (lighter full ellipse, opening sometimes)
    cv2.ellipse(canvas, (cx, y0), (w // 2, cap_h // 2), 0, 0, 360,
                tuple(float(v) for v in np.clip(color * 1.15 + 15, 0, 255)), -1)
    if rng.random() < 0.5:
        cv2.ellipse(canvas, (cx, y0), (int(w * 0.35), max(1, cap_h // 3)), 0, 0, 360,
                    tuple(float(v) for v in np.clip(color * 0.55, 0, 255)), -1)


def paste_warped(canvas, art, quad, alpha=1.0):
    s = canvas.shape[0]
    h, w = art.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(src, np.float32(quad))
    warped = cv2.warpPerspective(art.astype(np.float32), M, (s, s), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), M, (s, s), flags=cv2.INTER_LINEAR)
    mask = (mask * alpha)[..., None]
    canvas[:] = canvas * (1 - mask) + warped * mask


def card_quad(cx, cy, cw, ch, rng):
    j = 0.06 * cw
    pts = [[cx - cw / 2, cy - ch / 2], [cx + cw / 2, cy - ch / 2],
           [cx + cw / 2, cy + ch / 2], [cx - cw / 2, cy + ch / 2]]
    return [[x + rng.uniform(-j, j), y + rng.uniform(-j, j)] for x, y in pts]


def synth_bottle(letter, size, rng, labels, real_bg):
    s = size
    canvas = make_background(s, rng, real_bg)
    # optional partial distractor bottle at the edge (smaller, other color)
    if rng.random() < 0.2:
        other = rng.choice([l for l in LETTERS if l != letter])
        dw = int(s * rng.uniform(0.12, 0.2))
        dx = int(rng.choice([rng.uniform(-0.5, 0.1), rng.uniform(0.9, 1.5)]) * dw) \
            if rng.random() < 0.5 else s - int(rng.uniform(0.3, 0.9) * dw)
        dy0 = int(s * rng.uniform(0.3, 0.6))
        draw_cylinder(canvas, jitter_color(BOTTLE_RGB[other], rng), dx, dx + dw, dy0,
                      dy0 + int(dw * rng.uniform(1.2, 2.0)), rng)
    color = jitter_color(BOTTLE_RGB[letter], rng)
    bw = int(s * rng.uniform(0.25, 0.85))
    bh = int(bw * rng.uniform(1.0, 2.2))
    cx = int(s / 2 + rng.uniform(-0.2, 0.2) * s)
    top = int(s / 2 - bh / 2 + rng.uniform(-0.25, 0.25) * s)
    draw_cylinder(canvas, color, cx - bw // 2, cx + bw // 2, top, top + bh, rng)
    if rng.random() < 0.85:
        art = labels[letter]
        cw = bw * rng.uniform(0.7, 1.35)
        ch = cw * art.shape[0] / art.shape[1] * rng.uniform(0.85, 1.15)
        ly = top + bh * rng.uniform(0.35, 0.7)
        paste_warped(canvas, art, card_quad(cx, ly, cw, ch, rng))
    return np.clip(canvas, 0, 255).astype(np.uint8)


def synth_card(size, rng):
    """White label-like card with a barcode and a neutral (non-bottle) band."""
    cw, ch = 600, 320
    card = np.full((ch, cw, 3), rng.uniform(225, 255), np.float32)
    if rng.random() < 0.7:
        band = rng.uniform(20, 140)
        card[: int(ch * 0.2)] = band
    x = 60
    while x < cw - 60:
        bw = int(rng.integers(3, 14))
        if rng.random() < 0.55:
            card[int(ch * 0.45): int(ch * 0.9), x:x + bw] = rng.uniform(0, 40)
        x += bw
    return card


def synth_none(size, rng, real_bg):
    s = size
    canvas = make_background(s, rng, real_bg)
    r = rng.random()
    if r < 0.4:
        card = synth_card(s, rng)
        cw = s * rng.uniform(0.3, 0.95)
        ch = cw * card.shape[0] / card.shape[1]
        paste_warped(canvas, card, card_quad(s / 2 + rng.uniform(-0.2, 0.2) * s,
                                             s / 2 + rng.uniform(-0.2, 0.2) * s, cw, ch, rng))
    elif r < 0.7:
        # Non-bottle colored objects: yellow, orange, tan, slate, white, black.
        palette = [(230, 200, 40), (240, 140, 30), (190, 150, 100), (110, 130, 140),
                   (240, 240, 240), (30, 30, 30), (150, 175, 180)]
        for _ in range(int(rng.integers(1, 4))):
            col = jitter_color(palette[rng.integers(len(palette))], rng, hue_deg=4)
            w = int(s * rng.uniform(0.1, 0.5))
            x0 = int(rng.uniform(0, s - w))
            y0 = int(rng.uniform(0, s * 0.7))
            if rng.random() < 0.5:
                draw_cylinder(canvas, col, x0, x0 + w, y0, y0 + int(w * rng.uniform(0.8, 2)), rng)
            else:
                cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + int(w * rng.uniform(0.3, 1.5))),
                              tuple(float(v) for v in col), -1)
    return np.clip(canvas, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Photometric augmentation


def augment(img, size, rng, geometric=True):
    img = img.astype(np.uint8)
    if geometric:
        h, w = img.shape[:2]
        # perspective jitter
        j = 0.06
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = src + rng.uniform(-j, j, (4, 2)).astype(np.float32) * np.float32([w, h])
        M = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        ang = rng.uniform(-15, 15)
        R = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        img = cv2.warpAffine(img, R, (w, h), borderMode=cv2.BORDER_REPLICATE)
        if rng.random() < 0.5:
            img = img[:, ::-1]
    img = cv2.resize(np.ascontiguousarray(img), (size, size), interpolation=cv2.INTER_AREA)
    x = img.astype(np.float32)
    # brightness / contrast / gamma (hue preserving)
    x = (x - 128) * rng.uniform(0.7, 1.3) + 128 + rng.uniform(-35, 35)
    x = np.clip(x, 0, 255)
    x = 255 * (x / 255) ** rng.uniform(0.7, 1.4)
    # mild saturation scale + tiny hue shift
    hsv = cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-3, 3)) % 180
    hsv[..., 1] *= rng.uniform(0.75, 1.15)
    x = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    # white-balance tint
    x *= rng.uniform(0.92, 1.08, 3)
    if rng.random() < 0.4:
        k = int(rng.choice([3, 5]))
        x = cv2.GaussianBlur(x, (k, k), 0)
    if rng.random() < 0.15:
        k = int(rng.integers(3, 8))
        kern = np.zeros((k, k), np.float32)
        kern[k // 2] = 1.0 / k
        R = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
        kern = cv2.warpAffine(kern, R, (k, k))
        kern /= max(kern.sum(), 1e-6)
        x = cv2.filter2D(x, -1, kern)
    if rng.random() < 0.6:
        x += rng.normal(0, rng.uniform(2, 10), x.shape)
    x = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.6:
        q = int(rng.integers(30, 95))
        ok, enc = cv2.imencode(".jpg", x[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
        x = cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1]
    return np.ascontiguousarray(x)


# --------------------------------------------------------------------------
# Dataset


def expand(box, img, fx=0.25, fy=0.1):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    return (x0 - fx * w, y0 - fy * h, x1 + fx * w, y1 + fy * h + 0.15 * w)


def build_dataset(repo: Path, renders: Path, size: int, per_class: int, seed: int):
    rng = np.random.default_rng(seed)
    v3 = renders
    scans = {l: rgb(v3 / f"scan_{l}.png") for l in LETTERS}
    labels = {l: rgb(repo / "assets/pill-station/build/v3/labels" / f"label-{l}.png").astype(np.float32)
              for l in LETTERS}
    scan_boxes = {l: detect_bottles(scans[l], min_area=5000, union=True)[l] for l in LETTERS}
    wide = {n: rgb(v3 / n) for n in TRAIN_WIDE if (v3 / n).exists()}
    wide_boxes = {n: detect_bottles(img) for n, img in wide.items()}
    print("scan boxes", scan_boxes, "wide boxes", wide_boxes, flush=True)

    # Pool of real background crops (no bottle) used for `none` and as synthetic backdrops.
    bg_pool = []
    for l in LETTERS:
        scan = scans[l]
        bx = expand(scan_boxes[l], scan, fx=0.3)
        for _ in range(40):
            c = background_crop(scan, [(bx[0], 0, bx[2], scan.shape[0])],
                                rng, min_side=120, max_side=390)
            if c is not None:
                bg_pool.append(c)
    for n, img in wide.items():
        forb = [expand(b, img, 0.6, 0.4) for b in wide_boxes[n].values()]
        for _ in range(80):
            c = background_crop(img, forb, rng, min_side=80, max_side=500)
            if c is not None:
                bg_pool.append(c)

    X, y, src = [], [], []
    counts = {c: {} for c in CLASSES}

    def add(img, cls, source, geometric=True):
        X.append(augment(img, size, rng, geometric))
        y.append(CLASSES.index(cls))
        src.append(source)
        counts[cls][source] = counts[cls].get(source, 0) + 1

    for i, l in enumerate(LETTERS):
        cls = CLASSES[i]
        wide_srcs = [(n, expand(wide_boxes[n][l], None)) for n in wide if l in wide_boxes[n]]
        n_wide = int(per_class * 0.15) if wide_srcs else 0
        n_scan = int(per_class * 0.45)
        n_syn = per_class - n_scan - n_wide
        for _ in range(n_scan):
            add(scan_positive(scans[l], scan_boxes[l], rng), cls, "scan")
        for k in range(n_wide):
            n, box = wide_srcs[k % len(wide_srcs)]
            add(wide_positive(wide[n], box, rng), cls, "wide-crop")
        for _ in range(n_syn):
            add(synth_bottle(l, 256, rng, labels, bg_pool), cls, "synthetic", geometric=rng.random() < 0.5)

    n_bg = int(per_class * 0.55)
    for _ in range(n_bg):
        add(bg_pool[rng.integers(len(bg_pool))], "none", "real-background")
    for _ in range(per_class - n_bg):
        add(synth_none(256, rng, bg_pool), "none", "synthetic", geometric=rng.random() < 0.5)

    return np.stack(X), np.array(y, np.int64), np.array(src), counts


def build_test_set(renders: Path, size: int, seed: int):
    """Held-out real crops from fisheye.png (never used for training)."""
    rng = np.random.default_rng(seed + 999)
    X, y, names = [], [], []
    for n in TEST_WIDE:
        if not (renders / n).exists():
            continue
        img = rgb(renders / n)
        boxes = detect_bottles(img)
        print("test boxes", n, boxes, flush=True)
        for l, box in boxes.items():
            box = expand(box, img)
            for k in range(10):
                c = wide_positive(img, box, rng)
                X.append(cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA))
                y.append(LETTERS.index(l))
                names.append(f"{n}:{l}:{k}")
        forb = [expand(b, img, 0.6, 0.4) for b in boxes.values()]
        for k in range(40):
            c = background_crop(img, forb, rng, min_side=80, max_side=500)
            if c is not None:
                X.append(cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA))
                y.append(4)
                names.append(f"{n}:none:{k}")
    return np.stack(X), np.array(y), names


# --------------------------------------------------------------------------
# Model (PyTorch, NHWC-compatible layout so it maps 1:1 onto TFLite ops)


def make_torch_model(torch, n_classes):
    nn, F = torch.nn, torch.nn.functional

    class SamePad(nn.Module):
        """TensorFlow SAME padding for a 3x3 stride-2 conv on even inputs (pad bottom/right)."""

        def forward(self, x):
            return F.pad(x, (0, 1, 0, 1))

    def unit(cin, cout, k, stride, groups):
        layers = [SamePad()] if stride == 2 else []
        layers += [nn.Conv2d(cin, cout, k, stride, padding=(k // 2 if stride == 1 else 0),
                             groups=groups, bias=False), nn.BatchNorm2d(cout), nn.ReLU6()]
        return layers

    layers = unit(3, 16, 3, 2, 1)
    c = 16
    for f in (32, 64, 96, 128):
        layers += unit(c, c, 3, 2, c) + unit(c, f, 1, 1, 1) + unit(f, f, 3, 1, f)
        c = f

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(*layers)
            self.drop = nn.Dropout(0.2)
            self.fc = nn.Linear(c, n_classes)

        def forward(self, x_uint8_nhwc):
            x = x_uint8_nhwc.permute(0, 3, 1, 2).float() / 255.0
            x = self.features(x).mean((2, 3))
            return self.fc(self.drop(x))  # logits; softmax is added at export

    return Net()


def fold_units(torch, net):
    """Yield (kind, weight, bias, stride) with BatchNorm folded, in TFLite layouts."""
    mods = list(net.features)
    i = 0
    out = []
    while i < len(mods):
        stride_pad = False
        if mods[i].__class__.__name__ == "SamePad":
            stride_pad = True
            i += 1
        conv, bn = mods[i], mods[i + 1]
        i += 3  # conv, bn, relu6
        w = conv.weight.detach().double()
        scale = bn.weight.detach().double() / torch.sqrt(bn.running_var.double() + bn.eps)
        b = bn.bias.detach().double() - bn.running_mean.double() * scale
        w = w * scale[:, None, None, None]
        if conv.groups == 1:
            kind = "conv"
            w = w.permute(0, 2, 3, 1)  # [out, kh, kw, in]
        else:
            kind = "dw"
            w = w.permute(1, 2, 3, 0)  # [1, kh, kw, out]
        out.append((kind, w.float().numpy(), b.float().numpy(), conv.stride[0]))
        assert stride_pad == (conv.stride[0] == 2)
    # fold the /255 input normalization into the first conv
    k, w, b, st = out[0]
    out[0] = (k, w / 255.0, b, st)
    return out


def write_tflite(path: Path, units, fc_w, fc_b, size, n_classes, in_name="image", out_name="probability"):
    from ai_edge_litert import schema_py_generated as S
    import flatbuffers

    buffers = [S.BufferT()]
    tensors = []

    def buf(arr):
        b = S.BufferT()
        b.data = np.frombuffer(np.ascontiguousarray(arr).tobytes(), np.uint8).tolist() if arr is not None else None
        buffers.append(b)
        return len(buffers) - 1

    def tensor(name, shape, ttype=S.TensorType.FLOAT32, data=None):
        t = S.TensorT()
        t.name = name
        t.shape = list(shape)
        t.type = ttype
        t.buffer = buf(data) if data is not None else 0
        tensors.append(t)
        return len(tensors) - 1

    op_codes, ops = [], []

    def opcode(code):
        for j, oc in enumerate(op_codes):
            if oc.builtinCode == code:
                return j
        oc = S.OperatorCodeT()
        oc.builtinCode = code
        oc.deprecatedBuiltinCode = min(code, 127)
        oc.version = 1
        op_codes.append(oc)
        return len(op_codes) - 1

    def op(code, inputs, outputs, opt_type=0, opt=None):
        o = S.OperatorT()
        o.opcodeIndex = opcode(code)
        o.inputs, o.outputs = list(inputs), list(outputs)
        o.builtinOptionsType = opt_type
        o.builtinOptions = opt
        ops.append(o)

    BO, BOT = S.BuiltinOperator, S.BuiltinOptions
    x_in = tensor(in_name, [1, size, size, 3], S.TensorType.UINT8)
    x = tensor("image_float", [1, size, size, 3])
    co = S.CastOptionsT()
    co.inDataType, co.outDataType = S.TensorType.UINT8, S.TensorType.FLOAT32
    op(BO.CAST, [x_in], [x], BOT.CastOptions, co)

    h = size
    for li, (kind, w, b, stride) in enumerate(units):
        h = h // stride
        cout = w.shape[0] if kind == "conv" else w.shape[3]
        wt = tensor(f"l{li}_{kind}_w", w.shape, data=w.astype(np.float32))
        bt = tensor(f"l{li}_{kind}_b", [cout], data=b.astype(np.float32))
        y = tensor(f"l{li}_{kind}_out", [1, h, h, cout])
        if kind == "conv":
            o = S.Conv2DOptionsT()
            code, ot = BO.CONV_2D, BOT.Conv2DOptions
        else:
            o = S.DepthwiseConv2DOptionsT()
            o.depthMultiplier = 1
            code, ot = BO.DEPTHWISE_CONV_2D, BOT.DepthwiseConv2DOptions
        o.padding = S.Padding.SAME
        o.strideW = o.strideH = stride
        o.dilationWFactor = o.dilationHFactor = 1
        o.fusedActivationFunction = S.ActivationFunctionType.RELU6
        op(code, [x, wt, bt], [y], ot, o)
        x = y

    c = units[-1][1].shape[0] if units[-1][0] == "conv" else units[-1][1].shape[3]
    axes = tensor("gap_axes", [2], S.TensorType.INT32, data=np.array([1, 2], np.int32))
    g = tensor("gap_out", [1, c])
    ro = S.ReducerOptionsT()
    ro.keepDims = False
    op(BO.MEAN, [x, axes], [g], BOT.ReducerOptions, ro)
    fw = tensor("fc_w", fc_w.shape, data=fc_w.astype(np.float32))
    fb = tensor("fc_b", [n_classes], data=fc_b.astype(np.float32))
    logits = tensor("logits", [1, n_classes])
    fo = S.FullyConnectedOptionsT()
    fo.fusedActivationFunction = S.ActivationFunctionType.NONE
    op(BO.FULLY_CONNECTED, [g, fw, fb], [logits], BOT.FullyConnectedOptions, fo)
    prob = tensor(out_name, [1, n_classes])
    so = S.SoftmaxOptionsT()
    so.beta = 1.0
    op(BO.SOFTMAX, [logits], [prob], BOT.SoftmaxOptions, so)

    sg = S.SubGraphT()
    sg.tensors, sg.inputs, sg.outputs, sg.operators, sg.name = tensors, [x_in], [prob], ops, "main"
    sig = S.SignatureDefT()
    sig.signatureKey = "serving_default"
    sig.subgraphIndex = 0
    ti, to = S.TensorMapT(), S.TensorMapT()
    ti.name, ti.tensorIndex = in_name, x_in
    to.name, to.tensorIndex = out_name, prob
    sig.inputs, sig.outputs = [ti], [to]
    m = S.ModelT()
    m.version = 3
    m.operatorCodes = op_codes
    m.subgraphs = [sg]
    m.buffers = buffers
    m.signatureDefs = [sig]
    m.description = "pill-classifier: demo-pill-a/b/c/d/none; uint8 RGB in, softmax out"
    bld = flatbuffers.Builder(1024)
    bld.Finish(m.Pack(bld), file_identifier=b"TFL3")
    path.write_bytes(bytes(bld.Output()))


def tflite_predict(path: Path, images: np.ndarray):
    from ai_edge_litert.interpreter import Interpreter

    interp = Interpreter(model_path=str(path), num_threads=1)
    interp.allocate_tensors()
    ind = interp.get_input_details()[0]
    outd = interp.get_output_details()[0]
    probs = []
    for im in images:
        interp.set_tensor(ind["index"], im[None].astype(ind["dtype"]))
        interp.invoke()
        probs.append(interp.get_tensor(outd["index"])[0].copy())
    return np.array(probs), interp


def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def train(torch, X, y, tr_idx, val_idx, epochs, batch, seed):
    torch.manual_seed(seed)
    net = make_torch_model(torch, len(CLASSES))
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
    steps = epochs * math.ceil(len(tr_idx) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps, pct_start=0.15)
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y)
    rng = np.random.default_rng(seed)
    best, best_state = -1.0, None
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(tr_idx)
        tot, correct, loss_sum = 0, 0, 0.0
        for k in range(0, len(perm), batch):
            bi = torch.from_numpy(perm[k:k + batch])
            xb, yb = Xt[bi], yt[bi]
            logits = net(xb)
            loss = torch.nn.functional.cross_entropy(logits, yb, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(bi)
            correct += int((logits.argmax(1) == yb).sum())
            tot += len(bi)
        net.eval()
        with torch.no_grad():
            vp = torch.cat([net(Xt[torch.from_numpy(val_idx[k:k + 256])]).argmax(1)
                            for k in range(0, len(val_idx), 256)])
        vacc = float((vp == yt[torch.from_numpy(val_idx)]).float().mean())
        print(f"epoch {ep + 1}/{epochs} loss {loss_sum / tot:.4f} train {correct / tot:.4f} val {vacc:.4f}",
              flush=True)
        if vacc >= best:
            best = vacc
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    return net, best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--renders", type=Path, default=None,
                    help="directory with scan_[A-D].png, overview.png, ... (default <repo>/dist/v3)")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--per-class", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--preview", type=Path, default=None, help="write a contact sheet of samples here")
    args = ap.parse_args()
    repo = args.repo.resolve()
    renders = (args.renders or repo / "dist" / "v3").resolve()
    out = (args.out or repo / "assets/pill-station/build/v3/models").resolve()
    out.mkdir(parents=True, exist_ok=True)

    import torch

    torch.set_num_threads(args.threads)
    t0 = time.time()
    X, y, src, counts = build_dataset(repo, renders, args.size, args.per_class, args.seed)
    gen_s = time.time() - t0
    print(f"dataset {X.shape} in {gen_s:.1f}s; counts={counts}", flush=True)
    if args.preview:
        idx = np.random.default_rng(0).choice(len(X), 64, replace=False)
        idx = idx[np.argsort(y[idx])]
        rows = [np.concatenate([X[i] for i in idx[r * 8:(r + 1) * 8]], 1) for r in range(8)]
        cv2.imwrite(str(args.preview), np.concatenate(rows, 0)[..., ::-1])

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(X))
    n_val = int(round(0.15 * len(X)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    t1 = time.time()
    net, torch_val = train(torch, X, y, tr_idx, val_idx, args.epochs, args.batch, args.seed)
    train_s = time.time() - t1
    n_params = sum(p.numel() for p in net.parameters())

    tfl_path = out / "pill-classifier.tflite"
    units = fold_units(torch, net)
    write_tflite(tfl_path, units, net.fc.weight.detach().numpy(), net.fc.bias.detach().numpy(),
                 args.size, len(CLASSES))
    (out / "labels.txt").write_text("\n".join(CLASSES) + "\n")

    # Validation through the TFLite interpreter (what Viam's tflite_cpu runs).
    vprobs, interp = tflite_predict(tfl_path, X[val_idx])
    with torch.no_grad():
        tprob_ref = torch.softmax(net(torch.from_numpy(X[val_idx[:64]])), 1).numpy()
    max_diff = float(np.abs(tprob_ref - vprobs[:64]).max())
    vpred = vprobs.argmax(1)
    val_acc = float((vpred == y[val_idx]).mean())
    cm = confusion(y[val_idx], vpred, len(CLASSES))
    print(f"tflite val acc {val_acc:.4f} (torch {torch_val:.4f}, max |p_torch - p_tflite| {max_diff:.2e})\n{cm}",
          flush=True)

    Xt, yt, _ = build_test_set(renders, args.size, args.seed)
    tprobs, _ = tflite_predict(tfl_path, Xt)
    tpred = tprobs.argmax(1)
    test_acc = float((tpred == yt).mean())
    tcm = confusion(yt, tpred, len(CLASSES))
    print(f"held-out fisheye acc {test_acc:.4f}\n{tcm}", flush=True)

    real = {}
    frames = [f"scan_{l}.png" for l in LETTERS] + [f for f in ("shelf.png", "overview.png", "fisheye.png")
                                                   if (renders / f).exists()]
    fr = np.stack([cv2.resize(rgb(renders / f), (args.size, args.size), interpolation=cv2.INTER_AREA)
                   for f in frames])
    fprobs, _ = tflite_predict(tfl_path, fr)
    for f, p in zip(frames, fprobs):
        k = int(p.argmax())
        real[f] = {"pred": CLASSES[k], "prob": round(float(p[k]), 4),
                   "probs": {c: round(float(v), 4) for c, v in zip(CLASSES, p)}}
        print(f"{f}: {CLASSES[k]} {p[k]:.3f}", flush=True)

    ind, outd = interp.get_input_details()[0], interp.get_output_details()[0]
    meta = {
        "model": "pill-classifier.tflite",
        "architecture": "tiny depthwise-separable CNN (stem + 4 stages, ReLU6, global mean, FC, softmax); "
                        "trained from scratch in PyTorch, BatchNorm folded, written directly as a TFLite flatbuffer",
        "tflite_ops": ["CAST", "CONV_2D", "DEPTHWISE_CONV_2D", "MEAN", "FULLY_CONNECTED", "SOFTMAX"],
        "params": int(n_params),
        "classes": CLASSES,
        "input": {"name": ind["name"], "shape": [int(v) for v in ind["shape"]],
                  "dtype": np.dtype(ind["dtype"]).name,
                  "range": "raw RGB 0..255 (uint8); cast to float32 inside the graph and /255 folded "
                           "into the first conv weights"},
        "output": {"name": outd["name"], "shape": [int(v) for v in outd["shape"]],
                   "dtype": np.dtype(outd["dtype"]).name, "activation": "softmax"},
        "signature": {"key": "serving_default", "inputs": ["image"], "outputs": ["probability"]},
        "val_accuracy_tflite": round(val_acc, 4),
        "val_accuracy_torch": round(torch_val, 4),
        "torch_vs_tflite_max_abs_prob_diff": max_diff,
        "val_confusion_matrix": {"rows_true_cols_pred": CLASSES, "matrix": cm.tolist()},
        "heldout_fisheye_accuracy": round(test_acc, 4),
        "heldout_fisheye_confusion_matrix": tcm.tolist(),
        "heldout_fisheye_counts": {c: int((yt == i).sum()) for i, c in enumerate(CLASSES)},
        "per_class_counts": counts,
        "train_count": int(len(tr_idx)),
        "val_count": int(len(val_idx)),
        "dataset_seconds": round(gen_s, 1),
        "training_seconds": round(train_s, 1),
        "real_render_full_frame": real,
        "caveats": [
            "All data is synthetic or derived from a handful of Isaac renders; scan_* full-frame results "
            "are not held out because scan_* crops were augmented into training.",
            "The validation split is drawn from the same augmented distribution, so it overstates real accuracy.",
            "fisheye.png crops are the only held-out real test; they are few and small.",
        ],
        "seed": args.seed,
        "size": args.size,
        "torch": torch.__version__,
    }
    (out / "pill-classifier.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("input", "output", "val_accuracy_tflite",
                                            "heldout_fisheye_accuracy", "training_seconds")}, indent=2))


if __name__ == "__main__":
    main()
