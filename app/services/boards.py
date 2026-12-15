# BUILTX AI PVT LTD
# Copyright © 2026 BuiltX AI Pvt Ltd. All rights reserved.
"""Find payment-provider boards in street photos.

Whole-photo OCR misses shop signs: they are small and far away. Provider boards have
strong brand colours (Easypaisa green, JazzCash red/yellow), so we find saturated
green/red/yellow patches, crop and enlarge each, and read only those crops, with
fuzzy matching for OCR slips (e.g. "easypalsa", "jazzcas").
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess

import cv2
import numpy as np

FUZZY = {
    "easypaisa": re.compile(r"e?asy\s*p|ypa[il1|!]sa|sypa[il1|!]|easyp|telenor\s*micro", re.I),
    "jazzcash": re.compile(r"j[a@4]z{1,2}\s*c[a@4]s|zz\s*cash|azzca|jazz\s*cash|mobilink", re.I),
    "raast": re.compile(r"\braast\b", re.I),
}
# OpenCV HSV: H 0-180
COLOURS = {
    "green": [((38, 110, 70), (88, 255, 255))],
    "red": [((0, 140, 100), (9, 255, 255)), ((170, 140, 100), (180, 255, 255))],
    "yellow": [((15, 140, 140), (35, 255, 255))],
}
MAX_CROPS = 5


def _tess(img: np.ndarray, psm: int) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    try:
        env = {**os.environ, "OMP_THREAD_LIMIT": "1"}  # many tesseract threads at once slow everything down
        r = subprocess.run(["tesseract", "stdin", "stdout", "--psm", str(psm)], input=buf.tobytes(), capture_output=True, timeout=20, env=env)
        return r.stdout.decode("utf-8", "ignore")
    except (subprocess.TimeoutExpired, OSError):
        return ""


def candidate_boxes(img: np.ndarray) -> list[tuple[int, int, int, int, str]]:
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    area_img = h * w
    out = []
    for name, ranges in COLOURS.items():
        mask = np.zeros((h, w), np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        k = max(5, w // 120)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n):
            x, y, bw, bh, a = stats[i]
            if a < area_img * 0.0006 or a > area_img * 0.3 or bh < 12:
                continue
            ar = bw / max(1, bh)
            if not 0.6 <= ar <= 10:
                continue
            fill = a / (bw * bh)
            if fill < 0.35:
                continue
            out.append((int(x), int(y), int(bw), int(bh), name, int(a)))
    out.sort(key=lambda b: -b[5])
    return [b[:5] for b in out[:MAX_CROPS]]


def read_crop(img: np.ndarray, box: tuple[int, int, int, int, str]) -> str:
    x, y, bw, bh, _ = box
    H, W = img.shape[:2]
    px, py = int(bw * 0.15), int(bh * 0.25)
    crop = img[max(0, y - py): min(H, y + bh + py), max(0, x - px): min(W, x + bw + px)]
    scale = min(6.0, max(1.0, 180 / max(1, crop.shape[0])))
    if crop.shape[1] * scale > 1800:
        scale = 1800 / crop.shape[1]
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Brand boards use white lettering on the colour: make white pixels black text on white.
    white = cv2.inRange(hsv, np.array((0, 0, 170), np.uint8), np.array((180, 70, 255), np.uint8))
    if box[4] == "yellow":
        # Yellow boards carry dark or red lettering: treat anything not yellow-ish as ink.
        white = 255 - cv2.inRange(hsv, np.array((12, 90, 120), np.uint8), np.array((40, 255, 255), np.uint8))
    # Measure lettering inside the board itself, not the padding around it.
    oy, ox = int((y - max(0, y - py)) * scale), int((x - max(0, x - px)) * scale)
    inner = white[oy: oy + int(bh * scale), ox: ox + int(bw * scale)]
    frac = float(np.count_nonzero(inner)) / max(1, inner.size)
    # Ignore whatever sits around the board (it only confuses the reader).
    clean = np.zeros_like(white)
    clean[oy: oy + inner.shape[0], ox: ox + inner.shape[1]] = inner
    white = clean
    # A brand board has white lettering covering a modest share of it; skip plain patches.
    if not 0.03 <= frac <= 0.6:
        return ""
    return _tess(255 - white, 6)


def board_providers(img: np.ndarray) -> tuple[list[str], list[str]]:
    if not shutil.which("tesseract"):
        return [], []
    h, w = img.shape[:2]
    if max(h, w) > 2048:
        s = 2048 / max(h, w)
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    found: dict[str, str] = {}
    for box in candidate_boxes(img):
        text = read_crop(img, box)
        for prov, rx in FUZZY.items():
            m = rx.search(text)
            if m and prov not in found:
                found[prov] = f"{box[4]} board reads \"{m.group(0).strip()}\""
    provs = sorted(found)
    return provs, [f"Shopfront {v}." for v in found.values()]
