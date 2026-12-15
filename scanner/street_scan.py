# BUILTX AI PVT LTD
# Copyright © 2026 BuiltX AI Pvt Ltd. All rights reserved.
"""Street-photo scanner, run on free GitHub Actions runners.

Asks retail.builtxai.com for areas to scan, lists Mapillary street photos in each,
reads them for payment-provider boards (QR decode + OCR) on all CPU cores, and
posts back only the matches. The app marks the nearest shop.

Env: BRI_URL (default https://retail.builtxai.com), BRI_SCANNER_KEY, SCAN_MINUTES (default 50).
"""
from __future__ import annotations

import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import httpx

# Tesseract and OpenCV each spawn a thread per core; with one process per core that
# oversubscribes the CPU many times over. One thread each.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cv2  # noqa: E402

cv2.setNumThreads(1)
import numpy as np  # noqa: E402

from app.services.boards import board_providers  # noqa: E402
from app.services.qr_detect import decode_qr  # noqa: E402

URL = os.environ.get("BRI_URL", "https://retail.builtxai.com").rstrip("/")
KEY = os.environ.get("BRI_SCANNER_KEY", "")
MINUTES = float(os.environ.get("SCAN_MINUTES", "50"))
PER_CELL = int(os.environ.get("SCAN_PER_CELL", "80"))
GRAPH = os.environ.get("MAPILLARY_GRAPH", "https://graph.mapillary.com") + "/images"
UA = {"User-Agent": "BuiltX-Retail-Intelligence-Scanner/1.0"}


def box(lat: float, lng: float, half_m: float) -> str:
    dlat = half_m / 111_320
    dlng = half_m / (111_320 * math.cos(math.radians(lat)))
    return f"{lng - dlng:.6f},{lat - dlat:.6f},{lng + dlng:.6f},{lat + dlat:.6f}"


def list_images(c: httpx.Client, tok: str, cell: dict) -> list[dict]:
    r = c.get(GRAPH, params={"access_token": tok, "fields": "id,thumb_2048_url,thumb_1024_url,computed_geometry,geometry,compass_angle",
                             "bbox": box(cell["lat"], cell["lng"], cell["halfM"]), "limit": 2000})
    r.raise_for_status()
    seen, out = set(), []
    for im in r.json().get("data", []):
        g = im.get("computed_geometry") or im.get("geometry")
        url = im.get("thumb_2048_url") or im.get("thumb_1024_url")
        if not g or not url:
            continue
        lng, lat = g["coordinates"][:2]
        # One photo per ~22 m spot and direction: street sequences are very dense.
        k = (round(lat * 5000), round(lng * 5000), int((im.get("compass_angle") or 0) // 90))
        if k in seen:
            continue
        seen.add(k)
        out.append({"id": str(im["id"]), "url": url, "lat": lat, "lng": lng})
    return out[:PER_CELL]


def read(args: tuple[dict, bytes]) -> dict | None:
    im, data = args
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    from app.services.boards import candidate_boxes

    ncand = len(candidate_boxes(img))
    provs, evidence = board_providers(img)
    if any(c.startswith("000201") for c in decode_qr(img) if c):
        evidence.append("A payment QR code is readable in the photo.")
    return {"imageId": im["id"], "lat": im["lat"], "lng": im["lng"], "providers": provs, "evidence": evidence[:3], "candidates": ncand}


def call(fn, *a, **kw):
    """The app can be restarting (deploys, free-plan wake-up): retry for up to ~10 minutes."""
    for i in range(20):
        try:
            r = fn(*a, **kw)
            if r.status_code < 500:
                r.raise_for_status()
                return r
            print("app busy: HTTP", r.status_code)
        except httpx.TransportError as e:
            print("app unreachable:", type(e).__name__)
        time.sleep(30)
    raise RuntimeError("app did not answer")


def main() -> int:
    if not KEY:
        print("BRI_SCANNER_KEY is not set")
        return 1
    end = time.time() + MINUTES * 60
    api = httpx.Client(base_url=URL, headers={**UA, "X-Scanner-Key": KEY}, timeout=120)
    web = httpx.Client(headers=UA, timeout=40, follow_redirects=True)
    total_cells = total_photos = total_marked = 0
    with ProcessPoolExecutor() as cpu, ThreadPoolExecutor(16) as net:
        while time.time() < end:
            w = call(api.get, "/api/street/work", params={"limit": 4})
            job = w.json()
            if not job["cells"]:
                print("All areas scanned.")
                break
            tok, results = job["mapillaryToken"], []
            for cell in job["cells"]:
                if time.time() > end:
                    break
                try:
                    ims = list_images(web, tok, cell)
                except httpx.HTTPStatusError as e:
                    # Never print the URL: it carries the Mapillary token and logs may be public.
                    print("photo list failed: HTTP", e.response.status_code)
                    continue
                except httpx.HTTPError as e:
                    print("photo list failed:", type(e).__name__)
                    continue
                def fetch(im):
                    try:
                        return im, web.get(im["url"]).content
                    except httpx.HTTPError:
                        return im, b""
                blobs = [b for b in net.map(fetch, ims) if b[1]]
                rows = [h for h in cpu.map(read, blobs, chunksize=4) if h]
                hints = [h for h in rows if h["providers"]]
                # A few samples (most colour boards first) so the reader can be checked by eye in the app.
                samples = [r["imageId"] for r in sorted(rows, key=lambda r: -r["candidates"])[:3]]
                results.append({"key": cell["key"], "photos": len(ims), "hints": hints, "samples": samples,
                                "candidates": sum(r["candidates"] for r in rows)})
                total_cells += 1
                total_photos += len(ims)
                print(f"{time.strftime('%H:%M:%S')} area {total_cells}: {len(ims)} photos, {results[-1]['candidates']} coloured patches, {len(hints)} boards", flush=True)
            if results:
                r = call(api.post, "/api/street/results", json={"results": results})
                total_marked += r.json()["marked"]
    print(f"Done: {total_cells} areas, {total_photos} photos, {total_marked} shops marked")
    return 0


if __name__ == "__main__":
    sys.exit(main())
