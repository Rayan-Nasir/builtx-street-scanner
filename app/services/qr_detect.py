# BUILTX AI PVT LTD
# Copyright © 2026 BuiltX AI Pvt Ltd. All rights reserved.
"""QR-payment evidence analysis for photos taken by our own field team.

Pipeline (each step adds evidence; nothing is ever marked verified automatically):
 1. OpenCV QR detection + decoding. EMVCo merchant QR payloads start with "000201";
    the payload text is matched against provider keywords. The raw payload is never
    stored (it can contain merchant account identifiers) — only a SHA-256 hash.
 2. OCR (Tesseract) of visible stickers/signage for provider names.
 3. Optional vision-language model (Anthropic API) when BRI_ANTHROPIC_API_KEY is set.

We analyse only photos our team uploaded. Google Places photos are displayed with
attribution but are not analysed or stored (Google Maps Platform terms). Satellite
imagery is never used to infer QR acceptance.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field

import cv2
import numpy as np

PROVIDER_KEYWORDS: dict[str, list[str]] = {
    "jazzcash": ["jazzcash", "jazz cash", "mobilink"],
    "easypaisa": ["easypaisa", "easy paisa", "telenor microfinance"],
    "raast": ["raast"],
    "other": ["sadapay", "nayapay", "konnect", "keenu", "upaisa", "u paisa", "paypak", "meezan", "hbl", "ubl", "alfalah", "mcb", "zindigi", "simpaisa"],
}
PROVIDER_LABELS = {"jazzcash": "JazzCash", "easypaisa": "Easypaisa", "raast": "Raast", "other": "Other provider"}


@dataclass
class QrAnalysis:
    providers: list[str] = field(default_factory=list)
    qr_codes_found: int = 0
    emv_payment_qr: int = 0
    ocr_hits: list[str] = field(default_factory=list)
    confidence: float = 0.0
    no_qr_observed: bool = False
    evidence: list[str] = field(default_factory=list)
    payload_hashes: list[str] = field(default_factory=list)
    methods: list[str] = field(default_factory=list)

    def suggested_status(self) -> str:
        if len(self.providers) > 1:
            return "multiple"
        if self.providers:
            return self.providers[0]
        if self.emv_payment_qr:
            return "other"
        return "none_observed" if self.no_qr_observed else "not_checked"

    def to_dict(self) -> dict:
        return {
            "providers": self.providers,
            "providerLabels": [PROVIDER_LABELS[p] for p in self.providers],
            "qrCodesFound": self.qr_codes_found,
            "emvPaymentQr": self.emv_payment_qr,
            "ocrHits": self.ocr_hits,
            "confidence": round(self.confidence, 2),
            "noQrObserved": self.no_qr_observed,
            "evidence": self.evidence,
            "methods": self.methods,
            "suggestedStatus": self.suggested_status(),
            "verification": "auto_unverified",
        }


def _match(text: str) -> list[str]:
    t = text.lower()
    hits = []
    for prov, words in PROVIDER_KEYWORDS.items():
        for w in words:
            if re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", t):
                hits.append(prov)
                break
    return hits


def decode_qr(img: np.ndarray) -> list[str]:
    det = cv2.QRCodeDetector()
    out: list[str] = []
    try:
        ok, texts, _, _ = det.detectAndDecodeMulti(img)
        if ok:
            out += [t for t in texts if t]
    except cv2.error:
        pass
    if not out:
        try:
            t, pts, _ = det.detectAndDecode(img)
            if t:
                out.append(t)
            elif pts is not None:
                out.append("")  # QR located but unreadable
        except cv2.error:
            pass
    return out


def ocr_text(img: np.ndarray) -> str | None:
    if not shutil.which("tesseract"):
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape[:2]
    if max(h, w) < 1200:
        scale = 1200 / max(h, w)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", gray)
    if not ok:
        return None
    try:
        r = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "11"], input=buf.tobytes(), capture_output=True, timeout=30)
    except (subprocess.TimeoutExpired, OSError):
        return None
    return r.stdout.decode("utf-8", "ignore")


def analyse_image_bytes(data: bytes, *, vlm_key: str | None = None, vlm_model: str | None = None) -> QrAnalysis:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    a = QrAnalysis()
    if img is None:
        a.evidence.append("The file could not be read as an image.")
        return a
    codes = decode_qr(img)
    a.methods.append("qr_decode")
    a.qr_codes_found = len(codes)
    qr_providers: set[str] = set()
    for c in codes:
        if not c:
            a.evidence.append("A QR code was located but could not be decoded (blurred or partly hidden).")
            continue
        a.payload_hashes.append(hashlib.sha256(c.encode()).hexdigest())
        if c.startswith("000201"):
            a.emv_payment_qr += 1
            hits = _match(c)
            qr_providers.update(hits)
            a.evidence.append(
                "Decoded an EMVCo merchant payment QR" + (f" naming {', '.join(PROVIDER_LABELS[h] for h in hits)}." if hits else " (provider not named in the payload).")
            )
        else:
            hits = _match(c)
            qr_providers.update(hits)
            a.evidence.append("Decoded a QR code that is not an EMVCo payment QR" + (f"; it mentions {', '.join(PROVIDER_LABELS[h] for h in hits)}." if hits else "."))
    text = ocr_text(img)
    ocr_providers: set[str] = set()
    if text is not None:
        a.methods.append("ocr")
        ocr_providers = set(_match(text))
        a.ocr_hits = sorted(PROVIDER_LABELS[p] for p in ocr_providers)
        if ocr_providers:
            a.evidence.append(f"Signage text read: {', '.join(a.ocr_hits)}.")
    if vlm_key:
        v = _vlm(img, vlm_key, vlm_model or "")
        if v is not None:
            a.methods.append("vlm")
            for p in v.get("providers", []):
                if p in PROVIDER_LABELS:
                    ocr_providers.add(p)
            if v.get("note"):
                a.evidence.append("Vision model: " + str(v["note"])[:300])
    providers = qr_providers | ocr_providers
    a.providers = sorted(providers)
    # Confidence: a decoded payment QR naming a provider is strong; a logo alone is weak
    # (logos appear on posters, phones and unrelated packaging).
    if qr_providers:
        a.confidence = 0.9
    elif a.emv_payment_qr and ocr_providers:
        a.confidence = 0.75
    elif a.emv_payment_qr:
        a.confidence = 0.6
    elif ocr_providers and a.qr_codes_found:
        a.confidence = 0.6
    elif ocr_providers:
        a.confidence = 0.4
        a.evidence.append("A provider name is visible but no QR code was found; this alone does not prove the shop accepts QR payments.")
    else:
        a.no_qr_observed = True
        a.confidence = 0.3
        a.evidence.append("No payment QR or provider branding detected in this photo. Check the counter before recording 'No QR observed'.")
    return a


def _vlm(img: np.ndarray, key: str, model: str) -> dict | None:  # pragma: no cover - network
    import httpx

    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return None
    prompt = (
        "This is a photo of a shop counter or storefront in Pakistan taken by a field salesperson. "
        "List payment-QR providers whose QR stickers or standees are clearly visible (choose from jazzcash, easypaisa, raast, other). "
        "Do not guess from unrelated logos. Reply as JSON: {\"providers\": [...], \"note\": \"one sentence\"}."
    )
    try:
        r = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={
                "model": model,
                "max_tokens": 300,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(buf.tobytes()).decode()}},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
            },
            timeout=60,
        )
        text = "".join(b.get("text", "") for b in r.json().get("content", []))
        m = re.search(r"\{.*\}", text, re.S)
        return json.loads(m.group(0)) if m else None
    except Exception:
        return None
