#!/usr/bin/env python3
"""Scan root-level *.json tuning profiles and emit index.json for UniWave Profile Plaza."""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ.get("CONFIG_REPO_ROOT", ".")).resolve()
OUT_FILE = ROOT / "index.json"
DEFAULT_SUBMIT_GATEWAYS = [
    "https://purple-rice-6988.zhky86tp8n.workers.dev/submit",
]
SAMPLE_COUNT = 32
SAMPLE_RATE = 48000.0
MAX_SUPPORTED_VERSION = 99
ALLOWED_STORAGE_SCHEMA = 1


def log_freqs(count: int = SAMPLE_COUNT) -> list[float]:
    lo = math.log10(20.0)
    hi = math.log10(20000.0)
    return [10.0 ** (lo + (hi - lo) * i / (count - 1)) for i in range(count)]


def biquad_db(freq: float, fc: float, gain: float, q: float, ftype: str) -> float:
    fc = max(20.0, min(20000.0, float(fc)))
    gain = max(-40.0, min(40.0, float(gain)))
    q = max(0.05, min(50.0, float(q)))
    w0 = 2.0 * math.pi * fc / SAMPLE_RATE
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)
    a_amp = 10.0 ** (gain / 40.0)
    t = (ftype or "PEAKING").upper()

    if t == "PEAKING":
        b0, b1, b2 = 1 + alpha * a_amp, -2 * cos_w0, 1 - alpha * a_amp
        a0, a1, a2 = 1 + alpha / a_amp, -2 * cos_w0, 1 - alpha / a_amp
    elif t == "LOW_SHELF":
        sq = 2 * math.sqrt(a_amp) * alpha
        b0 = a_amp * ((a_amp + 1) - (a_amp - 1) * cos_w0 + sq)
        b1 = 2 * a_amp * ((a_amp - 1) - (a_amp + 1) * cos_w0)
        b2 = a_amp * ((a_amp + 1) - (a_amp - 1) * cos_w0 - sq)
        a0 = (a_amp + 1) + (a_amp - 1) * cos_w0 + sq
        a1 = -2 * ((a_amp - 1) + (a_amp + 1) * cos_w0)
        a2 = (a_amp + 1) + (a_amp - 1) * cos_w0 - sq
    elif t == "HIGH_SHELF":
        sq = 2 * math.sqrt(a_amp) * alpha
        b0 = a_amp * ((a_amp + 1) + (a_amp - 1) * cos_w0 + sq)
        b1 = -2 * a_amp * ((a_amp - 1) + (a_amp + 1) * cos_w0)
        b2 = a_amp * ((a_amp + 1) + (a_amp - 1) * cos_w0 - sq)
        a0 = (a_amp + 1) - (a_amp - 1) * cos_w0 + sq
        a1 = 2 * ((a_amp - 1) - (a_amp + 1) * cos_w0)
        a2 = (a_amp + 1) - (a_amp - 1) * cos_w0 - sq
    elif t == "LOW_PASS":
        b0, b1, b2 = (1 - cos_w0) / 2, 1 - cos_w0, (1 - cos_w0) / 2
        a0, a1, a2 = 1 + alpha, -2 * cos_w0, 1 - alpha
    elif t == "HIGH_PASS":
        b0, b1, b2 = (1 + cos_w0) / 2, -(1 + cos_w0), (1 + cos_w0) / 2
        a0, a1, a2 = 1 + alpha, -2 * cos_w0, 1 - alpha
    elif t == "NOTCH":
        b0, b1, b2 = 1.0, -2 * cos_w0, 1.0
        a0, a1, a2 = 1 + alpha, -2 * cos_w0, 1 - alpha
    elif t == "BAND_PASS":
        b0, b1, b2 = sin_w0 / 2, 0.0, -sin_w0 / 2
        a0, a1, a2 = 1 + alpha, -2 * cos_w0, 1 - alpha
    else:
        return 0.0

    w = 2.0 * math.pi * max(10.0, freq) / SAMPLE_RATE
    cos_w, sin_w = math.cos(w), math.sin(w)
    cos_2w, sin_2w = math.cos(2 * w), math.sin(2 * w)
    num_re = (b0 + b1 * cos_w + b2 * cos_2w) / a0
    num_im = -(b1 * sin_w + b2 * sin_2w) / a0
    den_re = (a0 + a1 * cos_w + a2 * cos_2w) / a0
    den_im = -(a1 * sin_w + a2 * sin_2w) / a0
    den = den_re * den_re + den_im * den_im
    if den <= 1e-18:
        return 0.0
    mag = math.sqrt((num_re * num_re + num_im * num_im) / den)
    return 20.0 * math.log10(max(mag, 1e-9))


def resolve_submit_gateways() -> list[str]:
    raw = os.environ.get("SUBMIT_GATEWAYS", "").strip() or os.environ.get("SUBMIT_GATEWAY_URL", "").strip()
    candidates = [item.strip() for item in raw.split(",") if item.strip()] if raw else list(DEFAULT_SUBMIT_GATEWAYS)
    return [u for u in candidates if u.startswith("https://") and "example.com" not in u.lower()]


def eval_graphic(bands: list[dict], freqs: list[float]) -> list[float]:
    active = sorted(
        [b for b in bands if b.get("enabled", True) and ("freq" in b or "frequency" in b)],
        key=lambda x: float(x.get("freq", x.get("frequency", 0.0))),
    )
    if not active:
        return [0.0] * len(freqs)
    log_c = [math.log10(max(10.0, float(b.get("freq", b.get("frequency", 10.0))))) for b in active]
    gains = [max(-40.0, min(40.0, float(b.get("gain", 0.0)))) for b in active]
    out: list[float] = []
    for f in freqs:
        lf = math.log10(max(10.0, f))
        if lf <= log_c[0]:
            out.append(round(gains[0], 2))
        elif lf >= log_c[-1]:
            out.append(round(gains[-1], 2))
        else:
            idx = 1
            while idx < len(log_c) and log_c[idx] < lf:
                idx += 1
            t = (lf - log_c[idx - 1]) / max(1e-6, log_c[idx] - log_c[idx - 1])
            s = t * t * (3.0 - 2.0 * t)
            out.append(round(gains[idx - 1] + s * (gains[idx] - gains[idx - 1]), 2))
    return out


def compute_preview_curves(data: dict) -> list[dict]:
    freqs = log_freqs()
    mode = str(data.get("eqMode", "GRAPHIC")).upper()
    curves: list[dict] = []
    if mode == "PARAMETRIC":
        kfs = data.get("parametricKeyframes") or []
        for entry in kfs:
            vol = int(entry.get("volume", -1))
            if not (0 <= vol <= 100):
                continue
            bands = entry.get("bands") or []
            pts = []
            for f in freqs:
                total = 0.0
                for b in bands:
                    total += biquad_db(
                        f,
                        b.get("freq", b.get("frequency", 1000.0)),
                        b.get("gain", 0.0),
                        b.get("q", b.get("qFactor", 0.707)),
                        b.get("type", b.get("filterType", "PEAKING")),
                    )
                pts.append(round(max(-40.0, min(40.0, total)), 2))
            curves.append({"volume": vol, "points": pts})
    else:
        kfs = data.get("graphicKeyframes") or []
        for entry in kfs:
            vol = int(entry.get("volume", -1))
            if not (0 <= vol <= 100):
                continue
            preset = entry.get("preset") or {}
            bands = preset.get("bands") or []
            curves.append({"volume": vol, "points": eval_graphic(bands, freqs)})
    curves.sort(key=lambda c: c["volume"])
    return curves


def git_last_modified(path: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "log", "-1", "--format=%cI", "--", str(path.name)],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def git_head_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return ""


def build() -> None:
    profiles: list[dict] = []
    for path in sorted(ROOT.glob("*.json")):
        if path.name.lower() in {"index.json", "package.json", "package-lock.json"}:
            continue
        raw_bytes = path.read_bytes()
        data = json.loads(raw_bytes.decode("utf-8-sig"))
        if not isinstance(data, dict):
            continue
        version = int(data.get("version", 1))
        storage_schema = int(data.get("storageSchema", 1))
        if storage_schema != ALLOWED_STORAGE_SCHEMA or version > MAX_SUPPORTED_VERSION:
            raise ValueError(f"Unsupported schema in {path.name}: version={version}, storageSchema={storage_schema}")

        meta = data.get("plazaMeta") if isinstance(data.get("plazaMeta"), dict) else {}
        mbc_bands = (data.get("mbcConfig") or {}).get("bands") or []
        limiter = data.get("limiterConfig") or {}
        eq_mode = str(data.get("eqMode", "GRAPHIC")).upper()
        curves = compute_preview_curves(data)

        profiles.append({
            "file": path.name,
            "name": str(meta.get("name") or path.stem.replace("-", " ").replace("_", " ")).strip()[:120],
            "author": str(meta.get("author") or "").strip()[:60],
            "device": str(meta.get("device") or "").strip()[:80],
            "tags": [str(t).strip()[:24] for t in (meta.get("tags") or []) if str(t).strip()][:8],
            "eqMode": eq_mode,
            "keyframeCount": len(curves),
            "hasMbc": any(bool(b.get("enabled", False)) for b in mbc_bands),
            "hasLimiter": bool(limiter.get("inUse", True) and limiter.get("enabled", False)),
            "hasPostEq": bool((data.get("postEqConfig") or {}).get("enabled", False)),
            "hasReverb": bool((data.get("reverbConfig") or {}).get("enabled", False)),
            "hasEqualLoudness": bool((data.get("equalLoudnessConfig") or {}).get("enabled", False)),
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "size": len(raw_bytes),
            "updatedAt": git_last_modified(path),
            "version": version,
            "storageSchema": storage_schema,
            "previewCurves": curves,
        })

    output = {
        "schemaVersion": 1,
        "updatedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "commit": git_head_sha(),
        "submitGateways": resolve_submit_gateways(),
        "profiles": profiles,
    }
    gh_client_id = os.environ.get("GITHUB_OAUTH_CLIENT_ID", "").strip()
    if gh_client_id:
        output["githubClientId"] = gh_client_id
    OUT_FILE.write_text(json.dumps(output, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Generated {OUT_FILE} with {len(profiles)} profile(s).")


if __name__ == "__main__":
    build()
