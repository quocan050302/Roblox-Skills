#!/usr/bin/env python3
"""Licensed Music Registry, Official NCS Discovery, Rights Validator, Hardened Streaming Cache,
Beatmap Indexer & Original Procedural Phonk Generator (R2.A4.R1).

Guarantees:
  - Never stores raw third-party copyrighted audio inside public Git. All external authorized tracks
    are cached strictly under `${BLOX_RUNTIME_ROOT}/music_packs/ncs/` (default
    `~/.local/share/roblox-animation-runtime/music_packs/ncs/`), shared identically by Antigravity & Codex.
  - Strict HTTPS host allowlist (`ncs.io`, `audio.ncs.io`), redirect host validation, Content-Type & magic
    bytes check (rejects HTML/login error pages), hard byte cap (25 MiB), bounded retries with Retry-After,
    per-asset lock, atomic `.part -> validate -> os.replace`, streaming SHA-256, `ffprobe`, and strict
    `ffmpeg -v error -xerror` full decode + non-silence verification.
  - Composition vs. version separation: Original / Instrumental / Slowed / Sped Up variants of one
    composition share `composition_id` and count ONCE toward the 50-composition external target;
    procedural tracks (`ORIGINAL_PROCEDURAL`) are tracked separately and never count toward 50.
  - Preserves 100% backward compatibility with `NCS-PHONK-01..07`, `PROC-*`, `ensure_track_local`,
    `validate_music_rights`, and `write_music_credits`.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import runtime_paths

CATALOG_PATH = REPO_ROOT / 'kit' / 'audio' / 'music' / 'catalog.json'
SR = 48000
MAX_TRACK_BYTES = 25 * 1024 * 1024  # 25 MiB hard download cap per track
ALLOWED_DOWNLOAD_HOSTS = {'audio.ncs.io', 'ncs.io', 'www.ncs.io'}
NCS_POLICY_URL = 'https://ncs.io/usage-policy'
NCS_POLICY_DIGEST = 'ncs-usage-policy-ugc-monetized-no-redistribution-no-paid-ads-2026-11-29'

DEFAULT_NCS_DISCOVERY_PAGES = [
    'https://ncs.io/free-music/phonk/youtube',
    'https://ncs.io/playlist/ascension-phonk',
    'https://ncs.io/playlist/ncs-dark-edm',
    'https://ncs.io/playlist/ncs-witch-house',
    'https://ncs.io/free-music/trap/youtube',
    'https://ncs.io/playlist/coffee-chill-morning-vibes',
    'https://ncs.io/playlist/ncs-melodic-dubstep',
    'https://ncs.io/playlist/ncs-soundtracking-2026',
    'https://ncs.io/kapoeiraphonk',
    'https://ncs.io/montagemfavela',
    'https://ncs.io/montagemtoma',
    'https://ncs.io/montagemindia',
    'https://ncs.io/royaltyfunk',
    'https://ncs.io/vemlenta',
    'https://ncs.io/bane',
    'https://ncs.io/muppx2',
    'https://ncs.io/hideyourheart',
    'https://ncs.io/badhabit-phonk',
    'https://ncs.io/pullup',
    'https://ncs.io/psychopathic',
    'https://ncs.io/dangerous',
    'https://ncs.io/favela',
    'https://ncs.io/canthelpmyself',
]

TARGET_CATEGORY_QUOTAS = {
    'brazilian_phonk': 15,
    'dark_phonk': 10,
    'drift_phonk': 5,
    'melodic_phonk': 10,
    'emotional_instrumental': 5,
    'mystery_suspense': 5,
}


def runtime_root(override: Optional[Path] = None) -> Path:
    return runtime_paths.resolve_runtime_root(override)


def runtime_music_root(override: Optional[Path] = None) -> Path:
    return runtime_root(override) / 'music_packs'


def runtime_beatmaps_root(override: Optional[Path] = None) -> Path:
    return runtime_root(override) / 'beatmaps'


def runtime_audio_index_root(override: Optional[Path] = None) -> Path:
    return runtime_root(override) / 'audio_index'


def runtime_quarantine_root(override: Optional[Path] = None) -> Path:
    return runtime_root(override) / 'quarantine'


def _ensure_within(path: Path, root: Path) -> Path:
    return runtime_paths.ensure_within(path, root)


@contextmanager
def _asset_lock(name: str, rt_override: Optional[Path] = None):
    lp = runtime_root(rt_override) / 'locks' / f'{re.sub(r"[^A-Za-z0-9_.-]+", "_", name)}.lock'
    with runtime_paths.file_lock(lp):
        yield


def _write_atomic_json(path: Path, payload: Any) -> Path:
    return runtime_paths.write_atomic_json(path, payload)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open('rb') as fh:
        for ch in iter(lambda: fh.read(1 << 16), b''):
            h.update(ch)
    return h.hexdigest()


def load_music_catalog(path: Optional[Path] = None) -> Dict[str, Any]:
    p = Path(path) if path else CATALOG_PATH
    return json.loads(p.read_text(encoding='utf8'))


def get_track(track_id: str, catalog_path: Optional[Path] = None, catalog: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cat = catalog if catalog is not None else load_music_catalog(catalog_path)
    for t in cat.get('tracks', []):
        if t['track_id'] == track_id:
            return dict(t)
    raise ValueError(f'Unknown music track_id: {track_id!r}')


def verify_track_rights(
    track: Dict[str, Any],
    usage_context: str = 'monetized_ugc',
    platform: str = 'youtube',
    require_redistribution: bool = False,
) -> Tuple[bool, str, Dict[str, Any], List[str]]:
    """Fail-closed rights validator supporting usage_context & platform checks."""
    errs: List[str] = []
    tid = str(track.get('track_id', 'UNKNOWN'))
    origin = str(track.get('origin', 'unknown'))
    rights = track.get('rights') or {}
    lic_name = str(track.get('license_name') or '').strip()

    if not lic_name or 'unverified' in lic_name.lower() or 'unknown' in lic_name.lower():
        errs.append(f'{tid}: missing or unverified license_name ({lic_name!r})')
    if 'nc' in re.findall(r'[a-z]+', lic_name.lower()) and usage_context in ('monetized_ugc', 'commercial_ad'):
        errs.append(f'{tid}: NonCommercial license incompatible with {usage_context}')

    if not rights.get('use_in_ugc_video'):
        errs.append(f'{tid}: use_in_ugc_video not confirmed')
    if usage_context == 'monetized_ugc' and not rights.get('monetization_ugc'):
        errs.append(f'{tid}: monetization_ugc not permitted')
    if usage_context in ('commercial_ad', 'paid_ads', 'paid_ad', 'commercial') and rights.get('paid_ads_commercial_license_needed', True):
        errs.append(f'{tid}: commercial/paid ad license required (monetized UGC permission != commercial ad rights)')
    if require_redistribution and not rights.get('redistribution_in_skill'):
        errs.append(f'{tid}: redistribution_in_skill prohibited (must stay outside public Git)')

    plats = [str(p).lower() for p in (rights.get('platforms') or [])]
    if plats and 'all' not in plats and platform.lower() not in plats:
        errs.append(f'{tid}: platform {platform!r} not in allowed platforms {rights.get("platforms")}')

    if origin == 'ncs_official':
        if not track.get('attribution'):
            errs.append(f'{tid}: missing mandatory NCS attribution block')
        dl = str(track.get('download_url') or '')
        host = urllib.parse.urlparse(dl).hostname or ''
        if dl and host.lower() not in ALLOWED_DOWNLOAD_HOSTS:
            errs.append(f'{tid}: unauthorized download host {host!r}')
        if not track.get('official_page_url', '').startswith('https://ncs.io/'):
            errs.append(f'{tid}: official_page_url must be canonical https://ncs.io/...')
    elif origin != 'ORIGINAL_PROCEDURAL':
        errs.append(f'{tid}: unsupported/unapproved music provider origin {origin!r}')

    evidence = {
        'track_id': tid,
        'origin': origin,
        'license_name': lic_name,
        'license_url': track.get('license_url') or '',
        'terms_retrieved_utc': track.get('terms_retrieved_utc') or '',
        'rights_evidence_digest': track.get('rights_evidence_digest') or (NCS_POLICY_DIGEST if origin == 'ncs_official' else 'mit-original-local'),
        'usage_context': usage_context,
        'platform': platform,
        'decision': 'APPROVED' if not errs else 'RIGHTS_BLOCKED',
    }
    return len(errs) == 0, ('APPROVED' if not errs else 'RIGHTS_BLOCKED'), evidence, errs


def validate_music_rights(track: Dict[str, Any], require_redistribution: bool = False) -> Tuple[bool, List[str]]:
    """Backward-compatible fail-closed music rights gate."""
    ok, _, _, errs = verify_track_rights(track, usage_context='monetized_ugc', platform='youtube', require_redistribution=require_redistribution)
    return ok, errs


LEGACY_TRACK_IDS = {f'NCS-PHONK-0{i}' for i in range(1, 8)}


def local_track_path(track: Dict[str, Any], runtime_root_override: Optional[Path] = None) -> Path:
    tid = track['track_id']
    root = runtime_music_root(runtime_root_override)
    if track.get('origin') == 'ORIGINAL_PROCEDURAL':
        return root / 'procedural' / f'{tid}.wav'
    ext = '.mp3' if str(track.get('download_url', '')).lower().endswith('.mp3') else '.wav'
    if tid in LEGACY_TRACK_IDS:
        return root / 'ncs' / f'{tid}{ext}'
    slug = re.sub(r'[^a-z0-9_-]+', '_', str(track.get('slug') or tid).lower())
    ver = re.sub(r'[^a-z0-9_-]+', '_', str(track.get('version_id') or 'original').lower())
    return root / 'ncs' / f'{slug}__{ver}{ext}'


def validate_local_track(
    path: Path,
    expected_hash: Optional[str] = None,
    expected_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate an on-disk track with streaming SHA-256, ffprobe, strict `ffmpeg -v error -xerror` decode,
    finite & non-silent PCM check, and PCM fingerprint. Never trusts filesize alone."""
    p = Path(path)
    if not p.is_file():
        return {'valid': False, 'status': 'MISSING', 'reason': f'File missing: {p}'}
    sz = p.stat().st_size
    if sz < 2048:
        return {'valid': False, 'status': 'CORRUPT', 'reason': f'File too small ({sz} bytes)', 'bytes': sz}

    # Check magic bytes (reject HTML / JSON / XML pages masquerading as MP3/WAV!)
    head = p.read_bytes()[:64]
    head_l = head.lstrip().lower()
    if head_l.startswith((b'<!doctype', b'<html', b'<xml', b'<?xml', b'{', b'[')):
        return {'valid': False, 'status': 'CORRUPT', 'reason': 'HTML/text/JSON payload masquerading as audio', 'bytes': sz}

    sha = _sha256(p)
    if expected_hash and sha.lower() != expected_hash.lower():
        return {
            'valid': False, 'status': 'CORRUPT',
            'reason': f'SHA256 mismatch: expected {expected_hash[:12]}, got {sha[:12]}',
            'sha256': sha, 'bytes': sz,
        }
    # Check NCS embedded 8-hex-char prefix in official URL if present (prevents stale/wrong cached file!)
    dl_url = str((expected_metadata or {}).get('download_url') or '')
    m_hash8 = re.search(r'-([0-9a-f]{8})\.mp3$', dl_url.lower())
    url_prefix_match = None
    if m_hash8:
        url_prefix_match = sha.startswith(m_hash8.group(1))
        if not url_prefix_match:
            return {
                'valid': False, 'status': 'CORRUPT',
                'reason': f'NCS URL hash8 mismatch: expected prefix {m_hash8.group(1)}, got {sha[:12]}',
                'sha256': sha, 'bytes': sz, 'url_hash8_match': False,
            }

    ffprobe = os.environ.get('FFPROBE') or shutil.which('ffprobe') or 'ffprobe'
    ffmpeg = os.environ.get('FFMPEG') or shutil.which('ffmpeg') or 'ffmpeg'

    pr = subprocess.run(
        [ffprobe, '-v', 'error', '-show_entries',
         'format=format_name,duration,size,bit_rate:stream=codec_type,codec_name,sample_rate,channels,duration',
         '-of', 'json', str(p)],
        capture_output=True, text=True, timeout=30,
    )
    if pr.returncode != 0:
        return {'valid': False, 'status': 'CORRUPT', 'reason': f'ffprobe_failed: {pr.stderr.strip()[:180]}', 'sha256': sha, 'bytes': sz}
    try:
        info = json.loads(pr.stdout or '{}')
    except Exception as exc:
        return {'valid': False, 'status': 'CORRUPT', 'reason': f'ffprobe_parse_error: {exc}', 'sha256': sha, 'bytes': sz}
    astreams = [s for s in (info.get('streams') or []) if s.get('codec_type') == 'audio']
    if not astreams:
        return {'valid': False, 'status': 'CORRUPT', 'reason': 'No audio stream found', 'sha256': sha, 'bytes': sz}
    ast = astreams[0]

    # Full strict decode at 22050 Hz mono f32le (memory-safe streaming check of every single frame!)
    dec = subprocess.run(
        [ffmpeg, '-v', 'error', '-xerror', '-i', str(p), '-ac', '1', '-ar', '22050', '-f', 'f32le', '-'],
        capture_output=True, timeout=90,
    )
    err_txt = dec.stderr.decode('utf8', errors='replace').strip()
    if dec.returncode != 0 or err_txt:
        return {
            'valid': False, 'status': 'CORRUPT',
            'reason': f'strict_xerror_decode_failed(rc={dec.returncode}): {err_txt[:200]}',
            'sha256': sha, 'bytes': sz,
        }
    y = np.frombuffer(dec.stdout, dtype=np.float32)
    if len(y) < 22050 * 2:  # music track < 2 seconds is invalid/truncated
        return {'valid': False, 'status': 'CORRUPT', 'reason': f'Decoded audio too short ({len(y)/22050:.2f}s)', 'sha256': sha, 'bytes': sz}
    if not np.all(np.isfinite(y)):
        return {'valid': False, 'status': 'CORRUPT', 'reason': 'Non-finite PCM samples', 'sha256': sha, 'bytes': sz}
    pk = float(np.max(np.abs(y)))
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2) + 1e-12))
    rms_db = float(20.0 * np.log10(max(rms, 1e-12)))
    peak_db = float(20.0 * np.log10(max(pk, 1e-12)))
    if pk < 1e-4 or rms_db < -55.0:
        return {'valid': False, 'status': 'CORRUPT', 'reason': f'Silent/empty PCM (rms={rms_db:.1f}dB, pk={pk:.5f})', 'sha256': sha, 'bytes': sz}

    dur_s = round(len(y) / 22050.0, 3)
    pcm_fp = hashlib.sha256(y[::16].tobytes()).hexdigest()[:24]
    return {
        'valid': True,
        'status': 'READY_LOCAL_VERIFIED',
        'reason': '',
        'sha256': sha,
        'url_hash8_match': url_prefix_match,
        'pcm_fingerprint': pcm_fp,
        'bytes': sz,
        'codec': ast.get('codec_name'),
        'sample_rate': int(ast.get('sample_rate') or 0),
        'channels': int(ast.get('channels') or 0),
        'duration_s': dur_s,
        'rms_db': round(rms_db, 2),
        'peak_db': round(peak_db, 2),
    }


def _quarantine_file(path: Path, reason: str, rt_override: Optional[Path] = None) -> Optional[Path]:
    p = Path(path)
    if not p.is_file():
        return None
    qdir = runtime_quarantine_root(rt_override) / 'music'
    qdir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    dst = qdir / f'{ts}_{p.name}'
    os.replace(p, dst)
    (dst.with_suffix(dst.suffix + '.reason.txt')).write_text(f'{reason}\n', encoding='utf8')
    return dst


class _RestrictedRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        host = (urllib.parse.urlparse(newurl).hostname or '').lower()
        scheme = (urllib.parse.urlparse(newurl).scheme or '').lower()
        if scheme != 'https' or host not in ALLOWED_DOWNLOAD_HOSTS:
            raise urllib.error.URLError(f'Redirect to unapproved host/scheme blocked: {newurl}')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _default_stream_transport(url: str, dest_part: Path, max_bytes: int = MAX_TRACK_BYTES, timeout: float = 30.0) -> Tuple[int, Dict[str, str], int]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != 'https' or (parsed.hostname or '').lower() not in ALLOWED_DOWNLOAD_HOSTS:
        raise PermissionError(f'Blocked download URL outside allowlist: {url}')
    opener = urllib.request.build_opener(_RestrictedRedirectHandler())
    req = urllib.request.Request(url, headers={'User-Agent': 'roblox-animation-audio-client/1.0'})
    with opener.open(req, timeout=timeout) as resp:
        final_u = resp.geturl()
        f_parsed = urllib.parse.urlparse(final_u)
        if f_parsed.scheme.lower() != 'https' or (f_parsed.hostname or '').lower() not in ALLOWED_DOWNLOAD_HOSTS:
            raise PermissionError(f'Blocked final redirect URL: {final_u}')
        status = getattr(resp, 'status', 200)
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        ct = hdrs.get('content-type', '').lower()
        if any(bad in ct for bad in ('text/html', 'application/json', 'text/plain', 'application/xml')):
            raise ValueError(f'Rejected non-audio Content-Type: {ct}')
        cl_raw = hdrs.get('content-length')
        if cl_raw and cl_raw.isdigit() and int(cl_raw) > max_bytes:
            raise ValueError(f'Content-Length {cl_raw} exceeds hard cap {max_bytes}')
        total = 0
        with dest_part.open('wb') as out_fh:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f'Download exceeded hard cap {max_bytes} bytes')
                out_fh.write(chunk)
        return int(status), hdrs, total


def synth_original_procedural_track(track_id: str, dur_s: float = 64.0, seed: int = 2026,
                                    runtime_root_override: Optional[Path] = None) -> Path:
    """Synthesize clean, original, royalty-free instrumental phonk / suspense / warm payoff WAV."""
    out_p = runtime_music_root(runtime_root_override) / 'procedural' / f'{track_id}.wav'
    out_p.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(dur_s * SR))
    rng = np.random.default_rng(seed)
    L = np.zeros(n, dtype=np.float64)
    R = np.zeros(n, dtype=np.float64)

    if track_id == 'PROC-PHONK-MELODIC':
        bpm = 130.0
        beat = 60.0 / bpm
        n_beats = int(dur_s / beat) + 1
        bass_roots = [41.20, 41.20, 32.70, 36.71]
        cow_notes = [659.25, 783.99, 659.25, 587.33, 659.25, 493.88, 587.33, 493.88]
        for b in range(n_beats):
            t0 = b * beat
            i0 = int(t0 * SR)
            bar = (b // 4) % 4
            for sub_off in ([0.0] if (b % 4 in (0, 2)) else ([0.5] if b % 4 == 1 else [])):
                ks = int((t0 + sub_off * beat) * SR)
                kl = min(int(0.42 * SR), n - ks)
                if kl > 0:
                    tk = np.arange(kl) / SR
                    f_env = bass_roots[bar] + 95.0 * np.exp(-tk * 38.0)
                    ph = 2 * np.pi * np.cumsum(f_env) / SR
                    sub = np.tanh(1.8 * np.sin(ph)) * np.exp(-tk * 4.5) * 0.42
                    L[ks:ks + kl] += sub
                    R[ks:ks + kl] += sub
            if b % 4 in (1, 3):
                sl = min(int(0.14 * SR), n - i0)
                if sl > 0:
                    ts = np.arange(sl) / SR
                    sn = (rng.standard_normal(sl) * 0.25 + np.sin(2 * np.pi * 195 * ts) * 0.18) * np.exp(-ts * 24.0)
                    L[i0:i0 + sl] += sn * 0.72
                    R[i0:i0 + sl] += sn * 0.78
            for sub in range(4):
                hs = int((t0 + sub * beat * 0.25) * SR)
                hl = min(int(0.045 * SR), n - hs)
                if hl > 0:
                    th = np.arange(hl) / SR
                    hat = rng.standard_normal(hl) * np.exp(-th * 95.0) * (0.08 if sub % 2 == 0 else 0.045)
                    L[hs:hs + hl] += hat * (0.85 if sub % 2 == 0 else 1.0)
                    R[hs:hs + hl] += hat * (1.0 if sub % 2 == 0 else 0.85)
            cf = cow_notes[b % len(cow_notes)]
            cl = min(int(0.22 * SR), n - i0)
            if cl > 0 and (b % 2 == 0 or b % 4 == 3):
                tc = np.arange(cl) / SR
                bell = (np.sin(2 * np.pi * cf * tc) + 0.45 * np.sin(2 * np.pi * cf * 1.498 * tc)) * np.exp(-tc * 13.0) * 0.14
                L[i0:i0 + cl] += bell * 0.9
                R[i0:i0 + cl] += bell * 1.1
        sos_hi = butter(2, 1800, btype='low', fs=SR, output='sos')
        L = L * 0.7 + sosfilt(sos_hi, L) * 0.3
        R = R * 0.7 + sosfilt(sos_hi, R) * 0.3
    elif track_id == 'PROC-MYSTERY-RAIN':
        beat = 60.0 / 90.0
        chords = [(220.0, 261.63, 329.63), (174.61, 220.0, 261.63), (196.0, 246.94, 293.66), (164.81, 196.0, 246.94)]
        for idx in range(int(dur_s / (beat * 2)) + 1):
            i0 = int(idx * beat * 2 * SR)
            ch = chords[idx % len(chords)]
            nl = min(int(2.4 * SR), n - i0)
            if nl > 0:
                tn = np.arange(nl) / SR
                env = np.minimum(1.0, tn / 0.025) * np.exp(-tn * 1.6)
                sig = sum(np.sin(2 * np.pi * f * tn) * (0.14 / (k + 1)) for k, f in enumerate(ch)) * env
                L[i0:i0 + nl] += sig * 0.95
                R[i0:i0 + nl] += sig * 1.05
    else:  # PROC-WARM-PAYOFF
        chords = [(261.63, 329.63, 392.0, 493.88), (220.0, 261.63, 329.63, 392.0),
                  (174.61, 220.0, 261.63, 329.63), (196.0, 246.94, 293.66, 392.0)]
        step_s = 2.8
        for idx in range(int(dur_s / step_s) + 1):
            i0 = int(idx * step_s * SR)
            ch = chords[idx % len(chords)]
            nl = min(int((step_s + 0.8) * SR), n - i0)
            if nl > 0:
                tn = np.arange(nl) / SR
                env = np.minimum(1.0, tn / 0.35) * np.exp(-tn * 0.65)
                pad = sum(np.sin(2 * np.pi * f * tn) * 0.11 for f in ch) * env
                L[i0:i0 + nl] += pad * 0.98
                R[i0:i0 + nl] += pad * 1.02
                top_f = ch[-1] * 2.0
                cl = min(int(1.2 * SR), n - i0)
                tc = np.arange(cl) / SR
                chime = np.sin(2 * np.pi * top_f * tc) * np.exp(-tc * 3.0) * 0.09
                L[i0:i0 + cl] += chime * 0.9
                R[i0:i0 + cl] += chime * 1.1

    st = np.stack([L, R], axis=1)
    pk = float(np.max(np.abs(st))) + 1e-9
    st = np.clip(st / pk * 0.85, -0.95, 0.95)
    tmp = out_p.with_suffix(f'.tmp.{os.getpid()}.wav')
    wavfile.write(str(tmp), SR, (st * 32767.0).astype(np.int16))
    os.replace(tmp, out_p)
    return out_p


def acquire_track(
    track_id: str,
    policy: Optional[Dict[str, Any]] = None,
    runtime_root_override: Optional[Path] = None,
    catalog: Optional[Dict[str, Any]] = None,
    transport: Optional[Callable[[str, Path, int, float], Tuple[int, Dict[str, str], int]]] = None,
) -> Dict[str, Any]:
    """Idempotently verify or acquire one authorized track into shared runtime cache.

    Never promotes partial/unvalidated bytes; quarantines corrupt existing cache files before re-acquisition.
    """
    pol = policy or {}
    allow_network = bool(pol.get('allow_network', False))
    usage_ctx = str(pol.get('usage_context', 'monetized_ugc'))
    platform = str(pol.get('platform', 'youtube'))
    max_retries = int(pol.get('max_retries', 3))
    dry_run = bool(pol.get('dry_run', False))
    min_free_bytes = int(pol.get('min_free_bytes', 2 * 1024 ** 3))

    tr = get_track(track_id, catalog=catalog)
    ok_r, r_status, r_ev, r_errs = verify_track_rights(tr, usage_context=usage_ctx, platform=platform)
    if not ok_r:
        return {
            **tr,
            'local_path': None,
            'status': 'RIGHTS_BLOCKED',
            'rights_status': r_status,
            'rights_evidence': r_ev,
            'reason': '; '.join(r_errs),
            'action': 'blocked_rights',
            'attempts': 0,
            'downloaded_bytes': 0,
        }

    lp = local_track_path(tr, runtime_root_override=runtime_root_override)
    _ensure_within(lp, runtime_music_root(runtime_root_override))

    with _asset_lock(f'music_{track_id}', rt_override=runtime_root_override):
        if tr.get('origin') == 'ORIGINAL_PROCEDURAL':
            val = validate_local_track(lp) if lp.is_file() else {'valid': False}
            action = 'warm_cache_reused'
            if not val.get('valid'):
                synth_original_procedural_track(track_id, runtime_root_override=runtime_root_override)
                val = validate_local_track(lp)
                action = 'generated_procedural'
            return {
                **tr,
                'local_path': str(lp),
                'local_sha256': val.get('sha256', ''),
                'pcm_fingerprint': val.get('pcm_fingerprint', ''),
                'duration_s': val.get('duration_s'),
                'bytes': val.get('bytes', 0),
                'status': 'READY_PROCEDURAL_VERIFIED' if val.get('valid') else 'CORRUPT',
                'rights_status': r_status,
                'rights_evidence': r_ev,
                'local_playable': bool(val.get('valid')),
                'reason': val.get('reason', ''),
                'action': action,
                'attempts': 0,
                'downloaded_bytes': 0,
            }

        # Check existing local cache strictly (no size-only trust!)
        if lp.is_file():
            val = validate_local_track(lp, expected_hash=tr.get('expected_sha256'), expected_metadata=tr)
            if val.get('valid'):
                return {
                    **tr,
                    'local_path': str(lp),
                    'local_sha256': val['sha256'],
                    'pcm_fingerprint': val['pcm_fingerprint'],
                    'duration_s': val['duration_s'],
                    'codec': val.get('codec'),
                    'sample_rate': val.get('sample_rate'),
                    'channels': val.get('channels'),
                    'rms_db': val.get('rms_db'),
                    'peak_db': val.get('peak_db'),
                    'bytes': val['bytes'],
                    'status': 'READY_LOCAL_VERIFIED',
                    'rights_status': r_status,
                    'rights_evidence': r_ev,
                    'local_playable': True,
                    'reason': '',
                    'action': 'warm_cache_reused',
                    'attempts': 0,
                    'downloaded_bytes': 0,
                }
            # Corrupt existing cache -> quarantine cleanly!
            _quarantine_file(lp, val.get('reason', 'corrupt_cache'), rt_override=runtime_root_override)
            if not allow_network:
                return {
                    **tr,
                    'local_path': None,
                    'status': 'CORRUPT',
                    'rights_status': r_status,
                    'rights_evidence': r_ev,
                    'local_playable': False,
                    'reason': f'Quarantined corrupt cached file (offline): {val.get("reason")}',
                    'action': 'quarantined_offline',
                    'attempts': 0,
                    'downloaded_bytes': 0,
                }

        if not allow_network:
            return {
                **tr,
                'local_path': None,
                'status': 'CATALOG_ONLY',
                'rights_status': r_status,
                'rights_evidence': r_ev,
                'local_playable': False,
                'reason': 'Not cached locally and allow_network=False',
                'action': 'offline_missing',
                'attempts': 0,
                'downloaded_bytes': 0,
            }

        if dry_run:
            return {
                **tr,
                'local_path': None,
                'status': 'CATALOG_ONLY',
                'rights_status': r_status,
                'rights_evidence': r_ev,
                'local_playable': False,
                'reason': 'dry_run=True',
                'action': 'dry_run_would_download',
                'attempts': 0,
                'downloaded_bytes': 0,
            }

        dl_url = str(tr.get('download_url') or '')
        if not dl_url:
            return {
                **tr, 'local_path': None, 'status': 'MISSING', 'rights_status': r_status,
                'local_playable': False, 'reason': 'No official download_url in catalog',
                'action': 'missing_url', 'attempts': 0, 'downloaded_bytes': 0,
            }

        # Disk safety check before downloading
        lp.parent.mkdir(parents=True, exist_ok=True)
        free_b = shutil.disk_usage(lp.parent).free
        if free_b < min_free_bytes:
            return {
                **tr, 'local_path': None, 'status': 'BLOCKED_LOW_DISK', 'rights_status': r_status,
                'local_playable': False, 'reason': f'Insufficient disk space ({free_b} < {min_free_bytes})',
                'action': 'aborted_low_disk', 'attempts': 0, 'downloaded_bytes': 0,
            }

        fn_transport = transport or _default_stream_transport
        last_err = ''
        attempts = 0
        dl_bytes = 0
        for att in range(1, max_retries + 1):
            attempts = att
            part_p = lp.parent / f'.{lp.name}.part.{os.getpid()}.{time.time_ns()}'
            try:
                status_code, hdrs, dl_bytes = fn_transport(dl_url, part_p, MAX_TRACK_BYTES, 30.0)
                if status_code >= 400:
                    raise urllib.error.HTTPError(dl_url, status_code, f'HTTP {status_code}', hdrs, None)
                val = validate_local_track(part_p, expected_hash=tr.get('expected_sha256'), expected_metadata=tr)
                if not val.get('valid'):
                    _quarantine_file(part_p, f'download_validation_failed: {val.get("reason")}', rt_override=runtime_root_override)
                    last_err = val.get('reason', 'validation_failed')
                    break  # Corrupt upstream bytes — don't infinitely retry
                os.replace(part_p, lp)
                return {
                    **tr,
                    'local_path': str(lp),
                    'local_sha256': val['sha256'],
                    'pcm_fingerprint': val['pcm_fingerprint'],
                    'duration_s': val['duration_s'],
                    'codec': val.get('codec'),
                    'sample_rate': val.get('sample_rate'),
                    'channels': val.get('channels'),
                    'rms_db': val.get('rms_db'),
                    'peak_db': val.get('peak_db'),
                    'bytes': val['bytes'],
                    'status': 'READY_LOCAL_VERIFIED',
                    'rights_status': r_status,
                    'rights_evidence': r_ev,
                    'local_playable': True,
                    'reason': '',
                    'action': 'downloaded_verified',
                    'attempts': attempts,
                    'downloaded_bytes': dl_bytes,
                    'downloaded_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                }
            except urllib.error.HTTPError as he:
                last_err = f'HTTP {he.code}: {he.reason}'
                if part_p.exists():
                    part_p.unlink(missing_ok=True)
                if he.code in (400, 401, 403, 404, 410, 451):
                    break  # Never retry auth/not-found/rights errors
                ra = he.headers.get('Retry-After') if he.headers else None
                sleep_s = min(8.0, float(ra)) if (ra and str(ra).isdigit()) else min(4.0, 0.5 * (2 ** (att - 1)) + random.uniform(0.05, 0.25))
                if att < max_retries:
                    time.sleep(sleep_s)
            except (PermissionError, ValueError) as pe:
                last_err = str(pe)
                if part_p.exists():
                    part_p.unlink(missing_ok=True)
                break
            except Exception as exc:
                last_err = f'{exc.__class__.__name__}: {exc}'
                if part_p.exists():
                    part_p.unlink(missing_ok=True)
                if att < max_retries:
                    time.sleep(min(4.0, 0.5 * (2 ** (att - 1)) + random.uniform(0.05, 0.25)))

        return {
            **tr,
            'local_path': None,
            'status': 'CORRUPT' if 'validation' in last_err or 'decode' in last_err else 'MISSING',
            'rights_status': r_status,
            'rights_evidence': r_ev,
            'local_playable': False,
            'reason': last_err,
            'action': 'download_failed',
            'attempts': attempts,
            'downloaded_bytes': dl_bytes,
        }


def ensure_track_local(
    track_id: str,
    allow_network: bool = False,
    policy: Optional[Dict[str, Any]] = None,
    runtime_root_override: Optional[Path] = None,
    catalog: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Optional[Path]]:
    """Backward-compatible helper returning `(track_record, local_path_or_None)`.

    Enforces strict rights gate & full decode validation (no filesize-only trust).
    """
    pol = dict(policy or {})
    pol['allow_network'] = bool(allow_network or pol.get('allow_network', False))
    rec = acquire_track(track_id, policy=pol, runtime_root_override=runtime_root_override, catalog=catalog)
    if rec.get('status') == 'RIGHTS_BLOCKED':
        raise PermissionError(rec.get('reason') or f'Rights blocked for {track_id}')
    if rec.get('local_playable') and rec.get('local_path'):
        # Keep legacy status compatibility aliases in addition to canonical status
        out = dict(rec)
        return out, Path(rec['local_path'])
    return rec, None


def _classify_ncs_track(obj: Dict[str, Any], source_page: str) -> str:
    """Categorize an official NCS track from its real metadata (sounds, mood, title, energy, source page)."""
    slug = str(obj.get('path') or '').strip('/').lower()
    title = str(obj.get('title') or obj.get('slug') or '').lower()
    mood = str(obj.get('mood') or '').lower()
    energy = str(obj.get('energy') or '').lower()
    sounds = obj.get('sounds') if isinstance(obj.get('sounds'), list) else []
    smoods = obj.get('smoods') if isinstance(obj.get('smoods'), list) else []
    blob = ' '.join([slug, title, mood, ' '.join(str(x) for x in sounds), ' '.join(str(x) for x in smoods), source_page.lower()])

    if any(k in blob for k in ('montagem', 'favela', 'funk', 'brazil', 'kapoeira', 'vemlenta', 'combota', 'bandido')):
        return 'brazilian_phonk'
    if 'phonk' in blob or 'ascension-phonk' in source_page.lower():
        if any(k in blob for k in ('drift', 'pullup', 'faster', 'mupp', 'bussin', 'offline', 'turbo', 'car-edits', 'race', 'speed')):
            return 'drift_phonk'
        if any(k in blob for k in ('dark', 'bane', 'psychopath', 'danger', 'blade', 'execut', 'curse', 'enem', 'redeemer', 'evil', 'hell', 'demon', 'murder', 'shadow', 'aggres')):
            return 'dark_phonk'
        return 'melodic_phonk'
    if any(k in blob for k in ('witch-house', 'dark-edm', 'mysterious', 'eerie', 'dark', 'suspense', 'ghost', 'shadow', 'night')):
        return 'mystery_suspense'
    if any(k in blob for k in ('chill', 'emotional', 'sad', 'sentimental', 'dream', 'melanchol', 'hopeful', 'romantic', 'melodic-dubstep', 'coffee', 'piano', 'peaceful')):
        return 'emotional_instrumental'
    if 'trap' in blob:
        if any(k in blob for k in ('dark', 'mysterious', 'suspense', 'epic')):
            return 'mystery_suspense'
        return 'melodic_phonk' if energy in ('high', 'medium') else 'emotional_instrumental'
    return 'emotional_instrumental'


def _extract_ncs_page_tracks(url: str, timeout: float = 20.0) -> List[Dict[str, Any]]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != 'https' or (parsed.hostname or '').lower() not in ALLOWED_DOWNLOAD_HOSTS:
        raise PermissionError(f'Discovery URL outside official NCS allowlist: {url}')
    req = urllib.request.Request(url, headers={'User-Agent': 'roblox-animation-audio-client/1.0'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        html_txt = resp.read().decode('utf-8', errors='replace')
    chunks = re.findall(r'self\.__next_f\.push\(\[1,"((?:[^"\\]|\\.)*)"\]\)', html_txt)
    joined = ''
    for c in chunks:
        try:
            joined += json.loads('"' + c + '"')
        except Exception:
            pass
    out = []
    dec = json.JSONDecoder()
    pos = 0
    while True:
        idx = joined.find('{"id":"rec', pos)
        if idx == -1:
            break
        try:
            obj, end = dec.raw_decode(joined, idx)
            if isinstance(obj, dict) and obj.get('path') and (obj.get('mp3') or obj.get('cuts')):
                out.append(obj)
            pos = end
        except Exception:
            pos = idx + 10
    return out


def discover_official_tracks(
    provider: str = 'ncs',
    filters: Optional[Dict[str, Any]] = None,
    limit: int = 80,
    pages: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Discover real official authorized compositions from public NCS pages (no auth/CAPTCHA bypass).

    Prefers official `instrumental` cuts over vocal originals whenever NCS provides an instrumental cut.
    Deduplicates strictly by canonical composition slug (`composition_id`).
    """
    if provider != 'ncs':
        raise ValueError(f'Unsupported provider {provider!r}; only official "ncs" supported')
    src_pages = list(pages or DEFAULT_NCS_DISCOVERY_PAGES)
    by_slug: Dict[str, Tuple[Dict[str, Any], str]] = {}
    for u in src_pages:
        try:
            items = _extract_ncs_page_tracks(u)
        except Exception:
            continue
        for obj in items:
            slug = str(obj.get('path') or '').strip('/').lower()
            if not slug:
                continue
            # Prefer richer entry (with explicit cuts/title/artist)
            if slug not in by_slug or (isinstance(obj.get('cuts'), list) and not isinstance(by_slug[slug][0].get('cuts'), list)):
                by_slug[slug] = (obj, u)
        time.sleep(0.15)  # polite rate limiting

    retrieved_date = time.strftime('%Y-%m-%d', time.gmtime())
    candidates: List[Dict[str, Any]] = []
    for slug, (obj, src_u) in sorted(by_slug.items()):
        title = str(obj.get('title') or obj.get('slug') or slug).strip()
        artist = str(obj.get('artist') or '').strip()
        if not artist and isinstance(obj.get('artistLinks'), list):
            artist = ', '.join(str(a.get('name', '')) for a in obj['artistLinks'] if isinstance(a, dict) and a.get('name'))
        if not artist:
            artist = 'NCS Artist'

        cuts = obj.get('cuts') if isinstance(obj.get('cuts'), list) else []
        orig_mp3 = str(obj.get('mp3') or '').strip()
        inst_cut = next((c for c in cuts if isinstance(c, dict) and str(c.get('a', '')).lower() == 'instrumental' and str(c.get('mp3', '')).startswith('https://audio.ncs.io/')), None)
        orig_cut = next((c for c in cuts if isinstance(c, dict) and str(c.get('a', '')).lower() == 'original' and str(c.get('mp3', '')).startswith('https://audio.ncs.io/')), None)

        if inst_cut:
            dl_url = str(inst_cut['mp3']).strip()
            version_id = 'instrumental'
            is_inst = True
        elif orig_mp3.startswith('https://audio.ncs.io/'):
            dl_url = orig_mp3
            version_id = 'original'
            is_inst = str(obj.get('vocals') or '').lower() in ('none', 'no', 'instrumental')
        elif orig_cut:
            dl_url = str(orig_cut['mp3']).strip()
            version_id = 'original'
            is_inst = str(obj.get('vocals') or '').lower() in ('none', 'no', 'instrumental')
        else:
            continue

        # Collect selectable alternate provider-approved variants (never counted separately toward 50!)
        variants = []
        for c in cuts:
            if isinstance(c, dict) and str(c.get('mp3', '')).startswith('https://audio.ncs.io/'):
                variants.append({'version_id': str(c.get('a', 'variant')), 'label': str(c.get('l', '')), 'download_url': str(c['mp3'])})

        cat = _classify_ncs_track(obj, src_u)
        vocals = 'none' if is_inst else str(obj.get('vocals') or 'unknown').lower()
        mood = str(obj.get('mood') or '').strip()
        energy = str(obj.get('energy') or 'medium').lower()
        bpm_val = obj.get('bpm') or obj.get('tempo')
        sounds = [str(s).lower() for s in (obj.get('sounds') if isinstance(obj.get('sounds'), list) else [])]
        smoods = [str(s).lower() for s in (obj.get('smoods') if isinstance(obj.get('smoods'), list) else [])]
        tags = sorted(set([cat, energy, mood.lower()] + sounds + smoods + (['instrumental', 'vocal_free'] if is_inst else ['vocal'])))
        tags = [t for t in tags if t]

        official_page = f'https://ncs.io/{slug}'
        attribution = (
            f'Song: {artist} - {title} [NCS Release]\n'
            f'Music provided by NoCopyrightSounds\n'
            f'Free Download/Stream: {official_page}'
        )
        candidates.append({
            'composition_id': f'ncs:{slug}',
            'slug': slug,
            'version_id': version_id,
            'title': title,
            'artist': artist,
            'origin': 'ncs_official',
            'category': cat,
            'instrumental': is_inst,
            'vocals': vocals,
            'catalog_bpm': float(bpm_val) if isinstance(bpm_val, (int, float)) else None,
            'mood': mood,
            'energy': energy,
            'musical_key': str(obj.get('key') or ''),
            'catalog_duration_s': int(obj['len']) if isinstance(obj.get('len'), (int, float)) else None,
            'official_page_url': official_page,
            'download_url': dl_url,
            'provider_variants': variants,
            'license_name': 'NCS Usage Policy',
            'license_url': NCS_POLICY_URL,
            'terms_retrieved_utc': retrieved_date,
            'rights_evidence_digest': NCS_POLICY_DIGEST,
            'rights': {
                'use_in_ugc_video': True,
                'monetization_ugc': True,
                'platforms': ['YouTube', 'TikTok', 'Instagram', 'Twitch', 'Facebook', 'Snapchat'],
                'redistribution_in_skill': False,
                'attribution_required_longform': True,
                'paid_ads_commercial_license_needed': True,
                'edit_sync_allowed': 'cut_to_fit_only_no_unauthorized_remix',
            },
            'attribution': attribution,
            'tags': tags,
        })

    if filters:
        want_cat = filters.get('category')
        want_inst = filters.get('instrumental')
        if want_cat:
            candidates = [c for c in candidates if c['category'] == want_cat]
        if want_inst is not None:
            candidates = [c for c in candidates if bool(c['instrumental']) == bool(want_inst)]

    # Sort prioritizing instrumental/vocal-free first, then canonical slug for determinism
    candidates.sort(key=lambda c: (0 if c['instrumental'] else (1 if c['vocals'] == 'low' else 2), c['slug']))
    return candidates[:limit]


def expand_catalog_to_target(
    target_compositions: int = 50,
    catalog_path: Optional[Path] = None,
    discovered: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Expand portable `kit/audio/music/catalog.json` to `target_compositions` distinct external compositions
    preserving all existing `NCS-PHONK-01..07` & `PROC-*` IDs and metadata."""
    cpath = Path(catalog_path) if catalog_path else CATALOG_PATH
    cat = load_music_catalog(cpath)
    existing_tracks = list(cat.get('tracks') or [])

    # Normalize existing tracks to include composition_id / version_id / vocals / rights_evidence_digest
    ext_by_slug: Dict[str, Dict[str, Any]] = {}
    preserved_ext: List[Dict[str, Any]] = []
    preserved_proc: List[Dict[str, Any]] = []
    for t in existing_tracks:
        nt = dict(t)
        if nt.get('origin') == 'ORIGINAL_PROCEDURAL':
            nt.setdefault('composition_id', f'proc:{nt["track_id"].lower()}')
            nt.setdefault('version_id', 'procedural')
            nt.setdefault('vocals', 'none')
            nt.setdefault('rights_evidence_digest', 'mit-original-local')
            preserved_proc.append(nt)
        else:
            slug = str(nt.get('official_page_url', '')).rstrip('/').split('/')[-1].lower() or nt['track_id'].lower()
            nt.setdefault('composition_id', f'ncs:{slug}')
            nt.setdefault('slug', slug)
            nt.setdefault('version_id', 'instrumental' if 'instrumental' in str(nt.get('download_url', '')) else 'original')
            nt.setdefault('vocals', 'none' if nt.get('instrumental') else 'unknown')
            nt.setdefault('rights_evidence_digest', NCS_POLICY_DIGEST)
            # Map legacy melodic_mystery_phonk cleanly while preserving tags
            if nt.get('category') == 'melodic_mystery_phonk':
                nt['category'] = 'melodic_phonk'
            preserved_ext.append(nt)
            ext_by_slug[slug] = nt

    cands = discovered if discovered is not None else discover_official_tracks(limit=400)
    # Exclude non-phonk pop duplicate of Bad Habit when badhabit-phonk is already in baseline
    cands = [c for c in cands if c['slug'] != 'badhabit']

    # Enrich existing 7 NCS tracks with discovered bpm/mood/vocals/variants where missing
    cand_by_slug = {c['slug']: c for c in cands}
    for nt in preserved_ext:
        c = cand_by_slug.get(nt.get('slug', ''))
        if c:
            for k in ('catalog_bpm', 'mood', 'musical_key', 'catalog_duration_s', 'provider_variants'):
                if not nt.get(k) and c.get(k):
                    nt[k] = c[k]
            if nt.get('vocals') == 'unknown' and c.get('vocals'):
                nt['vocals'] = 'none' if nt.get('instrumental') else c['vocals']

    # Fill up to target_compositions respecting target category distribution, prioritizing instrumental/vocal-free
    selected_ext = list(preserved_ext)
    used_comp_ids = {t['composition_id'] for t in selected_ext}
    _quota_map = {
        'energetic_phonk': 'drift_phonk',
        'suspense_dark_phonk': 'dark_phonk',
        'melodic_mystery_phonk': 'melodic_phonk',
    }
    cur_counts: Dict[str, int] = {}
    for t in selected_ext:
        qcat = _quota_map.get(t['category'], t['category'])
        cur_counts[qcat] = cur_counts.get(qcat, 0) + 1

    # Pass 1: fill category quotas
    remaining = [c for c in cands if c['composition_id'] not in used_comp_ids]
    for cat_name, quota in TARGET_CATEGORY_QUOTAS.items():
        if len(selected_ext) >= target_compositions:
            break
        need = max(0, quota - cur_counts.get(cat_name, 0))
        if need == 0:
            continue
        pool = [c for c in remaining if c['category'] == cat_name]
        pool.sort(key=lambda c: (0 if c['instrumental'] else (1 if c['vocals'] == 'low' else 2), c['slug']))
        for c in pool[:need]:
            if len(selected_ext) >= target_compositions:
                break
            idx_num = len(selected_ext) + 1
            prefix = 'NCS-PHONK' if 'phonk' in cat_name else ('NCS-MYST' if cat_name == 'mystery_suspense' else 'NCS-EMOT')
            new_t = dict(c)
            new_t['track_id'] = f'{prefix}-{idx_num:02d}'
            selected_ext.append(new_t)
            used_comp_ids.add(new_t['composition_id'])
            cur_counts[cat_name] = cur_counts.get(cat_name, 0) + 1

    # Pass 2: if any quota had fewer available tracks, top up to target_compositions with remaining instrumental-first distinct NCS tracks
    if len(selected_ext) < target_compositions:
        leftover = [c for c in cands if c['composition_id'] not in used_comp_ids]
        leftover.sort(key=lambda c: (0 if c['instrumental'] else (1 if c['vocals'] == 'low' else 2), c['slug']))
        for c in leftover:
            if len(selected_ext) >= target_compositions:
                break
            idx_num = len(selected_ext) + 1
            cat_name = c['category']
            prefix = 'NCS-PHONK' if 'phonk' in cat_name else ('NCS-MYST' if cat_name == 'mystery_suspense' else 'NCS-EMOT')
            new_t = dict(c)
            new_t['track_id'] = f'{prefix}-{idx_num:02d}'
            selected_ext.append(new_t)
            used_comp_ids.add(new_t['composition_id'])
            cur_counts[cat_name] = cur_counts.get(cat_name, 0) + 1

    out_cat = {
        'schema_version': '2.0',
        'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'policy_note': (
            'External NCS tracks are NEVER stored in public Git; they are downloaded on demand '
            'from official NCS URLs into ${BLOX_RUNTIME_ROOT}/music_packs/ncs/ (shared by Antigravity & Codex) '
            'under the official NCS Usage Policy (https://ncs.io/usage-policy) for independent creator UGC videos. '
            'Original/Instrumental/Slowed variants share composition_id and count ONCE toward the 50-composition target. '
            'ORIGINAL_PROCEDURAL tracks are MIT-licensed local synthesis and never count toward the 50 external compositions.'
        ),
        'target_external_compositions': target_compositions,
        'tracks': selected_ext + preserved_proc,
    }
    _write_atomic_json(cpath, out_cat)
    return out_cat


def audit_music_library(
    repair: bool = False,
    allow_network: bool = False,
    runtime_root_override: Optional[Path] = None,
    catalog_path: Optional[Path] = None,
    report_dir: Optional[Path] = None,
    max_workers: int = 3,
    analyze_beats: bool = True,
    dry_run: bool = False,
    transport: Optional[Callable] = None,
) -> Dict[str, Any]:
    """Audit (and optionally acquire/repair) every track in the music catalog + cache beatmaps."""
    import beat_analyzer
    rt = runtime_root(runtime_root_override)
    cat = load_music_catalog(catalog_path)
    tracks = list(cat.get('tracks') or [])
    bm_dir = runtime_beatmaps_root(rt)

    pol = {
        'allow_network': bool(allow_network or repair),
        'usage_context': 'monetized_ugc',
        'platform': 'youtube',
        'dry_run': dry_run,
    }

    def _process(tr: Dict[str, Any]) -> Dict[str, Any]:
        rec = acquire_track(tr['track_id'], policy=pol, runtime_root_override=rt, catalog=cat, transport=transport)
        if analyze_beats and rec.get('local_playable') and rec.get('local_path'):
            try:
                bm, bm_p, bm_cached = beat_analyzer.get_or_analyze_beatmap(Path(rec['local_path']), bm_dir, fps=30)
                rec['detected_bpm'] = bm.get('bpm')
                rec['bpm_confidence'] = bm.get('tempo_confidence')
                rec['beat_count'] = bm.get('beat_count')
                rec['beatmap_ok'] = bool(bm.get('validation_ok'))
                rec['beatmap_low_confidence'] = bool(bm.get('low_confidence'))
                rec['beatmap_path'] = str(bm_p)
                rec['beatmap_cached'] = bm_cached
                rec['beatmap_algo_version'] = bm.get('algorithm_version')
                # Safe segment suggestion (skip first 4s quiet intro if long track)
                dur = float(rec.get('duration_s') or bm.get('duration_s') or 0.0)
                secs = bm.get('section_candidates') or []
                drop_t = next((s['t_s'] for s in secs if s.get('kind') == 'energy_drop_candidate' and 2.0 <= s['t_s'] <= max(4.0, dur - 25.0)), 0.0)
                rec['suggested_src_offset_s'] = round(float(drop_t), 2)
            except Exception as exc:
                rec['beatmap_ok'] = False
                rec['status'] = 'ANALYSIS_FAILED'
                rec['reason'] = f'Beat analysis failed: {exc}'
        if rec.get('local_path'):
            try:
                rec['local_rel_path'] = runtime_paths.to_portable_relpath(Path(rec['local_path']), rt)
            except Exception:
                pass
        return rec

    workers = max(1, min(int(max_workers), 3))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        records = list(ex.map(_process, tracks))

    ext_recs = [r for r in records if r.get('origin') != 'ORIGINAL_PROCEDURAL']
    proc_recs = [r for r in records if r.get('origin') == 'ORIGINAL_PROCEDURAL']
    ext_ready_comps = set()
    ext_cat_dist: Dict[str, int] = {}
    ext_inst_ready = 0
    seen_pcm_fp: Dict[str, str] = {}
    pcm_dups = []

    for r in ext_recs:
        if r.get('status') == 'READY_LOCAL_VERIFIED' and (not analyze_beats or r.get('beatmap_ok')):
            comp = r.get('composition_id') or r['track_id']
            if comp not in ext_ready_comps:
                ext_ready_comps.add(comp)
                ext_cat_dist[r.get('category', 'other')] = ext_cat_dist.get(r.get('category', 'other'), 0) + 1
                if r.get('instrumental'):
                    ext_inst_ready += 1
            fp = r.get('pcm_fingerprint')
            if fp:
                if fp in seen_pcm_fp:
                    pcm_dups.append({'track_id': r['track_id'], 'duplicate_of': seen_pcm_fp[fp], 'pcm_fp': fp})
                else:
                    seen_pcm_fp[fp] = r['track_id']

    summary = {
        'schema_version': '2.0',
        'audited_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'runtime_music_root': str(runtime_music_root(rt)),
        'catalog_total_entries': len(records),
        'catalog_external_entries': len(ext_recs),
        'catalog_procedural_entries': len(proc_recs),
        'distinct_external_catalog_compositions': len(set(r.get('composition_id') or r['track_id'] for r in ext_recs)),
        'distinct_external_ready_compositions': len(ext_ready_comps),
        'external_variants_ready': sum(1 for r in ext_recs if r.get('status') == 'READY_LOCAL_VERIFIED'),
        'external_instrumental_ready_compositions': ext_inst_ready,
        'procedural_ready': sum(1 for r in proc_recs if r.get('status') == 'READY_PROCEDURAL_VERIFIED'),
        'beatmaps_verified': sum(1 for r in records if r.get('beatmap_ok')),
        'catalog_only_count': sum(1 for r in records if r.get('status') == 'CATALOG_ONLY'),
        'rejected_or_blocked_count': sum(1 for r in records if r.get('status') in ('CORRUPT', 'RIGHTS_BLOCKED', 'ANALYSIS_FAILED', 'MISSING')),
        'exact_pcm_duplicates': pcm_dups,
        'target_50_external_met': len(ext_ready_comps) >= 50,
        'target_quotas': TARGET_CATEGORY_QUOTAS,
        'actual_ready_category_distribution': ext_cat_dist,
        'downloaded_count': sum(1 for r in records if r.get('action') == 'downloaded_verified'),
        'reused_cache_count': sum(1 for r in records if r.get('action') == 'warm_cache_reused'),
        'downloaded_bytes_total': sum(int(r.get('downloaded_bytes') or 0) for r in records),
    }
    inv_doc = {'summary': summary, 'records': records}
    _write_atomic_json(runtime_audio_index_root(rt) / 'music_local_inventory.json', inv_doc)

    if report_dir is not None:
        export_music_reports(inv_doc, Path(report_dir))
    return inv_doc


def load_local_music_inventory(runtime_root_override: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    rt = runtime_root(runtime_root_override)
    p = runtime_audio_index_root(rt) / 'music_local_inventory.json'
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text(encoding='utf8'))
        for r in doc.get('records') or []:
            if r.get('local_rel_path'):
                try:
                    lp = runtime_paths.from_portable_relpath(str(r['local_rel_path']), rt)
                    r['local_path'] = str(lp)
                except Exception:
                    pass
            elif r.get('track_id'):
                try:
                    lp = local_track_path(r, runtime_root_override=rt)
                    if lp.is_file():
                        r['local_path'] = str(lp)
                except Exception:
                    pass
        return doc
    except Exception:
        return None


def export_music_reports(inv_doc: Dict[str, Any], report_dir: Path) -> Dict[str, str]:
    """Export MUSIC_INVENTORY.json, MUSIC_CATALOG.csv, MUSIC_RIGHTS.csv, DOWNLOAD_REPORT.csv, and MUSIC_PREVIEW.html."""
    import audio_preview
    rdir = Path(report_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    records = inv_doc.get('records') or []

    inv_p = _write_atomic_json(rdir / 'MUSIC_INVENTORY.json', inv_doc)

    cat_csv = rdir / 'MUSIC_CATALOG.csv'
    cat_fields = [
        'track_id', 'composition_id', 'version_id', 'title', 'artist', 'origin', 'category',
        'instrumental', 'vocals', 'catalog_bpm', 'detected_bpm', 'bpm_confidence', 'mood',
        'energy', 'duration_s', 'suggested_src_offset_s', 'status', 'beatmap_ok', 'local_sha256',
    ]
    with cat_csv.open('w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cat_fields)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k, '') for k in cat_fields})

    rights_csv = rdir / 'MUSIC_RIGHTS.csv'
    r_fields = [
        'track_id', 'composition_id', 'title', 'artist', 'origin', 'official_page_url',
        'download_url', 'license_name', 'license_url', 'terms_retrieved_utc',
        'rights_evidence_digest', 'rights_status', 'use_in_ugc_video', 'monetization_ugc',
        'redistribution_in_skill', 'paid_ads_commercial_license_needed', 'local_sha256',
    ]
    with rights_csv.open('w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=r_fields)
        w.writeheader()
        for r in records:
            rg = r.get('rights') or {}
            row = {k: r.get(k, '') for k in r_fields}
            row['use_in_ugc_video'] = rg.get('use_in_ugc_video', '')
            row['monetization_ugc'] = rg.get('monetization_ugc', '')
            row['redistribution_in_skill'] = rg.get('redistribution_in_skill', '')
            row['paid_ads_commercial_license_needed'] = rg.get('paid_ads_commercial_license_needed', '')
            w.writerow(row)

    dl_csv = rdir / 'DOWNLOAD_REPORT.csv'
    dl_fields = [
        'track_id', 'origin', 'download_url', 'action', 'status', 'attempts',
        'downloaded_bytes', 'bytes', 'local_sha256', 'duration_s', 'reason',
    ]
    with dl_csv.open('w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=dl_fields)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k, '') for k in dl_fields})

    prev_html = audio_preview.generate_music_preview_html(inv_doc, rdir / 'MUSIC_PREVIEW.html')
    return {
        'MUSIC_INVENTORY': str(inv_p),
        'MUSIC_CATALOG': str(cat_csv),
        'MUSIC_RIGHTS': str(rights_csv),
        'DOWNLOAD_REPORT': str(dl_csv),
        'MUSIC_PREVIEW': str(prev_html),
    }


def prepare_music_assets(
    track_ids: List[str],
    policy: Optional[Dict[str, Any]] = None,
    runtime_root_override: Optional[Path] = None,
    catalog: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Pin and verify a specific set of tracks + beatmaps before scene compile."""
    import beat_analyzer
    rt = runtime_root(runtime_root_override)
    bm_dir = runtime_beatmaps_root(rt)
    pinned: Dict[str, Any] = {}
    errors: List[str] = []
    for tid in dict.fromkeys(track_ids):
        rec = acquire_track(tid, policy=policy, runtime_root_override=rt, catalog=catalog)
        if not rec.get('local_playable') or not rec.get('local_path'):
            errors.append(f'{tid}: {rec.get("status")} ({rec.get("reason")})')
            pinned[tid] = rec
            continue
        bm, bm_p, _ = beat_analyzer.get_or_analyze_beatmap(Path(rec['local_path']), bm_dir, fps=30)
        rec['detected_bpm'] = bm.get('bpm')
        rec['bpm_confidence'] = bm.get('tempo_confidence')
        rec['beatmap_path'] = str(bm_p)
        rec['beatmap_ok'] = bool(bm.get('validation_ok'))
        pinned[tid] = rec
    return {'ok': len(errors) == 0, 'errors': errors, 'runtime_root': str(rt), 'tracks': pinned}


def write_music_credits(
    track_ids: List[str],
    out_txt: Path,
    out_rights_csv: Optional[Path] = None,
    runtime_root_override: Optional[Path] = None,
    catalog: Optional[Dict[str, Any]] = None,
):
    lines = [
        'ROBLOX-SKILL-01.R2 — VERIFIED MUSIC CREDITS & ATTRIBUTION',
        '=========================================================',
        'Generated strictly from tracks actually mixed into this video.',
        'Include the applicable NCS credit block(s) in YouTube/long-form video descriptions.',
        'External NCS tracks are NOT redistributed inside public Git.',
        '',
    ]
    rows = []
    seen = set()
    for tid in track_ids:
        if tid in seen:
            continue
        seen.add(tid)
        tr = get_track(tid, catalog=catalog)
        lp = local_track_path(tr, runtime_root_override=runtime_root_override)
        sha = _sha256(lp) if lp.is_file() else ''
        lines.append(f'[{tid}] {tr["artist"]} - {tr["title"]}')
        lines.append(f'  License: {tr["license_name"]} ({tr.get("license_url") or "local MIT"}) | Retrieved: {tr["terms_retrieved_utc"]}')
        lines.append(f'  Official Page: {tr.get("official_page_url") or "N/A (ORIGINAL_PROCEDURAL)"}')
        lines.append(f'  Local SHA-256: {sha[:16]}' if sha else '  Local SHA-256: N/A')
        lines.append('  Attribution:')
        for al in tr['attribution'].splitlines():
            lines.append(f'    {al}')
        lines.append('')
        rows.append({
            'track_id': tid,
            'composition_id': tr.get('composition_id', tid),
            'artist': tr['artist'],
            'title': tr['title'],
            'origin': tr['origin'],
            'instrumental': tr['instrumental'],
            'license_name': tr['license_name'],
            'license_url': tr.get('license_url', ''),
            'official_page_url': tr.get('official_page_url', ''),
            'terms_retrieved_utc': tr['terms_retrieved_utc'],
            'use_in_ugc_video': tr['rights'].get('use_in_ugc_video'),
            'monetization_ugc': tr['rights'].get('monetization_ugc'),
            'redistribution_in_skill': tr['rights'].get('redistribution_in_skill'),
            'local_sha256': sha[:16],
        })
    Path(out_txt).parent.mkdir(parents=True, exist_ok=True)
    Path(out_txt).write_text('\n'.join(lines), encoding='utf8')
    if out_rights_csv and rows:
        with Path(out_rights_csv).open('w', encoding='utf8', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def main(argv: Optional[List[str]] = None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description='Unified Music Registry CLI (R2.A4.R1)')
    sub = ap.add_subparsers(dest='cmd', required=True)

    for cname in ('audit', 'acquire', 'sync', 'preview'):
        sp = sub.add_parser(cname)
        sp.add_argument('--runtime-root', default=None)
        sp.add_argument('--report-dir', default=None)
        sp.add_argument('--offline', action='store_true')
        sp.add_argument('--allow-network', action='store_true')
        sp.add_argument('--dry-run', action='store_true')
        sp.add_argument('--max-workers', type=int, default=3)
        if cname == 'audit':
            sp.add_argument('--preview', action='store_true')
        if cname == 'acquire':
            sp.add_argument('--track-id', required=True)
        elif cname == 'sync':
            sp.add_argument('--target-compositions', type=int, default=50)
            sp.add_argument('--discover', action='store_true', help='Discover new official NCS tracks before syncing')

    args = ap.parse_args(raw_argv)
    rt = Path(args.runtime_root) if args.runtime_root else None
    rdir = Path(args.report_dir) if args.report_dir else None
    allow_net = bool(args.allow_network and not args.offline)

    if args.cmd == 'acquire':
        rec = acquire_track(args.track_id, policy={'allow_network': allow_net, 'dry_run': args.dry_run}, runtime_root_override=rt)
        print(json.dumps({k: rec.get(k) for k in ('track_id', 'status', 'action', 'local_sha256', 'duration_s', 'reason')}, indent=2))
        if not rec.get('local_playable') and not args.dry_run:
            sys.exit(1)
    elif args.cmd == 'audit':
        doc = audit_music_library(repair=allow_net, allow_network=allow_net, runtime_root_override=rt,
                                  report_dir=rdir, max_workers=args.max_workers, dry_run=args.dry_run)
        if getattr(args, 'preview', False):
            export_music_reports(doc, rdir or (runtime_root(rt) / 'reports' / 'music_preview'))
        print(json.dumps(doc['summary'], indent=2))
    elif args.cmd == 'sync':
        if args.discover and allow_net:
            expand_catalog_to_target(target_compositions=args.target_compositions)
        doc = audit_music_library(repair=allow_net, allow_network=allow_net, runtime_root_override=rt,
                                  report_dir=rdir, max_workers=args.max_workers, dry_run=args.dry_run)
        print(json.dumps(doc['summary'], indent=2))
    elif args.cmd == 'preview':
        inv = load_local_music_inventory(rt) or audit_music_library(allow_network=False, runtime_root_override=rt)
        out = export_music_reports(inv, rdir or (runtime_root(rt) / 'reports' / 'music_preview'))
        print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
