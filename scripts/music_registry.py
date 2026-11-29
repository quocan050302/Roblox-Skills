#!/usr/bin/env python3
"""Licensed Music Registry, Rights Validator, Authorized NCS External Cache & Procedural Phonk Generator (R2.A4).

Never stores raw third-party copyrighted audio inside public Git. All external NCS tracks
are cached strictly in `${BLOX_RUNTIME_ROOT}/music_packs/ncs/` (default `~/.local/share/roblox-animation-runtime/music_packs/ncs/`)
with explicit attribution text (`MUSIC_CREDITS.txt`), rights validation, and `ORIGINAL_PROCEDURAL` offline fallback.
"""
import csv
import hashlib
import json
import math
import os
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

REPO_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = REPO_ROOT / 'kit' / 'audio' / 'music' / 'catalog.json'
SR = 48000


def runtime_music_root() -> Path:
    base = Path(os.environ.get('BLOX_RUNTIME_ROOT') or (Path.home() / '.local' / 'share' / 'roblox-animation-runtime'))
    return base / 'music_packs'


def load_music_catalog(path: Optional[Path] = None) -> Dict[str, Any]:
    p = Path(path) if path else CATALOG_PATH
    return json.loads(p.read_text(encoding='utf8'))


def get_track(track_id: str, catalog_path: Optional[Path] = None) -> Dict[str, Any]:
    for t in load_music_catalog(catalog_path).get('tracks', []):
        if t['track_id'] == track_id:
            return dict(t)
    raise ValueError(f'Unknown music track_id: {track_id!r}')


def validate_music_rights(track: Dict[str, Any], require_redistribution: bool = False) -> Tuple[bool, List[str]]:
    """Fail-closed music rights gate."""
    errs = []
    rights = track.get('rights') or {}
    if not rights.get('use_in_ugc_video'):
        errs.append(f"{track.get('track_id')}: use_in_ugc_video not confirmed")
    if require_redistribution and not rights.get('redistribution_in_skill'):
        errs.append(f"{track.get('track_id')}: redistribution_in_skill prohibited (must stay outside public Git)")
    if track.get('origin') == 'ncs_official' and not track.get('attribution'):
        errs.append(f"{track.get('track_id')}: missing mandatory NCS attribution block")
    return len(errs) == 0, errs


def local_track_path(track: Dict[str, Any]) -> Path:
    tid = track['track_id']
    if track.get('origin') == 'ORIGINAL_PROCEDURAL':
        return runtime_music_root() / 'procedural' / f'{tid}.wav'
    ext = '.mp3' if str(track.get('download_url', '')).endswith('.mp3') else '.wav'
    return runtime_music_root() / 'ncs' / f'{tid}{ext}'


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as fh:
        for ch in iter(lambda: fh.read(1 << 16), b''):
            h.update(ch)
    return h.hexdigest()


def synth_original_procedural_track(track_id: str, dur_s: float = 64.0, seed: int = 2026) -> Path:
    """Synthesize clean, original, royalty-free instrumental phonk / suspense / warm payoff WAV."""
    out_p = runtime_music_root() / 'procedural' / f'{track_id}.wav'
    out_p.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(dur_s * SR))
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(seed)
    L = np.zeros(n, dtype=np.float64)
    R = np.zeros(n, dtype=np.float64)

    if track_id == 'PROC-PHONK-MELODIC':
        # 130 BPM original dark-melodic phonk-inspired instrumental (punchy 808 + crisp hats + synth cowbell motif)
        bpm = 130.0
        beat = 60.0 / bpm
        n_beats = int(dur_s / beat) + 1
        # Minor key roots (E minor -> C -> D -> B)
        bass_roots = [41.20, 41.20, 32.70, 36.71]
        cow_notes = [659.25, 783.99, 659.25, 587.33, 659.25, 493.88, 587.33, 493.88]
        for b in range(n_beats):
            t0 = b * beat
            i0 = int(t0 * SR)
            bar = (b // 4) % 4
            # Punchy kick + 808 sub on beat 0 & 2.5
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
            # Crisp snare/clap on 1 and 3
            if b % 4 in (1, 3):
                sl = min(int(0.14 * SR), n - i0)
                if sl > 0:
                    ts = np.arange(sl) / SR
                    sn = (rng.standard_normal(sl) * 0.25 + np.sin(2 * np.pi * 195 * ts) * 0.18) * np.exp(-ts * 24.0)
                    L[i0:i0 + sl] += sn * 0.72
                    R[i0:i0 + sl] += sn * 0.78
            # 16th-note trap hi-hats
            for sub in range(4):
                hs = int((t0 + sub * beat * 0.25) * SR)
                hl = min(int(0.045 * SR), n - hs)
                if hl > 0:
                    th = np.arange(hl) / SR
                    hat = rng.standard_normal(hl) * np.exp(-th * 95.0) * (0.08 if sub % 2 == 0 else 0.045)
                    L[hs:hs + hl] += hat * (0.85 if sub % 2 == 0 else 1.0)
                    R[hs:hs + hl] += hat * (1.0 if sub % 2 == 0 else 0.85)
            # Original melodic cowbell-like metallic FM pulse (syncopated)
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
        # 90 BPM sparse moody minor piano + subtle warm sub pulse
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
        # 84 BPM hopeful major-9th warm pad + gentle bell arpeggio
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
                # Gentle warm top chime
                top_f = ch[-1] * 2.0
                cl = min(int(1.2 * SR), n - i0)
                tc = np.arange(cl) / SR
                chime = np.sin(2 * np.pi * top_f * tc) * np.exp(-tc * 3.0) * 0.09
                L[i0:i0 + cl] += chime * 0.9
                R[i0:i0 + cl] += chime * 1.1

    st = np.stack([L, R], axis=1)
    pk = float(np.max(np.abs(st))) + 1e-9
    st = np.clip(st / pk * 0.85, -0.95, 0.95)
    tmp = out_p.with_suffix('.tmp.wav')
    wavfile.write(str(tmp), SR, (st * 32767.0).astype(np.int16))
    tmp.replace(out_p)
    return out_p


def ensure_track_local(track_id: str, allow_network: bool = False) -> Tuple[Dict[str, Any], Optional[Path]]:
    """Return (track_meta, local_path). Downloads authorized NCS audio into external runtime cache only if allowed."""
    tr = get_track(track_id)
    ok, errs = validate_music_rights(tr, require_redistribution=False)
    if not ok:
        raise PermissionError('; '.join(errs))
    lp = local_track_path(tr)
    if tr.get('origin') == 'ORIGINAL_PROCEDURAL':
        if not lp.is_file() or lp.stat().st_size < 10000:
            synth_original_procedural_track(track_id)
        tr['local_path'] = str(lp)
        tr['local_sha256'] = _sha256(lp)
        tr['status'] = 'READY_LOCAL_PROCEDURAL'
        return tr, lp

    if lp.is_file() and lp.stat().st_size > 50000:
        tr['local_path'] = str(lp)
        tr['local_sha256'] = _sha256(lp)
        tr['status'] = 'READY_EXTERNAL_CACHE'
        return tr, lp

    if allow_network and tr.get('download_url'):
        lp.parent.mkdir(parents=True, exist_ok=True)
        tmp = lp.with_suffix('.tmp')
        req = urllib.request.Request(tr['download_url'], headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=20) as resp:
            tmp.write_bytes(resp.read())
        tmp.replace(lp)
        tr['local_path'] = str(lp)
        tr['local_sha256'] = _sha256(lp)
        tr['status'] = 'READY_EXTERNAL_CACHE'
        return tr, lp

    tr['status'] = 'CATALOG_ONLY_NOT_DOWNLOADED'
    return tr, None


def write_music_credits(track_ids: List[str], out_txt: Path, out_rights_csv: Optional[Path] = None):
    lines = [
        'ROBLOX-SKILL-01.R2 — VERIFIED MUSIC CREDITS & ATTRIBUTION',
        '=========================================================',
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
        tr = get_track(tid)
        lp = local_track_path(tr)
        sha = _sha256(lp) if lp.is_file() else ''
        lines.append(f'[{tid}] {tr["artist"]} - {tr["title"]}')
        lines.append(f'  License: {tr["license_name"]} ({tr.get("license_url") or "local MIT"}) | Retrieved: {tr["terms_retrieved_utc"]}')
        lines.append(f'  Official Page: {tr.get("official_page_url") or "N/A (ORIGINAL_PROCEDURAL)"}')
        lines.append('  Attribution:')
        for al in tr['attribution'].splitlines():
            lines.append(f'    {al}')
        lines.append('')
        rows.append({
            'track_id': tid,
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
    Path(out_txt).write_text('\n'.join(lines), encoding='utf8')
    if out_rights_csv and rows:
        with Path(out_rights_csv).open('w', encoding='utf8', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
