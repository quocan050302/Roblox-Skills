#!/usr/bin/env python3
"""Signal-processing Beat, Onset & Section Analyzer for unified `roblox-animation` (R2.A4).

Pure NumPy + SciPy + FFmpeg implementation (zero heavy optional dependencies).
Distinguishes estimated beat grid vs confirmed manual overrides, reports half/double
tempo candidates & confidence, detects prominent onset & energy-shift section candidates,
maps seconds -> integer frame indices at exact FPS, and exports `BEAT_MAP.json` / `EDIT_MARKERS.csv`.
"""
import csv
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import find_peaks, stft

ALGO_VERSION = 'r2_spectral_flux_v1'
ANALYSIS_SR = 22050
HOP = 256
NFFT = 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for ch in iter(lambda: fh.read(1 << 16), b''):
            h.update(ch)
    return h.hexdigest()


def decode_mono_float(path: Path, sr: int = ANALYSIS_SR, strict_xerror: bool = False) -> Tuple[np.ndarray, int]:
    """Decode any audio file (WAV/MP3/AAC) into mono float32 at `sr` via FFmpeg."""
    ffmpeg = shutil.which('ffmpeg') or 'ffmpeg'
    cmd = [ffmpeg, '-v', 'error']
    if strict_xerror:
        cmd.append('-xerror')
    cmd += ['-i', str(path), '-ac', '1', '-ar', str(sr), '-f', 'f32le', '-']
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 or (strict_xerror and r.stderr.strip()):
        raise ValueError(f'FFmpeg decode failed (rc={r.returncode}) for {path}: {r.stderr.decode("utf8", errors="replace").strip()[:200]}')
    y = np.frombuffer(r.stdout, dtype=np.float32)
    if len(y) == 0:
        raise ValueError(f'Decoded audio is empty: {path}')
    if not np.all(np.isfinite(y)):
        raise ValueError(f'Decoded audio contains non-finite samples: {path}')
    return y, sr


def _onset_envelopes(y: np.ndarray, sr: int = ANALYSIS_SR):
    f, t_frames, Z = stft(y, fs=sr, nperseg=NFFT, noverlap=NFFT - HOP, boundary='zeros')
    mag = np.abs(Z)
    log_mag = np.log1p(10.0 * mag)
    diff = np.maximum(0.0, np.diff(log_mag, axis=1, prepend=log_mag[:, :1]))

    sub_mask = (f >= 30.0) & (f <= 160.0)
    full_mask = (f >= 40.0) & (f <= 7000.0)
    env_full = diff[full_mask].mean(axis=0)
    env_sub = diff[sub_mask].mean(axis=0) if np.any(sub_mask) else env_full
    rms_energy = np.sqrt((mag ** 2).mean(axis=0) + 1e-12)

    def _norm(x):
        mx = float(np.percentile(x, 99.5)) if len(x) else 1.0
        return x / max(mx, 1e-6)

    return t_frames, _norm(env_full), _norm(env_sub), _norm(rms_energy)


def _estimate_tempo(env: np.ndarray, frame_rate: float, bpm_min: float = 75.0, bpm_max: float = 175.0):
    """Autocorrelation tempo estimator with explicit half/double tempo candidate scoring."""
    x = env - float(np.mean(env))
    if np.allclose(x, 0.0):
        return 120.0, 0.0, []
    n = len(x)
    nfft = 1 << int(math.ceil(math.log2(max(2, 2 * n))))
    ac = np.fft.irfft(np.abs(np.fft.rfft(x, n=nfft)) ** 2)[:n]
    ac = ac / max(float(ac[0]), 1e-9)

    lag_min = max(1, int(round(frame_rate * 60.0 / bpm_max)))
    lag_max = min(n - 1, int(round(frame_rate * 60.0 / bpm_min)))
    if lag_max <= lag_min:
        return 120.0, 0.0, []

    scores = []
    for lag in range(lag_min, lag_max + 1):
        # Harmonic comb score: fundamental + 2x + 4x period reinforcement
        s = ac[lag]
        if 2 * lag < n:
            s += 0.5 * ac[2 * lag]
        if 4 * lag < n:
            s += 0.25 * ac[4 * lag]
        bpm = 60.0 * frame_rate / lag
        # Gentle prior toward typical dance/phonk/storytelling range (95-150 BPM)
        prior = math.exp(-0.5 * ((math.log2(bpm / 124.0)) / 0.55) ** 2)
        scores.append((float(s * (0.75 + 0.25 * prior)), float(bpm), lag))

    scores.sort(key=lambda it: -it[0])
    best_score, best_bpm, best_lag = scores[0]
    med_score = float(np.median([s[0] for s in scores])) if scores else 0.0
    conf = max(0.0, min(1.0, (best_score - med_score) / max(abs(best_score) + 0.15, 0.25)))

    # Refine lag parabolically for sub-frame BPM accuracy
    if lag_min < best_lag < lag_max:
        y0, y1, y2 = ac[best_lag - 1], ac[best_lag], ac[best_lag + 1]
        denom = (y0 - 2 * y1 + y2)
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0
        delta = max(-0.5, min(0.5, delta))
        best_bpm = 60.0 * frame_rate / (best_lag + delta)

    candidates = [
        {'bpm': round(float(best_bpm), 2), 'relation': 'primary', 'confidence': round(float(conf), 3)},
        {'bpm': round(float(best_bpm) * 0.5, 2), 'relation': 'half_time'},
        {'bpm': round(float(best_bpm) * 2.0, 2), 'relation': 'double_time'},
    ]
    return round(float(best_bpm), 2), round(float(conf), 3), candidates


def detect_beats(env: np.ndarray, t_frames: np.ndarray, bpm: float, dur_s: float) -> List[float]:
    """Phase-locked dynamic beat tracking around detected BPM period."""
    period = 60.0 / max(bpm, 30.0)
    frame_rate = len(t_frames) / max(dur_s, 1e-3)
    # Find optimal phase offset in [0, period) maximizing onset energy on grid
    phases = np.linspace(0.0, period, 64, endpoint=False)
    best_ph, best_e = 0.0, -1.0
    for ph in phases:
        grid = np.arange(ph, dur_s, period)
        idx = np.clip((grid * frame_rate).astype(int), 0, len(env) - 1)
        e = float(env[idx].mean()) if len(idx) else 0.0
        if e > best_e:
            best_e, best_ph = e, float(ph)

    # Local peak snap within +/- 12% of period around each grid point
    win_frames = max(1, int(round(0.12 * period * frame_rate)))
    beats = []
    t_cur = best_ph
    while t_cur < dur_s - 0.02:
        c_idx = int(np.clip(round(t_cur * frame_rate), 0, len(env) - 1))
        lo = max(0, c_idx - win_frames)
        hi = min(len(env), c_idx + win_frames + 1)
        local_idx = lo + int(np.argmax(env[lo:hi]))
        bt = float(t_frames[local_idx]) if env[local_idx] > 0.12 else t_cur
        if not beats or bt - beats[-1] >= period * 0.55:
            beats.append(round(bt, 4))
        t_cur += period
    return beats


def detect_onset_candidates(env: np.ndarray, t_frames: np.ndarray, min_gap_s: float = 0.20, height: float = 0.32) -> List[Dict[str, Any]]:
    frame_rate = len(t_frames) / max(float(t_frames[-1]), 1e-3) if len(t_frames) > 1 else 86.0
    dist = max(1, int(round(min_gap_s * frame_rate)))
    peaks, props = find_peaks(env, distance=dist, height=height, prominence=0.14)
    out = []
    for p in peaks:
        out.append({'t_s': round(float(t_frames[p]), 4), 'strength': round(float(env[p]), 3)})
    return out


def estimate_music_sections(rms_env: np.ndarray, sub_env: np.ndarray, t_frames: np.ndarray, dur_s: float) -> List[Dict[str, Any]]:
    """Detect candidate energy/section transitions and bass-drop candidates using rolling 2-second contrast."""
    if len(t_frames) < 20:
        return [{'t_s': 0.0, 'label': 'section_0', 'energy': 0.5, 'kind': 'start'}]
    frame_rate = len(t_frames) / max(dur_s, 1e-3)
    win = max(8, int(round(2.0 * frame_rate)))
    sections = [{'t_s': 0.0, 'label': 'intro_or_start', 'energy': round(float(rms_env[:win].mean()), 3), 'kind': 'start'}]
    # Novelty jump between trailing and leading 2s windows
    step = max(4, int(round(0.5 * frame_rate)))
    last_t = 0.0
    idx_n = 1
    for i in range(win, len(rms_env) - win, step):
        before = float(rms_env[i - win:i].mean())
        after = float(rms_env[i:i + win].mean())
        sub_jump = float(sub_env[i:i + win].mean() - sub_env[i - win:i].mean())
        delta = after - before
        t_now = float(t_frames[i])
        if t_now - last_t >= 4.0 and abs(delta) >= 0.14:
            kind = 'energy_drop_candidate' if (delta > 0.16 and sub_jump > 0.08) else ('energy_rise' if delta > 0 else 'energy_dip')
            sections.append({
                't_s': round(t_now, 3),
                'label': f'section_{idx_n}',
                'energy': round(after, 3),
                'delta_energy': round(delta, 3),
                'kind': kind,
            })
            last_t = t_now
            idx_n += 1
    return sections


def map_beats_to_frames(beats_s: List[float], fps: int = 30) -> List[int]:
    return [int(round(float(t) * fps)) for t in beats_s]


def validate_beat_grid(beat_map: Dict[str, Any]) -> Tuple[bool, List[str]]:
    errs = []
    if not beat_map.get('duration_s') or beat_map['duration_s'] <= 0:
        errs.append('Invalid duration_s')
    beats = beat_map.get('beats_s') or []
    if not beats:
        errs.append('Empty beats_s')
    for i in range(1, len(beats)):
        if beats[i] <= beats[i - 1]:
            errs.append(f'Non-monotonic beat at index {i}: {beats[i]} <= {beats[i - 1]}')
            break
    frames = beat_map.get('beats_frame') or []
    if len(frames) != len(beats):
        errs.append('beats_frame length mismatch')
    return len(errs) == 0, errs


def analyze_track(
    path: Path,
    fps: int = 30,
    bpm_min: float = 75.0,
    bpm_max: float = 175.0,
    manual_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    p = Path(path)
    y, sr = decode_mono_float(p, ANALYSIS_SR)
    dur_s = round(len(y) / sr, 4)
    t_frames, env_full, env_sub, rms_env = _onset_envelopes(y, sr)
    frame_rate = len(t_frames) / max(dur_s, 1e-3)
    bpm, conf, cands = _estimate_tempo(env_full, frame_rate, bpm_min=bpm_min, bpm_max=bpm_max)

    grid_status = 'estimated_signal_grid'
    if manual_overrides and manual_overrides.get('bpm'):
        bpm = float(manual_overrides['bpm'])
        grid_status = 'manual_override_confirmed'

    beats_s = detect_beats(env_full, t_frames, bpm, dur_s)
    if manual_overrides and manual_overrides.get('beats_s'):
        beats_s = sorted(float(x) for x in manual_overrides['beats_s'])
        grid_status = 'manual_override_confirmed'

    strong_beats_s = [b for idx, b in enumerate(beats_s) if idx % 4 == 0]
    onsets = detect_onset_candidates(env_full, t_frames)
    sections = estimate_music_sections(rms_env, env_sub, t_frames, dur_s)

    # Compact 2 Hz energy curve for editorial envelopes
    curve_step = max(1, int(round(0.5 * frame_rate)))
    energy_curve = [
        {'t_s': round(float(t_frames[i]), 2), 'rms': round(float(rms_env[i]), 3), 'sub': round(float(env_sub[i]), 3)}
        for i in range(0, len(t_frames), curve_step)
    ]

    out = {
        'schema_version': '1.0',
        'algorithm_version': ALGO_VERSION,
        'source_file': p.name,
        'source_sha256': sha256_file(p),
        'sample_rate_analyzed': sr,
        'fps': int(fps),
        'duration_s': dur_s,
        'bpm': bpm,
        'tempo_confidence': conf,
        'tempo_candidates': cands,
        'grid_status': grid_status,
        'beat_count': len(beats_s),
        'beats_s': beats_s,
        'beats_frame': map_beats_to_frames(beats_s, fps=fps),
        'strong_beats_s': strong_beats_s,
        'strong_beats_frame': map_beats_to_frames(strong_beats_s, fps=fps),
        'onset_candidates': onsets[:120],
        'section_candidates': sections,
        'energy_curve': energy_curve,
    }
    ok, errs = validate_beat_grid(out)
    # Mark silence / very low confidence explicitly so consumers never invent beat snaps
    rms_peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if rms_peak < 1e-4:
        ok = False
        errs.append('Audio is silent')
        out['grid_status'] = 'silent_audio'
        out['low_confidence'] = True
    elif conf < 0.18 and grid_status != 'manual_override_confirmed':
        out['low_confidence'] = True
        out['grid_status'] = 'low_confidence_no_snap'
    else:
        out['low_confidence'] = False
    out['validation_ok'] = ok
    out['validation_errors'] = errs
    return out


def get_or_analyze_beatmap(
    audio_path: Path,
    beatmaps_dir: Path,
    fps: int = 30,
    bpm_min: float = 75.0,
    bpm_max: float = 175.0,
    manual_overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Path, bool]:
    """Load cached beatmap keyed by (source_sha256, ALGO_VERSION, fps) or analyze and save atomically."""
    import os
    p = Path(audio_path).resolve()
    sha = sha256_file(p)
    bdir = Path(beatmaps_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha256(f'{sha}:{ALGO_VERSION}:{int(fps)}:{bpm_min}:{bpm_max}'.encode('utf8')).hexdigest()[:20]
    cache_p = bdir / f'{sha[:16]}_{cache_key}.beatmap.json'
    if cache_p.is_file() and manual_overrides is None:
        try:
            cached = json.loads(cache_p.read_text(encoding='utf8'))
            if (
                cached.get('source_sha256') == sha
                and cached.get('algorithm_version') == ALGO_VERSION
                and int(cached.get('fps', 0)) == int(fps)
                and cached.get('validation_ok')
            ):
                return cached, cache_p, True
        except Exception:
            pass
    bm = analyze_track(p, fps=fps, bpm_min=bpm_min, bpm_max=bpm_max, manual_overrides=manual_overrides)
    bm['beatmap_cache_key'] = cache_key
    tmp = cache_p.with_suffix(f'.tmp.{os.getpid()}.json')
    tmp.write_text(json.dumps(bm, indent=1), encoding='utf8')
    os.replace(tmp, cache_p)
    return bm, cache_p, False


def project_beats_to_timeline(
    beat_map: Dict[str, Any],
    start_t: float,
    end_t: float,
    src_offset_s: float = 0.0,
    fps: int = 30,
) -> Dict[str, Any]:
    """Project source-file beat timestamps onto video timeline accounting for `src_offset_s` & loops."""
    dur_src = float(beat_map.get('duration_s') or 0.0)
    if dur_src <= 0.05 or end_t <= start_t:
        return {'beats_s': [], 'strong_beats_s': [], 'beats_frame': [], 'strong_beats_frame': []}
    src_beats = list(beat_map.get('beats_s') or [])
    src_strong = set(beat_map.get('strong_beats_s') or [])
    seg_dur = end_t - start_t
    out_b: List[float] = []
    out_s: List[float] = []
    # Walk source loops covering [src_offset_s, src_offset_s + seg_dur]
    loop_idx = 0
    while loop_idx * dur_src < src_offset_s + seg_dur + 0.05:
        base_src = loop_idx * dur_src
        for b in src_beats:
            pos_in_seg = (base_src + float(b)) - src_offset_s
            if -1e-4 <= pos_in_seg <= seg_dur + 1e-4:
                tl = round(start_t + max(0.0, pos_in_seg), 4)
                if not out_b or tl > out_b[-1] + 1e-3:
                    out_b.append(tl)
                    if b in src_strong:
                        out_s.append(tl)
        loop_idx += 1
    return {
        'beats_s': out_b,
        'strong_beats_s': out_s,
        'beats_frame': map_beats_to_frames(out_b, fps=fps),
        'strong_beats_frame': map_beats_to_frames(out_s, fps=fps),
    }


def export_markers_csv(beat_map: Dict[str, Any], out_csv: Path, extra_events: Optional[List[Dict[str, Any]]] = None):
    rows = []
    fps = int(beat_map.get('fps', 30))
    strong_set = set(beat_map.get('strong_beats_frame') or [])
    for idx, (ts, fr) in enumerate(zip(beat_map.get('beats_s') or [], beat_map.get('beats_frame') or [])):
        rows.append({
            'marker_id': f'BEAT-{idx + 1:03d}',
            'kind': 'strong_beat' if fr in strong_set else 'beat',
            'time_s': round(float(ts), 4),
            'frame': int(fr),
            'fps': fps,
            'label': f'Bar {(idx // 4) + 1}.{(idx % 4) + 1}',
        })
    for sec in beat_map.get('section_candidates') or []:
        rows.append({
            'marker_id': f'SEC-{sec["label"]}',
            'kind': sec.get('kind', 'section'),
            'time_s': round(float(sec['t_s']), 4),
            'frame': int(round(float(sec['t_s']) * fps)),
            'fps': fps,
            'label': f'{sec["label"]} (E={sec.get("energy")})',
        })
    for ev in (extra_events or []):
        ts = float(ev.get('time_s', 0.0))
        rows.append({
            'marker_id': str(ev.get('id', 'EVT')),
            'kind': str(ev.get('kind', 'story_event')),
            'time_s': round(ts, 4),
            'frame': int(round(ts * fps)),
            'fps': fps,
            'label': str(ev.get('label', '')),
        })
    rows.sort(key=lambda r: (r['time_s'], r['kind']))
    p = Path(out_csv)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['marker_id', 'kind', 'time_s', 'frame', 'fps', 'label'])
        w.writeheader()
        w.writerows(rows)
    return p


def snap_accent_with_constraints(
    event_t: float,
    beats_s: List[float],
    fps: int = 30,
    max_shift_frames: int = 2,
    protected_intervals: Optional[List[Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    """Soft-snap a visual/accent timestamp toward the nearest strong beat within +/- `max_shift_frames`
    WITHOUT ever violating protected dialogue/countdown intervals."""
    max_shift_s = max_shift_frames / float(fps)
    if not beats_s:
        return {'orig_t': round(event_t, 4), 'final_t': round(event_t, 4), 'shift_frames': 0, 'snapped': False, 'reason': 'no_beats'}
    nearest = min(beats_s, key=lambda b: abs(b - event_t))
    diff_s = nearest - event_t
    if abs(diff_s) > max_shift_s + 1e-6:
        return {
            'orig_t': round(event_t, 4), 'final_t': round(event_t, 4),
            'nearest_beat_s': round(nearest, 4), 'offset_frames': round(diff_s * fps, 2),
            'shift_frames': 0, 'snapped': False, 'reason': 'outside_tolerance',
        }
    for lo, hi in (protected_intervals or []):
        if (lo <= event_t <= hi) or (lo <= nearest <= hi):
            return {
                'orig_t': round(event_t, 4), 'final_t': round(event_t, 4),
                'nearest_beat_s': round(nearest, 4), 'shift_frames': 0,
                'snapped': False, 'reason': 'protected_interval',
            }
    return {
        'orig_t': round(event_t, 4), 'final_t': round(nearest, 4),
        'nearest_beat_s': round(nearest, 4), 'offset_frames': 0.0,
        'shift_frames': int(round(diff_s * fps)), 'snapped': True, 'reason': 'aligned_within_tolerance',
    }
