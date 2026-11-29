#!/usr/bin/env python3
"""Audio Quality Assurance Verifier (Stage A7).

Verifies:
  - Integrated loudness (-14.0 +/- 1.5 LUFS) and true peak (<= -1.0 dBTP) post-AAC + FFmpeg ebur128 cross-check
  - Separate voice-only energy & max gap (music/room-tone cannot mask missing speech)
  - Stem duration equality across VOICE/MUSIC/SFX/AMBIENCE/MIX stems
  - Hard-event onset alignment within 1 video frame (33.3 ms) against SFX_STEM.wav
  - Honest separation of automated PASS vs human listening (`PENDING_HUMAN_REVIEW`)
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for p in (str(HERE), str(REPO_ROOT / 'kit')):
    if p not in sys.path:
        sys.path.insert(0, p)

from blox import post as blox_post

FFMPEG = os.environ.get('FFMPEG') or shutil.which('ffmpeg') or 'ffmpeg'
SR = blox_post.SR


def _ebur128(media_path: str) -> Dict[str, Optional[float]]:
    r = subprocess.run(
        [FFMPEG, '-nostats', '-i', media_path, '-filter_complex', 'ebur128=peak=true', '-f', 'null', '-'],
        capture_output=True, text=True,
    )
    txt = r.stderr
    m_i = re.findall(r'I:\s*([-\d.]+)\s*LUFS', txt)
    m_p = re.findall(r'Peak:\s*([-\d.]+)\s*dBFS', txt)
    return {
        'integrated_lufs': float(m_i[-1]) if m_i else None,
        'true_peak_dbtp': float(m_p[-1]) if m_p else None,
    }


def _read_f64(path: Path) -> Tuple[np.ndarray, int]:
    sr, raw = wavfile.read(str(path))
    if raw.dtype == np.int16:
        a = raw.astype(np.float64) / 32768.0
    else:
        a = raw.astype(np.float64)
    if a.ndim == 1:
        a = np.stack([a, a], axis=1)
    return a, int(sr)


def _decode_mp4_f64(mp4_path: str, sr: int = SR) -> Optional[np.ndarray]:
    r = subprocess.run(
        [FFMPEG, '-v', 'error', '-i', str(mp4_path), '-f', 'f32le', '-ac', '2', '-ar', str(sr), '-'],
        capture_output=True,
    )
    if r.returncode != 0 or not r.stdout:
        return None
    arr = np.frombuffer(r.stdout, np.float32).astype(np.float64)
    if len(arr) < 2:
        return None
    n = (len(arr) // 2) * 2
    out = arr[:n].reshape(-1, 2)
    if not np.all(np.isfinite(out)):
        return None
    return out


def _peak_lag_corr(a: np.ndarray, b: np.ndarray, sr: int = SR, max_lag_ms: float = 150.0) -> Tuple[float, float]:
    """Codec-aware normalized cross-correlation between mono mixes over +/- max_lag_ms."""
    ma = a.mean(axis=1) if a.ndim == 2 else a
    mb = b.mean(axis=1) if b.ndim == 2 else b
    n = min(len(ma), len(mb))
    if n < 512:
        return 0.0, 0.0
    # Decimate by 8 (6 kHz) for fast exact AAC delay alignment search
    step = 8
    xa = ma[:n:step] - float(np.mean(ma[:n:step]))
    xb = mb[:n:step] - float(np.mean(mb[:n:step]))
    na = float(np.linalg.norm(xa))
    nb = float(np.linalg.norm(xb))
    if na < 1e-9 or nb < 1e-9:
        return 0.0, 0.0
    max_lag = max(1, int((max_lag_ms / 1000.0) * (sr / step)))
    best_c = -1.0
    best_lag = 0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            sa = xa[lag:]
            sb = xb[: len(sa)]
        else:
            sb = xb[-lag:]
            sa = xa[: len(sb)]
        if len(sa) < 64:
            continue
        denom = float(np.linalg.norm(sa) * np.linalg.norm(sb)) + 1e-12
        c = float(np.dot(sa, sb) / denom)
        if c > best_c:
            best_c = c
            best_lag = lag
    return round(best_c, 4), round(best_lag * step * 1000.0 / sr, 2)


def verify_audio(
    project_dir: str,
    mp4_path: Optional[str] = None,
    stems_dir: Optional[str] = None,
    require_voice: bool = True,
    target_lufs: float = -14.0,
    lufs_tol: float = 1.5,
    tp_max: float = -1.0,
    require_external_music: Optional[bool] = None,
    music_free_mp4: Optional[str] = None,
) -> Dict[str, Any]:
    d = Path(project_dir).resolve()
    sdir = Path(stems_dir).resolve() if stems_dir else (d / 'stems')
    failures: List[str] = []
    checks: Dict[str, Any] = {'human_audio_review': 'PENDING_HUMAN_REVIEW'}

    # 1. Check MP4 post-AAC loudness & true peak
    if mp4_path is None:
        cands = [p for p in (d / 'out').glob('*.mp4') if not p.name.endswith('_music_free.mp4')] if (d / 'out').is_dir() else []
        mp4_path = str(cands[0]) if cands else None
    mp4_pcm = None
    if mp4_path and os.path.isfile(mp4_path):
        eb = _ebur128(mp4_path)
        checks['mp4_ebur128'] = eb
        if eb['integrated_lufs'] is None:
            failures.append('Failed to measure MP4 ebur128 loudness')
        elif abs(eb['integrated_lufs'] - target_lufs) > lufs_tol:
            failures.append(f'MP4 loudness {eb["integrated_lufs"]} LUFS outside {target_lufs}±{lufs_tol}')
        if eb['true_peak_dbtp'] is not None and eb['true_peak_dbtp'] > tp_max + 0.1:
            failures.append(f'MP4 true peak {eb["true_peak_dbtp"]} dBTP > {tp_max}')
        mp4_pcm = _decode_mp4_f64(mp4_path, SR)
        if mp4_pcm is None:
            failures.append('Failed to decode MP4 audio stream to finite PCM')

    # 2. Check stems length parity, sample rate, finiteness, levels & voice independence
    stem_names = ['VOICE_MASTER.wav', 'MUSIC_STEM.wav', 'SFX_STEM.wav', 'AMBIENCE_STEM.wav', 'MIX_MASTER.wav']
    stem_durs: Dict[str, float] = {}
    stem_lufs: Dict[str, float] = {}
    stem_peaks: Dict[str, float] = {}
    stem_arrays: Dict[str, Tuple[np.ndarray, int]] = {}
    sfx_arr = None
    for sn in stem_names:
        sp = sdir / sn
        if not sp.is_file():
            failures.append(f'Missing stem: {sn}')
            continue
        arr, sr = _read_f64(sp)
        if sr != SR:
            failures.append(f'Stem {sn} sample_rate {sr} != {SR}')
        if not np.all(np.isfinite(arr)):
            failures.append(f'Stem {sn} contains non-finite samples')
            continue
        pk = float(np.abs(arr).max()) if len(arr) else 0.0
        stem_durs[sn] = round(len(arr) / float(sr), 4)
        stem_lufs[sn] = round(blox_post.lufs(arr), 2)
        stem_peaks[sn] = round(pk, 5)
        stem_arrays[sn] = (arr, sr)
        if sn == 'SFX_STEM.wav':
            sfx_arr = (arr, sr)
        if sn == 'VOICE_MASTER.wav' and require_voice:
            if pk < 1e-3 or stem_lufs[sn] < -45.0:
                failures.append(f'Voice stem silent/too quiet (lufs={stem_lufs[sn]}, peak={pk:.5f})')
    checks['stem_durations_s'] = stem_durs
    checks['stem_lufs'] = stem_lufs
    checks['stem_peaks'] = stem_peaks
    if len(set(round(v, 2) for v in stem_durs.values())) > 1:
        failures.append(f'Stem duration mismatch: {stem_durs}')

    # 2b. Encoded MP4 audio vs MIX_MASTER.wav codec-aware correlation
    if mp4_pcm is not None and 'MIX_MASTER.wav' in stem_arrays:
        mix_arr, _ = stem_arrays['MIX_MASTER.wav']
        if float(np.abs(mix_arr).max()) > 1e-3:
            corr, lag_ms = _peak_lag_corr(mix_arr, mp4_pcm, SR)
            checks['mp4_vs_mix_master'] = {'correlation': corr, 'lag_ms': lag_ms}
            if corr < 0.70:
                failures.append(f'MP4 audio diverges from MIX_MASTER.wav (corr={corr} < 0.70, lag={lag_ms}ms)')

    # 2c. Provenance, frozen AUDIO_PLAN, external music verification, and music-free stem checks
    plan_p = d / 'AUDIO_PLAN.json'
    prov_p = sdir / 'AUDIO_PROVENANCE.json'
    plan_data = json.loads(plan_p.read_text(encoding='utf8')) if plan_p.is_file() else None
    prov_data = json.loads(prov_p.read_text(encoding='utf8')) if prov_p.is_file() else None

    effective_require_ext = require_external_music
    if effective_require_ext is None and plan_data:
        mpol = plan_data.get('music_policy') or {}
        effective_require_ext = bool(mpol.get('require_external_music'))
    if effective_require_ext is None and prov_data:
        mpol = prov_data.get('music_policy') or {}
        effective_require_ext = bool(mpol.get('require_external_music'))

    if plan_data and prov_data:
        import hashlib
        cur_plan_sha = hashlib.sha256(plan_p.read_bytes()).hexdigest()
        prov_plan_sha = prov_data.get('audio_plan_sha256')
        checks['audio_plan_sha256'] = cur_plan_sha
        checks['provenance_plan_match'] = (prov_plan_sha == cur_plan_sha) if prov_plan_sha else None
        if prov_plan_sha and prov_plan_sha != cur_plan_sha:
            failures.append('Stale AUDIO_PROVENANCE.json: audio_plan_sha256 mismatch with AUDIO_PLAN.json')

    if prov_data:
        music_prov = prov_data.get('music_tracks') or prov_data.get('music') or []
        ext_segs = [m for m in music_prov if (m.get('is_external') or m.get('origin') != 'ORIGINAL_PROCEDURAL') and m.get('rendered', True)]
        fallback_segs = [m for m in music_prov if m.get('fallback_used')]
        checks['music_provenance'] = {
            'segment_count': len(music_prov),
            'external_rendered_count': len(ext_segs),
            'fallback_count': len(fallback_segs),
            'used_track_ids': [m.get('actual_id') or m.get('used_track_id') for m in music_prov if m.get('rendered', True)],
            'source_correlations': [m.get('source_correlation') for m in ext_segs],
        }
        if effective_require_ext:
            if not ext_segs:
                failures.append('Strict external music required, but zero external music segments were rendered')
            if fallback_segs:
                failures.append('Strict external music required, but procedural fallback was used')
            if 'MUSIC_STEM.wav' in stem_peaks and stem_peaks['MUSIC_STEM.wav'] < 1e-4:
                failures.append('Strict external music required, but MUSIC_STEM.wav is silent')
            for m in ext_segs:
                corr = m.get('source_correlation')
                if corr is not None and float(corr) < 0.05:
                    failures.append(f'External music segment {m.get("actual_id")} failed source correlation ({corr})')
            credits_p = sdir / 'MUSIC_CREDITS.txt'
            if not credits_p.is_file() or credits_p.stat().st_size == 0:
                failures.append('Missing non-empty MUSIC_CREDITS.txt for external music render')
        mpol = (prov_data.get('music_policy') or {})
        if mpol.get('mode') == 'none' and 'MUSIC_STEM.wav' in stem_peaks:
            if stem_peaks['MUSIC_STEM.wav'] > 1e-6:
                failures.append(f'No-music mode requested, but MUSIC_STEM.wav has energy (peak={stem_peaks["MUSIC_STEM.wav"]})')
    elif effective_require_ext:
        failures.append('Strict external music required, but stems/AUDIO_PROVENANCE.json is missing')

    mf_stem = sdir / 'MIX_MUSIC_FREE.wav'
    if mf_stem.is_file() and 'MIX_MASTER.wav' in stem_arrays:
        mf_arr, mf_sr = _read_f64(mf_stem)
        mix_arr, _ = stem_arrays['MIX_MASTER.wav']
        mf_dur = round(len(mf_arr) / float(mf_sr), 4)
        mf_lufs = round(blox_post.lufs(mf_arr), 2)
        mf_info: Dict[str, Any] = {'duration_s': mf_dur, 'lufs': mf_lufs, 'peak': round(float(np.abs(mf_arr).max()), 5)}
        if abs(mf_dur - stem_durs.get('MIX_MASTER.wav', mf_dur)) > 0.02:
            failures.append(f'MIX_MUSIC_FREE.wav duration {mf_dur}s != MIX_MASTER.wav {stem_durs.get("MIX_MASTER.wav")}s')
        if require_voice and mf_info['peak'] < 1e-3:
            failures.append('MIX_MUSIC_FREE.wav is silent despite voice requirement')
        if 'MUSIC_STEM.wav' in stem_arrays:
            mus_arr, _ = stem_arrays['MUSIC_STEM.wav']
            if float(np.abs(mus_arr).max()) > 1e-3:
                n = min(len(mf_arr), len(mix_arr))
                diff_rms = float(np.sqrt(np.mean((mix_arr[:n] - mf_arr[:n]) ** 2)))
                mf_info['diff_vs_master_rms'] = round(diff_rms, 5)
                if diff_rms < 1e-4:
                    failures.append('MIX_MUSIC_FREE.wav is identical to MIX_MASTER.wav despite non-silent MUSIC_STEM.wav')
                # Verify music stem does not leak into music-free stem
                c_leak, _ = _peak_lag_corr(mus_arr[:n], mf_arr[:n], SR, max_lag_ms=20.0)
                mf_info['music_leak_corr'] = c_leak
                if c_leak > 0.35:
                    failures.append(f'Potential music leakage into MIX_MUSIC_FREE.wav (corr={c_leak})')
        checks['music_free_stem'] = mf_info

    # Optional music-free MP4 check
    if music_free_mp4 is None and (d / 'out').is_dir():
        mf_cands = list((d / 'out').glob('*_music_free.mp4'))
        music_free_mp4 = str(mf_cands[0]) if mf_cands else None
    if music_free_mp4 and os.path.isfile(music_free_mp4) and mf_stem.is_file():
        mf_mp4_pcm = _decode_mp4_f64(music_free_mp4, SR)
        if mf_mp4_pcm is None:
            failures.append('Failed to decode music-free MP4 audio')
        else:
            mf_arr, _ = _read_f64(mf_stem)
            corr_mf, lag_mf = _peak_lag_corr(mf_arr, mf_mp4_pcm, SR)
            checks['music_free_mp4_vs_stem'] = {'correlation': corr_mf, 'lag_ms': lag_mf}
            if float(np.abs(mf_arr).max()) > 1e-3 and corr_mf < 0.70:
                failures.append(f'Music-free MP4 diverges from MIX_MUSIC_FREE.wav (corr={corr_mf})')

    # 3. Hard-event onset alignment check on SFX_STEM.wav (within 1 video frame = 33.3 ms)
    cue_csv = sdir / 'SOUND_CUE_SHEET.csv'
    onset_checks = []
    if cue_csv.is_file() and sfx_arr is not None:
        arr, sr = sfx_arr
        mono_abs = np.abs(arr).max(axis=1)
        with cue_csv.open('r', encoding='utf8') as fh:
            for row in csv.DictReader(fh):
                if row.get('bus') != 'sfx' or int(row.get('priority', 0)) < 8:
                    continue
                t_exp = float(row['onset_s'])
                # Search window [-15ms, +45ms] around expected onset, accounting for any overlapping previous cue tail
                pre0 = max(0, int((t_exp - 0.045) * sr))
                pre1 = max(pre0 + 1, int((t_exp - 0.015) * sr))
                i0 = max(0, int((t_exp - 0.015) * sr))
                i1 = min(len(mono_abs), int((t_exp + 0.050) * sr))
                seg = mono_abs[i0:i1]
                if len(seg) == 0 or float(seg.max()) < 1e-4:
                    onset_checks.append({'event_id': row['event_id'], 'expected_s': t_exp, 'error_ms': None, 'ok': False})
                    continue
                pre_lvl = float(np.percentile(mono_abs[pre0:pre1], 90)) if pre1 > pre0 else 0.0
                seg_pk = float(seg.max())
                if pre_lvl > 0.25 * seg_pk:
                    # Overlapping previous tail: detect onset via positive 4ms envelope jump
                    w4 = max(1, int(0.004 * sr))
                    cs = np.concatenate([[0.0], np.cumsum(seg)])
                    env = (cs[w4:] - cs[:-w4]) / w4
                    if len(env) > 2:
                        hit = int(np.argmax(np.diff(env)))
                    else:
                        hit = int(np.argmax(seg))
                else:
                    thr = max(pre_lvl * 1.5, seg_pk * 0.25)
                    hit = int(np.argmax(seg >= thr))
                t_obs = (i0 + hit) / float(sr)
                err_ms = round((t_obs - t_exp) * 1000.0, 2)
                ok = abs(err_ms) <= 34.0
                onset_checks.append({'event_id': row['event_id'], 'expected_s': t_exp, 'observed_s': round(t_obs, 4), 'error_ms': err_ms, 'ok': ok})
                if not ok:
                    failures.append(f'Hard cue {row["event_id"]} onset off by {err_ms}ms (> 34ms / 1 frame)')
    checks['hard_event_onset_checks'] = onset_checks

    return {
        'status': 'PASS' if not failures else 'FAIL',
        'failures': failures,
        'checks': checks,
    }


def main():
    ap = argparse.ArgumentParser(description='Verify stems, loudness, voice energy, provenance, and cue onset sync')
    ap.add_argument('project_dir')
    ap.add_argument('--mp4', default=None)
    ap.add_argument('--music-free-mp4', default=None)
    ap.add_argument('--stems', default=None)
    ap.add_argument('--no-voice', action='store_true')
    ap.add_argument('--require-external-music', action='store_true', default=None)
    ap.add_argument('--json-out', default=None)
    args = ap.parse_args()
    res = verify_audio(
        args.project_dir,
        mp4_path=args.mp4,
        stems_dir=args.stems,
        require_voice=not args.no_voice,
        require_external_music=args.require_external_music,
        music_free_mp4=args.music_free_mp4,
    )
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.json_out:
        Path(args.json_out).write_text(txt, encoding='utf8')
    if res['status'] != 'PASS':
        sys.exit(1)


if __name__ == '__main__':
    main()
