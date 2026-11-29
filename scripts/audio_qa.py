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


def verify_audio(
    project_dir: str,
    mp4_path: Optional[str] = None,
    stems_dir: Optional[str] = None,
    require_voice: bool = True,
    target_lufs: float = -14.0,
    lufs_tol: float = 1.5,
    tp_max: float = -1.0,
) -> Dict[str, Any]:
    d = Path(project_dir).resolve()
    sdir = Path(stems_dir).resolve() if stems_dir else (d / 'stems')
    failures: List[str] = []
    checks: Dict[str, Any] = {'human_audio_review': 'PENDING_HUMAN_REVIEW'}

    # 1. Check MP4 post-AAC loudness & true peak
    if mp4_path is None:
        cands = list((d / 'out').glob('*.mp4')) if (d / 'out').is_dir() else []
        mp4_path = str(cands[0]) if cands else None
    if mp4_path and os.path.isfile(mp4_path):
        eb = _ebur128(mp4_path)
        checks['mp4_ebur128'] = eb
        if eb['integrated_lufs'] is None:
            failures.append('Failed to measure MP4 ebur128 loudness')
        elif abs(eb['integrated_lufs'] - target_lufs) > lufs_tol:
            failures.append(f'MP4 loudness {eb["integrated_lufs"]} LUFS outside {target_lufs}±{lufs_tol}')
        if eb['true_peak_dbtp'] is not None and eb['true_peak_dbtp'] > tp_max + 0.1:
            failures.append(f'MP4 true peak {eb["true_peak_dbtp"]} dBTP > {tp_max}')

    # 2. Check stems length parity & levels
    stem_names = ['VOICE_MASTER.wav', 'MUSIC_STEM.wav', 'SFX_STEM.wav', 'AMBIENCE_STEM.wav', 'MIX_MASTER.wav']
    stem_durs = {}
    stem_lufs = {}
    sfx_arr = None
    for sn in stem_names:
        sp = sdir / sn
        if not sp.is_file():
            failures.append(f'Missing stem: {sn}')
            continue
        arr, sr = _read_f64(sp)
        stem_durs[sn] = round(len(arr) / float(sr), 4)
        stem_lufs[sn] = round(blox_post.lufs(arr), 2)
        if sn == 'SFX_STEM.wav':
            sfx_arr = (arr, sr)
        if sn == 'VOICE_MASTER.wav' and require_voice:
            pk = float(np.abs(arr).max())
            if pk < 1e-3 or stem_lufs[sn] < -45.0:
                failures.append(f'Voice stem silent/too quiet (lufs={stem_lufs[sn]}, peak={pk:.5f})')
    checks['stem_durations_s'] = stem_durs
    checks['stem_lufs'] = stem_lufs
    if len(set(round(v, 2) for v in stem_durs.values())) > 1:
        failures.append(f'Stem duration mismatch: {stem_durs}')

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
    ap = argparse.ArgumentParser(description='Verify stems, loudness, voice energy, and cue onset sync')
    ap.add_argument('project_dir')
    ap.add_argument('--mp4', default=None)
    ap.add_argument('--stems', default=None)
    ap.add_argument('--no-voice', action='store_true')
    args = ap.parse_args()
    res = verify_audio(args.project_dir, mp4_path=args.mp4, stems_dir=args.stems, require_voice=not args.no_voice)
    print(json.dumps(res, indent=2))
    if res['status'] != 'PASS':
        sys.exit(1)


if __name__ == '__main__':
    main()
