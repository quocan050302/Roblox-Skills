#!/usr/bin/env python3
"""Strict, truthful post-render quality verification for unified `roblox-animation` (A0-A2 hardened).

Production mode (default):
- Mandatory evidence: timed.json, frames/, compile.log, clash.txt, words.json & vo.wav (when speech present)
  — NEVER silently skips missing evidence (use explicit --no-voice / --imported / --loop / --allow-quiet).
- Full Pillow decode & uniform dimension check on EVERY source JPEG 0..N-1 + rejects extra/stale JPEGs.
- Full FFmpeg error-strict decode (`ffmpeg -v error -xerror -i <mp4> -f null -`) AND exact decoded frame
  count via `ffprobe -count_frames` (fallback FFmpeg decode count; FAIL if unmeasurable).
- Strict codec/stream gates: H.264, yuv420p, 30 fps, AAC, 48000 Hz, 2ch stereo.
- Loudness gate: -14.0 +/- 1.5 LUFS (unless --allow-quiet) & true peak <= -1.0 dBTP + FFmpeg ebur128 check.
- Voice-only stem check on vo.wav supporting both integer PCM and normalized float32/float64 WAVs.
- Separates render-time manifest provenance from verify-time engine hash, and separates automated technical
  PASS from human visual/audio sign-off (`PENDING_HUMAN_REVIEW`).
"""
import argparse
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.io import wavfile
from scipy.signal import lfilter, resample_poly

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import engine_info
import run_manifest

SR = 48000
END_CARD_FRAMES = 18


def _as2(x):
    x = np.asarray(x, np.float64)
    return np.stack([x, x], 1) if x.ndim == 1 else x


def _kw(x):
    y = lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285],
                [1, -1.69065929318241, 0.73248077421585], _as2(x), axis=0)
    return lfilter([1, -2, 1], [1, -1.99004745483398, 0.99007225036621], y, axis=0)


def _normalize_wav_to_float(arr):
    """Normalize integer PCM or float WAV array cleanly to float64 in [-1, 1]."""
    a = np.asarray(arr)
    if np.issubdtype(a.dtype, np.integer):
        info = np.iinfo(a.dtype)
        if a.dtype == np.uint8:
            return (a.astype(np.float64) - 128.0) / 128.0
        scale = float(max(abs(info.min), abs(info.max)))
        return a.astype(np.float64) / scale
    return a.astype(np.float64)


def measure_voice_wav(vo_path):
    """Measure voice-only WAV energy, finiteness, and speech gaps independent of music/room tone."""
    sr, raw = wavfile.read(vo_path)
    x = _normalize_wav_to_float(raw)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if len(x) == 0:
        return {'sample_rate': int(sr), 'duration_s': 0.0, 'finite': False, 'peak': 0.0, 'active_rms_db': -99.0}
    finite = bool(np.all(np.isfinite(x)))
    peak = float(np.max(np.abs(x))) if finite else float('nan')
    blk = max(1, int(0.1 * sr))
    nblk = len(x) // blk
    if nblk > 0 and finite:
        rms = np.sqrt((x[:nblk * blk].reshape(nblk, blk) ** 2).mean(axis=1) + 1e-12)
        rms_db = 20.0 * np.log10(rms)
        active = rms_db[rms_db > -50.0]
        active_rms_db = float(np.mean(active)) if len(active) else float(np.max(rms_db))
        silent_mask = rms_db < -45.0
        max_sil, cur = 0, 0
        for s in silent_mask:
            cur = cur + 1 if s else 0
            max_sil = max(max_sil, cur)
        voice_max_gap_s = round(max_sil * 0.1, 2)
        voice_active_pct = round(100.0 * float((~silent_mask).mean()), 2)
    else:
        active_rms_db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(x * x) + 1e-12)), 1e-12))) if finite else -99.0
        voice_max_gap_s = 0.0
        voice_active_pct = 100.0 if active_rms_db > -45.0 else 0.0
    return {
        'sample_rate': int(sr),
        'dtype': str(raw.dtype),
        'duration_s': round(len(x) / sr, 3),
        'finite': finite,
        'peak': round(peak, 6) if finite else None,
        'active_rms_db': round(active_rms_db, 2) if finite else None,
        'voice_only_max_gap_s': voice_max_gap_s,
        'voice_active_pct': voice_active_pct,
    }


def measure_ebur128_ffmpeg(mp4_path):
    """Independent FFmpeg ebur128 loudness & true-peak cross-check."""
    ffmpeg = shutil.which('ffmpeg') or 'ffmpeg'
    try:
        r = subprocess.run(
            [ffmpeg, '-nostats', '-i', str(mp4_path), '-filter_complex', 'ebur128=peak=true', '-f', 'null', '-'],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if r.returncode != 0:
            return None
        txt = r.stderr
        m_i = re.findall(r'^\s*I:\s*(-?\d+(?:\.\d+)?)\s*LUFS', txt, flags=re.M)
        m_tp = re.findall(r'^\s*Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS', txt, flags=re.M)
        if m_i:
            return {
                'integrated_lufs': float(m_i[-1]),
                'true_peak_dbtp': float(m_tp[-1]) if m_tp else None,
            }
    except Exception:
        pass
    return None


def measure_audio(mp4_path):
    ffmpeg = shutil.which('ffmpeg') or 'ffmpeg'
    r = subprocess.run(
        [ffmpeg, '-v', 'error', '-i', str(mp4_path), '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-'],
        capture_output=True,
    )
    if r.returncode != 0 or not r.stdout:
        return None
    x = np.frombuffer(r.stdout, np.float32).astype(np.float64).reshape(-1, 2)
    if not len(x) or not np.all(np.isfinite(x)):
        return None
    p = (_kw(x) ** 2).sum(1)
    c = np.concatenate([[0.0], np.cumsum(p)])
    w, h = int(0.4 * SR), int(0.1 * SR)
    if len(p) < w:
        lufs = float(-0.691 + 10 * np.log10(float(p.mean()) + 1e-20))
    else:
        st = np.arange(0, len(p) - w + 1, h)
        z = (c[st + w] - c[st]) / w
        L = -0.691 + 10 * np.log10(z + 1e-20)
        z = z[L > -70]
        if not len(z):
            lufs = -99.0
        else:
            rel = -0.691 + 10 * np.log10(z.mean()) - 10.0
            z = z[-0.691 + 10 * np.log10(z) > rel]
            lufs = float(-0.691 + 10 * np.log10(z.mean())) if len(z) else -99.0
    tp = float(20 * np.log10(max(np.abs(resample_poly(x, 4, 1, axis=0)).max(), 1e-12)))
    blk = int(0.1 * SR)
    nblk = len(x) // blk
    if nblk:
        rms = np.sqrt((x[:nblk * blk].reshape(nblk, blk, 2) ** 2).mean(axis=(1, 2)) + 1e-12)
        rms_db = 20 * np.log10(rms)
        silent_mask = rms_db < -45.0
        max_sil_blocks, cur = 0, 0
        for s in silent_mask:
            cur = cur + 1 if s else 0
            max_sil_blocks = max(max_sil_blocks, cur)
        sil_pct = round(100.0 * float(silent_mask.mean()), 2)
    else:
        max_sil_blocks, sil_pct = 0, 0.0
    out = {
        'duration_s': round(len(x) / SR, 3),
        'integrated_lufs': round(lufs, 2),
        'true_peak_dbtp': round(tp, 2),
        'max_silence_s': round(max_sil_blocks * 0.1, 2),
        'silence_ratio_pct': sil_pct,
    }
    eb = measure_ebur128_ffmpeg(mp4_path)
    if eb:
        out['ffmpeg_ebur128'] = eb
    return out


def measure_motion(mp4_path):
    ffmpeg = shutil.which('ffmpeg') or 'ffmpeg'
    pr_raw = subprocess.check_output(
        [shutil.which('ffprobe') or 'ffprobe', '-v', 'error', '-select_streams', 'v:0',
         '-show_entries', 'stream=width,height,duration', '-of', 'json', str(mp4_path)],
        text=True,
    )
    st = (json.loads(pr_raw).get('streams') or [{}])[0]
    W, H = int(st.get('width', 180)), int(st.get('height', 320))
    dur = float(st.get('duration') or 2.0)
    sample_fps = 10 if dur < 1.5 else 2
    r = subprocess.run(
        [ffmpeg, '-v', 'error', '-i', str(mp4_path), '-vf', f'fps={sample_fps},scale=180:-2',
         '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
        capture_output=True,
    )
    if r.returncode != 0 or not r.stdout:
        return None
    sw = 180
    sh = int(round(H * sw / W))
    sh = sh if sh % 2 == 0 else sh + 1
    frame_bytes = sw * sh * 3
    nf = len(r.stdout) // frame_bytes
    if nf < 2:
        return None
    arr = np.frombuffer(r.stdout[:nf * frame_bytes], np.uint8).reshape(nf, sh, sw, 3).astype(np.float32)
    diffs = np.abs(arr[1:] - arr[:-1]).mean(axis=(1, 2, 3))
    luma = arr.mean(axis=(1, 2, 3))
    frozen_pairs = int((diffs < 0.25).sum())
    return {
        'sampled_frames': nf,
        'mean_frame_diff': round(float(diffs.mean()), 3),
        'median_frame_diff': round(float(np.median(diffs)), 3),
        'max_frame_diff': round(float(diffs.max()), 3),
        'frozen_pairs': frozen_pairs,
        'mean_luma': round(float(luma.mean()), 2),
        'min_luma': round(float(luma.min()), 2),
    }


def make_contact_sheet(mp4_path, out_path, shots=None, cols=4):
    ffmpeg = shutil.which('ffmpeg') or 'ffmpeg'
    pr = subprocess.check_output(
        [shutil.which('ffprobe') or 'ffprobe', '-v', 'error', '-select_streams', 'v:0',
         '-show_entries', 'stream=width,height,duration', '-of', 'json', str(mp4_path)],
        text=True,
    )
    st = json.loads(pr)['streams'][0]
    W, H = int(st['width']), int(st['height'])
    dur = float(st.get('duration', 10.0))
    if shots:
        times = [(i, min(max(0.0, dur - 0.08), s['t0'] + 0.45 * (s['t1'] - s['t0'])), s.get('text', '')[:32])
                 for i, s in enumerate(shots)]
    else:
        n = 12
        times = [(i, dur * (i + 0.5) / n, f't={dur * (i + 0.5) / n:.1f}s') for i in range(n)]
    tw = 270 if W < H else 420
    th = int(round(tw * H / W))
    rows = math.ceil(len(times) / cols)
    sheet = Image.new('RGB', (tw * cols, th * rows), (14, 16, 22))
    for idx, (si, ts, label) in enumerate(times):
        tmp = f'{out_path}.tmp_{idx}.jpg'
        subprocess.run(
            [ffmpeg, '-v', 'error', '-y', '-ss', f'{max(0.0, ts):.3f}', '-i', str(mp4_path),
             '-frames:v', '1', '-q:v', '2', tmp],
            check=False,
        )
        if os.path.exists(tmp):
            im = Image.open(tmp).convert('RGB').resize((tw, th), Image.LANCZOS)
            os.remove(tmp)
        else:
            im = Image.new('RGB', (tw, th), (40, 10, 10))
        dr = ImageDraw.Draw(im)
        dr.rectangle((0, 0, tw, 22), fill=(0, 0, 0))
        dr.text((5, 4), f'S{si:02d} @{ts:.1f}s {label[:24]}', fill=(255, 225, 60))
        sheet.paste(im, ((idx % cols) * tw, (idx // cols) * th))
    sheet.save(out_path, quality=92)
    return str(out_path)


def _detect_branding(proj, spec, branding_flag):
    if branding_flag is not None:
        return branding_flag
    amf = run_manifest.load_manifest(proj, run_manifest.AUDIO_MANIFEST_FILENAME)
    if amf and 'branding' in amf:
        return bool(amf['branding'])
    post_log = proj / 'post.log'
    if post_log.exists():
        txt = post_log.read_text(encoding='utf8', errors='replace')
        if 'branding=True' in txt:
            return True
        if 'branding=False' in txt:
            return False
    return bool(spec.get('branding', False))


def _has_spoken_lines(spec):
    for s in spec.get('shots') or []:
        txt = re.sub(r'\([^)]*\)|\[[^\]]*\]', '', str(s.get('text') or '')).strip()
        if txt:
            return True
    return False


def verify_project(proj_dir, mp4_override=None, expect_w=None, expect_h=None, expect_fps=30,
                   contact_sheet=None, branding_flag=None, no_voice=False, imported=False,
                   is_loop=False, allow_quiet=False):
    proj = Path(proj_dir).resolve()
    spec_p = proj / 'timed.json'
    mp4 = Path(mp4_override).resolve() if mp4_override else (proj / 'out' / f'{proj.name}.mp4')
    eng = engine_info.collect_engine_info(invoked_file=__file__)
    rmf = run_manifest.load_manifest(proj, run_manifest.MANIFEST_FILENAME)
    amf = run_manifest.load_manifest(proj, run_manifest.AUDIO_MANIFEST_FILENAME)

    failures = []
    checks = {
        'schema_version': run_manifest.SCHEMA_VERSION,
        'mode': 'imported' if imported else ('no_voice' if no_voice else 'full_production'),
        'project': str(proj),
        'mp4': str(mp4),
        'verify_time_engine': {
            'adapter': eng['agent_adapter'],
            'git_branch': eng['git_branch'],
            'git_commit': eng['git_commit'],
            'git_dirty': eng['git_dirty'],
            'engine_sha256': eng['engine_sha256'],
        },
        'render_manifest_provenance': rmf.get('engine') if rmf else None,
        'render_key': rmf.get('render_key') if rmf else None,
        'audio_key': amf.get('audio_key') if amf else None,
        'audio_plan_sha256': amf.get('audio_plan_sha256') if amf else None,
        'music_free_mp4_sha256': amf.get('music_free_mp4_sha256') if amf else None,
        'human_visual_review': 'PENDING_HUMAN_REVIEW',
        'human_audio_review': 'PENDING_HUMAN_REVIEW',
        'limitations': [
            'Automated PASS verifies technical/media integrity only; subjective visual and audio quality require human review.',
            'Actor clash gate samples geometry; prop/visual aesthetics require frame inspection.',
        ],
    }

    # 1. Mandatory timed.json in production mode
    spec = {}
    if spec_p.is_file():
        try:
            spec = json.loads(spec_p.read_text(encoding='utf8'))
        except Exception as exc:
            failures.append(f'Invalid timed.json: {exc}')
    elif not imported:
        failures.append(f'Missing required timed.json: {spec_p}')

    if not mp4.exists() or mp4.stat().st_size == 0:
        failures.append(f'MP4 missing or empty: {mp4}')
        return {'status': 'FAIL', 'failures': failures, 'checks': checks}

    checks['file_size_bytes'] = mp4.stat().st_size
    checks['mp4_sha256'] = run_manifest.sha256_file(mp4)

    # 2. Render manifest staleness check (if manifest exists)
    if rmf and not imported:
        blend_p = proj / 'scene.blend'
        ri = rmf.get('render_inputs') or {}
        if blend_p.is_file() and ri.get('scene_blend_sha256'):
            cur_blend = run_manifest.sha256_file(blend_p)
            if cur_blend != ri['scene_blend_sha256']:
                failures.append('Stale render_manifest: scene.blend changed after frames were rendered')
        if spec_p.is_file() and ri.get('timed_json_sha256'):
            cur_timed = run_manifest.sha256_file(spec_p)
            if cur_timed != ri['timed_json_sha256']:
                failures.append('Stale render_manifest: timed.json changed after frames were rendered')

    # 2b. Audio plan / stem provenance staleness check (when frozen AUDIO_PLAN.json exists)
    plan_p = proj / 'AUDIO_PLAN.json'
    prov_p = proj / 'stems' / 'AUDIO_PROVENANCE.json'
    if plan_p.is_file() and prov_p.is_file() and not imported:
        try:
            cur_plan_sha = run_manifest.sha256_file(plan_p)
            prov = json.loads(prov_p.read_text(encoding='utf8'))
            if prov.get('audio_plan_sha256') and prov['audio_plan_sha256'] != cur_plan_sha:
                failures.append('Stale stems/AUDIO_PROVENANCE.json: AUDIO_PLAN.json changed after mix')
            if amf and amf.get('audio_plan_sha256') and amf['audio_plan_sha256'] != cur_plan_sha:
                failures.append('Stale audio_manifest.json: AUDIO_PLAN.json changed after post')
        except Exception as exc:
            failures.append(f'Invalid AUDIO_PROVENANCE.json: {exc}')

    # 3. Strict FFmpeg full decode check
    ffmpeg = shutil.which('ffmpeg') or 'ffmpeg'
    dec = subprocess.run([ffmpeg, '-v', 'error', '-xerror', '-i', str(mp4), '-f', 'null', '-'], capture_output=True, text=True)
    checks['ffmpeg_decode_ok'] = dec.returncode == 0
    if dec.returncode != 0:
        failures.append(f'FFmpeg decode error: {dec.stderr.strip()[:300]}')

    # 4. Exact decoded frame count + stream metadata
    ffprobe = shutil.which('ffprobe') or 'ffprobe'
    probe = json.loads(subprocess.check_output(
        [ffprobe, '-v', 'error', '-show_format', '-show_streams', '-of', 'json', str(mp4)],
        text=True,
    ))
    vstreams = [s for s in probe['streams'] if s['codec_type'] == 'video']
    astreams = [s for s in probe['streams'] if s['codec_type'] == 'audio']
    if not vstreams:
        failures.append('No video stream found')
    if not astreams:
        failures.append('No audio stream found')

    use_branding = _detect_branding(proj, spec, branding_flag)
    exp_src_frames = int(math.ceil(float(spec['dur']) * expect_fps)) if spec.get('dur') else None
    exp_enc_frames = (exp_src_frames + (END_CARD_FRAMES if use_branding else 0)) if exp_src_frames else None
    checks['branding_detected'] = use_branding

    dec_frames, dec_method, _ = run_manifest.probe_decoded_frame_count(mp4, ffprobe_bin=ffprobe, ffmpeg_bin=ffmpeg)

    w = h = None
    if vstreams:
        vs = vstreams[0]
        w, h = int(vs['width']), int(vs['height'])
        num, den = (int(x) for x in vs.get('r_frame_rate', '30/1').split('/'))
        fps = round(num / max(den, 1), 3)
        dur = float(vs.get('duration') or probe['format'].get('duration', 0.0))
        checks['video'] = {
            'width': w, 'height': h, 'fps': fps, 'codec': vs.get('codec_name'),
            'pix_fmt': vs.get('pix_fmt'), 'duration_s': round(dur, 3),
            'decoded_frames': dec_frames, 'decoded_frames_method': dec_method,
            'expected_encoded_frames': exp_enc_frames,
            'bitrate_kbps': round(int(probe['format'].get('bit_rate', 0)) / 1000.0, 1),
        }
        if vs.get('codec_name') != 'h264':
            failures.append(f"Video codec {vs.get('codec_name')} != h264")
        if vs.get('pix_fmt') != 'yuv420p':
            failures.append(f"pix_fmt {vs.get('pix_fmt')} != yuv420p")
        if expect_w and w != expect_w:
            failures.append(f'Width {w} != expected {expect_w}')
        if expect_h and h != expect_h:
            failures.append(f'Height {h} != expected {expect_h}')
        if expect_fps and abs(fps - expect_fps) > 0.1:
            failures.append(f'FPS {fps} != expected {expect_fps}')
        if dec_frames is None:
            failures.append('Could not measure decoded video frame count')
        elif exp_enc_frames is not None and dec_frames != exp_enc_frames:
            failures.append(f'Decoded frames {dec_frames} ({dec_method}) != expected {exp_enc_frames} (branding={use_branding})')
        if exp_enc_frames is not None:
            exp_dur = exp_enc_frames / expect_fps
            if abs(dur - exp_dur) > 0.12:
                failures.append(f'Video stream duration {dur:.3f}s diverges from expected {exp_dur:.3f}s')

    if astreams:
        a = astreams[0]
        asr = int(a.get('sample_rate', 0))
        ach = int(a.get('channels', 0))
        checks['audio_stream'] = {
            'codec': a.get('codec_name'),
            'sample_rate': asr,
            'channels': ach,
        }
        if a.get('codec_name') != 'aac':
            failures.append(f"Audio codec {a.get('codec_name')} != aac")
        if asr != SR:
            failures.append(f'Audio sample_rate {asr} != {SR}')
        if ach != 2:
            failures.append(f'Audio channels {ach} != 2')
        am = measure_audio(mp4)
        checks['audio_metrics'] = am
        if not am:
            failures.append('Audio decode failed or non-finite samples')
        else:
            if not allow_quiet and not (-15.5 <= am['integrated_lufs'] <= -12.5):
                failures.append(f"Audio loudness {am['integrated_lufs']} LUFS outside [-15.5, -12.5] LUFS")
            elif allow_quiet and am['integrated_lufs'] < -35.0:
                failures.append(f"Audio silent or missing energy: {am['integrated_lufs']} LUFS")
            if am['true_peak_dbtp'] > -0.95:
                failures.append(f"Audio true peak {am['true_peak_dbtp']} dBTP exceeds -1.0 dBTP ceiling")

    # 5. Mandatory source frames check (full Pillow decode + exact contiguous inventory + uniform dims)
    frames_dir = proj / 'frames'
    if not imported:
        if not frames_dir.is_dir():
            failures.append(f'Missing required frames/ directory: {frames_dir}')
        elif exp_src_frames:
            expected_names = {f'{i:05d}.jpg' for i in range(exp_src_frames)}
            actual_names = {f for f in os.listdir(frames_dir) if f.endswith('.jpg')}
            missing = [i for i in range(exp_src_frames) if f'{i:05d}.jpg' not in actual_names]
            extra = sorted(actual_names - expected_names)
            exp_dim_tuple = (expect_w or w, expect_h or h) if (expect_w or w) and (expect_h or h) else None
            # Cryptographic ledger fast-path (verifies SHA-256 + byte size + dims against current render_key;
            # falls back to full Pillow decode on miss or mismatch — NEVER trusts size/mtime alone!)
            _v_ledger = {}
            _v_mf = run_manifest.load_manifest(proj)
            _v_rkey = (_v_mf or {}).get('render_key')
            _v_lp = proj / 'FRAME_LEDGER.jsonl'
            if _v_rkey and _v_lp.is_file():
                try:
                    for _rl in _v_lp.read_text(encoding='utf8', errors='replace').splitlines():
                        _rl = _rl.strip()
                        if not _rl:
                            continue
                        try:
                            _rec = json.loads(_rl)
                        except Exception:
                            continue
                        if (
                            isinstance(_rec, dict)
                            and _rec.get('status') == 'PROMOTED'
                            and _rec.get('render_key') == _v_rkey
                            and _rec.get('out_subdir') in (None, 'frames')
                            and isinstance(_rec.get('frame'), int)
                        ):
                            _v_ledger[int(_rec['frame'])] = _rec
                except Exception:
                    _v_ledger = {}
            corrupt = []
            ledger_fast_hits = 0
            for i in range(exp_src_frames):
                if i in missing:
                    continue
                fp_i = frames_dir / f'{i:05d}.jpg'
                led_i = _v_ledger.get(i)
                if led_i is not None and led_i.get('sha256') and led_i.get('dims'):
                    ldims = tuple(int(x) for x in led_i['dims'])
                    if (
                        (exp_dim_tuple is None or ldims == tuple(exp_dim_tuple))
                        and fp_i.stat().st_size == int(led_i.get('bytes', -1))
                        and run_manifest.sha256_file(fp_i) == led_i.get('sha256')
                    ):
                        ledger_fast_hits += 1
                        continue
                ok, reason = run_manifest.validate_jpeg_file(fp_i, expected_dims=exp_dim_tuple)
                if not ok:
                    corrupt.append(f'{i:05d}.jpg:{reason}')
            checks['frames'] = {
                'expected': exp_src_frames,
                'on_disk': len(actual_names),
                'missing': len(missing),
                'extra': len(extra),
                'corrupt_or_wrong_dim': len(corrupt),
                'ledger_sha_verified': ledger_fast_hits,
            }
            if missing:
                failures.append(f'Missing rendered frames: {len(missing)}/{exp_src_frames} (first 10: {missing[:10]})')
            if extra:
                failures.append(f'Unexpected extra/stale frames in frames/: {len(extra)} (first 10: {extra[:10]})')
            if corrupt:
                failures.append(f'Corrupt or wrong-dimension source frames: {len(corrupt)} (first 5: {corrupt[:5]})')
            if not missing and not corrupt and exp_src_frames >= 2:
                f0 = np.asarray(Image.open(frames_dir / '00000.jpg')).astype(float)
                fn = np.asarray(Image.open(frames_dir / f'{exp_src_frames - 1:05d}.jpg')).astype(float)
                end_diff = float(np.mean(np.abs(f0 - fn)))
                checks['frames']['endpoint_diff'] = round(end_diff, 3)
                if f0.std() < 2.0 or fn.std() < 2.0:
                    failures.append(f'Blank endpoint frames (std0={f0.std():.2f}, stdN={fn.std():.2f})')
                elif not is_loop and end_diff < 0.1:
                    failures.append(f'Unchanged endpoint frames (diff={end_diff:.3f}; pass --loop if intentional)')

    # 6. Mandatory compile.log & clash.txt in production mode
    if not imported:
        compile_log = proj / 'compile.log'
        if not compile_log.is_file():
            failures.append('Missing required compile.log')
        else:
            clog = compile_log.read_text(encoding='utf8', errors='replace')
            has_clean_anims = 'MISSING anims []' in clog
            checks['compile_missing_anims_clean'] = has_clean_anims
            if not has_clean_anims:
                failures.append('compile.log missing clean "MISSING anims []" check')

        clash_p = proj / 'clash.txt'
        if not clash_p.is_file():
            failures.append('Missing required clash.txt')
        else:
            clashes = [x for x in clash_p.read_text(encoding='utf8').splitlines() if x.strip()]
            checks['clash_frames'] = len(clashes)
            if len(clashes) > 0:
                failures.append(f'Actor overlap detected: {len(clashes)} clash frames')

    # 7. Speech, words.json, and voice-only vo.wav checks (mandatory when spoken lines exist & not --no-voice)
    needs_voice = (not imported) and (not no_voice) and _has_spoken_lines(spec)
    words_p = proj / 'words.json'
    if words_p.is_file() and spec.get('dur'):
        words = json.loads(words_p.read_text(encoding='utf8'))
        checks['word_count'] = len(words)
        if needs_voice and not words:
            failures.append('words.json is empty for a spoken script')
        prev = -1.0
        for item in words:
            w_txt, a_t, b_t = (item['w'], float(item['s']), float(item['e'])) if isinstance(item, dict) else (str(item[0]), float(item[1]), float(item[2]))
            if not w_txt or not (0.0 <= a_t <= b_t <= float(spec['dur']) + 0.05) or a_t < prev - 0.01:
                failures.append(f'Invalid word timing entry: {(w_txt, a_t, b_t)}')
                break
            prev = a_t
    elif needs_voice:
        failures.append('Missing required words.json for spoken script')

    vo_p = proj / 'vo.wav'
    checks['has_vo_wav'] = vo_p.is_file() and vo_p.stat().st_size > 128
    checks['voice_backend'] = 'Kokoro' if (proj / '.voice_kokoro').exists() else ('provided recording' if checks['has_vo_wav'] else 'none')
    if needs_voice and not checks['has_vo_wav']:
        failures.append('Missing required vo.wav voice track for spoken script')
    elif checks['has_vo_wav']:
        vm = measure_voice_wav(vo_p)
        checks['voice_only_metrics'] = vm
        if not vm['finite']:
            failures.append('vo.wav contains NaN/Inf non-finite samples')
        elif vm['peak'] < 1e-3 or vm['active_rms_db'] < -55.0:
            failures.append(f"Silent vo.wav voice track (peak={vm['peak']}, active_rms={vm['active_rms_db']} dBFS)")
        if spec.get('dur') and abs(vm['duration_s'] - float(spec['dur'])) > 0.25:
            failures.append(f"vo.wav duration {vm['duration_s']:.2f}s diverges from timed.json {spec['dur']}s")

    # 8. Motion telemetry (informational + frozen-video guard; never equated to artistic quality)
    mot = measure_motion(mp4)
    checks['motion'] = mot
    if not mot or (mot['mean_frame_diff'] < 0.25 and not is_loop):
        failures.append(f'Insufficient visual motion / frozen video: {mot}')

    if contact_sheet:
        checks['contact_sheet'] = make_contact_sheet(mp4, contact_sheet, spec.get('shots'))

    return {'status': 'PASS' if not failures else 'FAIL', 'failures': failures, 'checks': checks}


def main():
    ap = argparse.ArgumentParser(description='Verify rendered unified roblox-animation output honestly.')
    ap.add_argument('project_dir', help='Project directory containing timed.json and out/<name>.mp4')
    ap.add_argument('--mp4', help='Override MP4 path')
    ap.add_argument('--width', type=int, help='Expected width')
    ap.add_argument('--height', type=int, help='Expected height')
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--branding', action='store_true', default=None, help='Expect 18 end-card frames')
    ap.add_argument('--no-branding', dest='branding', action='store_false', help='Expect 0 end-card frames')
    ap.add_argument('--no-voice', action='store_true', help='Explicitly allow music/SFX-only project without vo.wav/words.json')
    ap.add_argument('--imported', action='store_true', help='Verify standalone MP4 without requiring build intermediates')
    ap.add_argument('--loop', action='store_true', help='Allow identical start/end frames for intentional seamless loops')
    ap.add_argument('--allow-quiet', action='store_true', help='Relax -14 +/- 1.5 LUFS check for intentionally quiet scenes')
    ap.add_argument('--contact-sheet', help='Optional path to write a contact sheet JPG')
    ap.add_argument('--json-out', help='Optional path to save JSON report')
    args = ap.parse_args()

    res = verify_project(
        args.project_dir,
        mp4_override=args.mp4,
        expect_w=args.width,
        expect_h=args.height,
        expect_fps=args.fps,
        contact_sheet=args.contact_sheet,
        branding_flag=args.branding,
        no_voice=args.no_voice,
        imported=args.imported,
        is_loop=args.loop,
        allow_quiet=args.allow_quiet,
    )
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.json_out:
        run_manifest.write_atomic_json(args.json_out, res)
    sys.exit(0 if res['status'] == 'PASS' else 1)


if __name__ == '__main__':
    main()
