#!/usr/bin/env python3
"""Strict, truthful post-render quality verification for unified `roblox-animation`.

Combines Antigravity + Codex quality gates:
- Container streams & codec/pix_fmt/fps/dimensions (ffprobe)
- Full FFmpeg stream decode integrity (`ffmpeg -v error -i <mp4> -f null -`)
- Rendered frame completeness, uniform dimensions, and non-blank endpoint change
- Exact encoded frame count matching timeline (+18 end-card frames when branding=True)
- compile.log `MISSING anims []` check & actor clash check (`clash.txt`)
- Monotonic `words.json` bounds check & `vo.wav` non-silent duration check
- BS.1770-4 loudness (LUFS), true peak (dBTP), and silence-gap ratio
- Frame-to-frame RGB visual motion delta & optional contact sheet
- MP4 SHA-256 digest and Unified Engine revision fingerprint
Exits nonzero on any failed technical gate (never reports fake PASS).
"""
import argparse
import glob
import hashlib
import json
import math
import os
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

SR = 48000
END_CARD_FRAMES = 18


def _as2(x):
    x = np.asarray(x, np.float64)
    return np.stack([x, x], 1) if x.ndim == 1 else x


def _kw(x):
    y = lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285],
                [1, -1.69065929318241, 0.73248077421585], _as2(x), axis=0)
    return lfilter([1, -2, 1], [1, -1.99004745483398, 0.99007225036621], y, axis=0)


def measure_audio(mp4_path):
    ffmpeg = shutil.which('ffmpeg') or 'ffmpeg'
    r = subprocess.run(
        [ffmpeg, '-v', 'error', '-i', str(mp4_path), '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-'],
        capture_output=True,
    )
    if r.returncode != 0 or not r.stdout:
        return None
    x = np.frombuffer(r.stdout, np.float32).astype(np.float64).reshape(-1, 2)
    p = (_kw(x) ** 2).sum(1)
    c = np.concatenate([[0.0], np.cumsum(p)])
    w, h = int(0.4 * SR), int(0.1 * SR)
    if len(p) < w:
        lufs = -99.0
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
    rms = np.sqrt((x[:nblk * blk].reshape(nblk, blk, 2) ** 2).mean(axis=(1, 2)) + 1e-12)
    rms_db = 20 * np.log10(rms)
    silent_mask = rms_db < -45.0
    max_sil_blocks, cur = 0, 0
    for s in silent_mask:
        cur = cur + 1 if s else 0
        max_sil_blocks = max(max_sil_blocks, cur)
    return {
        'duration_s': round(len(x) / SR, 3),
        'integrated_lufs': round(lufs, 2),
        'true_peak_dbtp': round(tp, 2),
        'max_silence_s': round(max_sil_blocks * 0.1, 2),
        'silence_ratio_pct': round(100.0 * float(silent_mask.mean()), 2) if nblk else 100.0,
    }


def measure_motion(mp4_path):
    ffmpeg = shutil.which('ffmpeg') or 'ffmpeg'
    sample_fps = 2
    r = subprocess.run(
        [ffmpeg, '-v', 'error', '-i', str(mp4_path), '-vf', f'fps={sample_fps},scale=180:-2',
         '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
        capture_output=True,
    )
    if r.returncode != 0 or not r.stdout:
        return None
    pr = subprocess.check_output(
        [shutil.which('ffprobe') or 'ffprobe', '-v', 'error', '-select_streams', 'v:0',
         '-show_entries', 'stream=width,height', '-of', 'csv=p=0', str(mp4_path)],
        text=True,
    ).strip().split(',')
    W, H = int(pr[0]), int(pr[1])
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
        times = [(i, min(dur - 0.1, s['t0'] + 0.45 * (s['t1'] - s['t0'])), s.get('text', '')[:32])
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
    post_log = proj / 'post.log'
    if post_log.exists():
        txt = post_log.read_text(encoding='utf8', errors='replace')
        if 'branding=True' in txt:
            return True
        if 'branding=False' in txt:
            return False
    return bool(spec.get('branding', False))


def verify_project(proj_dir, mp4_override=None, expect_w=None, expect_h=None, expect_fps=30,
                   contact_sheet=None, branding_flag=None):
    proj = Path(proj_dir).resolve()
    spec_p = proj / 'timed.json'
    spec = json.loads(spec_p.read_text(encoding='utf8')) if spec_p.exists() else {}
    mp4 = Path(mp4_override).resolve() if mp4_override else (proj / 'out' / f'{proj.name}.mp4')
    eng = engine_info.collect_engine_info(invoked_file=__file__)

    failures = []
    checks = {
        'project': str(proj),
        'mp4': str(mp4),
        'engine': {
            'adapter': eng['agent_adapter'],
            'git_branch': eng['git_branch'],
            'git_commit': eng['git_commit'],
            'engine_sha256': eng['engine_sha256'],
        },
        'limitations': [
            'Actor clash gate samples alternating frames and does not check prop clearance.',
            'Subjective visual inspection and audio listening remain separate from automated gates.',
        ],
    }

    if not mp4.exists() or mp4.stat().st_size == 0:
        failures.append(f'MP4 missing or empty: {mp4}')
        return {'status': 'FAIL', 'failures': failures, 'checks': checks}

    checks['file_size_bytes'] = mp4.stat().st_size
    checks['mp4_sha256'] = hashlib.sha256(mp4.read_bytes()).hexdigest()

    # Full FFmpeg decode integrity check (from Codex verify)
    ffmpeg = shutil.which('ffmpeg') or 'ffmpeg'
    dec = subprocess.run([ffmpeg, '-v', 'error', '-i', str(mp4), '-f', 'null', '-'], capture_output=True, text=True)
    checks['ffmpeg_decode_ok'] = dec.returncode == 0
    if dec.returncode != 0:
        failures.append(f'FFmpeg decode error: {dec.stderr.strip()[:300]}')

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

    if vstreams:
        vs = vstreams[0]
        w, h = int(vs['width']), int(vs['height'])
        num, den = (int(x) for x in vs.get('r_frame_rate', '30/1').split('/'))
        fps = round(num / max(den, 1), 3)
        dur = float(probe['format'].get('duration', 0.0))
        nb_frames = int(vs['nb_frames']) if str(vs.get('nb_frames', '')).isdigit() else None
        checks['video'] = {
            'width': w, 'height': h, 'fps': fps, 'codec': vs.get('codec_name'),
            'pix_fmt': vs.get('pix_fmt'), 'duration_s': round(dur, 3),
            'nb_frames': nb_frames,
            'expected_encoded_frames': exp_enc_frames,
            'bitrate_kbps': round(int(probe['format'].get('bit_rate', 0)) / 1000.0, 1),
        }
        if expect_w and w != expect_w:
            failures.append(f'Width {w} != expected {expect_w}')
        if expect_h and h != expect_h:
            failures.append(f'Height {h} != expected {expect_h}')
        if expect_fps and abs(fps - expect_fps) > 0.1:
            failures.append(f'FPS {fps} != expected {expect_fps}')
        if vs.get('pix_fmt') != 'yuv420p':
            failures.append(f"pix_fmt {vs.get('pix_fmt')} != yuv420p")
        if exp_enc_frames and nb_frames is not None and nb_frames != exp_enc_frames:
            failures.append(f'Encoded nb_frames {nb_frames} != expected {exp_enc_frames} (branding={use_branding})')
        if spec.get('dur') and dur < float(spec['dur']) - 0.5:
            failures.append(f"Duration {dur:.2f}s shorter than spec {spec['dur']}s")

    if astreams:
        a = astreams[0]
        checks['audio_stream'] = {
            'codec': a.get('codec_name'),
            'sample_rate': int(a.get('sample_rate', 0)),
            'channels': int(a.get('channels', 0)),
        }
        am = measure_audio(mp4)
        checks['audio_metrics'] = am
        if not am or am['integrated_lufs'] < -35.0:
            failures.append(f"Audio silent or missing energy: {am}")
        elif am['true_peak_dbtp'] > 0.0:
            failures.append(f"Audio clipping: true peak {am['true_peak_dbtp']} dBTP")

    # Rendered frames completeness, uniform size, and endpoint distinctness
    frames_dir = proj / 'frames'
    if frames_dir.is_dir() and exp_src_frames:
        jpgs = sorted(glob.glob(str(frames_dir / '*.jpg')))
        zero_sz = sum(1 for p in jpgs if os.path.getsize(p) < 1000)
        missing = [i for i in range(exp_src_frames) if not (frames_dir / f'{i:05d}.jpg').is_file()]
        checks['frames'] = {
            'expected': exp_src_frames,
            'on_disk': len(jpgs),
            'missing': len(missing),
            'corrupt_or_empty': zero_sz,
        }
        if missing:
            failures.append(f'Missing rendered frames: {len(missing)}/{exp_src_frames} (first 10: {missing[:10]})')
        if zero_sz > 0:
            failures.append(f'Corrupt/empty frames detected: {zero_sz}')
        if not missing and exp_src_frames >= 2:
            f0 = np.asarray(Image.open(frames_dir / '00000.jpg')).astype(float)
            fn = np.asarray(Image.open(frames_dir / f'{exp_src_frames - 1:05d}.jpg')).astype(float)
            end_diff = float(np.mean(np.abs(f0 - fn)))
            checks['frames']['endpoint_diff'] = round(end_diff, 3)
            if f0.std() < 2.0 or fn.std() < 2.0 or end_diff < 0.1:
                failures.append(f'Blank or unchanged endpoint frames (std0={f0.std():.2f}, stdN={fn.std():.2f}, diff={end_diff:.3f})')

    # compile.log MISSING anims [] check (from Codex verify)
    compile_log = proj / 'compile.log'
    if compile_log.exists():
        clog = compile_log.read_text(encoding='utf8', errors='replace')
        has_clean_anims = 'MISSING anims []' in clog
        checks['compile_missing_anims_clean'] = has_clean_anims
        if not has_clean_anims:
            failures.append('compile.log missing clean "MISSING anims []" check')

    # Clash check
    clash_p = proj / 'clash.txt'
    if clash_p.exists():
        clashes = [x for x in clash_p.read_text(encoding='utf8').splitlines() if x.strip()]
        checks['clash_frames'] = len(clashes)
        if len(clashes) > 0:
            failures.append(f'Actor overlap detected: {len(clashes)} clash frames')

    # Monotonic words.json check (from Codex verify)
    words_p = proj / 'words.json'
    if words_p.exists() and spec.get('dur'):
        words = json.loads(words_p.read_text(encoding='utf8'))
        checks['word_count'] = len(words)
        prev = -1.0
        for item in words:
            w_txt, a_t, b_t = (item['w'], float(item['s']), float(item['e'])) if isinstance(item, dict) else (str(item[0]), float(item[1]), float(item[2]))
            if not w_txt or not (0.0 <= a_t <= b_t <= float(spec['dur']) + 0.05) or a_t < prev - 0.01:
                failures.append(f'Invalid word timing entry: {(w_txt, a_t, b_t)}')
                break
            prev = a_t

    # Voice file & non-silent energy check
    vo_p = proj / 'vo.wav'
    checks['has_vo_wav'] = vo_p.exists() and vo_p.stat().st_size > 1000
    checks['voice_backend'] = 'Kokoro' if (proj / '.voice_kokoro').exists() else ('provided recording' if checks['has_vo_wav'] else 'none')
    if not checks['has_vo_wav'] and spec.get('shots'):
        failures.append('Missing vo.wav voice track')
    elif checks['has_vo_wav']:
        sr, vo_data = wavfile.read(vo_p)
        checks['voice_sample_rate'] = int(sr)
        if len(vo_data) == 0 or float(np.max(np.abs(vo_data.astype(float)))) < 1.0:
            failures.append('Silent vo.wav voice track')
        elif spec.get('dur') and abs(len(vo_data) / sr - float(spec['dur'])) > 0.25:
            failures.append(f'vo.wav duration {len(vo_data)/sr:.2f}s diverges from timed.json {spec["dur"]}s')

    # Motion check
    mot = measure_motion(mp4)
    checks['motion'] = mot
    if not mot or mot['mean_frame_diff'] < 0.5:
        failures.append(f'Insufficient visual motion: {mot}')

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
    )
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.json_out:
        Path(args.json_out).write_text(txt, encoding='utf8')
    sys.exit(0 if res['status'] == 'PASS' else 1)


if __name__ == '__main__':
    main()
