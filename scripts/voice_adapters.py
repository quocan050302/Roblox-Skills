#!/usr/bin/env python3
"""Modular local voice synthesis & alignment for the global roblox-animation Antigravity skill.

Supports:
  - kokoro (default, built-in): Apache-2.0 Kokoro-82M with native word timestamps,
    per-line loudness normalization, leading/trailing silence trim, and local cache reuse.
  - custom: preserves user-supplied vo.wav + words.json (any language / voice recording).
  - external: optional pluggable external-venv hook for experimental backends
    (e.g., chatterbox or qwen3-tts) without polluting the core venv or auto-downloading
    multi-GB weights.

CLI:
  python scripts/voice_adapters.py PROJECTDIR [--backend kokoro|custom|external]
"""
import argparse
import hashlib
import json
import os
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter

SR = 24000


def spoken(text):
    return re.sub(r'\([^)]*\)|\[[^\]]*\]', '', str(text or '')).strip()


def _kw_mono(x, sr=SR):
    # Approximate loudness weighting at 24kHz using simple high-shelf/high-pass RMS for consistent per-line leveling
    x = np.asarray(x, np.float64).reshape(-1)
    if len(x) < 16:
        return -99.0
    # RMS over active frames (> -45 dBFS relative to peak)
    pk = float(np.abs(x).max() or 1e-12)
    thr = pk * 10 ** (-35.0 / 20.0)
    win = max(1, int(0.05 * sr))
    n = len(x) // win
    if n == 0:
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    else:
        blk = np.sqrt(np.mean(x[:n * win].reshape(n, win) ** 2, axis=1) + 1e-12)
        act = blk[blk > thr]
        rms = float(np.sqrt(np.mean((act if len(act) else blk) ** 2)))
    return 20.0 * np.log10(max(rms, 1e-12))


def trim_silence(audio, words, sr=SR, rel_db=-38.0, keep_head=0.015, keep_tail=0.035):
    """Trim dead leading/trailing TTS padding and shift word timestamps cleanly."""
    a = np.asarray(audio, np.float32).reshape(-1)
    if len(a) < int(0.05 * sr):
        return a, words
    pk = float(np.abs(a).max() or 0.0)
    if pk <= 1e-6:
        return a, words
    thr = pk * (10.0 ** (rel_db / 20.0))
    idx = np.nonzero(np.abs(a) >= thr)[0]
    if not len(idx):
        return a, words
    i0 = max(0, int(idx[0]) - int(keep_head * sr))
    i1 = min(len(a), int(idx[-1]) + 1 + int(keep_tail * sr))
    shift = i0 / sr
    dur = (i1 - i0) / sr
    out_words = []
    for w, t0, t1 in words:
        nt0 = max(0.0, round(float(t0) - shift, 3))
        nt1 = min(round(dur, 3), max(nt0 + 0.04, round(float(t1) - shift, 3)))
        out_words.append([w, nt0, nt1])
    return a[i0:i1], out_words


def level_line(audio, target_db=-18.0, peak_ceil=0.92):
    """Normalize each speaker line to uniform active speech RMS so multi-voice dialogue stays balanced."""
    a = np.asarray(audio, np.float32).reshape(-1)
    cur = _kw_mono(a)
    if cur < -60.0:
        return a
    gain = 10.0 ** ((target_db - cur) / 20.0)
    a = a * gain
    pk = float(np.abs(a).max() or 1.0)
    if pk > peak_ceil:
        a = a * (peak_ceil / pk)
    return a.astype(np.float32)


def synthesize_kokoro_line(pipes, text, voice, speed, cache_dir, device='cpu', trim=True):
    key = hashlib.sha1(f'v2|kokoro|{voice}|{speed}|{trim}|{text}'.encode('utf8')).hexdigest()[:16]
    wp = os.path.join(cache_dir, key + '.npy')
    jp = os.path.join(cache_dir, key + '.json')
    if os.path.exists(wp) and os.path.exists(jp):
        return np.load(wp), json.load(open(jp, encoding='utf8'))

    lang = voice[0] if voice and voice[0] in 'ab' else 'a'
    if lang not in pipes:
        from kokoro import KPipeline
        pipes[lang] = KPipeline(lang_code=lang, repo_id='hexgrad/Kokoro-82M', device=device)

    chunks, words, t = [], [], 0.0
    for r in pipes[lang](text, voice=voice, speed=speed):
        a = r.audio
        if a is None:
            continue
        a = a.detach().cpu().numpy() if hasattr(a, 'detach') else np.asarray(a)
        a = a.astype(np.float32).reshape(-1)
        toks = getattr(r, 'tokens', None) or []
        got = False
        for tk in toks:
            w = (tk.text or '').strip()
            if not w or not re.search(r'\w', w):
                continue
            if tk.start_ts is None or tk.end_ts is None:
                continue
            words.append([w, round(t + float(tk.start_ts), 3), round(t + float(tk.end_ts), 3)])
            got = True
        if not got:
            ws = [w for w in (getattr(r, 'graphemes', '') or '').split() if re.search(r'\w', w)]
            d = len(a) / SR
            for i, w in enumerate(ws):
                words.append([w, round(t + d * i / max(len(ws), 1), 3), round(t + d * (i + 1) / max(len(ws), 1), 3)])
        chunks.append(a)
        t += len(a) / SR

    audio = np.concatenate(chunks) if chunks else np.zeros(1, np.float32)
    src = text.split()
    if len(src) == len(words):
        for i, w in enumerate(src):
            words[i][0] = w
    if trim:
        audio, words = trim_silence(audio, words)
    audio = level_line(audio)
    np.save(wp, audio)
    json.dump(words, open(jp, 'w', encoding='utf8'))
    return audio, words


def run_kokoro_project(project_dir, pad_in=None, pad_out=None, tighten=True, device='cpu'):
    d = os.path.abspath(project_dir)
    tp = os.path.join(d, 'timed.json')
    sp = json.load(open(tp, encoding='utf8'))
    base_voice = sp.get('voice', 'af_heart')
    base_speed = float(sp.get('voice_speed', 1.0))
    p_in = float(pad_in if pad_in is not None else sp.get('voice_pad_in', 0.04 if tighten else 0.08))
    p_out = float(pad_out if pad_out is not None else sp.get('voice_pad_out', 0.12 if tighten else 0.25))
    fit_tight = bool(sp.get('tight_timing', tighten))
    cache = os.path.join(d, 'voice')
    os.makedirs(cache, exist_ok=True)

    pipes, lines = {}, []
    voices_used = set()
    for i, s in enumerate(sp['shots']):
        txt = spoken(s.get('text', ''))
        if not txt:
            lines.append(None)
            continue
        v = s.get('voice', base_voice)
        spd = float(s.get('voice_speed', base_speed))
        voices_used.add(v)
        a, w = synthesize_kokoro_line(pipes, txt, v, spd, cache, device=device, trim=tighten)
        lines.append((a, w))
        print(f'  {i:3d} [{v}] {len(a) / SR:5.2f} s  {txt[:56]}', flush=True)

    t, moved = 0.0, 0
    for s, ln in zip(sp['shots'], lines):
        orig_dur = float(s['t1']) - float(s['t0'])
        s_in = float(s.get('pad_in', p_in))
        s_out = float(s.get('pad_out', p_out))
        if ln:
            need = s_in + len(ln[0]) / SR + s_out
            min_d = float(s.get('min_dur', 0.0))
            nd = max(need, min_d) if fit_tight else max(orig_dur, need)
        else:
            nd = orig_dur
        if abs(nd - orig_dur) > 1e-3 or abs(float(s['t0']) - t) > 1e-3:
            moved += 1
        s['t0'], s['t1'] = round(t, 3), round(t + nd, 3)
        t += nd
    sp['dur'] = round(t, 3)

    total = np.zeros(int(np.ceil(sp['dur'] * SR)) + SR, np.float32)
    words = []
    for s, ln in zip(sp['shots'], lines):
        if not ln:
            continue
        a, w = ln
        s_in = float(s.get('pad_in', p_in))
        o = s['t0'] + s_in
        k = int(round(o * SR))
        total[k:k + len(a)] += a[:max(0, len(total) - k)]
        words += [[x, round(o + a0, 3), round(o + a1, 3)] for x, a0, a1 in w]

    total = total[:int(np.ceil(sp['dur'] * SR))]
    pk = float(np.abs(total).max() or 1.0)
    if pk > 0.92:
        total = total / pk * 0.92
    vo_path = os.path.join(d, 'vo.wav')
    wavfile.write(vo_path, SR, (np.clip(total, -1.0, 1.0) * 32767).astype(np.int16))
    json.dump(words, open(os.path.join(d, 'words.json'), 'w', encoding='utf8'))
    json.dump(sp, open(tp, 'w', encoding='utf8'), indent=1)
    open(os.path.join(d, '.voice_kokoro'), 'w', encoding='utf8').write(','.join(sorted(voices_used)))
    print(
        f'voice(kokoro): {len(words)} words, {sp["dur"]:.2f} s, '
        f'voices={sorted(voices_used)}, {moved} shots re-timed',
        flush=True,
    )


def run_external_hook(project_dir, cmd_template):
    """Run a user-configured external TTS command (e.g., isolated Chatterbox or Qwen3-TTS venv)."""
    d = os.path.abspath(project_dir)
    cmd = cmd_template.replace('{project}', d)
    print(f'[voice] external hook: {cmd}', flush=True)
    r = subprocess.run(cmd, shell=True)
    if r.returncode != 0:
        sys.exit(f'External voice command failed ({r.returncode})')
    if not (os.path.exists(os.path.join(d, 'vo.wav')) and os.path.exists(os.path.join(d, 'words.json'))):
        sys.exit('External voice command did not produce vo.wav and words.json')


def main():
    ap = argparse.ArgumentParser(description='Voice synthesizer & aligner for roblox-animation')
    ap.add_argument('project_dir')
    ap.add_argument('--backend', default='kokoro', choices=['kokoro', 'custom', 'external'])
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda'])
    ap.add_argument('--no-tighten', action='store_true', help='Preserve upstream shot padding & slack')
    ap.add_argument('--external-cmd', help='Shell command template for external TTS backend')
    args = ap.parse_args()

    d = os.path.abspath(args.project_dir)
    own = (
        os.path.exists(os.path.join(d, 'vo.wav'))
        and os.path.exists(os.path.join(d, 'words.json'))
        and not os.path.exists(os.path.join(d, '.voice_kokoro'))
    )
    if args.backend == 'custom' or own:
        if not (os.path.exists(os.path.join(d, 'vo.wav')) and os.path.exists(os.path.join(d, 'words.json'))):
            sys.exit('custom voice backend requires existing vo.wav and words.json in project dir')
        print('   custom vo.wav + words.json preserved', flush=True)
        return
    if args.backend == 'external':
        if not args.external_cmd:
            sys.exit('--external-cmd is required when --backend external')
        run_external_hook(d, args.external_cmd)
        return
    run_kokoro_project(d, tighten=not args.no_tighten, device=args.device)


if __name__ == '__main__':
    main()
