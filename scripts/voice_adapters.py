#!/usr/bin/env python3
"""Modular local voice synthesis & alignment for roblox-animation (Stage A6 upgraded).

Supports:
  - kokoro (default, built-in): Apache-2.0 Kokoro-82M with native word timestamps,
    catalog profile resolution (`RBX-*` + direct legacy speaker IDs), 256-dim neural
    speaker-embedding tensor blends, per-line loudness normalization, silence trimming,
    version-pinned atomic cache, speaker-attributed `voice_timing.json`, and shot-anchored
    event/rule retiming.
  - custom: preserves user-supplied vo.wav + words.json (any language / voice recording).
  - external: optional pluggable external-venv hook for isolated experimental backends
    (e.g., Qwen3-TTS, Chatterbox, or MLX) without polluting the core venv.

CLI:
  python scripts/voice_adapters.py PROJECTDIR [--backend kokoro|custom|external]
"""
import argparse
import hashlib
import json
import os
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for p in (str(HERE), str(REPO_ROOT / 'kit')):
    if p not in sys.path:
        sys.path.insert(0, p)

import runtime_paths
import voice_registry
from blox import anim_tracks

os.environ.setdefault('HF_HOME', str(runtime_paths.resolve_hf_home()))

SR = 24000
NORM_TARGET_DB = -18.0
PEAK_CEIL = 0.92


def spoken(text):
    return re.sub(r'\([^)]*\)|\[[^\]]*\]', '', str(text or '')).strip()


def _kokoro_version():
    try:
        import kokoro
        return str(getattr(kokoro, '__version__', 'installed'))
    except Exception:
        return 'unavailable'


def _kw_mono(x, sr=SR):
    x = np.asarray(x, np.float64).reshape(-1)
    if len(x) < 16:
        return -99.0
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
    for item in words:
        w, t0, t1 = item[0], float(item[1]), float(item[2])
        prov = item[3] if len(item) > 3 else 'native_kokoro'
        nt0 = max(0.0, round(t0 - shift, 3))
        nt1 = min(round(dur, 3), max(nt0 + 0.04, round(t1 - shift, 3)))
        out_words.append([w, nt0, nt1, prov])
    return a[i0:i1], out_words


def level_line(audio, target_db=NORM_TARGET_DB, peak_ceil=PEAK_CEIL):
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


def _atomic_write_json(path, data):
    tmp = f'{path}.tmp.{os.getpid()}'
    with open(tmp, 'w', encoding='utf8') as fh:
        json.dump(data, fh, indent=1)
    os.replace(tmp, path)


def _atomic_save_npy(path, arr):
    tmp = f'{path}.tmp.{os.getpid()}.npy'
    np.save(tmp, arr)
    os.replace(tmp, path)


def _line_cache_key(profile, text, speed, trim, norm_db=NORM_TARGET_DB):
    payload = {
        'v': 'a6-v3',
        'kokoro_version': _kokoro_version(),
        'model_revision': profile.get('model_revision', 'hexgrad/Kokoro-82M'),
        'spec_hash': profile.get('spec_hash') or voice_registry.profile_spec_hash(profile),
        'speed': round(float(speed), 4),
        'trim': bool(trim),
        'norm_db': float(norm_db),
        'text': text,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf8')).hexdigest()[:20]


def synthesize_kokoro_line(pipes, text, voice, speed, cache_dir, device='cpu', trim=True):
    """Synthesize a single line using a catalog profile ID or direct Kokoro speaker ID.

    Returns (audio_float32, words_list_4tuple) where each word item is [word, start, end, provenance].
    """
    profile = voice_registry.resolve_voice(voice)
    if not profile.get('ready', False):
        raise RuntimeError(
            f'Kokoro voice "{voice}" (resolved={profile["id"]}, speaker={profile.get("speaker_id")}) '
            f'is not present in local cache (offline-safe fail-closed).'
        )

    os.makedirs(cache_dir, exist_ok=True)
    key = _line_cache_key(profile, text, speed, trim)
    wp = os.path.join(cache_dir, key + '.npy')
    jp = os.path.join(cache_dir, key + '.json')
    if os.path.exists(wp) and os.path.exists(jp):
        try:
            cached_a = np.load(wp)
            cached_w = json.load(open(jp, encoding='utf8'))
            if cached_a.ndim == 1 and len(cached_a) > 0 and np.all(np.isfinite(cached_a)):
                # Upgrade legacy 3-tuple cache if encountered
                norm_w = [
                    [x[0], float(x[1]), float(x[2]), x[3] if len(x) > 3 else 'native_kokoro']
                    for x in cached_w
                ]
                return cached_a.astype(np.float32), norm_w
        except Exception:
            pass

    lang = profile.get('lang_code') or (profile['speaker_id'][0] if profile['speaker_id'][:1] in 'ab' else 'a')
    if lang not in pipes:
        from kokoro import KPipeline
        pipes[lang] = KPipeline(lang_code=lang, repo_id='hexgrad/Kokoro-82M', device=device)

    voice_arg = voice_registry.load_voice_tensor(profile, pipes[lang])
    chunks, words, t = [], [], 0.0
    for r in pipes[lang](text, voice=voice_arg, speed=float(speed)):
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
            words.append([w, round(t + float(tk.start_ts), 3), round(t + float(tk.end_ts), 3), 'native_kokoro'])
            got = True
        if not got:
            ws = [w for w in (getattr(r, 'graphemes', '') or '').split() if re.search(r'\w', w)]
            d = len(a) / SR
            for i, w in enumerate(ws):
                words.append([w, round(t + d * i / max(len(ws), 1), 3), round(t + d * (i + 1) / max(len(ws), 1), 3), 'estimated'])
        chunks.append(a)
        t += len(a) / SR

    audio = np.concatenate(chunks) if chunks else np.zeros(1, np.float32)
    audio = voice_registry.apply_profile_post_fx(audio, profile, sr=SR)
    src = text.split()
    if len(src) == len(words):
        for i, w in enumerate(src):
            words[i][0] = w
    if trim:
        audio, words = trim_silence(audio, words)
    audio = level_line(audio)
    _atomic_save_npy(wp, audio)
    _atomic_write_json(jp, words)
    return audio, words


def _infer_shot_speaker(shot):
    """Determine speaking actor name (or NARRATOR) for a shot."""
    if shot.get('speaker'):
        return str(shot['speaker'])
    talkers = [a['who'] for a in (shot.get('actors') or []) if a.get('talk')]
    if len(talkers) == 1:
        return str(talkers[0])
    if len(talkers) > 1:
        return str(talkers[0])
    return 'NARRATOR'


def _remap_spec_after_retime(sp, old_shots, new_shots):
    """Remap shot-anchored or global timeline events cleanly after voice retiming."""
    if not old_shots or len(old_shots) != len(new_shots):
        return 0
    remapped = 0

    def _remap_t(val):
        nonlocal remapped
        if isinstance(val, (int, float)):
            nv = round(anim_tracks.remap_time_by_shots(float(val), old_shots, new_shots), 3)
            if abs(nv - float(val)) > 1e-4:
                remapped += 1
            return nv
        return val

    # 1. World rules: remap numeric event times and entity start_t unless anchored string ('shot:...')
    wr = sp.get('world_rules')
    if isinstance(wr, dict):
        for ent in wr.get('entities', []):
            if 'start_t' in ent and isinstance(ent['start_t'], (int, float)) and not ent.get('start_anchor'):
                ent['start_t'] = _remap_t(ent['start_t'])
            elif ent.get('start_anchor'):
                ent['start_t'] = round(anim_tracks.resolve_event_time(ent['start_anchor'], {'shots': new_shots, 'dur': sp['dur']}), 3)
                remapped += 1
        for ev in wr.get('events', []):
            if ev.get('anchor'):
                ev['t'] = round(anim_tracks.resolve_event_time(ev['anchor'], {'shots': new_shots, 'dur': sp['dur']}), 3)
                remapped += 1
            elif 't' in ev and isinstance(ev['t'], (int, float)):
                ev['t'] = _remap_t(ev['t'])

    # 2. Generic anim_props tracks with anchor fields or numeric t
    for ap in sp.get('anim_props', []) or []:
        if isinstance(ap, dict) and isinstance(ap.get('tracks'), dict):
            for _prop, keys in ap['tracks'].items():
                if not isinstance(keys, list):
                    continue
                for k in keys:
                    if isinstance(k, dict):
                        if k.get('anchor'):
                            k['t'] = round(anim_tracks.resolve_event_time(k['anchor'], {'shots': new_shots, 'dur': sp['dur']}), 3)
                            remapped += 1
                        elif 't' in k and isinstance(k['t'], (int, float)):
                            k['t'] = _remap_t(k['t'])

    # 3. Audio cues with explicit anchor
    for cue in sp.get('audio_cues', []) or []:
        if isinstance(cue, dict):
            if cue.get('anchor'):
                cue['t'] = round(anim_tracks.resolve_event_time(cue['anchor'], {'shots': new_shots, 'dur': sp['dur']}), 3)
                remapped += 1
            elif 't' in cue and isinstance(cue['t'], (int, float)):
                cue['t'] = _remap_t(cue['t'])

    # 3b. HF1.A7: Remap music_tracks segment anchors / timestamps cleanly after voice retiming
    for mt in sp.get('music_tracks', []) or []:
        if isinstance(mt, dict):
            if mt.get('anchor'):
                mt['t0'] = round(anim_tracks.resolve_event_time(mt['anchor'], {'shots': new_shots, 'dur': sp['dur']}), 3)
                remapped += 1
            elif 't0' in mt and isinstance(mt['t0'], (int, float)) and float(mt['t0']) > 0.0:
                mt['t0'] = _remap_t(mt['t0'])
            if 't1' in mt and isinstance(mt['t1'], (int, float)):
                mt['t1'] = _remap_t(mt['t1'])

    # 4. HF1.A6: Remap world.world_events cleanly after voice retiming (anchors OR numeric t0/t1)!
    wspec = sp.get('world')
    if isinstance(wspec, dict):
        for wev in wspec.get('world_events') or []:
            if not isinstance(wev, dict):
                continue
            dur_ev = None
            if isinstance(wev.get('t0'), (int, float)) and isinstance(wev.get('t1'), (int, float)):
                dur_ev = max(0.5, float(wev['t1']) - float(wev['t0']))
            elif isinstance(wev.get('dur'), (int, float)):
                dur_ev = max(0.5, float(wev['dur']))
            if wev.get('anchor'):
                new_t0 = round(anim_tracks.resolve_event_time(wev['anchor'], {'shots': new_shots, 'dur': sp['dur']}), 3)
                wev['t0'] = new_t0
                if wev.get('end_anchor'):
                    new_t1 = round(anim_tracks.resolve_event_time(wev['end_anchor'], {'shots': new_shots, 'dur': sp['dur']}), 3)
                    wev['t1'] = max(new_t0 + 0.25, new_t1)
                else:
                    wev['t1'] = round(min(float(sp['dur']), new_t0 + (dur_ev if dur_ev is not None else 2.0)), 3)
                remapped += 1
            else:
                if 't0' in wev and isinstance(wev['t0'], (int, float)):
                    wev['t0'] = _remap_t(wev['t0'])
                elif 't' in wev and isinstance(wev['t'], (int, float)):
                    wev['t'] = _remap_t(wev['t'])
                if 't1' in wev and isinstance(wev['t1'], (int, float)):
                    wev['t1'] = _remap_t(wev['t1'])
                    t0_cur = float(wev.get('t0', wev.get('t', 0.0)))
                    if float(wev['t1']) < t0_cur + 0.15:
                        wev['t1'] = round(t0_cur + (dur_ev if dur_ev is not None else 1.5), 3)

    return remapped


def run_kokoro_project(project_dir, pad_in=None, pad_out=None, tighten=True, device='cpu'):
    d = os.path.abspath(project_dir)
    tp = os.path.join(d, 'timed.json')
    sp = json.load(open(tp, encoding='utf8'))
    old_shots = [{'t0': float(s['t0']), 't1': float(s['t1'])} for s in sp['shots']]
    base_voice = sp.get('voice', 'af_heart')
    base_speed = float(sp.get('voice_speed', 1.0))
    p_in = float(pad_in if pad_in is not None else sp.get('voice_pad_in', 0.04 if tighten else 0.08))
    p_out = float(pad_out if pad_out is not None else sp.get('voice_pad_out', 0.12 if tighten else 0.25))
    fit_tight = bool(sp.get('tight_timing', tighten))
    cache = os.path.join(d, 'voice')
    os.makedirs(cache, exist_ok=True)

    pipes, lines = {}, []
    voices_used = set()
    profiles_used = {}
    speaker_voices = {}
    for i, s in enumerate(sp['shots']):
        txt_canon = spoken(s.get('text', ''))
        txt_tts = spoken(s.get('tts_text', txt_canon))
        if not txt_canon:
            lines.append(None)
            continue
        v = s.get('voice', base_voice)
        prof = voice_registry.resolve_voice(v)
        spd = float(s.get('voice_speed', prof.get('default_speed', base_speed) if 'voice_speed' not in sp else base_speed))
        spk = _infer_shot_speaker(s)
        voices_used.add(prof['id'])
        profiles_used[prof['id']] = {
            'speaker_id': prof.get('speaker_id'),
            'source_kind': prof.get('source_kind'),
            'spec_hash': prof.get('spec_hash'),
            'model_revision': prof.get('model_revision'),
        }
        speaker_voices[spk] = prof['id']
        a, w = synthesize_kokoro_line(pipes, txt_tts, v, spd, cache, device=device, trim=tighten)
        # Preserve exact canonical spoken words if internal tts_text only adapted punctuation for prosody
        canon_ws = txt_canon.split()
        if len(canon_ws) == len(w):
            for wi, cw in enumerate(canon_ws):
                w[wi][0] = cw
        lines.append((a, w, spk, prof['id']))
        print(f'  {i:3d} [{prof["id"]}/{spk}] {len(a) / SR:5.2f} s  {txt_canon[:56]}', flush=True)

    fps = int(sp.get('fps', 30))
    frame_locked = bool(sp.get('frame_locked_shots', False))
    t, moved = 0.0, 0
    for si, (s, ln) in enumerate(zip(sp['shots'], lines)):
        orig_dur = float(s['t1']) - float(s['t0'])
        s_in = float(s.get('pad_in', p_in))
        s_out = float(s.get('pad_out', p_out))
        if ln:
            speech_dur = len(ln[0]) / SR
            need = s_in + speech_dur + s_out
            if s.get('exact_dur') is not None:
                ex = float(s['exact_dur'])
                if s_in + speech_dur > ex + 0.02:
                    raise RuntimeError(
                        f'Shot {si} speech ({s_in + speech_dur:.3f}s) exceeds exact_dur={ex:.3f}s; '
                        'revise pacing/line instead of truncating voice!'
                    )
                nd = ex
            else:
                min_d = float(s.get('min_dur', 0.0))
                nd = max(need, min_d) if fit_tight else max(orig_dur, need)
        else:
            nd = float(s['exact_dur']) if s.get('exact_dur') is not None else orig_dur
        if frame_locked:
            f_start = int(round(t * fps))
            f_dur = max(1, int(round(nd * fps)))
            if ln and s.get('exact_dur') is None:
                # Never shorten below spoken duration + pad_in when rounding to integer frames
                min_f = int(np.ceil((s_in + len(ln[0]) / SR + min(s_out, 0.02)) * fps))
                f_dur = max(f_dur, min_f)
            t0_new = round(f_start / float(fps), 4)
            t1_new = round((f_start + f_dur) / float(fps), 4)
            nd = t1_new - t0_new
        else:
            t0_new, t1_new = round(t, 3), round(t + nd, 3)
        if abs(nd - orig_dur) > 1e-3 or abs(float(s['t0']) - t0_new) > 1e-3:
            moved += 1
        s['t0'], s['t1'] = t0_new, t1_new
        t = t1_new
    sp['dur'] = round(t, 4) if frame_locked else round(t, 3)

    remapped = _remap_spec_after_retime(sp, old_shots, sp['shots'])
    # Verify locked world-rule frames did not drift silently under voice retime
    wr_chk = sp.get('world_rules')
    if isinstance(wr_chk, dict):
        from blox import world_rules as _wr_mod
        for ev in wr_chk.get('events') or []:
            if ev.get('locked_frame') is not None:
                ef_now = _wr_mod._resolve_event_frame(ev, sp, fps=fps)
                if ef_now != int(ev['locked_frame']):
                    raise RuntimeError(
                        f"Voice retime shifted locked world_rules event for {ev.get('entity')} "
                        f"from frame {ev['locked_frame']} to {ef_now}"
                    )

    total = np.zeros(int(np.ceil(sp['dur'] * SR)) + SR, np.float32)
    words_legacy = []
    voice_timing = []
    for shot_idx, (s, ln) in enumerate(zip(sp['shots'], lines)):
        if not ln:
            continue
        a, w, spk, vid = ln
        s_in = float(s.get('pad_in', p_in))
        o = s['t0'] + s_in
        k = int(round(o * SR))
        total[k:k + len(a)] += a[:max(0, len(total) - k)]
        for item in w:
            wx, a0, a1 = item[0], float(item[1]), float(item[2])
            prov = item[3] if len(item) > 3 else 'native_kokoro'
            ws, we = round(o + a0, 3), round(o + a1, 3)
            words_legacy.append([wx, ws, we])
            voice_timing.append({
                'word': wx,
                'start': ws,
                'end': we,
                'shot_idx': shot_idx,
                'speaker': spk,
                'voice_id': vid,
                'provenance': prov,
            })

    total = total[:int(np.ceil(sp['dur'] * SR))]
    pk = float(np.abs(total).max() or 1.0)
    if pk > PEAK_CEIL:
        total = total / pk * PEAK_CEIL

    vo_path = os.path.join(d, 'vo.wav')
    vo_tmp = os.path.join(d, f'.vo.tmp.{os.getpid()}.wav')
    wavfile.write(vo_tmp, SR, (np.clip(total, -1.0, 1.0) * 32767).astype(np.int16))
    os.replace(vo_tmp, vo_path)

    _atomic_write_json(os.path.join(d, 'words.json'), words_legacy)
    _atomic_write_json(os.path.join(d, 'voice_timing.json'), voice_timing)
    _atomic_write_json(tp, sp)
    with open(os.path.join(d, '.voice_kokoro'), 'w', encoding='utf8') as fh:
        fh.write(','.join(sorted(voices_used)))

    ok_vo, vo_metrics = voice_registry.validate_voice_artifact(vo_path, os.path.join(d, 'words.json'))
    _atomic_write_json(os.path.join(d, 'voice_manifest.json'), {
        'schema_version': '1.0',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'backend': 'kokoro',
        'kokoro_version': _kokoro_version(),
        'model_repo': 'hexgrad/Kokoro-82M',
        'voices_used': sorted(voices_used),
        'profiles': profiles_used,
        'speaker_voices': speaker_voices,
        'word_count': len(words_legacy),
        'shots_retimed': moved,
        'events_remapped': remapped,
        'timing_provenance': sorted({w['provenance'] for w in voice_timing}),
        'voice_validation_ok': ok_vo,
        'voice_metrics': vo_metrics,
    })
    print(
        f'voice(kokoro): {len(words_legacy)} words, {sp["dur"]:.2f} s, '
        f'voices={sorted(voices_used)}, {moved} shots re-timed, {remapped} anchors remapped',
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
        and not os.path.exists(os.path.join(d, 'voice_manifest.json'))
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
