#!/usr/bin/env python3
"""Cinematic Sound Director, Stem Renderer & Cue-Sheet Builder (Stage A7).

Builds a sample-accurate sound plan anchored to the final retimed `timed.json`,
`world_rules` ticks/dissolves, and `voice_timing.json`, then renders separate stems:
  - VOICE_MASTER.wav
  - MUSIC_STEM.wav
  - SFX_STEM.wav
  - AMBIENCE_STEM.wav
  - MIX_MASTER.wav
  - SOUND_CUE_SHEET.csv

Preserves full compatibility with `kit/blox/post.py` legacy SFX names & music motifs.
"""
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import maximum_filter1d, uniform_filter1d

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for p in (str(HERE), str(REPO_ROOT / 'kit')):
    if p not in sys.path:
        sys.path.insert(0, p)

import sfx_registry
from blox import anim_tracks, world_rules
from blox import post as blox_post

SR = blox_post.SR


def resolve_cue_time(anchor: Any, spec: Dict[str, Any]) -> float:
    return anim_tracks.resolve_event_time(anchor, spec)


def build_sound_plan(
    spec: Dict[str, Any],
    events: Optional[List[Dict[str, Any]]] = None,
    word_timings: Optional[List[Any]] = None,
    catalog: Optional[Dict[str, Any]] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build deterministic semantic cue plan from retimed spec, world rules, and explicit audio_cues."""
    cat = catalog if catalog is not None else sfx_registry.load_catalog()
    dur = float(spec.get('dur', 0.0))
    cues: List[Dict[str, Any]] = []
    cid = 0

    def add_cue(
        shot_idx: int,
        actor_or_obj: str,
        reason: str,
        event_query: str,
        onset_s: float,
        bus: str = 'sfx',
        gain_db: float = -6.0,
        pan: float = 0.0,
        priority: int = 6,
        duration_s: Optional[float] = None,
        category: Optional[str] = None,
        asset_id: Optional[str] = None,
        intentional_lap: str = 'none',
        tags: Optional[List[str]] = None,
        prefer_procedural: bool = False,
    ):
        nonlocal cid
        if onset_s < -0.05 or onset_s >= dur:
            return
        onset_s = max(0.0, round(float(onset_s), 4))
        asset = None
        if asset_id:
            asset = next((a for a in cat.get('assets', []) if a['id'] == asset_id), None)
        if asset is None:
            asset = sfx_registry.find_sfx(
                event_query, tags=tags, category=category, duration=duration_s,
                seed=seed + cid, catalog=cat, prefer_procedural=prefer_procedural,
            )
        if asset is None:
            # Fallback to legacy built-in name if present
            if event_query in blox_post.SFX:
                cid += 1
                cues.append({
                    'event_id': f'CUE-{cid:03d}',
                    'shot_idx': shot_idx,
                    'actor_or_object': actor_or_obj,
                    'semantic_reason': reason,
                    'asset_id': f'LEGACY:{event_query}',
                    'source_kind': 'legacy_builtin',
                    'onset_s': onset_s,
                    'offset_s': round(min(dur, onset_s + (duration_s or 0.5)), 4),
                    'fade_in_s': 0.004,
                    'fade_out_s': 0.03,
                    'gain_db': float(gain_db),
                    'pan': float(np.clip(pan, -0.7, 0.7)),
                    'priority': int(priority),
                    'bus': bus,
                    'intentional_lap': intentional_lap,
                    'asset_obj': None,
                    'legacy_name': event_query,
                })
            return
        cid += 1
        d_eff = float(duration_s) if duration_s else float(asset.get('duration_s', 0.5))
        cues.append({
            'event_id': f'CUE-{cid:03d}',
            'shot_idx': shot_idx,
            'actor_or_object': actor_or_obj,
            'semantic_reason': reason,
            'asset_id': asset['id'],
            'source_kind': asset.get('source_kind', 'procedural_builtin'),
            'onset_s': onset_s,
            'offset_s': round(min(dur, onset_s + d_eff), 4),
            'fade_in_s': 0.02 if bus == 'ambience' else 0.003,
            'fade_out_s': 0.12 if bus == 'ambience' else 0.025,
            'gain_db': float(gain_db),
            'pan': float(np.clip(pan, -0.7, 0.7)),
            'priority': int(priority),
            'bus': bus,
            'intentional_lap': intentional_lap,
            'asset_obj': asset,
            'legacy_name': None,
        })

    # 1. Explicit spec['audio_cues'] (highest editorial intent)
    for raw in spec.get('audio_cues', []) or []:
        if not isinstance(raw, dict):
            continue
        t_val = resolve_cue_time(raw['anchor'], spec) if raw.get('anchor') else float(raw.get('t', 0.0))
        add_cue(
            shot_idx=int(raw.get('shot_idx', -1)),
            actor_or_obj=str(raw.get('actor') or raw.get('object') or 'scene'),
            reason=str(raw.get('reason') or raw.get('event') or 'authored_cue'),
            event_query=str(raw.get('event') or raw.get('sfx') or 'ui_click'),
            onset_s=t_val,
            bus=str(raw.get('bus', 'sfx')),
            gain_db=float(raw.get('gain_db', -6.0)),
            pan=float(raw.get('pan', 0.0)),
            priority=int(raw.get('priority', 8)),
            duration_s=raw.get('duration_s'),
            category=raw.get('category'),
            asset_id=raw.get('asset_id'),
            intentional_lap=str(raw.get('intentional_lap', 'none')),
            tags=raw.get('tags'),
            prefer_procedural=bool(raw.get('prefer_procedural', False)),
        )

    # 2. Automatic world-rule tick & dissolve cues (when world_rules present and not disabled)
    wr = spec.get('world_rules')
    if isinstance(wr, dict) and spec.get('auto_rule_sfx', True):
        wr_events = wr.get('events') or []
        for ent in wr.get('entities', []):
            rule_ticks = world_rules.extract_rule_tick_events(ent, wr_events, dur, fps=int(spec.get('fps', 30)), timeline=spec)
            for ev in rule_ticks:
                kind = ev.get('event')
                if kind == 'value_change' and ent.get('mode') == 'countdown':
                    val = ev.get('value')
                    if isinstance(val, (int, float)):
                        ival = int(round(val))
                        if 1 <= ival <= 10:
                            is_alert = (ival == 10 and ent.get('urgent_threshold') == 10)
                            add_cue(
                                shot_idx=-1,
                                actor_or_obj=ev['entity'],
                                reason=f'countdown_red_alert_{ival}' if is_alert else f'countdown_tick_{ival}',
                                event_query='timer_tick_urgent' if (ival <= 3 or is_alert) else 'timer_tick_crisp',
                                onset_s=float(ev['t']),
                                bus='sfx',
                                gain_db=-4.5 if is_alert else (-5.0 if ival <= 3 else -7.5),
                                priority=9,
                                category='countdown_ui',
                                prefer_procedural=True,
                            )
                        elif ival == 0:
                            add_cue(
                                shot_idx=-1,
                                actor_or_obj=ev['entity'],
                                reason='countdown_zero_chime',
                                event_query='counter_chime',
                                onset_s=float(ev['t']),
                                bus='sfx',
                                gain_db=-6.0,
                                priority=9,
                                category='countdown_ui',
                                prefer_procedural=True,
                            )
                elif kind == 'dissolve':
                    add_cue(
                        shot_idx=-1,
                        actor_or_obj=ev['entity'],
                        reason='timer_dissolve_shimmer',
                        event_query='timer_dissolve',
                        onset_s=float(ev['t']),
                        bus='sfx',
                        gain_db=-4.5,
                        priority=10,
                        category='magic_transform',
                        prefer_procedural=True,
                    )

    # 3. Weather / environment continuity cues from shots (rain -> continuous ambience bed)
    rain_spans: List[List[float]] = []
    for si, sh in enumerate(spec.get('shots', [])):
        if sh.get('weather') == 'rain' or sh.get('mood') in ('rainy', 'rainy_r2'):
            t0, t1 = float(sh['t0']), float(sh['t1'])
            if rain_spans and abs(rain_spans[-1][1] - t0) <= 0.05:
                rain_spans[-1][1] = t1
            else:
                rain_spans.append([t0, t1])
    for sp0, sp1 in rain_spans:
        add_cue(
            shot_idx=-1,
            actor_or_obj='weather',
            reason='rain_continuity_bed',
            event_query='rain_steady',
            onset_s=sp0,
            bus='ambience',
            gain_db=-26.0,
            priority=5,
            duration_s=sp1 - sp0,
            category='weather_env',
            prefer_procedural=True,
        )

    # 4. Shot-level legacy sfx[] cues + foley footsteps
    for si, sh in enumerate(spec.get('shots', [])):
        t0, t1 = float(sh['t0']), float(sh['t1'])
        for c_str in sh.get('sfx', []) or []:
            nm, _, dt = str(c_str).partition('@')
            off = float(dt) if dt else 0.0
            if nm in ('rain', 'drizzle'):
                add_cue(si, 'weather', f'shot_sfx_{nm}', nm, t0 + off, bus='ambience', gain_db=-26.0,
                        duration_s=max(0.5, t1 - (t0 + off)), priority=5, category='weather_env', prefer_procedural=True)
            else:
                add_cue(si, 'shot', f'shot_sfx_{nm}', nm, t0 + off, bus='sfx',
                        gain_db=float(blox_post.SFX_GAIN.get(nm, -6.0)), priority=7)
        for act in sh.get('actors', []) or []:
            if act.get('walkTo') and act.get('anim') in ('walk', 'run', 'walk_isolated') and act.get('at'):
                p0, p1 = act['at'][:2], act['walkTo'][:2]
                dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                v = dist / max(t1 - t0, 0.1)
                if v > 0.05:
                    run = act['anim'] == 'run'
                    stride = (4.0 if run else 2.6) / (0.6 if run else 1.0)
                    per = stride / v
                    c = 0.25
                    surf = 'grass' if (spec.get('places', {}).get(sh['set'], {}).get('ground') == 'grass') else 'tile'
                    while c * per < t1 - t0 - 0.05:
                        add_cue(si, act['who'], f'footstep_{surf}', f'footstep_{surf}', t0 + c * per,
                                bus='sfx', gain_db=-14.0, pan=float(np.clip(p0[0] / 12.0, -0.35, 0.35)),
                                priority=4, category='footsteps_foley', prefer_procedural=True)
                        c += 0.5

    cues.sort(key=lambda x: (x['onset_s'], -x['priority'], x['event_id']))
    return cues


def write_cue_sheet_csv(cues: List[Dict[str, Any]], out_csv: Path) -> Path:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        'event_id', 'shot_idx', 'actor_or_object', 'semantic_reason', 'asset_id', 'source_kind',
        'onset_s', 'offset_s', 'fade_in_s', 'fade_out_s', 'gain_db', 'pan', 'priority', 'bus', 'intentional_lap',
    ]
    with out_csv.open('w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for c in cues:
            w.writerow({k: c.get(k, '') for k in fields})
    return out_csv


def mix_master(
    vo: np.ndarray,
    music: np.ndarray,
    sfx: np.ndarray,
    ambience: np.ndarray,
    has_vo: bool = True,
    target_lufs: float = -14.0,
    tp_ceil: float = -1.0,
) -> np.ndarray:
    """Dialogue-first stereo master with per-bus protection and lookahead true-peak limiting."""
    N = len(vo)
    pre = vo + music + sfx + ambience
    cur = blox_post.lufs(pre)
    g = 10.0 ** ((target_lufs - cur) / 20.0) if cur > -70.0 else 1.0

    def _run(gain):
        return blox_post.limit(
            blox_post.limit(vo * gain, -2.8)
            + blox_post.limit(music * gain, -4.5)
            + blox_post.limit(sfx * gain, -3.2)
            + blox_post.limit(ambience * gain, -12.0),
            blox_post.TGT['ceil'],
        )

    out = _run(g)
    for _ in range(5):
        err = target_lufs - blox_post.lufs(out)
        if abs(err) < 0.12:
            break
        g *= 10.0 ** (err / 20.0)
        out = _run(g)
    tp = blox_post.true_peak(out)
    if tp > tp_ceil:
        out = out * (10.0 ** ((tp_ceil - 0.08 - tp) / 20.0))
    return out.astype(np.float32)


def render_stems(
    project_dir: str,
    spec: Dict[str, Any],
    cues: Optional[List[Dict[str, Any]]] = None,
    words: Optional[List[Any]] = None,
    out_dir: Optional[str] = None,
    packs_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Render & write separate 48 kHz stereo stems + master + cue sheet CSV."""
    d = Path(project_dir).resolve()
    target_dir = Path(out_dir).resolve() if out_dir else (d / 'stems')
    target_dir.mkdir(parents=True, exist_ok=True)
    T = float(spec['dur'])
    N = int(round(T * SR))

    # 1. VOICE_MASTER stem
    vo = np.zeros((N, 2), dtype=np.float64)
    vp = d / 'vo.wav'
    has_vo = vp.is_file()
    if has_vo:
        v = blox_post.read_audio(str(vp))[:N]
        vo[:len(v)] = blox_post.as2(v)
        vl = blox_post.lufs(vo)
        if vl > -70.0:
            vo *= 10.0 ** ((blox_post.TGT['vo'] - vl) / 20.0)
            vo = blox_post.compress(vo, -26.0, 3.0)
            vl2 = blox_post.lufs(vo)
            if vl2 > -70.0:
                vo *= 10.0 ** ((blox_post.TGT['vo'] - vl2) / 20.0)

    w_list = words if words is not None else blox_post.load_words(str(d))
    w_eff = w_list if has_vo else []

    # 2. MUSIC_STEM (licensed external NCS / procedural track timeline OR legacy coded bed, smoothly ducked under dialogue)
    secs = blox_post.music_plan(spec)
    holes = blox_post.holes_plan(spec, secs, w_eff)
    # Optional deliberate tension gaps from spec['music_gaps'] = [[anchor_or_t0, dur_s], ...]
    for gap in (spec.get('music_gaps') or []):
        gt0 = world_rules.resolve_event_time(gap[0], spec) if isinstance(gap[0], str) else float(gap[0])
        gd = float(gap[1])
        holes.append((max(0.0, gt0), min(T, gt0 + gd)))

    used_music_tracks: List[str] = []
    music_provenance: List[Dict[str, Any]] = []
    if spec.get('music_tracks'):
        import shutil as _shutil, subprocess as _sp
        import music_registry
        ffmpeg_bin = _shutil.which('ffmpeg') or 'ffmpeg'
        music = np.zeros((N, 2), dtype=np.float64)
        shots_list = spec.get('shots') or []
        for seg in spec['music_tracks']:
            req_tid = str(seg['track_id'])
            tid = req_tid
            fallback_used = False
            tr, lp = music_registry.ensure_track_local(tid, allow_network=False)
            if lp is None or not lp.is_file():
                if spec.get('strict_external_music'):
                    raise FileNotFoundError(f'Requested external music track {req_tid!r} is missing from local cache (strict_external_music=True)')
                # Clean fallback to ORIGINAL_PROCEDURAL if offline external cache absent
                fallback_id = seg.get('fallback_track_id', 'PROC-PHONK-MELODIC')
                tr, lp = music_registry.ensure_track_local(fallback_id, allow_network=False)
                tid = fallback_id
                fallback_used = True
            used_music_tracks.append(tid)
            music_provenance.append({
                'requested_track_id': req_tid,
                'used_track_id': tid,
                'fallback_used': fallback_used,
                'origin': tr.get('origin'),
                'status': tr.get('status'),
                'local_sha256': tr.get('local_sha256'),
                'src_offset_s': float(seg.get('src_offset_s', 0.0)),
                'license_name': tr.get('license_name'),
            })
            if 'start_t' in seg:
                t0 = float(seg['start_t'])
            elif 'start_anchor' in seg:
                t0 = world_rules.resolve_event_time(seg['start_anchor'], spec)
            elif 'start_shot' in seg and 0 <= int(seg['start_shot']) < len(shots_list):
                t0 = float(shots_list[int(seg['start_shot'])]['t0'])
            else:
                t0 = 0.0
            if 'end_t' in seg:
                t1 = float(seg['end_t'])
            elif 'end_anchor' in seg:
                t1 = world_rules.resolve_event_time(seg['end_anchor'], spec)
            elif 'end_shot' in seg and 0 <= int(seg['end_shot']) < len(shots_list):
                t1 = float(shots_list[int(seg['end_shot'])]['t1'])
            else:
                t1 = T
            t0, t1 = max(0.0, t0), min(T, t1)
            seg_dur = t1 - t0
            if seg_dur <= 0.05:
                continue
            src_off = float(seg.get('src_offset_s', 0.0))
            r_dec = _sp.run(
                [ffmpeg_bin, '-v', 'error', '-ss', f'{src_off:.3f}', '-i', str(lp),
                 '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-'],
                capture_output=True, check=True,
            )
            arr = np.frombuffer(r_dec.stdout, dtype=np.float32).reshape(-1, 2).astype(np.float64)
            want_n = int(round(seg_dur * SR))
            if len(arr) == 0:
                continue
            if len(arr) < want_n:
                reps = int(math.ceil(want_n / len(arr)))
                arr = np.tile(arr, (reps, 1))
            arr = arr[:want_n].copy()
            # Normalize section to target music bed LUFS before speech ducking
            tgt_lufs = float(seg.get('lufs', -19.0))
            cur_l = blox_post.lufs(arr)
            if cur_l > -70.0:
                arr *= 10.0 ** ((tgt_lufs - cur_l) / 20.0)
            fi = min(int(float(seg.get('fade_in_s', 0.25)) * SR), want_n // 2)
            fo = min(int(float(seg.get('fade_out_s', 0.60)) * SR), want_n // 2)
            if fi > 1:
                arr[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
            if fo > 1:
                arr[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]
            blox_post.put(music, arr, t0)
        # Smooth speech-forward ducking envelope (-11 dB under active speech so voice stays crystal clear!)
        ctl = np.zeros(int(T * 1000) + 2)
        for a, b in blox_post.speech_regions(w_eff):
            ctl[max(0, int((a - 0.07) * 1000)):int((b + 0.18) * 1000)] = 1.0
        ctl = uniform_filter1d(ctl, 95)
        duck_db = float(spec.get('music_duck_db', -10.5))
        music *= 10.0 ** (np.interp(np.arange(N) / SR, np.arange(len(ctl)) / 1000.0, ctl * duck_db) / 20.0)[:, None]
        if used_music_tracks:
            music_registry.write_music_credits(used_music_tracks, target_dir / 'MUSIC_CREDITS.txt', target_dir / 'MUSIC_RIGHTS.csv')
    else:
        music = blox_post.music_bed(spec, secs, holes)[:N]
        if len(music) < N:
            music = np.concatenate([music, np.zeros((N - len(music), 2))])
        ctl = np.zeros(int(T * 1000) + 2)
        for a, b in blox_post.speech_regions(w_eff):
            ctl[max(0, int((a - 0.06) * 1000)):int((b + 0.16) * 1000)] = 1.0
        ctl = uniform_filter1d(ctl, 60)
        dd = np.zeros_like(ctl)
        for a, b, mood in secs:
            lvl = blox_post.MOOD_LVL.get(mood)
            if lvl is not None:
                dd[int(a * 1000):int(b * 1000) + 1] = max(-6.0, blox_post.TGT['under'] - lvl) if mood == 'hit' else min(0.0, blox_post.TGT['under'] - lvl)
        music *= 10.0 ** (np.interp(np.arange(N) / SR, np.arange(len(ctl)) / 1000.0, ctl * dd) / 20.0)[:, None]

    # 3. SFX_STEM & AMBIENCE_STEM (from cues with priority stacking guard)
    cue_plan = cues if cues is not None else build_sound_plan(spec, word_timings=w_eff)
    sfx_bus = np.zeros((N, 2), dtype=np.float64)
    amb_bus = np.zeros((N, 2), dtype=np.float64)
    rng = np.random.default_rng(17)

    # Stacking guard for one-shot SFX (max 3 simultaneous, higher priority wins)
    one_shots = [c for c in cue_plan if c['bus'] == 'sfx']
    amb_cues = [c for c in cue_plan if c['bus'] == 'ambience']
    kept_sfx = []
    for c in sorted(one_shots, key=lambda x: (-x['priority'], x['onset_s'])):
        a0, b0 = c['onset_s'], max(c['onset_s'] + 0.05, c['offset_s'])
        pts = [a0] + [k['onset_s'] for k in kept_sfx if a0 <= k['onset_s'] < b0]
        if all(1 + sum(k['onset_s'] <= p < max(k['onset_s'] + 0.05, k['offset_s']) for k in kept_sfx) <= 3 for p in pts):
            kept_sfx.append(c)

    for c in kept_sfx + amb_cues:
        if c.get('asset_obj') is not None:
            a = sfx_registry.resolve_asset_audio(c['asset_obj'], packs_root=packs_root)
        elif c.get('legacy_name'):
            a = blox_post.sfx_asset(c['legacy_name'], rng)
        else:
            continue
        a = blox_post.as2(a)
        if c['bus'] == 'ambience':
            want_d = max(0.2, c['offset_s'] - c['onset_s'])
            a = blox_post.loop_to(blox_post.trim_on(a, -18), want_d, fade_in=c['fade_in_s'], fade_out=c['fade_out_s'])
            al = blox_post.lufs(a)
            if al > -75.0:
                a *= 10.0 ** ((c['gain_db'] - al) / 20.0)
            blox_post.put(amb_bus, a, c['onset_s'])
        else:
            a = blox_post.trim_on(a, -28)
            pk = float(np.abs(a).max() or 1.0)
            # Scale relative to voice ceiling (-16 LUFS) + cue gain_db
            a = (a / pk) * (10.0 ** ((c['gain_db'] - 8.0) / 20.0))
            if c.get('pan'):
                p = float(c['pan'])
                a = a * np.array([math.sqrt(1 - p) if p > 0 else 1.0, math.sqrt(1 + p) if p < 0 else 1.0])
            blox_post.put(sfx_bus, a, c['onset_s'])

    # Subtle room tone on ambience bus if enabled and ambience bus is very quiet
    if spec.get('room_tone', True):
        rt_rng = np.random.default_rng(77)
        rt = blox_post.filt(rt_rng.standard_normal((N, 2)), 'bandpass', [140, 2600])
        rt *= 10.0 ** ((-42.0 - blox_post.lufs(rt)) / 20.0)
        amb_bus += rt

    # Keep SFX bus cleanly under VO
    if has_vo and blox_post.lufs(sfx_bus) > (blox_post.TGT['vo'] - 5.0):
        over = blox_post.lufs(sfx_bus) - (blox_post.TGT['vo'] - 5.0)
        sfx_bus *= 10.0 ** (-over / 20.0)

    for a, b in holes:
        i0, i1 = max(0, int(a * SR)), min(N, int(b * SR))
        if i1 > i0:
            # Click-free 15ms ramp into and out of deliberate tension gap
            fade_n = min(int(0.015 * SR), (i1 - i0) // 2)
            music[i0:i1] = 0.0
            if fade_n > 1 and i0 >= fade_n:
                music[i0 - fade_n:i0] *= np.linspace(1.0, 0.0, fade_n)[:, None]
            if fade_n > 1 and i1 + fade_n <= N:
                music[i1:i1 + fade_n] *= np.linspace(0.0, 1.0, fade_n)[:, None]

    master = mix_master(vo, music, sfx_bus, amb_bus, has_vo=has_vo)
    music_free_master = mix_master(vo, np.zeros_like(music), sfx_bus, amb_bus, has_vo=has_vo) if spec.get('export_music_free') else None

    def _save(name: str, arr: np.ndarray) -> str:
        p = target_dir / name
        tmp = target_dir / f'.{name}.tmp.{os.getpid()}.wav'
        wavfile.write(str(tmp), SR, np.clip(arr, -1.0, 1.0).astype(np.float32))
        os.replace(tmp, p)
        return str(p)

    paths = {
        'VOICE_MASTER': _save('VOICE_MASTER.wav', vo),
        'MUSIC_STEM': _save('MUSIC_STEM.wav', music),
        'SFX_STEM': _save('SFX_STEM.wav', sfx_bus),
        'AMBIENCE_STEM': _save('AMBIENCE_STEM.wav', amb_bus),
        'MIX_MASTER': _save('MIX_MASTER.wav', master),
        'SOUND_CUE_SHEET': str(write_cue_sheet_csv(kept_sfx + amb_cues, target_dir / 'SOUND_CUE_SHEET.csv')),
    }
    prov_doc = {
        'music_tracks': music_provenance,
        'sfx_cues_used': [
            {
                'event_id': c['event_id'],
                'semantic_reason': c['semantic_reason'],
                'asset_id': c['asset_id'],
                'source_kind': c['source_kind'],
                'onset_s': c['onset_s'],
                'bus': c['bus'],
                'sha256': (c.get('asset_obj') or {}).get('sha256', ''),
                'license': (c.get('asset_obj') or {}).get('license', 'MIT-original-procedural'),
            }
            for c in kept_sfx + amb_cues
        ],
    }
    prov_p = target_dir / 'AUDIO_PROVENANCE.json'
    prov_p.write_text(json.dumps(prov_doc, indent=2), encoding='utf8')
    paths['AUDIO_PROVENANCE'] = str(prov_p)
    if music_free_master is not None:
        paths['MIX_MUSIC_FREE'] = _save('MIX_MUSIC_FREE.wav', music_free_master)
    return {
        'paths': paths,
        'master_audio': master,
        'music_free_audio': music_free_master,
        'used_music_tracks': used_music_tracks,
        'music_provenance': music_provenance,
        'cues_kept': len(kept_sfx) + len(amb_cues),
        'cues_planned': len(cue_plan),
        'metrics': {
            'voice_lufs': round(blox_post.lufs(vo), 2),
            'music_lufs': round(blox_post.lufs(music), 2),
            'sfx_lufs': round(blox_post.lufs(sfx_bus), 2),
            'ambience_lufs': round(blox_post.lufs(amb_bus), 2),
            'master_lufs': round(blox_post.lufs(master), 2),
            'master_tp_dbtp': round(blox_post.true_peak(master), 2),
        },
    }
