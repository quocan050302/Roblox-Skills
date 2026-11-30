#!/usr/bin/env python3
"""Strict, pure-Python schema validator & legacy normalizer for `timed.json` (A3).

Runs BEFORE expensive Blender compilation and AFTER voice retiming.
Rejects NaN/Inf, shot gaps/overlaps, unknown actors/sets/animations/expressions/cameras,
invalid parent/attachment cycles, out-of-bounds event anchors, and malformed world_rules.
"""
import argparse
import json
import math
import sys
from pathlib import Path

KIT_BLOX = Path(__file__).resolve().parents[1] / 'kit' / 'blox'
if str(KIT_BLOX) not in sys.path:
    sys.path.insert(0, str(KIT_BLOX))
from anim_tracks import VALID_INTERPS, resolve_event_time
from world_rules import VALID_TRANSITIONS, validate_countdown_schedule

SCHEMA_VERSION = '2.0'

VALID_ANIMS = {
    'idle', 'talk', 'walk', 'run', 'point', 'shrug', 'shock', 'scared', 'cheer', 'eat',
    'cross_arms', 'think', 'sad', 'angry', 'wave', 'sit', 'facepalm',
    'nod', 'headshake', 'flinch', 'slump', 'jump_joy', 'surrender', 'head_tilt',
    'what', 'clap', 'lean_in',
    # A4 emotional & contact acting poses
    'sit_bench', 'sit_scared', 'reach_shoulder', 'comfort_sit', 'look_up',
    'walk_isolated', 'hesitate', 'warm_smile_stand',
    # R2.A2 + R2.A9.R1 snappy motivated storytelling poses
    'check_overhead', 'point_shock', 'recoil', 'whisper_gossip', 'huddle_rain', 'reach_comfort',
    'offer_hand', 'accept_hand',
}
VALID_EXPRS = {
    'neutral', 'smile', 'grin', 'laugh', 'shock', 'scared', 'sad', 'worried',
    'angry', 'smug', 'think', 'blink',
    # A4 emotional aliases/states
    'curious', 'isolated', 'fear', 'compassion', 'relief',
    # R2.A2 classic Roblox storytelling faces
    'suspicion', 'shame', 'empathy', 'joy',
}
VALID_HAIRS = {
    'short', 'curly', 'spiky', 'cap', 'long', 'pigtails', 'bald', 'bun', 'grey_old',
    'messy', 'beanie', 'cap_backwards', 'side_sweep',
}
VALID_MOODS = {'sunny', 'storm', 'night', 'rainy', 'warm_relief', 'golden', 'roblox_day', 'rainy_r2'}
VALID_CAMS = {
    'ecu', 'cu', 'mcu', 'ms', 'mls', 'ws', 'ews', 'ots', 'low', 'worm',
    'ground', 'high', 'top', 'ins', 'pov', 'two', 'est', 'ws_track', 'react',
}
VALID_RIG_KINDS = {
    'magnet_pipe_rig',
    'generic_track',
    'floating_counter',
    'floating_symbol',
    'rule_display',
    'attachable_prop',
    'particle_dissolve',
}
VALID_BONES = {
    'root', 'torso', 'head',
    'upper_arm.L', 'lower_arm.L', 'hand.L',
    'upper_arm.R', 'lower_arm.R', 'hand.R',
    'upper_leg.L', 'lower_leg.L', 'foot.L',
    'upper_leg.R', 'lower_leg.R', 'foot.R',
}
BUILTIN_SETS = {
    'Street', 'Kitchen', 'Gym', 'MusicRow', 'TownPool',
    'Bedroom', 'LivingRoom', 'Classroom', 'Office', 'Cafe',
    'Park', 'Beach', 'Forest', 'Hallway', 'Rooftop', 'Lab', 'Workshop',
}


def _walk_numbers(obj, path='root', errors=None):
    if errors is None:
        errors = []
    if isinstance(obj, bool):
        return errors
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            errors.append(f'{path}: non-finite number ({obj})')
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _walk_numbers(v, f'{path}[{i}]', errors)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _walk_numbers(v, f'{path}.{k}', errors)
    return errors


def normalize_legacy_spec(spec):
    """Upgrade a legacy v1 timed.json into normalized v2 form without losing keys."""
    out = dict(spec)
    out.setdefault('schema_version', SCHEMA_VERSION)
    out.setdefault('fps', 30)
    out.setdefault('aspect', '9:16')
    out.setdefault('places', {})
    out.setdefault('things', {})
    out.setdefault('anim_props', {})
    out.setdefault('world_rules', {})
    out.setdefault('crowd', [])
    out.setdefault('beats', {})
    return out


def validate_spec(spec, strict=True):
    """Validate a project spec dict. Returns (ok: bool, errors: list[str], warnings: list[str])."""
    errors = []
    warnings = []
    if not isinstance(spec, dict):
        return False, ['Spec must be a JSON object'], []

    _walk_numbers(spec, 'spec', errors)

    dur = spec.get('dur')
    if not isinstance(dur, (int, float)) or isinstance(dur, bool) or dur <= 0:
        errors.append(f'spec.dur must be positive finite number, got {dur!r}')
        dur = 0.0
    else:
        dur = float(dur)

    fps = spec.get('fps', 30)
    if not isinstance(fps, int) or fps <= 0:
        errors.append(f'spec.fps must be positive int, got {fps!r}')

    if spec.get('style') is not None:
        import style_registry as _sr
        if str(spec['style']) not in _sr.valid_style_ids():
            errors.append(f"spec.style: unknown style profile {spec['style']!r}")

    cast = spec.get('cast')
    if not isinstance(cast, dict):
        errors.append('spec.cast must be an object mapping actor names to specs')
        cast = {}
    else:
        for cname, cspec in cast.items():
            if isinstance(cspec, dict) and cspec.get('hair') and strict and cspec['hair'] not in VALID_HAIRS:
                errors.append(f'cast.{cname}: unsupported hair {cspec["hair"]!r}')
    crowd_names = set()
    for c_idx, c_item in enumerate(spec.get('crowd') or []):
        if not isinstance(c_item, dict):
            errors.append(f'crowd[{c_idx}] must be an object')
            continue
        cid = c_item.get('id') or c_item.get('prefix')
        if cid:
            crowd_names.add(str(cid))

    places = spec.get('places') or {}
    valid_sets = set(places.keys()) | BUILTIN_SETS
    world_cfg = spec.get('world')
    if isinstance(world_cfg, dict):
        if world_cfg.get('set_name'):
            valid_sets.add(str(world_cfg['set_name']))
        if world_cfg.get('world_id'):
            valid_sets.add(str(world_cfg['world_id']))
        from world.world_schema import validate_world_spec as _validate_world_spec
        _wok, _werrs, _wwarns, _ = _validate_world_spec(world_cfg)
        if not _wok:
            errors.extend([f'world: {e}' for e in _werrs])
        warnings.extend([f'world: {w}' for w in _wwarns])
    elif world_cfg is not None:
        errors.append('spec.world must be an object')

    shots = spec.get('shots')
    if not isinstance(shots, list) or not shots:
        errors.append('spec.shots must be a non-empty list')
        shots = []

    prev_t1 = 0.0
    for si, s in enumerate(shots):
        if not isinstance(s, dict):
            errors.append(f'shots[{si}] must be an object')
            continue
        t0, t1 = s.get('t0'), s.get('t1')
        if not (isinstance(t0, (int, float)) and isinstance(t1, (int, float))) or t1 <= t0:
            errors.append(f'shots[{si}]: invalid time range t0={t0}, t1={t1}')
        else:
            if si == 0 and abs(float(t0)) > 0.02:
                errors.append(f'shots[0]: must start at t0=0.0, got {t0}')
            if si > 0 and abs(float(t0) - prev_t1) > 0.02:
                errors.append(f'shots[{si}]: gap or overlap with previous shot (t0={t0}, prev_t1={prev_t1})')
            prev_t1 = float(t1)

        st_nm = s.get('set')
        if st_nm not in valid_sets:
            errors.append(f'shots[{si}]: unknown set {st_nm!r}')

        cam = s.get('cam', 'ms')
        if strict and cam not in VALID_CAMS:
            errors.append(f'shots[{si}]: unsupported cam preset {cam!r}')
        mood = s.get('mood')
        if strict and mood is not None and mood not in VALID_MOODS:
            errors.append(f'shots[{si}]: unsupported mood {mood!r}')

        seen_actors = set()
        for ai, a in enumerate(s.get('actors') or []):
            who = a.get('who')
            if who not in cast:
                errors.append(f'shots[{si}].actors[{ai}]: unknown actor {who!r}')
            if who in seen_actors:
                errors.append(f'shots[{si}]: duplicate actor {who!r} in same shot')
            seen_actors.add(who)
            an = a.get('anim', 'idle')
            if strict and an not in VALID_ANIMS:
                errors.append(f'shots[{si}].actors[{ai}] ({who}): unsupported anim {an!r}')
            for _, an2 in (a.get('animAt') or []):
                if strict and an2 not in VALID_ANIMS:
                    errors.append(f'shots[{si}].actors[{ai}] ({who}): unsupported animAt {an2!r}')
            fc = a.get('face', 'neutral')
            if strict and fc not in VALID_EXPRS:
                errors.append(f'shots[{si}].actors[{ai}] ({who}): unsupported face {fc!r}')
            for _, fc2 in (a.get('faceAt') or []):
                if strict and fc2 not in VALID_EXPRS:
                    errors.append(f'shots[{si}].actors[{ai}] ({who}): unsupported faceAt {fc2!r}')

    if shots and dur > 0 and abs(prev_t1 - dur) > 0.05:
        errors.append(f'Timeline mismatch: last shot ends at {prev_t1:.3f}s != spec.dur {dur:.3f}s')

    # Validate anim_props
    anim_props = spec.get('anim_props') or {}
    if not isinstance(anim_props, dict):
        errors.append('spec.anim_props must be an object')
        anim_props = {}
    parent_map = {}
    for nm, cfg in anim_props.items():
        if not isinstance(cfg, dict):
            errors.append(f'anim_props.{nm}: must be an object')
            continue
        kind = cfg.get('kind', 'magnet_pipe_rig')
        if kind not in VALID_RIG_KINDS:
            errors.append(f'anim_props.{nm}: unsupported rig kind {kind!r}')
        set_nm = cfg.get('set')
        if set_nm and set_nm not in valid_sets:
            errors.append(f'anim_props.{nm}: unknown set {set_nm!r}')
        att = cfg.get('attach')
        if att:
            act = att.get('actor')
            bone = att.get('bone', 'head')
            if act and act not in cast and act not in crowd_names:
                errors.append(f'anim_props.{nm}.attach: unknown actor {act!r}')
            if bone not in VALID_BONES:
                errors.append(f'anim_props.{nm}.attach: unsupported bone {bone!r}')
        if cfg.get('parent'):
            parent_map[nm] = cfg['parent']
        for tname, tr in (cfg.get('tracks') or {}).items():
            if not isinstance(tr, dict):
                continue
            interp = tr.get('interp', 'linear')
            if interp not in VALID_INTERPS:
                errors.append(f'anim_props.{nm}.tracks.{tname}: invalid interp {interp!r}')
            for ki, key in enumerate(tr.get('keys') or []):
                if 'interp' in key and key['interp'] not in VALID_INTERPS:
                    errors.append(f'anim_props.{nm}.tracks.{tname}.keys[{ki}]: invalid interp {key["interp"]!r}')
                try:
                    kt = resolve_event_time(key['anchor'], spec) if 'anchor' in key else float(key['t'])
                    if dur > 0 and (kt < -0.05 or kt > dur + 0.25):
                        errors.append(f'anim_props.{nm}.tracks.{tname}.keys[{ki}]: time {kt:.3f}s outside [0, {dur:.3f}]')
                except Exception as exc:
                    errors.append(f'anim_props.{nm}.tracks.{tname}.keys[{ki}]: {exc}')

    # Parent cycle detection
    for nm in parent_map:
        seen = set()
        cur = nm
        while cur in parent_map:
            if cur in seen:
                errors.append(f'anim_props parent cycle involving {nm!r}')
                break
            seen.add(cur)
            nxt = parent_map[cur]
            if nxt not in anim_props:
                errors.append(f'anim_props.{cur}: parent {nxt!r} does not exist')
                break
            cur = nxt

    # Validate declarative world_rules
    wr = spec.get('world_rules') or {}
    if wr:
        if not isinstance(wr, dict):
            errors.append('spec.world_rules must be an object')
        else:
            entities = wr.get('entities') or []
            ent_ids = set()
            for ei, ent in enumerate(entities):
                eid = ent.get('id')
                if not eid:
                    errors.append(f'world_rules.entities[{ei}]: missing id')
                    continue
                if eid in ent_ids:
                    errors.append(f'world_rules.entities: duplicate entity id {eid!r}')
                ent_ids.add(eid)
                att = ent.get('attach') or {}
                if att.get('actor') and att['actor'] not in cast and att['actor'] not in crowd_names:
                    errors.append(f'world_rules.entities[{eid}]: unknown attached actor {att["actor"]!r}')
                if att.get('bone') and att['bone'] not in VALID_BONES:
                    errors.append(f'world_rules.entities[{eid}]: unsupported bone {att["bone"]!r}')
            for evi, ev in enumerate(wr.get('events') or []):
                eid = ev.get('entity')
                if eid not in ent_ids:
                    errors.append(f'world_rules.events[{evi}]: unknown entity {eid!r}')
                act = ev.get('transition') or ev.get('action')
                if act not in VALID_TRANSITIONS:
                    errors.append(f'world_rules.events[{evi}]: unsupported transition {act!r}')
                try:
                    if 'frame' in ev and ev['frame'] is not None:
                        et = float(ev['frame']) / float(max(1, fps))
                    elif 'anchor' in ev:
                        et = resolve_event_time(ev['anchor'], spec)
                    else:
                        et = float(ev.get('t', 0.0))
                    if dur > 0 and (et < -0.05 or et > dur + 0.25):
                        errors.append(f'world_rules.events[{evi}]: resolved time {et:.3f}s outside [0, {dur:.3f}]')
                except Exception as exc:
                    errors.append(f'world_rules.events[{evi}]: {exc}')
            if spec.get('strict_countdown_gate'):
                ok_cd, cd_errs, _ = validate_countdown_schedule(spec, fps=fps)
                if not ok_cd:
                    errors.extend(cd_errs)

    # Validate R2.A4.R1 music_policy, music_tracks & meme_policy (preserving legacy specs)
    mp = spec.get('music_policy')
    if mp is not None:
        if not isinstance(mp, dict):
            errors.append('spec.music_policy must be an object')
        else:
            mode = mp.get('mode', 'auto')
            if mode not in ('auto', 'explicit', 'none', 'legacy_procedural'):
                errors.append(f'music_policy.mode invalid: {mode!r}')
            fb = mp.get('fallback', 'approved_procedural')
            if fb not in ('error', 'approved_procedural'):
                errors.append(f'music_policy.fallback invalid: {fb!r}')
            uc = mp.get('usage_context', 'monetized_ugc')
            if uc not in ('monetized_ugc', 'non_monetized_ugc', 'commercial_ad'):
                errors.append(f'music_policy.usage_context invalid: {uc!r}')

    if spec.get('music_duck_db') is not None:
        md = spec.get('music_duck_db')
        if not isinstance(md, (int, float)) or isinstance(md, bool) or not (-30.0 <= float(md) <= 0.0):
            errors.append(f'spec.music_duck_db must be in [-30.0, 0.0], got {md!r}')

    mtracks = spec.get('music_tracks')
    if mtracks is not None:
        if not isinstance(mtracks, list):
            errors.append('spec.music_tracks must be a list')
        else:
            for ti, seg in enumerate(mtracks):
                if not isinstance(seg, dict) or not seg.get('track_id'):
                    errors.append(f'music_tracks[{ti}]: must be an object with track_id')
                    continue
                off = seg.get('src_offset_s', 0.0)
                if not isinstance(off, (int, float)) or isinstance(off, bool) or float(off) < 0.0:
                    errors.append(f'music_tracks[{ti}]: invalid src_offset_s {off!r}')
                if 'start_t' in seg and 'end_t' in seg:
                    if float(seg['end_t']) <= float(seg['start_t']):
                        errors.append(f'music_tracks[{ti}]: end_t ({seg["end_t"]}) <= start_t ({seg["start_t"]})')

    memep = spec.get('meme_policy')
    if memep is not None:
        if isinstance(memep, str):
            if memep not in ('auto', 'off'):
                errors.append(f'spec.meme_policy invalid: {memep!r}')
        elif isinstance(memep, dict):
            mm = memep.get('mode', 'auto')
            if mm not in ('auto', 'off'):
                errors.append(f'meme_policy.mode invalid: {mm!r}')
        else:
            errors.append('spec.meme_policy must be "auto"|"off" or an object')

    return len(errors) == 0, errors, warnings


def main():
    ap = argparse.ArgumentParser(description='Validate timed.json schema & world rules strictly.')
    ap.add_argument('timed_json', help='Path to timed.json')
    ap.add_argument('--lenient', action='store_true', help='Skip strict anim/face/cam enum checks')
    args = ap.parse_args()
    spec = json.loads(Path(args.timed_json).read_text(encoding='utf8'))
    ok, errs, warns = validate_spec(spec, strict=not args.lenient)
    print(json.dumps({'ok': ok, 'errors': errs, 'warnings': warns}, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
