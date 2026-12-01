#!/usr/bin/env python3
"""Pure-Python deterministic track evaluation, event anchor resolution,
and voice-retime remapping for unified `roblox-animation` (A3).

Zero `bpy` imports so all timeline/interpolation/transform math can be
unit-tested directly outside Blender.
"""
import math

VALID_INTERPS = {'step', 'linear', 'ease'}


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def ease_smooth(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * (3.0 - 2.0 * u)


def _lerp_val(a, b, u: float):
    if _is_num(a) and _is_num(b):
        return float(a) + (float(b) - float(a)) * u
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return [_lerp_val(x, y, u) for x, y in zip(a, b)]
    return a if u < 1.0 else b


def resolve_event_time(anchor, timeline):
    """Resolve an event anchor into absolute timeline seconds.

    Supported anchor formats:
      - float/int: absolute seconds
      - 'abs:<sec>'
      - 'shot:<idx>' or 'shot:<idx>+<off>' or 'shot:<idx>-<off>' (shot start)
      - 'shot_end:<idx>' or 'shot_end:<idx>+<off>' or 'shot_end:<idx>-<off>'
      - 'beat:<name>' or 'beat:<name>+<off>' or 'beat:<name>-<off>'
      - dict: {'shot': idx, 'offset': sec} | {'shot_end': idx, 'offset': sec} |
              {'beat': name, 'offset': sec} | {'abs': sec}
    """
    shots = (timeline or {}).get('shots') or []
    beats = (timeline or {}).get('beats') or {}

    if _is_num(anchor):
        return float(anchor)
    if isinstance(anchor, dict):
        if 'abs' in anchor:
            return float(anchor['abs'])
        off = float(anchor.get('offset', 0.0))
        if 'shot' in anchor:
            idx = int(anchor['shot'])
            if not (0 <= idx < len(shots)):
                raise ValueError(f'Anchor shot index out of range: {idx}')
            return float(shots[idx]['t0']) + off
        if 'shot_end' in anchor:
            idx = int(anchor['shot_end'])
            if not (0 <= idx < len(shots)):
                raise ValueError(f'Anchor shot_end index out of range: {idx}')
            return float(shots[idx]['t1']) + off
        if 'beat' in anchor:
            bn = str(anchor['beat'])
            if bn not in beats:
                raise ValueError(f'Unknown beat anchor: {bn}')
            return resolve_event_time(beats[bn], timeline) + off
        raise ValueError(f'Unsupported dict anchor: {anchor}')

    if isinstance(anchor, str):
        s = anchor.strip()
        if s.startswith('abs:'):
            return float(s[4:])
        if s.startswith('frame:'):
            fps = float(timeline.get('fps', 30) or 30)
            return float(s[6:]) / fps
        for prefix, field in (('shot_end:', 't1'), ('shot_start:', 't0'), ('shot:', 't0')):
            if s.startswith(prefix):
                rest = s[len(prefix):]
                if '@' in rest and prefix == 'shot:':
                    idx_s, _, frac_s = rest.partition('@')
                    idx = int(idx_s)
                    if not (0 <= idx < len(shots)):
                        raise ValueError(f'Anchor {prefix}{idx} out of range (shots={len(shots)})')
                    frac = float(frac_s)
                    return float(shots[idx]['t0']) + frac * (float(shots[idx]['t1']) - float(shots[idx]['t0']))
                base_str, off = _split_offset(rest)
                idx = int(base_str)
                if not (0 <= idx < len(shots)):
                    raise ValueError(f'Anchor {prefix}{idx} out of range (shots={len(shots)})')
                return float(shots[idx][field]) + off
        if s.startswith('beat:'):
            rest = s[5:]
            bn, off = _split_offset(rest)
            if bn not in beats:
                raise ValueError(f'Unknown beat anchor: {bn}')
            return resolve_event_time(beats[bn], timeline) + off
        return float(s)

    raise ValueError(f'Invalid anchor type: {type(anchor).__name__}')


def _split_offset(expr: str):
    """Split '3+0.5' or 'countdown_start-0.2' -> ('3', 0.5) or ('countdown_start', -0.2)."""
    for sep, sign in (('+', 1.0), ('-', -1.0)):
        pos = expr.rfind(sep)
        if pos > 0:
            tail = expr[pos + 1:]
            try:
                return expr[:pos], sign * float(tail)
            except ValueError:
                pass
    return expr, 0.0


def evaluate_track(track, t: float, timeline=None):
    """Evaluate a deterministic sorted keyframe track at time `t`.

    Track format:
      {
        'default': <val>,
        'interp': 'linear' | 'step' | 'ease',   # optional track default
        'keys': [
          {'t': 0.0, 'v': [0, 0, 1], 'interp': 'ease'},
          {'anchor': 'shot:1+0.2', 'v': [0, 0, 3]},
        ]
      }
    """
    if track is None:
        return None
    if not isinstance(track, dict):
        return track
    default_interp = track.get('interp', 'linear')
    raw_keys = track.get('keys') or []
    if not raw_keys:
        return track.get('default')

    resolved = []
    for k in raw_keys:
        kt = resolve_event_time(k['anchor'], timeline) if 'anchor' in k else float(k['t'])
        resolved.append((kt, k['v'], k.get('interp', default_interp)))
    resolved.sort(key=lambda item: item[0])

    if t <= resolved[0][0]:
        return resolved[0][1]
    if t >= resolved[-1][0]:
        return resolved[-1][1]

    for i in range(len(resolved) - 1):
        t0, v0, interp0 = resolved[i]
        t1, v1, _ = resolved[i + 1]
        if t0 <= t <= t1:
            if interp0 == 'step' or abs(t1 - t0) < 1e-9:
                return v0
            u = (t - t0) / (t1 - t0)
            if interp0 == 'ease':
                u = ease_smooth(u)
            return _lerp_val(v0, v1, u)
    return resolved[-1][1]


def compose_world_transform(local_loc, local_yaw_deg=0.0, parent_loc=(0.0, 0.0, 0.0), parent_yaw_deg=0.0):
    """Compose a local position & yaw under a yaw-rotated parent origin."""
    r = math.radians(float(parent_yaw_deg))
    c, s = math.cos(r), math.sin(r)
    lx, ly, lz = float(local_loc[0]), float(local_loc[1]), float(local_loc[2])
    wx = float(parent_loc[0]) + lx * c - ly * s
    wy = float(parent_loc[1]) + lx * s + ly * c
    wz = float(parent_loc[2]) + lz
    return (wx, wy, wz), float(parent_yaw_deg) + float(local_yaw_deg)


def remap_time_by_shots(t: float, old_shots, new_shots):
    """Map an absolute timestamp `t` from old shot timings proportionally into retimed shots."""
    if not old_shots or not new_shots or len(old_shots) != len(new_shots):
        return t
    for os_, ns_ in zip(old_shots, new_shots):
        ot0, ot1 = float(os_['t0']), float(os_['t1'])
        nt0, nt1 = float(ns_['t0']), float(ns_['t1'])
        if ot0 - 1e-6 <= t <= ot1 + 1e-6:
            odur = max(ot1 - ot0, 1e-6)
            u = max(0.0, min(1.0, (t - ot0) / odur))
            return round(nt0 + u * (nt1 - nt0), 3)
    if t < float(old_shots[0]['t0']):
        return round(float(new_shots[0]['t0']), 3)
    return round(float(new_shots[-1]['t1']), 3)
