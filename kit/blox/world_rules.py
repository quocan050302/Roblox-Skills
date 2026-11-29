#!/usr/bin/env python3
"""Pure-Python declarative Visible World Rules state machine (A3 + R2.A9.R1 hardened).

Completely story-agnostic: drives floating countdown timers, numeric counters
(e.g., lie-coins, promise links, scores), symbols, visibility, colors, and
dissolve/reveal cues across cuts with deterministic integer-frame ticks and strict
distinction between `absent` (present=False, value=None) and `zero`
(present=True, value=0).

R2.A9.R1 Reusable Countdown Engine Guarantees:
  - Exact integer-frame clock domain (`resolve_rule_anchor`, `evaluate_countdown_at_frame`)
  - For a countdown of D seconds starting at integer frame f0 (at fps):
      fZ = f0 + D * fps
      for f >= f0: remaining = 0 if f >= fZ else ceil((fZ - f) / fps)
                             = 0 if f >= fZ else (fZ - f + fps - 1) // fps
    So at 30fps, D=10: f0 displays 00:10, f0+30 displays 00:09, ..., f0+270 displays 00:01,
    f0+300 displays 00:00, held for `zero_hold_frames` (typically 2-4 frames), then dissolves!
  - Same entity persists across camera/shot/set cuts without resetting.
  - Strict schedule validation (`validate_countdown_schedule`) rejects frozen timers across cuts,
    unmotivated resets, nonmonotonic jumps, premature dissolves, wrong fZ, or shifted locked anchors.
  - Full frame-by-frame trace export (`export_rule_event_trace`) compares pure-Python state against
    actual evaluated Blender rig state.
"""
import csv
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from .anim_tracks import resolve_event_time
except ImportError:
    from anim_tracks import resolve_event_time

VALID_TRANSITIONS = {
    'set',
    'increment',
    'decrement',
    'start_countdown',
    'pause_countdown',
    'dissolve',
    'reveal',
    'hide',
    'show',
    'change_symbol',
    'set_color',
}


def resolve_rule_anchor(anchor: Any, timeline: Optional[Dict[str, Any]], fps: int = 30) -> int:
    """Resolve any declarative rule anchor into an exact integer frame index at `fps`.

    Supports:
      - 'frame:<int>' or {'frame': <int>} (exact integer frame)
      - All `anim_tracks.resolve_event_time` anchors ('shot:idx+off', 'shot_end:idx', 'beat:name', 'abs:sec', float)
    """
    fps = max(1, int(fps))
    if isinstance(anchor, dict) and 'frame' in anchor:
        return int(anchor['frame'])
    if isinstance(anchor, str):
        s = anchor.strip()
        if s.startswith('frame:'):
            return int(s[6:].strip())
    t_sec = resolve_event_time(anchor, timeline)
    return int(round(float(t_sec) * fps))


def _resolve_event_frame(ev: Dict[str, Any], timeline: Optional[Dict[str, Any]], fps: int = 30) -> int:
    if 'frame' in ev and ev['frame'] is not None:
        return int(ev['frame'])
    if 'anchor' in ev and ev['anchor'] is not None:
        return resolve_rule_anchor(ev['anchor'], timeline, fps=fps)
    return int(round(float(ev.get('t', 0.0)) * max(1, int(fps))))


def init_rule_state(entity_cfg: Dict[str, Any], fps: int = 30) -> Dict[str, Any]:
    """Build initial deterministic state dict for a single world-rule entity."""
    fps = max(1, int(fps))
    present = bool(entity_cfg.get('present', True))
    mode = entity_cfg.get('mode', 'static')  # 'static' | 'countdown' | 'counter' | 'symbol'
    val = entity_cfg.get('initial_value', None)
    start_t = float(entity_cfg.get('start_t', 0.0))
    start_f = int(entity_cfg['start_frame']) if entity_cfg.get('start_frame') is not None else int(round(start_t * fps))
    zero_hold_frames = entity_cfg.get('zero_hold_frames')
    if zero_hold_frames is not None:
        zhf = int(zero_hold_frames)
        zhs = zhf / float(fps)
    else:
        zhs = float(entity_cfg.get('zero_hold_s', 0.35))
        zhf = max(1, int(round(zhs * fps)))
    return {
        'id': str(entity_cfg['id']),
        'present': present,
        'dissolved': False,
        'dissolve_t': None,
        'dissolve_frame': None,
        'mode': mode,
        'value': val if present else None,
        'symbol': entity_cfg.get('initial_symbol') if 'initial_symbol' in entity_cfg else entity_cfg.get('symbol', ''),
        'format': entity_cfg.get('format', 'mm:ss' if mode == 'countdown' else 'int'),
        'prefix': str(entity_cfg.get('prefix', '')),
        'suffix': str(entity_cfg.get('suffix', '')),
        'color': entity_cfg.get('color', '#e2f4ff'),
        'urgent_color': entity_cfg.get('urgent_color', '#ff3b3b'),
        'urgent_threshold': entity_cfg.get('urgent_threshold', 5 if mode == 'countdown' else None),
        'countdown_running': bool(entity_cfg.get('running', mode == 'countdown' and present and val is not None)),
        'countdown_anchor_t': start_t,
        'countdown_anchor_frame': start_f,
        'countdown_anchor_val': int(val) if (mode == 'countdown' and val is not None) else None,
        'auto_dissolve_at_zero': bool(entity_cfg.get('auto_dissolve_at_zero', False)),
        'zero_hold_s': zhs,
        'zero_hold_frames': zhf,
        'last_transition': 'init',
    }


def _tick_countdown_to_frame(state: Dict[str, Any], frame: int, fps: int = 30) -> Dict[str, Any]:
    """Advance a running integer countdown deterministically using exact integer frame math.

    For anchor frame f0 and integer seconds D = anchor_val, fZ = f0 + D * fps:
      remaining = 0 if frame >= fZ else ceil((fZ - frame) / fps) = (fZ - frame + fps - 1) // fps.
    """
    if not state['present'] or state['dissolved'] or not state['countdown_running']:
        return state
    if state['countdown_anchor_val'] is None:
        return state
    fps = max(1, int(fps))
    f0 = int(state['countdown_anchor_frame'])
    d_sec = int(state['countdown_anchor_val'])
    fZ = f0 + d_sec * fps
    if frame <= f0:
        cur = max(0, d_sec)
    elif frame >= fZ:
        cur = 0
    else:
        rem_frames = fZ - frame
        cur = (rem_frames + fps - 1) // fps
    state['value'] = cur
    if cur == 0:
        zhf = int(state.get('zero_hold_frames', max(1, int(round(float(state.get('zero_hold_s', 0.35)) * fps)))))
        diss_f = fZ + zhf
        if state['auto_dissolve_at_zero'] and frame >= diss_f:
            state['dissolved'] = True
            state['dissolve_frame'] = diss_f
            state['dissolve_t'] = round(diss_f / float(fps), 6)
            state['present'] = False
            state['countdown_running'] = False
            state['last_transition'] = 'auto_dissolve'
    return state


def _tick_countdown_to(state: Dict[str, Any], t: float) -> Dict[str, Any]:
    """Advance a running integer countdown deterministically up to global time `t` (float compat)."""
    if not state['present'] or state['dissolved'] or not state['countdown_running']:
        return state
    if state['countdown_anchor_val'] is None:
        return state
    dt = max(0.0, float(t) - float(state['countdown_anchor_t']))
    ticks = int(math.floor(dt + 1e-6))
    cur = max(0, int(state['countdown_anchor_val']) - ticks)
    state['value'] = cur
    if cur == 0:
        t_zero = float(state['countdown_anchor_t']) + int(state['countdown_anchor_val'])
        if state['auto_dissolve_at_zero'] and t >= t_zero + state['zero_hold_s'] - 1e-6:
            state['dissolved'] = True
            state['dissolve_t'] = t_zero + state['zero_hold_s']
            state['present'] = False
            state['countdown_running'] = False
            state['last_transition'] = 'auto_dissolve'
    return state


def apply_rule_event(state: Dict[str, Any], event: Dict[str, Any], event_t: float,
                     event_frame: Optional[int] = None, fps: int = 30) -> Dict[str, Any]:
    """Apply one declarative rule event at resolved timestamp/frame.

    Returns a new state dict (pure functional transition, never mutates input).
    """
    st = deepcopy(state)
    fps = max(1, int(fps))
    if event_frame is not None:
        _tick_countdown_to_frame(st, int(event_frame), fps=fps)
        ef = int(event_frame)
        et = ef / float(fps)
    else:
        _tick_countdown_to(st, event_t)
        et = float(event_t)
        ef = int(round(et * fps))

    action = str(event.get('transition') or event.get('action') or 'set')
    if action not in VALID_TRANSITIONS:
        raise ValueError(f'Unsupported rule transition: {action}')

    if action == 'set':
        st['present'] = True
        st['dissolved'] = False
        st['dissolve_t'] = None
        st['dissolve_frame'] = None
        st['value'] = event.get('value')
        if st['mode'] == 'countdown' and st['value'] is not None:
            st['countdown_anchor_t'] = et
            st['countdown_anchor_frame'] = ef
            st['countdown_anchor_val'] = int(st['value'])
            if 'running' in event:
                st['countdown_running'] = bool(event['running'])
    elif action == 'increment':
        st['present'] = True
        st['dissolved'] = False
        delta = event.get('delta', 1)
        base = 0 if st['value'] is None else st['value']
        st['value'] = base + delta
    elif action == 'decrement':
        st['present'] = True
        st['dissolved'] = False
        delta = event.get('delta', 1)
        base = 0 if st['value'] is None else st['value']
        floor_v = event.get('min', 0)
        st['value'] = max(floor_v, base - delta)
    elif action == 'start_countdown':
        st['present'] = True
        st['dissolved'] = False
        st['dissolve_t'] = None
        st['dissolve_frame'] = None
        st['mode'] = 'countdown'
        val = event.get('value', st['value'])
        if val is None:
            raise ValueError(f"start_countdown for {st['id']} requires a numeric value")
        st['value'] = int(val)
        st['countdown_running'] = True
        st['countdown_anchor_t'] = et
        st['countdown_anchor_frame'] = ef
        st['countdown_anchor_val'] = int(val)
        if 'zero_hold_frames' in event:
            st['zero_hold_frames'] = int(event['zero_hold_frames'])
            st['zero_hold_s'] = st['zero_hold_frames'] / float(fps)
        if 'auto_dissolve_at_zero' in event:
            st['auto_dissolve_at_zero'] = bool(event['auto_dissolve_at_zero'])
        if 'urgent_threshold' in event:
            st['urgent_threshold'] = event['urgent_threshold']
    elif action == 'pause_countdown':
        st['countdown_running'] = False
        if st['value'] is not None:
            st['countdown_anchor_t'] = et
            st['countdown_anchor_frame'] = ef
            st['countdown_anchor_val'] = int(st['value'])
    elif action == 'dissolve':
        st['dissolved'] = True
        st['dissolve_t'] = et
        st['dissolve_frame'] = ef
        st['present'] = False
        st['countdown_running'] = False
    elif action == 'reveal' or action == 'show':
        st['present'] = True
        st['dissolved'] = False
        if 'value' in event:
            st['value'] = event['value']
        if 'symbol' in event:
            st['symbol'] = str(event['symbol'])
    elif action == 'hide':
        st['present'] = False
        # Do NOT reset countdown_running if keep_running_hidden is set; hidden timers keep advancing!
        if not event.get('keep_running', False):
            st['countdown_running'] = False
    elif action == 'change_symbol':
        st['present'] = True
        st['dissolved'] = False
        st['mode'] = 'symbol'
        st['symbol'] = str(event.get('symbol', ''))
    elif action == 'set_color':
        st['color'] = str(event['color'])

    if 'color' in event and action != 'set_color':
        st['color'] = str(event['color'])
    if 'format' in event:
        st['format'] = str(event['format'])
    st['last_transition'] = action
    return st


def evaluate_countdown_at_frame(
    entity_cfg: Dict[str, Any],
    events: Optional[List[Dict[str, Any]]],
    frame: int,
    fps: int = 30,
    timeline: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate a rule entity's exact integer-frame state at `frame` (`fps` frame domain)."""
    fps = max(1, int(fps))
    frame = int(frame)
    st = init_rule_state(entity_cfg, fps=fps)
    resolved = []
    for idx, ev in enumerate(events or []):
        if ev.get('entity') != entity_cfg['id']:
            continue
        ef = _resolve_event_frame(ev, timeline, fps=fps)
        resolved.append((ef, idx, ev))
    resolved.sort(key=lambda item: (item[0], item[1]))

    for ef, _, ev in resolved:
        if ef <= frame:
            st = apply_rule_event(st, ev, ef / float(fps), event_frame=ef, fps=fps)
        else:
            break
    _tick_countdown_to_frame(st, frame, fps=fps)
    return st


def evaluate_rule_entity(entity_cfg: Dict[str, Any], events: Optional[List[Dict[str, Any]]],
                         t: float, timeline: Optional[Dict[str, Any]] = None,
                         fps: Optional[int] = None) -> Dict[str, Any]:
    """Evaluate a rule entity's exact state at global time `t`."""
    if fps is not None:
        return evaluate_countdown_at_frame(entity_cfg, events, int(round(float(t) * int(fps))), fps=int(fps), timeline=timeline)
    st = init_rule_state(entity_cfg)
    resolved = []
    for idx, ev in enumerate(events or []):
        if ev.get('entity') != entity_cfg['id']:
            continue
        et = resolve_event_time(ev['anchor'], timeline) if 'anchor' in ev else float(ev.get('t', 0.0))
        resolved.append((et, idx, ev))
    resolved.sort(key=lambda item: (item[0], item[1]))

    for et, _, ev in resolved:
        if et <= t + 1e-6:
            st = apply_rule_event(st, ev, et)
        else:
            break
    _tick_countdown_to(st, t)
    return st


def format_rule_display(state: Dict[str, Any]) -> Optional[str]:
    """Format an evaluated rule state into its diegetic display string (None when absent)."""
    if not state.get('present'):
        return None
    mode = state.get('mode', 'static')
    if mode == 'symbol':
        txt = str(state.get('symbol') or '')
        return txt if txt else None
    val = state.get('value')
    if val is None:
        return None
    fmt = state.get('format', 'int')
    if fmt == 'mm:ss':
        sec = max(0, int(round(float(val))))
        mm, ss = divmod(sec, 60)
        core = f'{mm:02d}:{ss:02d}'
    elif fmt == 'hh:mm:ss':
        sec = max(0, int(round(float(val))))
        hh, rem = divmod(sec, 3600)
        mm, ss = divmod(rem, 60)
        core = f'{hh:02d}:{mm:02d}:{ss:02d}'
    elif fmt == 'auto_timer':
        sec = max(0, int(round(float(val))))
        if sec >= 365 * 86400:
            days_tot = sec // 86400
            yrs, rem_d = divmod(days_tot, 365)
            core = f'{yrs}y {rem_d:03d}d'
        elif sec >= 86400:
            days, rem_s = divmod(sec, 86400)
            hrs = rem_s // 3600
            core = f'{days}d {hrs:02d}h'
        elif sec >= 3600:
            hrs, rem_s = divmod(sec, 3600)
            mins = rem_s // 60
            core = f'{hrs:02d}h {mins:02d}m'
        else:
            mm, ss = divmod(sec, 60)
            core = f'{mm:02d}:{ss:02d}'
    elif fmt == 'years_days':
        sec = max(0, int(round(float(val))))
        days_tot = sec // 86400
        yrs, rem_d = divmod(days_tot, 365)
        core = f'{yrs}y {rem_d:03d}d'
    elif fmt == 'days':
        sec = max(0, int(round(float(val))))
        core = f'{sec}d'
    elif fmt == 'raw':
        core = str(val)
    else:
        core = str(int(round(float(val)))) if isinstance(val, (int, float)) else str(val)
    return f"{state.get('prefix', '')}{core}{state.get('suffix', '')}"


def active_rule_color(state: Dict[str, Any]) -> str:
    """Return active hex display color, applying urgent highlight when <= threshold."""
    val = state.get('value')
    thr = state.get('urgent_threshold')
    if thr is not None and isinstance(val, (int, float)) and val <= thr:
        return state.get('urgent_color', '#ff3b3b')
    return state.get('color', '#e2f4ff')


def collect_distinct_labels(entity_cfg: Dict[str, Any], events: Optional[List[Dict[str, Any]]],
                            dur: float, fps: int = 30, timeline: Optional[Dict[str, Any]] = None) -> List[Tuple[str, str]]:
    """Enumerate all distinct (label, color) pairs an entity displays across [0, dur]."""
    seen = []
    seen_set = set()
    fps = max(1, int(fps))
    n = max(1, int(math.ceil(float(dur) * fps)))
    for f in range(n):
        st = evaluate_countdown_at_frame(entity_cfg, events, f, fps=fps, timeline=timeline)
        lbl = format_rule_display(st)
        if lbl is not None:
            col = active_rule_color(st)
            pair = (lbl, col)
            if pair not in seen_set:
                seen_set.add(pair)
                seen.append(pair)
    return seen


def extract_rule_tick_events(entity_cfg: Dict[str, Any], events: Optional[List[Dict[str, Any]]],
                             dur: float, fps: int = 30, timeline: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Detect exact integer-frame value change and dissolve timestamps for audio/visual sync."""
    out = []
    prev_lbl = None
    prev_val = None
    prev_diss = False
    fps = max(1, int(fps))
    n = max(1, int(math.ceil(float(dur) * fps)))
    for f in range(n):
        t = f / float(fps)
        st = evaluate_countdown_at_frame(entity_cfg, events, f, fps=fps, timeline=timeline)
        lbl = format_rule_display(st)
        val = st.get('value')
        if f > 0 and lbl != prev_lbl and lbl is not None:
            out.append({
                't': round(t, 4),
                'frame': f,
                'entity': entity_cfg['id'],
                'event': 'value_change',
                'label': lbl,
                'value': val,
                'prev_value': prev_val,
                'color': active_rule_color(st),
            })
        if st.get('dissolved') and not prev_diss:
            out.append({
                't': round(t, 4),
                'frame': f,
                'entity': entity_cfg['id'],
                'event': 'dissolve',
                'label': None,
                'value': val,
                'prev_value': prev_val,
                'color': active_rule_color(st),
            })
        prev_lbl = lbl
        prev_val = val
        prev_diss = bool(st.get('dissolved'))
    return out


def _shot_index_at_frame(shots: List[Dict[str, Any]], frame: int, fps: int) -> int:
    if not shots:
        return -1
    cuts = [int(round(float(s['t0']) * fps)) for s in shots]
    for idx in range(len(shots)):
        f0 = cuts[idx]
        f1 = cuts[idx + 1] if idx + 1 < len(shots) else int(math.ceil(float(shots[-1]['t1']) * fps))
        if f0 <= frame < f1:
            return idx
    return len(shots) - 1


def validate_countdown_schedule(
    spec: Dict[str, Any],
    fps: Optional[int] = None,
    voice_timing: Optional[List[Dict[str, Any]]] = None,
    blender_eval_rows: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Strictly validate all countdown world_rules schedules across the entire episode.

    Rejects:
      - Duplicate entity IDs, unknown actor references, negative times, events outside timeline
      - Static/frozen short countdown across multiple shots (e.g. frozen red 00:05)
      - Unmotivated countdown reset/increase across cuts (unless event has `time_skip: True`)
      - Nonmonotonic tick intervals (drift != fps frames per second during active countdown)
      - Premature dissolve before reaching 00:00
      - Zero hold outside [2, 4] frames when `enforce_zero_hold` or `zero_hold_frames` is set
      - Shifted locked anchors (`locked_start_frame` / `locked_zero_frame`) after voice retime
      - Crisis timer hidden in every shot during crisis window
      - Mismatch between expected state and actual evaluated Blender rig state (`blender_eval_rows`)
    """
    fps = int(fps or spec.get('fps', 30))
    dur = float(spec.get('dur', 0.0))
    total_frames = max(1, int(math.ceil(dur * fps)))
    shots = spec.get('shots') or []
    cast = spec.get('cast') or {}
    wr = spec.get('world_rules') or {}
    entities = wr.get('entities') or []
    events = wr.get('events') or []

    errors: List[str] = []
    warnings: List[str] = []
    entity_summaries: Dict[str, Any] = {}

    if dur <= 0:
        errors.append(f'Invalid spec.dur: {dur}')
        return False, errors, {'errors': errors, 'warnings': warnings, 'entities': {}}

    # Build Blender eval lookup by (frame, entity_id)
    bl_lookup: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for row in (blender_eval_rows or []):
        fr = int(row['frame'])
        for eid, info in (row.get('rules') or {}).items():
            bl_lookup[(fr, str(eid))] = info

    seen_ids = set()
    for ent in entities:
        eid = str(ent.get('id') or '')
        if not eid:
            errors.append('world_rules entity missing id')
            continue
        if eid in seen_ids:
            errors.append(f'Duplicate world_rules entity id: {eid!r}')
            continue
        seen_ids.add(eid)

        att = ent.get('attach') or {}
        att_actor = att.get('actor')
        if att_actor and att_actor not in cast:
            # Allow crowd IDs if declared
            crowd_ids = {str(sl.get('id')) for c in (spec.get('crowd') or []) for sl in (c.get('slots') or []) if sl.get('id')}
            if att_actor not in crowd_ids:
                errors.append(f'Entity {eid!r} attaches to missing actor {att_actor!r}')

        ent_events = [ev for ev in events if ev.get('entity') == eid]
        time_skip_frames = set()
        resolved_evs = []
        for idx, ev in enumerate(ent_events):
            try:
                ef = _resolve_event_frame(ev, spec, fps=fps)
            except Exception as exc:
                errors.append(f'Entity {eid!r} event[{idx}] invalid anchor: {exc}')
                continue
            if ef < 0 or ef > total_frames + 1:
                errors.append(f'Entity {eid!r} event[{idx}] frame {ef} outside [0, {total_frames}]')
                continue
            if ev.get('time_skip'):
                time_skip_frames.add(ef)
            if ev.get('locked_frame') is not None and abs(ef - int(ev['locked_frame'])) > 0:
                errors.append(
                    f'Entity {eid!r} event[{idx}] locked_frame={ev["locked_frame"]} shifted to {ef} (retime drift)'
                )
            resolved_evs.append((ef, idx, ev))
        resolved_evs.sort(key=lambda x: (x[0], x[1]))

        if ent.get('mode') != 'countdown':
            entity_summaries[eid] = {'mode': ent.get('mode'), 'present_initial': bool(ent.get('present', True))}
            continue

        # Absent entity check (e.g. Noah has no timer)
        if not ent.get('present', True) and ent.get('initial_value') is None and not ent_events:
            entity_summaries[eid] = {'mode': 'countdown', 'absent_all_frames': True, 'visible_frames': 0}
            continue

        # Evaluate every single frame 0..total_frames-1
        states = []
        visible_shots_by_val: Dict[int, set] = {}
        val_run_len = 0
        prev_val = None
        prev_running = False
        zero_frames = []
        dissolve_frame = None
        crisis_start_frame = None
        crisis_start_val = None
        crisis_visible_frames = 0
        crisis_total_frames = 0
        tick_frames: Dict[int, int] = {}  # value -> first frame reached during active crisis
        blender_mismatches = 0

        urgent_thr = ent.get('urgent_threshold', 10)
        for f in range(total_frames):
            st = evaluate_countdown_at_frame(ent, ent_events, f, fps=fps, timeline=spec)
            lbl = format_rule_display(st)
            si = _shot_index_at_frame(shots, f, fps)
            actor_in_shot = True
            if att_actor and 0 <= si < len(shots):
                actor_in_shot = any(a.get('who') == att_actor for a in (shots[si].get('actors') or []))
            eff_vis = bool(st.get('present') and not st.get('dissolved') and actor_in_shot)
            val = st.get('value')
            running = bool(st.get('countdown_running'))

            # Track Blender evaluation parity if supplied
            if (f, eid) in bl_lookup:
                bi = bl_lookup[(f, eid)]
                bl_vis = bool(bi.get('visible'))
                bl_lbl = bi.get('blender_label') if 'blender_label' in bi else bi.get('label')
                if bl_vis != eff_vis or (eff_vis and bl_lbl != lbl):
                    blender_mismatches += 1
                    if blender_mismatches <= 5:
                        errors.append(
                            f'Blender mismatch on {eid!r} frame {f}: expected (vis={eff_vis}, lbl={lbl!r}) '
                            f'got (vis={bl_vis}, lbl={bl_lbl!r})'
                        )

            if st.get('dissolved') and dissolve_frame is None:
                dissolve_frame = f
                if not zero_frames and not ent.get('allow_premature_dissolve', False):
                    errors.append(f'Entity {eid!r} dissolved at frame {f} BEFORE reaching 00:00')

            if st.get('present') and not st.get('dissolved') and val is not None:
                ival = int(val)
                if eff_vis:
                    visible_shots_by_val.setdefault(ival, set()).add(si)
                # Detect crisis window (value <= urgent_thr and <= 60)
                in_crisis = (urgent_thr is not None and ival <= int(urgent_thr))
                if in_crisis:
                    if crisis_start_frame is None:
                        crisis_start_frame = f
                        crisis_start_val = ival
                    crisis_total_frames += 1
                    if eff_vis:
                        crisis_visible_frames += 1
                    if ival not in tick_frames:
                        tick_frames[ival] = f
                if ival == 0:
                    zero_frames.append(f)

                # Frozen short countdown detector (e.g. static 00:05 across multiple shots!)
                if prev_val is not None and ival == prev_val and ival <= 60 and ival > 0:
                    val_run_len += 1
                else:
                    val_run_len = 1
                if not ent.get('allow_static', False) and ival <= 60 and ival > 0:
                    if val_run_len > int(round(1.5 * fps)) and len(visible_shots_by_val.get(ival, ())) >= 2:
                        errors.append(
                            f'Entity {eid!r} frozen at {lbl} (val={ival}) for {val_run_len} frames '
                            f'across {len(visible_shots_by_val[ival])} shots (frame {f})'
                        )
                        # Prevent duplicate spam for same stuck value
                        visible_shots_by_val[ival].clear()

                # Monotonicity & reset-after-cut detector (ignore explicit time_skip events!)
                if prev_val is not None and ival > prev_val and f not in time_skip_frames:
                    errors.append(
                        f'Entity {eid!r} countdown reset/increased from {prev_val} to {ival} at frame {f} without time_skip'
                    )
                if prev_val is not None and prev_running and running and (prev_val - ival) > 1 and f not in time_skip_frames:
                    errors.append(
                        f'Entity {eid!r} skipped digits from {prev_val} to {ival} at frame {f}'
                    )
                prev_val = ival
            else:
                val_run_len = 0
                prev_val = None
            prev_running = running
            states.append((f, val, lbl, eff_vis, bool(st.get('dissolved'))))

        # Check exact tick spacing inside crisis countdown (every 1s tick must be exactly fps frames!)
        if crisis_start_frame is not None and crisis_start_val is not None and crisis_start_val >= 2:
            expected_fZ = crisis_start_frame + crisis_start_val * fps
            if zero_frames:
                actual_fZ = zero_frames[0]
                if actual_fZ != expected_fZ:
                    errors.append(
                        f'Entity {eid!r} zero frame mismatch: actual fZ={actual_fZ} != expected f0({crisis_start_frame}) + {crisis_start_val}*{fps} = {expected_fZ}'
                    )
            for v in range(crisis_start_val, 0, -1):
                if v in tick_frames and (v - 1) in tick_frames:
                    delta_f = tick_frames[v - 1] - tick_frames[v]
                    if delta_f != fps:
                        errors.append(
                            f'Entity {eid!r} tick interval {v}->{v-1} is {delta_f} frames != {fps} frames (f={tick_frames[v]}..{tick_frames[v-1]})'
                        )
            if ent.get('locked_start_frame') is not None and crisis_start_frame != int(ent['locked_start_frame']):
                errors.append(
                    f'Entity {eid!r} crisis_start_frame={crisis_start_frame} != locked_start_frame={ent["locked_start_frame"]}'
                )
            if ent.get('locked_zero_frame') is not None and zero_frames and zero_frames[0] != int(ent['locked_zero_frame']):
                errors.append(
                    f'Entity {eid!r} zero_frame={zero_frames[0]} != locked_zero_frame={ent["locked_zero_frame"]}'
                )
            if crisis_total_frames > 0 and crisis_visible_frames == 0:
                errors.append(f'Entity {eid!r} crisis timer hidden in EVERY frame of crisis window')
            elif crisis_total_frames >= fps and crisis_visible_frames < max(1, int(0.15 * crisis_total_frames)):
                errors.append(
                    f'Entity {eid!r} crisis timer hidden across almost entire crisis ({crisis_visible_frames}/{crisis_total_frames} visible frames)'
                )

        # Check zero hold duration if entity reaches zero and dissolves
        zero_hold_actual = len(zero_frames)
        if zero_frames and dissolve_frame is not None and (ent.get('enforce_zero_hold') or ent.get('zero_hold_frames') is not None):
            if not (2 <= zero_hold_actual <= 4):
                errors.append(
                    f'Entity {eid!r} held 00:00 for {zero_hold_actual} frames before dissolve (expected 2-4 frames)'
                )

        entity_summaries[eid] = {
            'mode': 'countdown',
            'crisis_start_frame': crisis_start_frame,
            'crisis_start_s': round(crisis_start_frame / float(fps), 4) if crisis_start_frame is not None else None,
            'crisis_start_val': crisis_start_val,
            'zero_frame': zero_frames[0] if zero_frames else None,
            'zero_s': round(zero_frames[0] / float(fps), 4) if zero_frames else None,
            'zero_hold_frames': zero_hold_actual,
            'dissolve_frame': dissolve_frame,
            'dissolve_s': round(dissolve_frame / float(fps), 4) if dissolve_frame is not None else None,
            'tick_frames': tick_frames,
            'crisis_visible_frames': crisis_visible_frames,
            'crisis_total_frames': crisis_total_frames,
            'blender_mismatches': blender_mismatches,
        }

    return len(errors) == 0, errors, {
        'ok': len(errors) == 0,
        'fps': fps,
        'total_frames': total_frames,
        'errors': errors,
        'warnings': warnings,
        'entities': entity_summaries,
    }


def export_rule_event_trace(
    spec: Dict[str, Any],
    out_csv: Path,
    out_qa_json: Optional[Path] = None,
    blender_eval_rows: Optional[List[Dict[str, Any]]] = None,
    voice_timing: Optional[List[Dict[str, Any]]] = None,
    sound_cues: Optional[List[Dict[str, Any]]] = None,
    fps: Optional[int] = None,
) -> Dict[str, Any]:
    """Export frame-exact RULE_EVENT_TRACE.csv (every frame in crisis + ticks/cuts) & WORLD_RULES_QA.json."""
    fps = int(fps or spec.get('fps', 30))
    dur = float(spec.get('dur', 0.0))
    total_frames = max(1, int(math.ceil(dur * fps)))
    shots = spec.get('shots') or []
    wr = spec.get('world_rules') or {}
    entities = wr.get('entities') or []
    events = wr.get('events') or []

    ok, errors, qa = validate_countdown_schedule(
        spec, fps=fps, voice_timing=voice_timing, blender_eval_rows=blender_eval_rows
    )

    # Index voice word onsets by integer frame
    word_by_frame: Dict[int, List[str]] = {}
    for w in (voice_timing or []):
        if isinstance(w, dict):
            wf = int(round(float(w.get('start', 0.0)) * fps))
            tag = f"{w.get('speaker', '')}:{w.get('word', '')}" if w.get('speaker') else str(w.get('word', ''))
            word_by_frame.setdefault(wf, []).append(tag)
        elif isinstance(w, (list, tuple)) and len(w) >= 2:
            wf = int(round(float(w[1]) * fps))
            word_by_frame.setdefault(wf, []).append(str(w[0]))

    # Index audio cues by integer frame
    cue_by_frame: Dict[int, List[str]] = {}
    for c in (sound_cues or []):
        cf = int(round(float(c.get('onset_s', 0.0)) * fps))
        cue_by_frame.setdefault(cf, []).append(f"{c.get('event_id', '')}:{c.get('semantic_reason', '')}")

    # Index Blender eval rows
    bl_lookup: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for row in (blender_eval_rows or []):
        fr = int(row['frame'])
        for eid, info in (row.get('rules') or {}).items():
            bl_lookup[(fr, str(eid))] = info

    # Determine frames to emit: EVERY frame inside any crisis countdown window [f_start-5, f_dissolve+10],
    # plus all shot cut boundaries and tick frames.
    trace_frames = set([0, total_frames - 1])
    for s in shots:
        trace_frames.add(max(0, min(total_frames - 1, int(round(float(s['t0']) * fps)))))
        trace_frames.add(max(0, min(total_frames - 1, int(round(float(s['t1']) * fps)) - 1)))
    for eid, info in qa.get('entities', {}).items():
        if info.get('crisis_start_frame') is not None:
            f_lo = max(0, int(info['crisis_start_frame']) - 5)
            f_hi_base = info.get('dissolve_frame') or info.get('zero_frame') or (int(info['crisis_start_frame']) + 10 * fps)
            f_hi = min(total_frames - 1, int(f_hi_base) + 10)
            trace_frames.update(range(f_lo, f_hi + 1))

    rows = []
    for f in sorted(trace_frames):
        si = _shot_index_at_frame(shots, f, fps)
        actors_in = {a.get('who') for a in (shots[si].get('actors') or [])} if 0 <= si < len(shots) else set()
        for ent in entities:
            eid = str(ent['id'])
            ent_evs = [ev for ev in events if ev.get('entity') == eid]
            st = evaluate_countdown_at_frame(ent, ent_evs, f, fps=fps, timeline=spec)
            lbl = format_rule_display(st)
            col = active_rule_color(st)
            att_actor = (ent.get('attach') or {}).get('actor')
            eff_vis = bool(st.get('present') and not st.get('dissolved') and (not att_actor or att_actor in actors_in))
            bi = bl_lookup.get((f, eid))
            bl_lbl = (bi.get('blender_label') if 'blender_label' in bi else bi.get('label')) if bi else ''
            bl_vis = bool(bi.get('visible')) if bi else ''
            matches_bl = '' if not bi else bool(bl_vis == eff_vis and (not eff_vis or bl_lbl == lbl))
            rows.append({
                'frame': f,
                't_s': round(f / float(fps), 4),
                'shot_idx': si,
                'entity_id': eid,
                'actor': att_actor or '',
                'value': '' if st.get('value') is None else st.get('value'),
                'displayed_string': lbl or '',
                'active_color': col if eff_vis else '',
                'visible': eff_vis,
                'dissolved': bool(st.get('dissolved')),
                'blender_label': bl_lbl or '',
                'blender_visible': bl_vis,
                'matches_blender': matches_bl,
                'speaker_word_onset': ';'.join(word_by_frame.get(f, [])),
                'audio_cue': ';'.join(cue_by_frame.get(f, [])),
            })

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        'frame', 't_s', 'shot_idx', 'entity_id', 'actor', 'value', 'displayed_string',
        'active_color', 'visible', 'dissolved', 'blender_label', 'blender_visible',
        'matches_blender', 'speaker_word_onset', 'audio_cue',
    ]
    with out_csv.open('w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    qa['trace_csv'] = str(out_csv)
    qa['trace_rows'] = len(rows)
    if out_qa_json:
        p_qa = Path(out_qa_json)
        p_qa.parent.mkdir(parents=True, exist_ok=True)
        p_qa.write_text(json.dumps(qa, indent=2), encoding='utf8')
    return qa
