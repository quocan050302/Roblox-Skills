#!/usr/bin/env python3
"""Pure-Python declarative Visible World Rules state machine (A3).

Completely story-agnostic: drives floating countdown timers, numeric counters
(e.g., lie-coins, promise links, scores), symbols, visibility, colors, and
dissolve/reveal cues across cuts with deterministic integer ticks and strict
distinction between `absent` (present=False, value=None) and `zero`
(present=True, value=0).
"""
import math
from copy import deepcopy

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


def init_rule_state(entity_cfg):
    """Build initial deterministic state dict for a single world-rule entity."""
    present = bool(entity_cfg.get('present', True))
    mode = entity_cfg.get('mode', 'static')  # 'static' | 'countdown' | 'counter' | 'symbol'
    val = entity_cfg.get('initial_value', None)
    return {
        'id': str(entity_cfg['id']),
        'present': present,
        'dissolved': False,
        'dissolve_t': None,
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
        'countdown_anchor_t': float(entity_cfg.get('start_t', 0.0)),
        'countdown_anchor_val': int(val) if (mode == 'countdown' and val is not None) else None,
        'auto_dissolve_at_zero': bool(entity_cfg.get('auto_dissolve_at_zero', False)),
        'zero_hold_s': float(entity_cfg.get('zero_hold_s', 0.35)),
        'last_transition': 'init',
    }


def _tick_countdown_to(state, t: float):
    """Advance a running integer countdown deterministically up to global time `t`."""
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
        if state['auto_dissolve_at_zero'] and t >= t_zero + state['zero_hold_s']:
            state['dissolved'] = True
            state['dissolve_t'] = t_zero + state['zero_hold_s']
            state['present'] = False
            state['countdown_running'] = False
            state['last_transition'] = 'auto_dissolve'
    return state


def apply_rule_event(state, event, event_t: float):
    """Apply one declarative rule event at resolved timestamp `event_t`.

    Returns a new state dict (pure functional transition, never mutates input).
    """
    st = deepcopy(state)
    _tick_countdown_to(st, event_t)
    action = str(event.get('transition') or event.get('action') or 'set')
    if action not in VALID_TRANSITIONS:
        raise ValueError(f'Unsupported rule transition: {action}')

    if action == 'set':
        st['present'] = True
        st['dissolved'] = False
        st['value'] = event.get('value')
        if st['mode'] == 'countdown' and st['value'] is not None:
            st['countdown_anchor_t'] = float(event_t)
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
        st['mode'] = 'countdown'
        val = event.get('value', st['value'])
        if val is None:
            raise ValueError(f"start_countdown for {st['id']} requires a numeric value")
        st['value'] = int(val)
        st['countdown_running'] = True
        st['countdown_anchor_t'] = float(event_t)
        st['countdown_anchor_val'] = int(val)
    elif action == 'pause_countdown':
        st['countdown_running'] = False
        if st['value'] is not None:
            st['countdown_anchor_t'] = float(event_t)
            st['countdown_anchor_val'] = int(st['value'])
    elif action == 'dissolve':
        st['dissolved'] = True
        st['dissolve_t'] = float(event_t)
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
    st['last_transition'] = action
    return st


def evaluate_rule_entity(entity_cfg, events, t: float, timeline=None):
    """Evaluate a rule entity's exact state at global time `t`."""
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


def format_rule_display(state):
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
    elif fmt == 'days':
        sec = max(0, int(round(float(val))))
        core = f'{sec}d'
    elif fmt == 'raw':
        core = str(val)
    else:
        core = str(int(round(float(val)))) if isinstance(val, (int, float)) else str(val)
    return f"{state.get('prefix', '')}{core}{state.get('suffix', '')}"


def active_rule_color(state):
    """Return active hex display color, applying urgent highlight when <= threshold."""
    val = state.get('value')
    thr = state.get('urgent_threshold')
    if thr is not None and isinstance(val, (int, float)) and val <= thr:
        return state.get('urgent_color', '#ff3b3b')
    return state.get('color', '#e2f4ff')


def collect_distinct_labels(entity_cfg, events, dur: float, fps: int = 30, timeline=None):
    """Enumerate all distinct (label, color) pairs an entity displays across [0, dur]."""
    seen = []
    seen_set = set()
    n = max(1, int(math.ceil(float(dur) * fps)))
    for f in range(n):
        st = evaluate_rule_entity(entity_cfg, events, f / fps, timeline=timeline)
        lbl = format_rule_display(st)
        if lbl is not None:
            col = active_rule_color(st)
            pair = (lbl, col)
            if pair not in seen_set:
                seen_set.add(pair)
                seen.append(pair)
    return seen


def extract_rule_tick_events(entity_cfg, events, dur: float, fps: int = 30, timeline=None):
    """Detect exact integer value change and dissolve timestamps for audio/visual sync."""
    out = []
    prev_lbl = None
    prev_diss = False
    n = max(1, int(math.ceil(float(dur) * fps)))
    for f in range(n):
        t = f / fps
        st = evaluate_rule_entity(entity_cfg, events, t, timeline=timeline)
        lbl = format_rule_display(st)
        if f > 0 and lbl != prev_lbl and lbl is not None:
            out.append({
                't': round(t, 4),
                'frame': f,
                'entity': entity_cfg['id'],
                'event': 'value_change',
                'label': lbl,
                'value': st.get('value'),
            })
        if st.get('dissolved') and not prev_diss:
            out.append({
                't': round(t, 4),
                'frame': f,
                'entity': entity_cfg['id'],
                'event': 'dissolve',
                'label': None,
                'value': st.get('value'),
            })
        prev_lbl = lbl
        prev_diss = bool(st.get('dissolved'))
    return out
