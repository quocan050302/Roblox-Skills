"""Deterministic Absolute-Frame-Clock World Events State Machine (R3.A6).

Evaluates every environmental transition (`set_snow_cover`, `set_wetness`, `set_weather`,
`set_time_of_day`, `set_lantern_glow`, `bloom_wave`, `frost_advance`, `clear_sky`) purely
as a smooth function of absolute timeline time `t = f / fps`.
  - 100% frame-order independent (safe for distributed/resumed rendering across workers).
  - Never mutates or interferes with `world_rules.py` countdown/counter timer state.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List


def _smoothstep(u: float) -> float:
    x = max(0.0, min(1.0, float(u)))
    return x * x * (3.0 - 2.0 * x)


def evaluate_world_events_at_time(world_spec: Dict[str, Any], t: float) -> Dict[str, Any]:
    """Deterministically evaluate continuous environmental state at absolute time `t` (seconds)."""
    layout = str(world_spec.get('layout', 'two_biome_valley'))
    wcfg = world_spec.get('weather') or {}

    state: Dict[str, Any] = {
        't': round(float(t), 4),
        'snow_cover_shift': 0.0,        # added to terrain biome_winter (-0.5..+0.85)
        'wetness': 0.35 if layout == 'eternal_night_city' else 0.0,
        'weather_intensity': 1.0,       # multiplier on weather zone particles (0..2.0)
        'wind_strength': float(wcfg.get('wind_strength', 0.35)),
        'lantern_glow': 7.5 if layout == 'eternal_night_city' else 3.0,
        'lantern_light_mult': 1.0,
        'sky_warmth': 0.0,              # -1 (deep icy/night) .. +1 (warm golden sunrise/bloom)
        'active_events': [],
    }

    events: List[Dict[str, Any]] = list(world_spec.get('world_events') or [])
    events.sort(key=lambda e: (float(e.get('t0', e.get('t', 0.0))), str(e.get('id', ''))))

    for ev in events:
        t0 = float(ev.get('t0', ev.get('t', 0.0)))
        t1 = float(ev.get('t1', t0 + max(0.5, float(ev.get('dur', 2.0)))))
        if t < t0:
            continue
        u = 1.0 if t1 <= t0 + 1e-6 else _smoothstep((t - t0) / (t1 - t0))
        act = str(ev.get('action') or '')
        val = float(ev.get('value', 1.0))
        if u > 0.0:
            state['active_events'].append({'id': ev.get('id', ''), 'action': act, 'progress': round(u, 4)})

        if act == 'set_snow_cover':
            state['snow_cover_shift'] = state['snow_cover_shift'] * (1.0 - u) + val * u
        elif act == 'frost_advance':
            # Dramatic frost sweep advancing across the valley + snowstorm surge
            state['snow_cover_shift'] = state['snow_cover_shift'] * (1.0 - u) + (0.65 * val) * u
            state['weather_intensity'] = state['weather_intensity'] * (1.0 - u) + (1.75 * val) * u
            state['sky_warmth'] = state['sky_warmth'] * (1.0 - u) + (-0.55 * val) * u
        elif act == 'bloom_wave':
            # Warm sunlit thaw & golden bloom surge
            state['snow_cover_shift'] = state['snow_cover_shift'] * (1.0 - u) + (-0.45 * val) * u
            state['weather_intensity'] = state['weather_intensity'] * (1.0 - u) + (0.20) * u
            state['sky_warmth'] = state['sky_warmth'] * (1.0 - u) + (0.75 * val) * u
            state['lantern_glow'] = state['lantern_glow'] * (1.0 - u) + (1.5) * u
        elif act == 'set_wetness':
            state['wetness'] = state['wetness'] * (1.0 - u) + val * u
        elif act == 'set_weather':
            state['weather_intensity'] = state['weather_intensity'] * (1.0 - u) + val * u
        elif act == 'set_lantern_glow':
            state['lantern_glow'] = state['lantern_glow'] * (1.0 - u) + val * u
            state['lantern_light_mult'] = state['lantern_light_mult'] * (1.0 - u) + max(0.2, val / 5.0) * u
        elif act == 'set_time_of_day':
            # val in [-1 (night) .. +1 (golden dawn/day)]
            state['sky_warmth'] = state['sky_warmth'] * (1.0 - u) + val * u
            if val > 0.2:
                state['lantern_light_mult'] = state['lantern_light_mult'] * (1.0 - u) + 0.35 * u
            else:
                state['lantern_light_mult'] = state['lantern_light_mult'] * (1.0 - u) + 1.8 * u
        elif act == 'clear_sky':
            state['weather_intensity'] = state['weather_intensity'] * (1.0 - u) + 0.05 * u
            state['sky_warmth'] = state['sky_warmth'] * (1.0 - u) + (0.55 * val) * u

    state['snow_cover_shift'] = round(max(-0.8, min(0.95, float(state['snow_cover_shift']))), 4)
    state['wetness'] = round(max(0.0, min(1.0, float(state['wetness']))), 4)
    state['weather_intensity'] = round(max(0.0, min(2.5, float(state['weather_intensity']))), 4)
    state['lantern_glow'] = round(max(0.0, min(25.0, float(state['lantern_glow']))), 4)
    state['lantern_light_mult'] = round(max(0.1, min(4.0, float(state['lantern_light_mult']))), 4)
    state['sky_warmth'] = round(max(-1.0, min(1.0, float(state['sky_warmth']))), 4)
    return state


def sample_world_event_trace(world_spec: Dict[str, Any], dur_s: float, fps: int = 30) -> List[Dict[str, Any]]:
    """Sample deterministic environmental state at key timestamps (start/mid/end + every second)."""
    n_frames = max(1, int(math.ceil(float(dur_s) * fps)))
    sample_frames = sorted(set([0, n_frames // 2, n_frames - 1] + list(range(0, n_frames, max(1, fps)))))
    out = []
    for f in sample_frames:
        st = evaluate_world_events_at_time(world_spec, f / float(fps))
        st['frame'] = f
        out.append(st)
    return out
