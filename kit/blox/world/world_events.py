"""Deterministic Absolute-Frame-Clock World Events State Machine (R3.A6 / R3.R1.A4 / HF1.A6).

Evaluates every environmental transition (`set_snow_cover`, `set_wetness`, `set_weather`,
`set_time_of_day`, `set_lantern_glow`, `bloom_wave`, `frost_advance`, `clear_sky`,
`water_caustic_pulse`, `sunlight_shift`, `snow_melt`, `door_open`) purely as a smooth
function of absolute timeline time `t = f / fps + chapter_offset_s`.
  - 100% frame-order independent (safe for distributed/resumed rendering across workers).
  - HF1.A6 Full-Thaw Persistence: `bloom_wave` and `snow_melt` drive `thaw_progress -> 1.0`,
    `roof_snow_cover -> 0.0`, `snow_cover_shift -> -1.0`, and `weather_intensity -> 0.0`,
    and persist cleanly through the final frame unless overridden by a later explicit event.
  - Never mutates or interferes with `world_rules.py` countdown/counter timer state.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List


def _smoothstep(u: float) -> float:
    x = max(0.0, min(1.0, float(u)))
    return x * x * (3.0 - 2.0 * x)


def evaluate_world_events_at_time(
    world_spec: Dict[str, Any],
    t: float,
    *,
    disable_event_ids: List[str] | None = None,
) -> Dict[str, Any]:
    """Deterministically evaluate continuous environmental state at absolute time `t` (seconds)."""
    layout = str(world_spec.get('layout', 'two_biome_valley'))
    wcfg = world_spec.get('weather') or {}
    disabled = {str(eid) for eid in (disable_event_ids or [])}
    t_eff = float(t) + float(world_spec.get('chapter_offset_s', 0.0))

    state: Dict[str, Any] = {
        't': round(float(t), 4),
        't_effective': round(t_eff, 4),
        'snow_cover_shift': 0.0,        # added to terrain biome_winter (-1.0..+1.0)
        'thaw_progress': 0.0,           # 0.0 = default winter intact, 1.0 = full winter thaw (terrain + pines + roofs!)
        'roof_snow_cover': 0.88 if layout in ('two_biome_valley', 'dense_hill_town') else 0.0,
        'wetness': 0.35 if layout == 'eternal_night_city' else (0.55 if layout == 'underwater_habitat' else 0.0),
        'weather_intensity': 1.0,       # multiplier on weather zone particles (0..2.5)
        'wind_strength': float(wcfg.get('wind_strength', 0.35)),
        'lantern_glow': 7.5 if layout == 'eternal_night_city' else 3.0,
        'lantern_light_mult': 1.0,
        'sky_warmth': 0.0,              # -1 (deep icy/night) .. +1 (warm golden sunrise/bloom)
        'caustic_strength': 0.55 if layout == 'underwater_habitat' else 0.0,
        'sun_azimuth_shift': 0.0,       # radians yaw offset on WorldSun
        'door_open_amount': 0.0,        # 0..1 for hero doorway/prop motion
        'active_events': [],
    }

    events: List[Dict[str, Any]] = list(world_spec.get('world_events') or [])
    events.sort(key=lambda e: (float(e.get('t0', e.get('t', 0.0))), str(e.get('id', ''))))

    for ev in events:
        eid = str(ev.get('id', ''))
        if eid and eid in disabled:
            continue
        t0 = float(ev.get('t0', ev.get('t', 0.0)))
        t1 = float(ev.get('t1', t0 + max(0.5, float(ev.get('dur', 2.0)))))
        if t_eff < t0:
            continue
        u = 1.0 if t1 <= t0 + 1e-6 else _smoothstep((t_eff - t0) / (t1 - t0))
        act = str(ev.get('action') or '')
        val = float(ev.get('value', 1.0))
        if u > 0.0:
            state['active_events'].append({'id': eid, 'action': act, 'progress': round(u, 4)})

        if act == 'set_snow_cover':
            state['snow_cover_shift'] = state['snow_cover_shift'] * (1.0 - u) + val * u
            state['roof_snow_cover'] = state['roof_snow_cover'] * (1.0 - u) + max(0.0, min(1.0, 0.5 + val)) * u
            if val < -0.5:
                state['thaw_progress'] = state['thaw_progress'] * (1.0 - u) + min(1.0, abs(val)) * u
        elif act == 'frost_advance':
            # Dramatic frost sweep advancing across the valley + snowstorm surge + frost on roofs
            state['snow_cover_shift'] = state['snow_cover_shift'] * (1.0 - u) + (0.76 * val) * u
            state['thaw_progress'] = state['thaw_progress'] * (1.0 - u) + 0.0 * u
            state['roof_snow_cover'] = state['roof_snow_cover'] * (1.0 - u) + 1.0 * u
            state['weather_intensity'] = state['weather_intensity'] * (1.0 - u) + (1.80 * val) * u
            state['sky_warmth'] = state['sky_warmth'] * (1.0 - u) + (-0.60 * val) * u
        elif act == 'bloom_wave':
            # Full sunlit thaw & golden bloom surge: melts terrain snow, winter pine snowcaps, roof snow, & stops snow!
            thaw_t = max(0.0, min(1.0, val))
            state['snow_cover_shift'] = state['snow_cover_shift'] * (1.0 - u) + (-0.98 * thaw_t) * u
            state['thaw_progress'] = state['thaw_progress'] * (1.0 - u) + thaw_t * u
            state['roof_snow_cover'] = state['roof_snow_cover'] * (1.0 - u) + max(0.0, 1.0 - thaw_t) * u
            state['weather_intensity'] = state['weather_intensity'] * (1.0 - u) + max(0.0, 0.10 * (1.0 - thaw_t)) * u
            state['sky_warmth'] = state['sky_warmth'] * (1.0 - u) + (0.85 * thaw_t) * u
            state['lantern_glow'] = state['lantern_glow'] * (1.0 - u) + 1.8 * u
        elif act == 'snow_melt':
            thaw_t = max(0.0, min(1.0, val))
            state['snow_cover_shift'] = state['snow_cover_shift'] * (1.0 - u) + (-1.0 * thaw_t) * u
            state['thaw_progress'] = state['thaw_progress'] * (1.0 - u) + thaw_t * u
            state['roof_snow_cover'] = state['roof_snow_cover'] * (1.0 - u) + max(0.0, 1.0 - thaw_t) * u
            state['weather_intensity'] = state['weather_intensity'] * (1.0 - u) + 0.0 * u
            state['wetness'] = state['wetness'] * (1.0 - u) + 0.55 * u
            state['sky_warmth'] = state['sky_warmth'] * (1.0 - u) + (0.65 * thaw_t) * u
        elif act == 'set_wetness':
            state['wetness'] = state['wetness'] * (1.0 - u) + val * u
        elif act == 'set_weather':
            state['weather_intensity'] = state['weather_intensity'] * (1.0 - u) + val * u
        elif act == 'set_lantern_glow':
            state['lantern_glow'] = state['lantern_glow'] * (1.0 - u) + val * u
            state['lantern_light_mult'] = state['lantern_light_mult'] * (1.0 - u) + max(0.2, val / 2.6) * u
            state['sky_warmth'] = state['sky_warmth'] * (1.0 - u) + (0.28 * min(1.0, val / 15.0)) * u
        elif act == 'set_time_of_day':
            state['sky_warmth'] = state['sky_warmth'] * (1.0 - u) + val * u
            if val > 0.2:
                state['lantern_light_mult'] = state['lantern_light_mult'] * (1.0 - u) + 0.35 * u
            else:
                state['lantern_light_mult'] = state['lantern_light_mult'] * (1.0 - u) + 1.8 * u
        elif act == 'clear_sky':
            state['weather_intensity'] = state['weather_intensity'] * (1.0 - u) + 0.02 * u
            state['sky_warmth'] = state['sky_warmth'] * (1.0 - u) + (0.60 * val) * u
        elif act == 'water_caustic_pulse':
            state['caustic_strength'] = state['caustic_strength'] * (1.0 - u) + (1.50 * val) * u
            state['weather_intensity'] = state['weather_intensity'] * (1.0 - u) + (1.85 * val) * u
            state['sky_warmth'] = state['sky_warmth'] * (1.0 - u) + (0.65 * val) * u
        elif act == 'sunlight_shift':
            state['sun_azimuth_shift'] = state['sun_azimuth_shift'] * (1.0 - u) + (1.15 * val) * u
            state['sky_warmth'] = state['sky_warmth'] * (1.0 - u) + (0.95 * val) * u
            state['lantern_light_mult'] = state['lantern_light_mult'] * (1.0 - u) + 1.85 * u
        elif act == 'door_open':
            state['door_open_amount'] = state['door_open_amount'] * (1.0 - u) + max(0.0, min(1.0, val)) * u

    state['snow_cover_shift'] = round(max(-1.0, min(1.0, float(state['snow_cover_shift']))), 4)
    state['thaw_progress'] = round(max(0.0, min(1.0, float(state['thaw_progress']))), 4)
    state['roof_snow_cover'] = round(max(0.0, min(1.0, float(state['roof_snow_cover']))), 4)
    state['wetness'] = round(max(0.0, min(1.0, float(state['wetness']))), 4)
    state['weather_intensity'] = round(max(0.0, min(2.5, float(state['weather_intensity']))), 4)
    state['lantern_glow'] = round(max(0.0, min(25.0, float(state['lantern_glow']))), 4)
    state['lantern_light_mult'] = round(max(0.1, min(8.0, float(state['lantern_light_mult']))), 4)
    state['sky_warmth'] = round(max(-1.0, min(1.0, float(state['sky_warmth']))), 4)
    state['caustic_strength'] = round(max(0.0, min(2.5, float(state['caustic_strength']))), 4)
    state['sun_azimuth_shift'] = round(max(-1.6, min(1.6, float(state['sun_azimuth_shift']))), 4)
    state['door_open_amount'] = round(max(0.0, min(1.0, float(state['door_open_amount']))), 4)
    return state


def sample_world_event_trace(world_spec: Dict[str, Any], dur_s: float, fps: int = 30) -> List[Dict[str, Any]]:
    """Sample deterministic environmental state at key timestamps (start/mid/end + every second + event edges)."""
    n_frames = max(1, int(math.ceil(float(dur_s) * fps)))
    sample_set = {0, n_frames // 2, n_frames - 1} | set(range(0, n_frames, max(1, fps)))
    for ev in (world_spec.get('world_events') or []):
        for k in ('t0', 't', 't1'):
            if ev.get(k) is not None:
                f_e = max(0, min(n_frames - 1, int(round(float(ev[k]) * fps))))
                sample_set.add(f_e)
    out = []
    for f in sorted(sample_set):
        st = evaluate_world_events_at_time(world_spec, f / float(fps))
        st['frame'] = f
        out.append(st)
    return out


def export_world_event_trace_csv(
    world_spec: Dict[str, Any],
    dur_s: float,
    fps: int,
    out_csv: Path,
) -> str:
    """Export deterministic per-timestamp world state continuity trace to `WORLD_EVENT_TRACE.csv`."""
    p = Path(out_csv)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = sample_world_event_trace(world_spec, dur_s=dur_s, fps=fps)
    fields = [
        'frame', 't', 't_effective', 'snow_cover_shift', 'thaw_progress', 'roof_snow_cover',
        'wetness', 'weather_intensity', 'wind_strength', 'lantern_glow', 'lantern_light_mult',
        'sky_warmth', 'caustic_strength', 'sun_azimuth_shift', 'door_open_amount', 'active_events',
    ]
    with open(p, 'w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            ro = {k: r.get(k, '') for k in fields}
            evs = r.get('active_events') or []
            ro['active_events'] = ';'.join(f"{e['id']}:{e['progress']}" for e in evs)
            w.writerow(ro)
    return str(p)
