"""Deterministic Absolute-Frame-Clock World Events State Machine (R3.A6 / R3.R1.A4).

Evaluates every environmental transition (`set_snow_cover`, `set_wetness`, `set_weather`,
`set_time_of_day`, `set_lantern_glow`, `bloom_wave`, `frost_advance`, `clear_sky`,
`water_caustic_pulse`, `sunlight_shift`, `snow_melt`, `door_open`) purely as a smooth
function of absolute timeline time `t = f / fps`.
  - 100% frame-order independent (safe for distributed/resumed rendering across workers).
  - Never mutates or interferes with `world_rules.py` countdown/counter timer state.
"""
from __future__ import annotations

import math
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
    """Deterministically evaluate continuous environmental state at absolute time `t` (seconds).

    `disable_event_ids` supports matched-camera causal control probes (R3.R1.A7) where a
    specific event is suppressed to verify the event itself — not camera motion — caused the visual delta.
    """
    layout = str(world_spec.get('layout', 'two_biome_valley'))
    wcfg = world_spec.get('weather') or {}
    disabled = {str(eid) for eid in (disable_event_ids or [])}

    state: Dict[str, Any] = {
        't': round(float(t), 4),
        'snow_cover_shift': 0.0,        # added to terrain biome_winter (-0.5..+0.85)
        'roof_snow_cover': 0.88 if layout in ('two_biome_valley', 'dense_hill_town') else 0.0,
        'wetness': 0.35 if layout == 'eternal_night_city' else (0.55 if layout == 'underwater_habitat' else 0.0),
        'weather_intensity': 1.0,       # multiplier on weather zone particles (0..2.0)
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
        if t < t0:
            continue
        u = 1.0 if t1 <= t0 + 1e-6 else _smoothstep((t - t0) / (t1 - t0))
        act = str(ev.get('action') or '')
        val = float(ev.get('value', 1.0))
        if u > 0.0:
            state['active_events'].append({'id': eid, 'action': act, 'progress': round(u, 4)})

        if act == 'set_snow_cover':
            state['snow_cover_shift'] = state['snow_cover_shift'] * (1.0 - u) + val * u
            state['roof_snow_cover'] = state['roof_snow_cover'] * (1.0 - u) + max(0.0, min(1.0, 0.5 + val)) * u
        elif act == 'frost_advance':
            # Dramatic frost sweep advancing across the valley + snowstorm surge + frost on roofs
            state['snow_cover_shift'] = state['snow_cover_shift'] * (1.0 - u) + (0.68 * val) * u
            state['roof_snow_cover'] = state['roof_snow_cover'] * (1.0 - u) + 1.0 * u
            state['weather_intensity'] = state['weather_intensity'] * (1.0 - u) + (1.75 * val) * u
            state['sky_warmth'] = state['sky_warmth'] * (1.0 - u) + (-0.58 * val) * u
        elif act == 'bloom_wave':
            # Warm sunlit thaw & golden bloom surge + melting roof snow
            state['snow_cover_shift'] = state['snow_cover_shift'] * (1.0 - u) + (-0.48 * val) * u
            state['roof_snow_cover'] = state['roof_snow_cover'] * (1.0 - u) + 0.12 * u
            state['weather_intensity'] = state['weather_intensity'] * (1.0 - u) + 0.18 * u
            state['sky_warmth'] = state['sky_warmth'] * (1.0 - u) + (0.78 * val) * u
            state['lantern_glow'] = state['lantern_glow'] * (1.0 - u) + 1.5 * u
        elif act == 'snow_melt':
            state['snow_cover_shift'] = state['snow_cover_shift'] * (1.0 - u) + (-0.55 * val) * u
            state['roof_snow_cover'] = state['roof_snow_cover'] * (1.0 - u) + 0.05 * u
            state['wetness'] = state['wetness'] * (1.0 - u) + 0.65 * u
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
            state['weather_intensity'] = state['weather_intensity'] * (1.0 - u) + 0.05 * u
            state['sky_warmth'] = state['sky_warmth'] * (1.0 - u) + (0.55 * val) * u
        elif act == 'water_caustic_pulse':
            # Underwater luminous caustic & rising bubble burst (R3.R1 held-out underwater school)
            state['caustic_strength'] = state['caustic_strength'] * (1.0 - u) + (1.45 * val) * u
            state['weather_intensity'] = state['weather_intensity'] * (1.0 - u) + (1.85 * val) * u
            state['sky_warmth'] = state['sky_warmth'] * (1.0 - u) + (0.65 * val) * u
        elif act == 'sunlight_shift':
            # Sweeping golden-hour sun azimuth & warm light lift (R3.R1 held-out market street)
            state['sun_azimuth_shift'] = state['sun_azimuth_shift'] * (1.0 - u) + (1.15 * val) * u
            state['sky_warmth'] = state['sky_warmth'] * (1.0 - u) + (0.95 * val) * u
            state['lantern_light_mult'] = state['lantern_light_mult'] * (1.0 - u) + 1.85 * u
        elif act == 'door_open':
            state['door_open_amount'] = state['door_open_amount'] * (1.0 - u) + max(0.0, min(1.0, val)) * u

    state['snow_cover_shift'] = round(max(-0.8, min(0.95, float(state['snow_cover_shift']))), 4)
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
    """Sample deterministic environmental state at key timestamps (start/mid/end + every second)."""
    n_frames = max(1, int(math.ceil(float(dur_s) * fps)))
    sample_frames = sorted(set([0, n_frames // 2, n_frames - 1] + list(range(0, n_frames, max(1, fps)))))
    out = []
    for f in sample_frames:
        st = evaluate_world_events_at_time(world_spec, f / float(fps))
        st['frame'] = f
        out.append(st)
    return out
