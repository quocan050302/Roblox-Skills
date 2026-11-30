#!/usr/bin/env python3
"""World Director — Deterministic Story-Intent to Validated Persistent World Planner (R3.A3/A4/A6).

Translates story/world intent into strictly schema-validated, seed-reproducible persistent
3D world specifications (`spec['world']`) with ZERO paid external LLM calls and ZERO MCP dependency.

Provides structured builders for:
  - `build_summer_winter_valley_world`: WB-01 two-biome valley split by a meandering river & arched bridge
  - `build_floating_islands_world`: WB-02 vertical floating sky islands with emerald & crystal biomes
  - `build_eternal_night_city_world`: WB-03 basalt lantern city with open-front furnished interior & dawn shift
  - `resolve_world_from_intent`: routes natural prompt/dict intent to validated world contracts
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kit.blox.world.world_schema import validate_world_spec


def build_summer_winter_valley_world(
    seed: int = 101,
    set_name: str = 'WorldValley',
    world_events: Optional[List[Dict[str, Any]]] = None,
    grid_size: int = 72,
) -> Dict[str, Any]:
    """WB-01: Persistent same-world Summer Meadow (west) vs Winter Snow (east) separated by river & arched bridge."""
    events = world_events if world_events is not None else [
        {'id': 'ev_frost_surge', 'action': 'frost_advance', 't0': 6.0, 't1': 10.5, 'value': 0.85},
        {'id': 'ev_golden_thaw', 'action': 'bloom_wave', 't0': 11.2, 't1': 14.8, 'value': 0.90},
    ]
    raw = {
        'schema_version': '1.0',
        'world_id': 'summer_winter_valley',
        'set_name': set_name,
        'seed': int(seed),
        'units': 'roblox_stud',
        'up_axis': 'Z',
        'actor_scale': 1.0,
        'layout': 'two_biome_valley',
        'bounds': {'x': [-60.0, 60.0], 'y': [-60.0, 60.0], 'z': [-12.0, 48.0]},
        'terrain': {
            'source': 'hybrid_terrain_generator',
            'grid_w': int(grid_size),
            'grid_h': int(grid_size),
            'relief_amp': 6.4,
            'use_upstream_terrain_gen': True,
            'river_enabled': True,
            'river_x_center': 0.0,
            'river_meander': 2.0,
            'river_half_width': 6.2,
            'river_bed_z': -3.2,
            'water_z': -0.85,
            'flat': False,
        },
        'biome_override': {
            'mode': 'split_x',
            'split_x': 0.0,
            'meander': 2.0,
            'transition_width': 4.5,
            'winter_side': 'positive_x',
        },
        'regions': [
            {
                'id': 'summer_bank',
                'biome': 'summer_meadow',
                'x_range': [-60.0, -1.0],
                'y_range': [-60.0, 60.0],
                'label': 'Sunmeadow Village',
            },
            {
                'id': 'winter_bank',
                'biome': 'winter_snow',
                'x_range': [1.0, 60.0],
                'y_range': [-60.0, 60.0],
                'label': 'Frostpine Hamlet',
            },
        ],
        'bridges': [
            {
                'id': 'main_border_bridge',
                'start': [-10.5, 0.0],
                'end': [10.5, 0.0],
                'width': 4.6,
                'arch_height': 1.15,
                'min_water_clearance': 1.5,
            }
        ],
        'paths': [
            {'id': 'summer_road', 'width': 3.4, 'points': [[-28.0, 0.0], [-18.0, 0.0], [-10.5, 0.0]]},
            {'id': 'winter_road', 'width': 3.4, 'points': [[10.5, 0.0], [18.0, 0.0], [28.0, 0.0]]},
            {'id': 'summer_north_lane', 'width': 2.8, 'points': [[-19.0, 0.0], [-19.0, 14.0]]},
            {'id': 'winter_north_lane', 'width': 2.8, 'points': [[19.0, 0.0], [19.0, 14.0]]},
        ],
        'buildings': [
            {'id': 'sum_cottage_w', 'at': [-24.0, 9.5], 'size': [8.0, 7.0, 6.2], 'style': 'summer_cottage', 'yaw': 0.0},
            {'id': 'sum_cottage_sw', 'at': [-24.0, -9.5], 'size': [7.5, 6.8, 5.8], 'style': 'summer_cottage', 'yaw': 180.0},
            {'id': 'sum_barn_nw', 'at': [-14.0, 15.5], 'size': [7.2, 6.5, 6.4], 'style': 'summer_cottage', 'yaw': -25.0},
            {'id': 'win_chalet_e', 'at': [24.0, 9.5], 'size': [8.2, 7.2, 6.6], 'style': 'winter_chalet', 'yaw': 0.0},
            {'id': 'win_chalet_se', 'at': [24.0, -9.5], 'size': [7.6, 6.8, 6.0], 'style': 'winter_chalet', 'yaw': 180.0},
            {'id': 'win_lodge_ne', 'at': [14.5, 16.0], 'size': [7.5, 6.8, 6.8], 'style': 'winter_chalet', 'yaw': 25.0},
        ],
        'interiors': [],
        'anchors': {
            'summer_plaza': [-17.0, 0.0],
            'bridge_west': [-10.0, 0.0],
            'bridge_mid': [0.0, 0.0],
            'bridge_east': [10.0, 0.0],
            'winter_plaza': [17.0, 0.0],
        },
        'vegetation': {
            'enabled': True,
            'density': 1.0,
            'road_clearance': 3.2,
            'water_clearance': 2.4,
            'door_clearance': 4.2,
            'max_slope_deg': 32.0,
        },
        'water': {
            'enabled': True,
            'water_z': -0.85,
            'flow_speed': 1.35,
            'shore_foam': True,
        },
        'weather': {
            'wind_strength': 0.42,
            'time_of_day': 'day',
            'zones': [
                {
                    'id': 'winter_snowfall',
                    'region_id': 'winter_bank',
                    'kind': 'snow',
                    'x_range': [4.5, 48.0],
                    'y_range': [-36.0, 42.0],
                    'z_min': 0.4,
                    'z_max': 24.0,
                    'count': 68,
                    'density': 1.0,
                }
            ],
        },
        'world_events': copy.deepcopy(events),
    }
    ok, errs, _w, norm = validate_world_spec(raw)
    if not ok:
        raise ValueError('WB-01 world invalid: ' + '; '.join(errs))
    return norm


def build_floating_islands_world(
    seed: int = 202,
    set_name: str = 'WorldSkyIslands',
    world_events: Optional[List[Dict[str, Any]]] = None,
    grid_size: int = 68,
) -> Dict[str, Any]:
    """WB-02: Vertical Floating Islands connected by sky bridges (Emerald Isle vs Crystal Isle + Spire Citadel)."""
    events = world_events if world_events is not None else [
        {'id': 'ev_sky_frost', 'action': 'frost_advance', 't0': 5.0, 't1': 9.5, 'value': 0.75},
        {'id': 'ev_sky_bloom', 'action': 'bloom_wave', 't0': 10.5, 't1': 14.5, 'value': 0.85},
    ]
    raw = {
        'schema_version': '1.0',
        'world_id': 'floating_sky_islands',
        'set_name': set_name,
        'seed': int(seed),
        'units': 'roblox_stud',
        'up_axis': 'Z',
        'actor_scale': 1.0,
        'layout': 'floating_islands',
        'bounds': {'x': [-52.0, 52.0], 'y': [-48.0, 52.0], 'z': [-22.0, 48.0]},
        'terrain': {
            'source': 'hybrid_terrain_generator',
            'grid_w': int(grid_size),
            'grid_h': int(grid_size),
            'relief_amp': 4.2,
            'use_upstream_terrain_gen': True,
            'river_enabled': False,
            'water_z': -18.0,
            'flat': False,
            'islands': [
                {'id': 'emerald_isle', 'center': [-15.0, 0.0], 'rx': 14.5, 'ry': 14.0, 'top_z': 6.0},
                {'id': 'crystal_isle', 'center': [17.0, 1.0], 'rx': 14.0, 'ry': 13.5, 'top_z': 7.5},
                {'id': 'spire_isle', 'center': [1.0, 25.0], 'rx': 11.0, 'ry': 10.0, 'top_z': 11.5},
            ],
        },
        'biome_override': {
            'mode': 'split_x',
            'split_x': 1.0,
            'meander': 0.0,
            'transition_width': 5.0,
            'winter_side': 'positive_x',
        },
        'regions': [
            {'id': 'emerald_region', 'biome': 'sky_emerald', 'x_range': [-52.0, 1.0], 'y_range': [-48.0, 52.0]},
            {'id': 'crystal_region', 'biome': 'sky_crystal', 'x_range': [1.0, 52.0], 'y_range': [-48.0, 52.0]},
        ],
        'bridges': [
            {
                'id': 'sky_bridge_main',
                'start': [-6.0, 0.0],
                'end': [8.5, 0.8],
                'width': 4.4,
                'arch_height': 1.25,
                'min_water_clearance': 1.5,
            },
            {
                'id': 'sky_bridge_spire',
                'start': [10.0, 9.5],
                'end': [4.5, 19.0],
                'width': 3.8,
                'arch_height': 1.0,
                'min_water_clearance': 1.5,
            },
        ],
        'paths': [
            {'id': 'emerald_path', 'width': 3.0, 'points': [[-22.0, 0.0], [-6.0, 0.0]]},
            {'id': 'crystal_path', 'width': 3.0, 'points': [[8.5, 0.8], [22.0, 1.0]]},
        ],
        'buildings': [
            {'id': 'emerald_sanctuary', 'at': [-18.5, 8.2], 'size': [7.4, 6.8, 7.2], 'style': 'summer_cottage', 'yaw': -15.0},
            {'id': 'crystal_observatory', 'at': [20.5, 8.5], 'size': [7.2, 7.2, 8.4], 'style': 'winter_chalet', 'yaw': 15.0},
            {'id': 'spire_beacon', 'at': [1.0, 27.0], 'size': [6.8, 6.8, 10.5], 'style': 'winter_chalet', 'yaw': 0.0},
        ],
        'interiors': [],
        'anchors': {
            'emerald_pad': [-16.0, 0.0],
            'sky_bridge_mid': [1.2, 0.4],
            'crystal_pad': [16.5, 1.0],
        },
        'vegetation': {
            'enabled': True,
            'density': 1.0,
            'road_clearance': 3.0,
            'water_clearance': 2.0,
            'door_clearance': 3.8,
            'max_slope_deg': 30.0,
        },
        'water': {'enabled': False, 'water_z': -18.0, 'flow_speed': 0.0, 'shore_foam': False},
        'weather': {
            'wind_strength': 0.55,
            'time_of_day': 'day',
            'zones': [
                {
                    'id': 'crystal_drift',
                    'region_id': 'crystal_region',
                    'kind': 'snow',
                    'x_range': [4.0, 34.0],
                    'y_range': [-18.0, 32.0],
                    'z_min': 6.0,
                    'z_max': 26.0,
                    'count': 54,
                    'density': 1.0,
                },
                {
                    'id': 'emerald_motes',
                    'region_id': 'emerald_region',
                    'kind': 'fireflies',
                    'x_range': [-30.0, -3.0],
                    'y_range': [-14.0, 16.0],
                    'z_min': 6.2,
                    'z_max': 14.0,
                    'count': 36,
                    'density': 1.0,
                },
            ],
        },
        'world_events': copy.deepcopy(events),
    }
    ok, errs, _w, norm = validate_world_spec(raw)
    if not ok:
        raise ValueError('WB-02 world invalid: ' + '; '.join(errs))
    return norm


def build_eternal_night_city_world(
    seed: int = 303,
    set_name: str = 'WorldNightCity',
    world_events: Optional[List[Dict[str, Any]]] = None,
    grid_size: int = 64,
) -> Dict[str, Any]:
    """WB-03: City of Eternal Night — basalt towers, canal bridge, glowing lanterns, furnished open interior & lantern surge."""
    events = world_events if world_events is not None else [
        {'id': 'ev_lantern_flare', 'action': 'set_lantern_glow', 't0': 4.5, 't1': 9.0, 'value': 18.0},
        {'id': 'ev_dawn_shift', 'action': 'set_time_of_day', 't0': 10.0, 't1': 14.5, 'value': 0.85},
    ]
    raw = {
        'schema_version': '1.0',
        'world_id': 'city_of_eternal_night',
        'set_name': set_name,
        'seed': int(seed),
        'units': 'roblox_stud',
        'up_axis': 'Z',
        'actor_scale': 1.0,
        'layout': 'eternal_night_city',
        'bounds': {'x': [-52.0, 52.0], 'y': [-48.0, 52.0], 'z': [-10.0, 48.0]},
        'terrain': {
            'source': 'hybrid_terrain_generator',
            'grid_w': int(grid_size),
            'grid_h': int(grid_size),
            'relief_amp': 2.4,
            'use_upstream_terrain_gen': True,
            'river_enabled': True,
            'river_x_center': 0.0,
            'river_meander': 0.0,
            'river_half_width': 4.4,
            'river_bed_z': -2.4,
            'water_z': -0.75,
            'flat': False,
        },
        'biome_override': {
            'mode': 'split_x',
            'split_x': 0.0,
            'meander': 0.0,
            'transition_width': 6.0,
            'winter_side': 'positive_x',
        },
        'regions': [
            {'id': 'shadow_quarter', 'biome': 'night_basalt', 'x_range': [-52.0, 0.0], 'y_range': [-48.0, 52.0]},
            {'id': 'lantern_ward', 'biome': 'night_lantern', 'x_range': [0.0, 52.0], 'y_range': [-48.0, 52.0]},
        ],
        'bridges': [
            {
                'id': 'canal_arch_bridge',
                'start': [-7.5, 0.0],
                'end': [7.5, 0.0],
                'width': 4.8,
                'arch_height': 0.85,
                'min_water_clearance': 1.3,
            }
        ],
        'paths': [
            {'id': 'west_boulevard', 'width': 3.8, 'points': [[-26.0, 0.0], [-7.5, 0.0]]},
            {'id': 'east_boulevard', 'width': 3.8, 'points': [[7.5, 0.0], [22.0, 0.0]]},
            {'id': 'hall_approach', 'width': 3.4, 'points': [[15.0, 0.0], [15.0, 7.0]]},
        ],
        'buildings': [
            {'id': 'west_spire_n', 'at': [-16.0, 10.5], 'size': [8.0, 8.0, 14.0], 'style': 'night_tower', 'yaw': 0.0},
            {'id': 'west_spire_s', 'at': [-17.5, -10.5], 'size': [7.6, 7.6, 12.0], 'style': 'night_tower', 'yaw': 180.0},
            {'id': 'clocktower_far', 'at': [-12.0, 24.0], 'size': [9.0, 9.0, 18.0], 'style': 'night_tower', 'yaw': 0.0},
            {'id': 'lantern_tower_se', 'at': [24.0, -10.5], 'size': [7.8, 7.8, 13.5], 'style': 'night_tower', 'yaw': 180.0},
            {'id': 'lantern_sanctum_hall', 'at': [15.0, 14.5], 'size': [11.0, 9.5, 9.2], 'style': 'night_tower', 'open_front': True, 'yaw': 0.0},
        ],
        'interiors': [
            {
                'id': 'sanctum_interior',
                'at': [15.0, 14.5],
                'size': [10.4, 9.0, 8.5],
                'floor_z': 0.16,
            }
        ],
        'anchors': {
            'west_street': [-14.0, 0.0],
            'canal_bridge_mid': [0.0, 0.0],
            'east_plaza': [15.0, 0.0],
            'sanctum_threshold': [15.0, 9.8],
            'sanctum_center': [15.0, 14.2],
        },
        'vegetation': {
            'enabled': True,
            'density': 0.8,
            'road_clearance': 3.5,
            'water_clearance': 2.5,
            'door_clearance': 4.5,
            'max_slope_deg': 30.0,
        },
        'water': {'enabled': True, 'water_z': -0.75, 'flow_speed': 0.85, 'shore_foam': False},
        'weather': {
            'wind_strength': 0.25,
            'time_of_day': 'night',
            'zones': [
                {
                    'id': 'lantern_fireflies',
                    'region_id': 'lantern_ward',
                    'kind': 'fireflies',
                    'x_range': [2.0, 32.0],
                    'y_range': [-18.0, 26.0],
                    'z_min': 0.8,
                    'z_max': 11.0,
                    'count': 56,
                    'density': 1.0,
                },
                {
                    'id': 'shadow_drizzle',
                    'region_id': 'shadow_quarter',
                    'kind': 'drizzle',
                    'x_range': [-34.0, -4.0],
                    'y_range': [-22.0, 26.0],
                    'z_min': 0.5,
                    'z_max': 22.0,
                    'count': 48,
                    'density': 0.85,
                },
            ],
        },
        'world_events': copy.deepcopy(events),
    }
    ok, errs, _w, norm = validate_world_spec(raw)
    if not ok:
        raise ValueError('WB-03 world invalid: ' + '; '.join(errs))
    return norm


def resolve_world_from_intent(intent: Any, seed: int = 42, set_name: Optional[str] = None) -> Dict[str, Any]:
    """Resolve a story prompt string or partial world dict into a validated persistent world contract."""
    if isinstance(intent, dict) and intent.get('regions'):
        ok, errs, _w, norm = validate_world_spec(intent)
        if not ok:
            raise ValueError('Invalid custom world spec: ' + '; '.join(errs))
        return norm
    txt = str(intent or '').lower()
    if any(k in txt for k in ('floating', 'island', 'sky', 'cloud')):
        return build_floating_islands_world(seed=seed, set_name=set_name or 'WorldSkyIslands')
    if any(k in txt for k in ('night', 'lantern', 'eternal', 'basalt', 'city', 'cyber')):
        return build_eternal_night_city_world(seed=seed, set_name=set_name or 'WorldNightCity')
    return build_summer_winter_valley_world(seed=seed, set_name=set_name or 'WorldValley')
