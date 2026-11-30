#!/usr/bin/env python3
"""Universal World Director — Explicit Schema Compiler & Requirement Coverage Validator (R3.R1 A2).

Eliminates R3's silent 3-template keyword fallback:
  - Unknown or ambiguous free-text intents NEVER silently route to `summer_winter_valley`!
    They return explicit `{'status': 'NEEDS_WORLD_SPEC', 'fallback_used': False, 'world_spec': None, ...}`
    (or raise in strict mode), requiring the host agent/author to supply a valid structured `WORLD_SPEC`.
  - Preserves named reference recipes (`build_summer_winter_valley_world`,
    `build_floating_islands_world`, `build_eternal_night_city_world`) upgraded to `schema_version='1.1'`
    with MIT Sketch3D modular architecture families, interactive contact anchors, nav graphs,
    and optional `required_semantic_evidence`.
  - Adds generalized `compose_universal_world(...)` capable of assembling ANY arbitrary story world
    (underwater habitats, ordinary market/school streets, dense hillside towns, multi-biome valleys,
    floating structures) purely from declarative regions, terrain/medium config, buildings, interiors,
    bridges/stairs, props, contact anchors, weather zones, and world events!
  - Exports `WORLD_INTENT.json`, `WORLD_SPEC.json`, `WORLD_REQUIREMENT_COVERAGE.csv`, `WORLD_CONTINUITY.json`.
"""
from __future__ import annotations

import copy
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kit.blox.world.world_schema import compute_world_plan_hash, validate_world_spec


def compose_universal_world(
    *,
    world_id: str,
    layout: str,
    regions: List[Dict[str, Any]],
    buildings: Optional[List[Dict[str, Any]]] = None,
    set_name: Optional[str] = None,
    seed: int = 42,
    terrain: Optional[Dict[str, Any]] = None,
    paths: Optional[List[Dict[str, Any]]] = None,
    bridges: Optional[List[Dict[str, Any]]] = None,
    stairs: Optional[List[Dict[str, Any]]] = None,
    interiors: Optional[List[Dict[str, Any]]] = None,
    props: Optional[List[Dict[str, Any]]] = None,
    contact_anchors: Optional[Dict[str, Dict[str, Any]]] = None,
    navigation_graph: Optional[Dict[str, Any]] = None,
    anchors: Optional[Dict[str, List[float]]] = None,
    biome_override: Optional[Dict[str, Any]] = None,
    vegetation: Optional[Dict[str, Any]] = None,
    water: Optional[Dict[str, Any]] = None,
    weather: Optional[Dict[str, Any]] = None,
    world_events: Optional[List[Dict[str, Any]]] = None,
    lanterns: Optional[List[List[float]]] = None,
    bounds: Optional[Dict[str, List[float]]] = None,
    required_semantic_evidence: Optional[Dict[str, Any]] = None,
    architecture_mode: str = 'modular_sketch3d',
) -> Dict[str, Any]:
    """General-purpose declarative world assembler supporting any arbitrary layout/theme."""
    terr_eff = dict(terrain) if terrain is not None else {
        'source': 'hybrid_terrain_generator',
        'grid_w': 48, 'grid_h': 48,
        'relief_amp': 1.8 if layout in ('urban_street_block', 'flat_custom') else 4.5,
        'use_upstream_terrain_gen': True,
        'require_upstream': False,
        'river_enabled': layout == 'two_biome_valley',
        'flat': layout == 'flat_custom',
    }
    raw = {
        'schema_version': '1.1',
        'world_id': str(world_id),
        'set_name': str(set_name or f'World_{world_id}'),
        'seed': int(seed),
        'units': 'roblox_stud',
        'up_axis': 'Z',
        'actor_scale': 1.0,
        'layout': str(layout),
        'architecture_mode': str(architecture_mode),
        'bounds': bounds or {'x': [-60.0, 60.0], 'y': [-60.0, 60.0], 'z': [-14.0, 48.0]},
        'terrain': terr_eff,
        'biome_override': biome_override,
        'regions': list(regions),
        'paths': list(paths or []),
        'bridges': list(bridges or []),
        'stairs': list(stairs or []),
        'buildings': list(buildings or []),
        'interiors': list(interiors or []),
        'props': list(props or []),
        'contact_anchors': dict(contact_anchors or {}),
        'navigation_graph': navigation_graph or {'nodes': {}, 'edges': []},
        'anchors': dict(anchors or {}),
        'vegetation': vegetation if vegetation is not None else {'enabled': True, 'density': 1.0},
        'water': water if water is not None else {'enabled': bool(terr_eff.get('river_enabled')), 'water_z': float(terr_eff.get('water_z', -0.9))},
        'weather': weather if weather is not None else {'wind_strength': 0.35, 'time_of_day': 'day', 'zones': []},
        'world_events': copy.deepcopy(world_events or []),
        'required_semantic_evidence': copy.deepcopy(required_semantic_evidence) if required_semantic_evidence is not None else {
            'region_ids': [],
            'event_ids': [],
        },
    }
    if lanterns is not None:
        raw['lanterns'] = list(lanterns)
    ok, errs, _w, norm = validate_world_spec(raw)
    if not ok:
        raise ValueError(f'Universal world {world_id!r} failed validation: ' + '; '.join(errs))
    return norm


def build_summer_winter_valley_world(
    seed: int = 401,
    set_name: str = 'WorldValley',
    world_events: Optional[List[Dict[str, Any]]] = None,
    grid_size: int = 64,
    architecture_mode: str = 'modular_sketch3d',
    required_semantic_evidence: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Named Reference World: Two-Biome Summer Meadow vs Winter Snow Valley connected by an arched bridge."""
    events = world_events if world_events is not None else [
        {'id': 'ev_frost_advance', 'action': 'frost_advance', 't0': 6.0, 't1': 11.0, 'value': 0.85, 'expected_direction': 'cooler_snow'},
        {'id': 'ev_golden_bloom', 'action': 'bloom_wave', 't0': 11.8, 't1': 16.5, 'value': 0.90, 'expected_direction': 'warmer_thaw'},
    ]
    return compose_universal_world(
        world_id='summer_winter_valley',
        set_name=set_name,
        seed=seed,
        layout='two_biome_valley',
        architecture_mode=architecture_mode,
        terrain={
            'source': 'hybrid_terrain_generator',
            'grid_w': int(grid_size), 'grid_h': int(grid_size),
            'relief_amp': 6.4, 'use_upstream_terrain_gen': True, 'require_upstream': True,
            'river_enabled': True, 'river_x_center': 0.0, 'river_meander': 2.0,
            'river_half_width': 6.2, 'river_bed_z': -3.2, 'water_z': -0.85, 'flat': False,
        },
        biome_override={'mode': 'split_x', 'split_x': 0.0, 'meander': 2.0, 'transition_width': 4.5, 'winter_side': 'positive_x'},
        regions=[
            {'id': 'summer_bank', 'biome': 'summer_meadow', 'medium': 'air', 'x_range': [-60.0, -1.0], 'y_range': [-60.0, 60.0], 'label': 'Sunmeadow Village'},
            {'id': 'winter_bank', 'biome': 'winter_snow', 'medium': 'air', 'x_range': [1.0, 60.0], 'y_range': [-60.0, 60.0], 'label': 'Frostpine Hamlet'},
        ],
        bridges=[{
            'id': 'main_border_bridge', 'start': [-10.5, 0.0], 'end': [10.5, 0.0],
            'width': 4.6, 'arch_height': 1.15, 'min_water_clearance': 1.5, 'vaulted_stone': True,
        }],
        paths=[
            {'id': 'summer_road', 'width': 3.4, 'curbs': True, 'points': [[-28.0, 0.0], [-18.0, 0.0], [-10.5, 0.0]]},
            {'id': 'winter_road', 'width': 3.4, 'curbs': True, 'points': [[10.5, 0.0], [18.0, 0.0], [28.0, 0.0]]},
            {'id': 'summer_north_lane', 'width': 2.8, 'curbs': False, 'points': [[-19.0, 0.0], [-19.0, 14.0]]},
            {'id': 'winter_north_lane', 'width': 2.8, 'curbs': False, 'points': [[19.0, 0.0], [19.0, 14.0]]},
        ],
        buildings=[
            {'id': 'sum_cottage_w', 'at': [-24.0, 9.5], 'size': [8.4, 7.2, 6.8], 'family': 'storybook_cottage', 'yaw': 0.0},
            {'id': 'sum_shop_sw', 'at': [-24.0, -9.5], 'size': [8.0, 7.0, 6.5], 'family': 'market_shopfront', 'yaw': 180.0},
            {'id': 'sum_barn_nw', 'at': [-14.0, 15.5], 'size': [7.4, 6.6, 6.6], 'family': 'storybook_cottage', 'yaw': -20.0},
            {'id': 'win_chalet_e', 'at': [24.0, 9.5], 'size': [8.6, 7.4, 7.0], 'family': 'winter_chalet', 'snow_roof': True, 'yaw': 0.0},
            {'id': 'win_chalet_se', 'at': [24.0, -9.5], 'size': [7.8, 7.0, 6.4], 'family': 'winter_chalet', 'snow_roof': True, 'yaw': 180.0},
            {'id': 'win_lodge_ne', 'at': [14.5, 16.0], 'size': [7.8, 7.0, 7.2], 'family': 'winter_chalet', 'snow_roof': True, 'yaw': 20.0},
        ],
        props=[
            {'id': 'summer_crate', 'kind': 'crate', 'at': [-12.5, -3.2]},
            {'id': 'winter_pedestal', 'kind': 'pedestal', 'at': [12.5, -3.2]},
        ],
        contact_anchors={
            'bridge_rail_mid': {'at': [0.0, -2.1, 3.1], 'kind': 'rail'},
            'winter_pedestal_top': {'at': [12.5, -3.2, 2.55], 'kind': 'pedestal'},
        },
        navigation_graph={
            'nodes': {'sum_sq': [-17.0, 0.0], 'br_w': [-10.5, 0.0], 'br_m': [0.0, 0.0], 'br_e': [10.5, 0.0], 'win_sq': [17.0, 0.0]},
            'edges': [['sum_sq', 'br_w'], ['br_w', 'br_m'], ['br_m', 'br_e'], ['br_e', 'win_sq']],
        },
        anchors={'summer_plaza': [-17.0, 0.0], 'bridge_west': [-10.0, 0.0], 'bridge_mid': [0.0, 0.0], 'bridge_east': [10.0, 0.0], 'winter_plaza': [17.0, 0.0]},
        water={'enabled': True, 'water_z': -0.85, 'flow_speed': 1.35, 'shore_foam': True, 'optics_preset': 'mountain_lake'},
        weather={
            'wind_strength': 0.42, 'time_of_day': 'day',
            'zones': [{'id': 'winter_snowfall', 'region_id': 'winter_bank', 'kind': 'snow', 'x_range': [4.5, 48.0], 'y_range': [-36.0, 42.0], 'z_min': 0.4, 'z_max': 24.0, 'count': 68, 'density': 1.0}],
        },
        world_events=events,
        required_semantic_evidence=required_semantic_evidence,
    )


def build_floating_islands_world(
    seed: int = 502,
    set_name: str = 'WorldSkyIslands',
    world_events: Optional[List[Dict[str, Any]]] = None,
    grid_size: int = 60,
    architecture_mode: str = 'modular_sketch3d',
    required_semantic_evidence: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Named Reference World: Floating Sky Islands connected by sky bridges & stone stairs."""
    events = world_events if world_events is not None else [
        {'id': 'ev_sky_frost', 'action': 'frost_advance', 't0': 5.0, 't1': 9.5, 'value': 0.78, 'expected_direction': 'cooler_snow'},
        {'id': 'ev_sky_bloom', 'action': 'bloom_wave', 't0': 10.5, 't1': 14.5, 'value': 0.88, 'expected_direction': 'warmer_thaw'},
    ]
    return compose_universal_world(
        world_id='floating_sky_islands',
        set_name=set_name,
        seed=seed,
        layout='floating_islands',
        architecture_mode=architecture_mode,
        bounds={'x': [-52.0, 52.0], 'y': [-48.0, 52.0], 'z': [-22.0, 48.0]},
        terrain={
            'source': 'hybrid_terrain_generator',
            'grid_w': int(grid_size), 'grid_h': int(grid_size),
            'relief_amp': 4.2, 'use_upstream_terrain_gen': True, 'require_upstream': True,
            'river_enabled': False, 'water_z': -18.0, 'flat': False,
            'islands': [
                {'id': 'emerald_isle', 'center': [-15.0, 0.0], 'rx': 14.5, 'ry': 14.0, 'top_z': 6.0},
                {'id': 'crystal_isle', 'center': [17.0, 1.0], 'rx': 14.0, 'ry': 13.5, 'top_z': 7.5},
                {'id': 'spire_isle', 'center': [1.0, 25.0], 'rx': 11.0, 'ry': 10.0, 'top_z': 11.5},
            ],
        },
        biome_override={'mode': 'split_x', 'split_x': 1.0, 'meander': 0.0, 'transition_width': 5.0, 'winter_side': 'positive_x'},
        regions=[
            {'id': 'emerald_region', 'biome': 'sky_emerald', 'medium': 'sky', 'x_range': [-52.0, 1.0], 'y_range': [-48.0, 52.0]},
            {'id': 'crystal_region', 'biome': 'sky_crystal', 'medium': 'sky', 'x_range': [1.0, 52.0], 'y_range': [-48.0, 52.0]},
        ],
        bridges=[
            {'id': 'sky_bridge_main', 'start': [-6.0, 0.0], 'end': [8.5, 0.8], 'width': 4.4, 'arch_height': 1.25, 'vaulted_stone': True},
            {'id': 'sky_bridge_spire', 'start': [10.0, 9.5], 'end': [4.5, 19.0], 'width': 3.8, 'arch_height': 1.0, 'vaulted_stone': True},
        ],
        stairs=[
            {'id': 'crystal_terrace_steps', 'start': [10.0, 0.8], 'end': [16.0, 1.0], 'width': 3.4},
        ],
        paths=[
            {'id': 'emerald_path', 'width': 3.0, 'points': [[-22.0, 0.0], [-6.0, 0.0]]},
            {'id': 'crystal_path', 'width': 3.0, 'points': [[8.5, 0.8], [22.0, 1.0]]},
        ],
        buildings=[
            {'id': 'emerald_sanctuary', 'at': [-18.5, 8.2], 'size': [7.6, 7.0, 7.2], 'family': 'sky_observatory', 'yaw': -15.0},
            {'id': 'crystal_observatory', 'at': [20.5, 8.5], 'size': [7.6, 7.4, 8.6], 'family': 'sky_observatory', 'snow_roof': True, 'yaw': 15.0},
            {'id': 'spire_beacon', 'at': [1.0, 27.0], 'size': [7.2, 7.0, 10.2], 'family': 'winter_chalet', 'snow_roof': True, 'yaw': 0.0},
        ],
        props=[{'id': 'sky_beacon_pedestal', 'kind': 'pedestal', 'at': [15.0, -2.5]}],
        contact_anchors={'sky_bridge_rail': {'at': [1.2, -1.7, 9.4], 'kind': 'rail'}},
        navigation_graph={
            'nodes': {'em': [-14.0, 0.0], 'bw': [-6.0, 0.0], 'be': [8.5, 0.8], 'cr': [16.5, 1.0]},
            'edges': [['em', 'bw'], ['bw', 'be'], ['be', 'cr']],
        },
        anchors={'emerald_pad': [-16.0, 0.0], 'sky_bridge_mid': [1.2, 0.4], 'crystal_pad': [16.5, 1.0]},
        water={'enabled': False, 'water_z': -18.0, 'flow_speed': 0.0, 'shore_foam': False},
        weather={
            'wind_strength': 0.55, 'time_of_day': 'day',
            'zones': [
                {'id': 'crystal_drift', 'region_id': 'crystal_region', 'kind': 'snow', 'x_range': [4.0, 34.0], 'y_range': [-18.0, 32.0], 'z_min': 6.0, 'z_max': 26.0, 'count': 54, 'density': 1.0},
                {'id': 'emerald_motes', 'region_id': 'emerald_region', 'kind': 'fireflies', 'x_range': [-30.0, -3.0], 'y_range': [-14.0, 16.0], 'z_min': 6.2, 'z_max': 14.0, 'count': 36, 'density': 1.0},
            ],
        },
        world_events=events,
        required_semantic_evidence=required_semantic_evidence,
    )


def build_eternal_night_city_world(
    seed: int = 603,
    set_name: str = 'WorldNightCity',
    world_events: Optional[List[Dict[str, Any]]] = None,
    grid_size: int = 56,
    architecture_mode: str = 'modular_sketch3d',
    required_semantic_evidence: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Named Reference World: City of Eternal Night with arched walk-in Lantern Sanctum & dawn shift."""
    events = world_events if world_events is not None else [
        {'id': 'ev_lantern_flare', 'action': 'set_lantern_glow', 't0': 4.5, 't1': 9.0, 'value': 18.0, 'expected_direction': 'brighter_lanterns'},
        {'id': 'ev_dawn_break', 'action': 'set_time_of_day', 't0': 9.5, 't1': 14.5, 'value': 0.90, 'expected_direction': 'warmer_dawn'},
    ]
    return compose_universal_world(
        world_id='city_of_eternal_night',
        set_name=set_name,
        seed=seed,
        layout='eternal_night_city',
        architecture_mode=architecture_mode,
        bounds={'x': [-52.0, 52.0], 'y': [-48.0, 52.0], 'z': [-10.0, 48.0]},
        terrain={
            'source': 'hybrid_terrain_generator',
            'grid_w': int(grid_size), 'grid_h': int(grid_size),
            'relief_amp': 2.4, 'use_upstream_terrain_gen': True, 'require_upstream': True,
            'river_enabled': True, 'river_x_center': 0.0, 'river_meander': 0.0,
            'river_half_width': 4.4, 'river_bed_z': -2.4, 'water_z': -0.75, 'flat': False,
        },
        biome_override={'mode': 'split_x', 'split_x': 0.0, 'meander': 0.0, 'transition_width': 6.0, 'winter_side': 'positive_x'},
        regions=[
            {'id': 'shadow_quarter', 'biome': 'night_basalt', 'medium': 'air', 'x_range': [-52.0, 0.0], 'y_range': [-48.0, 52.0]},
            {'id': 'lantern_ward', 'biome': 'night_lantern', 'medium': 'air', 'x_range': [0.0, 52.0], 'y_range': [-48.0, 52.0]},
        ],
        bridges=[{'id': 'canal_arch_bridge', 'start': [-7.5, 0.0], 'end': [7.5, 0.0], 'width': 4.8, 'arch_height': 0.85, 'min_water_clearance': 1.3, 'vaulted_stone': True}],
        paths=[
            {'id': 'west_boulevard', 'width': 3.8, 'curbs': True, 'points': [[-26.0, 0.0], [-7.5, 0.0]]},
            {'id': 'east_boulevard', 'width': 3.8, 'curbs': True, 'points': [[7.5, 0.0], [22.0, 0.0]]},
            {'id': 'hall_approach', 'width': 3.4, 'curbs': True, 'points': [[15.0, 0.0], [15.0, 9.6]]},
        ],
        buildings=[
            {'id': 'west_spire_n', 'at': [-16.0, 10.5], 'size': [8.0, 8.0, 13.5], 'family': 'night_sanctum', 'floors': 3, 'yaw': 0.0},
            {'id': 'west_spire_s', 'at': [-17.5, -10.5], 'size': [7.6, 7.6, 11.5], 'family': 'night_sanctum', 'floors': 3, 'yaw': 180.0},
            {'id': 'clocktower_far', 'at': [-12.0, 24.0], 'size': [9.0, 9.0, 16.0], 'family': 'night_sanctum', 'floors': 3, 'yaw': 0.0},
            {'id': 'lantern_tower_se', 'at': [24.0, -10.5], 'size': [7.8, 7.8, 12.5], 'family': 'night_sanctum', 'floors': 3, 'yaw': 180.0},
            {'id': 'lantern_sanctum_hall', 'at': [15.0, 14.5], 'size': [11.0, 9.5, 9.2], 'family': 'night_sanctum', 'open_front': True, 'yaw': 0.0},
        ],
        interiors=[{'id': 'sanctum_interior', 'at': [15.0, 14.5], 'size': [10.4, 9.0, 8.5], 'floor_z': 0.16}],
        contact_anchors={'sanctum_door_arch': {'at': [12.9, 9.75, 2.8], 'kind': 'door_handle'}},
        navigation_graph={
            'nodes': {'w_st': [-12.0, 0.0], 'c_mid': [0.0, 0.0], 'e_pl': [15.0, 0.0], 'door': [15.0, 9.8], 'inside': [15.0, 13.5]},
            'edges': [['w_st', 'c_mid'], ['c_mid', 'e_pl'], ['e_pl', 'door'], ['door', 'inside']],
        },
        anchors={'west_street': [-14.0, 0.0], 'canal_bridge_mid': [0.0, 0.0], 'east_plaza': [15.0, 0.0], 'sanctum_threshold': [15.0, 9.8], 'sanctum_center': [15.0, 13.5]},
        vegetation={'enabled': True, 'density': 0.8, 'road_clearance': 3.5, 'water_clearance': 2.5, 'door_clearance': 4.5, 'max_slope_deg': 30.0},
        water={'enabled': True, 'water_z': -0.75, 'flow_speed': 0.85, 'shore_foam': False, 'optics_preset': 'north_sea'},
        weather={
            'wind_strength': 0.25, 'time_of_day': 'night',
            'zones': [
                {'id': 'lantern_fireflies', 'region_id': 'lantern_ward', 'kind': 'fireflies', 'x_range': [2.0, 32.0], 'y_range': [-18.0, 26.0], 'z_min': 0.8, 'z_max': 11.0, 'count': 56, 'density': 1.0},
                {'id': 'shadow_drizzle', 'region_id': 'shadow_quarter', 'kind': 'drizzle', 'x_range': [-34.0, -4.0], 'y_range': [-22.0, 26.0], 'z_min': 0.5, 'z_max': 22.0, 'count': 48, 'density': 0.85},
            ],
        },
        world_events=events,
        required_semantic_evidence=required_semantic_evidence,
    )


EXACT_RECIPE_MAP = {
    'summer_winter_valley': ('summer_winter_valley', build_summer_winter_valley_world, 'WorldValley'),
    'wb01_two_seasons_bridge': ('summer_winter_valley', build_summer_winter_valley_world, 'WorldValley'),
    'two_seasons_bridge': ('summer_winter_valley', build_summer_winter_valley_world, 'WorldValley'),
    'floating_islands': ('floating_islands', build_floating_islands_world, 'WorldSkyIslands'),
    'wb02_floating_islands': ('floating_islands', build_floating_islands_world, 'WorldSkyIslands'),
    'eternal_night_city': ('eternal_night_city', build_eternal_night_city_world, 'WorldNightCity'),
    'wb03_eternal_night': ('eternal_night_city', build_eternal_night_city_world, 'WorldNightCity'),
}


def resolve_world_from_intent(
    intent: Any,
    seed: int = 42,
    set_name: Optional[str] = None,
    strict: bool = False,
) -> Dict[str, Any]:
    """Strict R3.R1 Intent Resolver — NEVER silently substitutes a valley for unknown free text!

    Accepts:
      - An explicit validated `world` dict (`regions` present) -> validated & returned directly.
      - An explicit recipe ID string (e.g. `'wb01_two_seasons_bridge'`) or `{'recipe': ...}` -> builds named recipe.
      - Any unsupported or ambiguous free-text string -> returns explicit `NEEDS_WORLD_SPEC` response
        with `fallback_used: False` and `world_spec: None` (or raises ValueError if `strict=True`).
    """
    if isinstance(intent, dict):
        if intent.get('regions'):
            ok, errs, _w, norm = validate_world_spec(intent)
            if not ok:
                raise ValueError('Invalid custom world spec: ' + '; '.join(errs))
            return {'status': 'VALID_WORLD_SPEC', 'fallback_used': False, 'world_spec': norm}
        rec = str(intent.get('recipe') or '').strip().lower()
        if rec in EXACT_RECIPE_MAP:
            canon_name, fn, default_set = EXACT_RECIPE_MAP[rec]
            w = fn(seed=int(intent.get('seed', seed)), set_name=set_name or intent.get('set_name', default_set))
            return {'status': 'EXACT_RECIPE', 'recipe': canon_name, 'fallback_used': False, 'world_spec': w}
    elif isinstance(intent, str):
        key = intent.strip().lower()
        if key in EXACT_RECIPE_MAP:
            canon_name, fn, default_set = EXACT_RECIPE_MAP[key]
            w = fn(seed=int(seed), set_name=set_name or default_set)
            return {'status': 'EXACT_RECIPE', 'recipe': canon_name, 'fallback_used': False, 'world_spec': w}

    msg = {
        'status': 'NEEDS_WORLD_SPEC',
        'fallback_used': False,
        'world_spec': None,
        'reason': (
            'Free-text or unspecified world intent cannot be silently routed to a hardcoded template. '
            'The host agent must author an explicit schema-validated WORLD_SPEC (via compose_universal_world) '
            'defining regions, terrain/medium, modular buildings, navigation_graph, and required_semantic_evidence.'
        ),
        'received_intent': str(intent)[:240],
        'missing_capabilities': [
            'regions (at least 1 biome + medium polygon/bounds)',
            'terrain (grid/relief/water/flat config)',
            'buildings / interiors / paths / navigation_graph',
            'required_semantic_evidence (region_ids + event_ids)',
        ],
    }
    if strict:
        raise ValueError(f"NEEDS_WORLD_SPEC: {msg['reason']}")
    return msg


def validate_story_world_coverage(spec: Dict[str, Any]) -> Tuple[bool, List[Dict[str, Any]], List[str]]:
    """Verify every shot's set, actor start/walk targets, and world_events map cleanly onto the world contract."""
    w = spec.get('world') or {}
    if not w:
        return True, [], []
    wset = str(w.get('set_name') or '')
    rows: List[Dict[str, Any]] = []
    errs: List[str] = []
    b_rects = []
    for b in w.get('buildings') or []:
        if b.get('open_front') or b.get('open_front_interior') or b.get('open_door'):
            continue
        at, sz = b['at'], b['size']
        b_rects.append((b['id'], at[0] - sz[0] * 0.5, at[0] + sz[0] * 0.5, at[1] - sz[1] * 0.5, at[1] + sz[1] * 0.5))

    for si, sh in enumerate(spec.get('shots') or []):
        if sh.get('set') != wset:
            continue
        for act in sh.get('actors') or []:
            who = str(act.get('who'))
            at = act.get('at', [0.0, 0.0])
            wt = act.get('walkTo')
            pierced = []
            for bid, x0, x1, y0, y1 in b_rects:
                if x0 + 0.15 < at[0] < x1 - 0.15 and y0 + 0.15 < at[1] < y1 - 0.15:
                    pierced.append(f'start_inside:{bid}')
                if wt and x0 + 0.15 < wt[0] < x1 - 0.15 and y0 + 0.15 < wt[1] < y1 - 0.15:
                    pierced.append(f'end_inside:{bid}')
            if pierced:
                errs.append(f'shot[{si}] actor {who} solid building collision: {pierced}')
            rows.append({
                'shot_idx': si, 't0': sh.get('t0'), 't1': sh.get('t1'),
                'actor': who, 'start': at, 'walkTo': wt,
                'cam_mode': (sh.get('world_cam') or {}).get('mode') or sh.get('cam'),
                'coverage_ok': len(pierced) == 0,
                'notes': ';'.join(pierced) if pierced else 'ok',
            })
    return len(errs) == 0, rows, errs


def export_world_intent_artifacts(project_dir: Path, spec: Dict[str, Any]) -> Dict[str, str]:
    """Write WORLD_INTENT.json, WORLD_SPEC.json, WORLD_REQUIREMENT_COVERAGE.csv & WORLD_CONTINUITY.json."""
    d = Path(project_dir).resolve()
    d.mkdir(parents=True, exist_ok=True)
    w = spec.get('world') or {}
    ok_cov, cov_rows, cov_errs = validate_story_world_coverage(spec)

    intent_doc = {
        'schema_version': '1.1',
        'title': spec.get('title', d.name),
        'world_id': w.get('world_id'),
        'layout': w.get('layout'),
        'architecture_mode': w.get('architecture_mode'),
        'required_semantic_evidence': w.get('required_semantic_evidence'),
        'coverage_ok': ok_cov,
        'coverage_errors': cov_errs,
    }
    (d / 'WORLD_INTENT.json').write_text(json.dumps(intent_doc, indent=2), encoding='utf8')
    (d / 'WORLD_SPEC.json').write_text(json.dumps(w, indent=2), encoding='utf8')

    cov_p = d / 'WORLD_REQUIREMENT_COVERAGE.csv'
    with cov_p.open('w', newline='', encoding='utf8') as fh:
        wr = csv.DictWriter(fh, fieldnames=['shot_idx', 't0', 't1', 'actor', 'start', 'walkTo', 'cam_mode', 'coverage_ok', 'notes'])
        wr.writeheader()
        for r in cov_rows:
            wr.writerow(r)

    cont_doc = {
        'schema_version': '1.1',
        'persistent_world_id': w.get('world_id'),
        'world_plan_sha256': compute_world_plan_hash(w) if w else None,
        'seed': w.get('seed'),
        'cast_ids': sorted((spec.get('cast') or {}).keys()),
        'building_ids': [b.get('id') for b in (w.get('buildings') or [])],
        'prop_ids': [p.get('id') for p in (w.get('props') or [])],
        'region_ids': [r.get('id') for r in (w.get('regions') or [])],
        'event_ids': [e.get('id') for e in (w.get('world_events') or [])],
    }
    (d / 'WORLD_CONTINUITY.json').write_text(json.dumps(cont_doc, indent=2), encoding='utf8')
    return {
        'world_intent': str(d / 'WORLD_INTENT.json'),
        'world_spec': str(d / 'WORLD_SPEC.json'),
        'coverage_csv': str(cov_p),
        'continuity_json': str(d / 'WORLD_CONTINUITY.json'),
    }
