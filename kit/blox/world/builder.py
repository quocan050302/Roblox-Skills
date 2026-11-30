"""Unified Opt-In R3 World Builder Orchestrator (called inside compile.py ONLY when spec['world'] is set).

Builds the complete persistent multi-biome world (terrain + shader + settlement + bridges +
MIT Geometry Nodes instanced vegetation + analytic water + region-scoped weather + lighting),
computes evaluated BVH for camera obstacle avoidance, provides exact `walkable_z(x, y)` for
actor foot contact, and writes `WORLD_BUILD_REPORT.json` & `WORLD_CAMERA_TRACE.json`.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .asset_registry import build_world_asset_manifest
from .biome import build_multi_biome_terrain_material
from .geometry_library import canonical_graph_dump, lint_node_tree
from .settlement_adapter import (
    WalkableSurface,
    build_settlement_blender,
    compute_walkable_surfaces,
    sample_walkable_z,
)
from .terrain_adapter import TerrainField, build_terrain_field, build_terrain_mesh_blender
from .vegetation import build_world_vegetation
from .water import build_world_water
from .weather import WorldWeatherRig
from .world_camera import enforce_bvh_camera_clearance, plan_world_shot_trajectory
from .world_events import sample_world_event_trace
from .world_schema import compute_world_plan_hash, validate_world_spec


class WorldRuntime:
    """Live compiled world handle attached to `compile.py` when `spec['world']` is enabled."""

    def __init__(
        self,
        spec: Dict[str, Any],
        field: TerrainField,
        surfaces: List[WalkableSurface],
        collection: Any,
        origin: Tuple[float, float, float],
        terrain_obj: Any,
        terrain_mat: Any,
        weather_rig: WorldWeatherRig,
        settlement_report: Dict[str, Any],
        veg_report: Dict[str, Any],
        water_info: Optional[Dict[str, Any]],
        bvh: Any,
    ):
        self.spec = spec
        self.field = field
        self.surfaces = surfaces
        self.collection = collection
        self.origin = origin
        self.terrain_obj = terrain_obj
        self.terrain_mat = terrain_mat
        self.weather_rig = weather_rig
        self.settlement_report = settlement_report
        self.veg_report = veg_report
        self.water_info = water_info
        self.bvh = bvh
        self.camera_trace: List[Dict[str, Any]] = []
        self._shot_cam_cache: Dict[int, Dict[str, Any]] = {}

    def walkable_z(self, x: float, y: float) -> float:
        return sample_walkable_z(float(x), float(y), self.field, self.surfaces)

    def key_frame(self, f: int, t: float) -> Dict[str, Any]:
        return self.weather_rig.key_frame(f, t)

    def solve_world_cam_frame(
        self,
        shot_idx: int,
        shot: Dict[str, Any],
        local_frame: int,
        shot_n_frames: int,
        fps: int,
        eval_heads_for_shot: List[Dict[str, Any]],
        aspect: float = 9.0 / 16.0,
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], float, Tuple[float, float, float], float]:
        ox, oy, oz = self.origin
        if shot_idx not in self._shot_cam_cache:
            def _head_fn(i: int, subj_nm: Optional[str]) -> Tuple[float, float, float]:
                hd = eval_heads_for_shot[min(i, len(eval_heads_for_shot) - 1)]
                if subj_nm and subj_nm in hd:
                    hp = hd[subj_nm][0]
                    return (float(hp.x - ox), float(hp.y - oy), float(hp.z - oz))
                if hd:
                    hp = next(iter(hd.values()))[0]
                    return (float(hp.x - ox), float(hp.y - oy), float(hp.z - oz))
                return (0.0, 0.0, self.walkable_z(0.0, 0.0) + 4.5)

            traj = plan_world_shot_trajectory(
                shot=shot,
                n_frames=shot_n_frames,
                fps=fps,
                field=self.field,
                surfaces=self.surfaces,
                actor_heads_fn=_head_fn,
                aspect=aspect,
                seed=int(self.spec.get('seed', 42)) + shot_idx * 13,
            )
            self._shot_cam_cache[shot_idx] = traj

        traj = self._shot_cam_cache[shot_idx]
        idx = max(0, min(len(traj['positions']) - 1, int(local_frame)))
        e_loc = traj['positions'][idx]
        t_loc = traj['targets'][idx]
        eye_w = (ox + float(e_loc[0]), oy + float(e_loc[1]), oz + float(e_loc[2]))
        tgt_w = (ox + float(t_loc[0]), oy + float(t_loc[1]), oz + float(t_loc[2]))

        eye_safe, bvh_adjusted = enforce_bvh_camera_clearance(eye_w, tgt_w, self.bvh)
        if local_frame in (0, shot_n_frames // 2, max(0, shot_n_frames - 1)):
            self.camera_trace.append({
                'shot_idx': shot_idx,
                'local_frame': local_frame,
                'mode': traj['mode'],
                'rig': traj['rig'],
                'lens': traj['lens'],
                'eye': [round(v, 3) for v in eye_safe],
                'target': [round(v, 3) for v in tgt_w],
                'bvh_adjusted': bvh_adjusted,
                'rig_notes': traj['notes'],
            })
        fstop = float((shot.get('world_cam') or {}).get('fstop', 5.6 if traj['mode'] in ('aerial_establish', 'fly_through') else 3.2))
        return eye_safe, tgt_w, float(traj['lens']), tgt_w, fstop

    def export_build_report(self, ep_dir: str, dur_s: float, fps: int = 30) -> str:
        import bpy

        ng_dumps = {}
        lint_issues = []
        for md in self.terrain_obj.modifiers:
            if md.type == 'NODES' and md.node_group is not None:
                ng_dumps[md.node_group.name] = canonical_graph_dump(md.node_group)['canonical_sha256']
                lint_issues.extend(lint_node_tree(md.node_group))

        report = {
            'schema_version': '1.0',
            'world_id': self.spec.get('world_id'),
            'layout': self.spec.get('layout'),
            'seed': self.spec.get('seed'),
            'world_plan_sha256': compute_world_plan_hash(self.spec),
            'terrain_hash': self.field.terrain_hash(),
            'terrain_upstream': self.field.upstream_meta,
            'terrain_verts': len(self.terrain_obj.data.vertices),
            'terrain_faces': len(self.terrain_obj.data.polygons),
            'walkable_surfaces': [
                {'id': s.surface_id, 'kind': s.kind, 'z_start': round(s.z_start, 3), 'z_end': round(s.z_end, 3), 'length': round(s.length, 2)}
                for s in self.surfaces
            ],
            'settlement': self.settlement_report,
            'vegetation': self.veg_report,
            'water': self.water_info,
            'node_group_hashes': ng_dumps,
            'node_lint_issues': lint_issues,
            'event_trace': sample_world_event_trace(self.spec, dur_s=dur_s, fps=fps),
            'camera_trace_count': len(self.camera_trace),
        }
        ep = Path(ep_dir)
        rp = ep / 'WORLD_BUILD_REPORT.json'
        rp.write_text(json.dumps(report, indent=2), encoding='utf8')
        (ep / 'WORLD_CAMERA_TRACE.json').write_text(json.dumps(self.camera_trace, indent=2), encoding='utf8')
        return str(rp)


def _build_world_lighting(collection: Any, world_spec: Dict[str, Any], origin: Tuple[float, float, float]) -> None:
    """Add crisp key/fill/rim world sunlight & directional fill appropriate to layout."""
    import bpy
    from mathutils import Vector

    ox, oy, oz = origin
    layout = str(world_spec.get('layout', 'two_biome_valley'))
    if layout == 'eternal_night_city':
        sun_e, sun_col = 1.85, (0.58, 0.74, 1.0)
        fill_e, fill_col = 6800.0, (0.48, 0.64, 0.96)
    else:
        sun_e, sun_col = 3.8, (1.0, 0.95, 0.86)
        fill_e, fill_col = 3200.0, (0.72, 0.86, 1.0)

    sd = bpy.data.lights.new('WorldSun', 'SUN')
    sd.energy = sun_e
    sd.color = sun_col
    sd.angle = math.radians(1.6)
    so = bpy.data.objects.new('WorldSun', sd)
    so.location = (ox - 20.0, oy - 30.0, oz + 55.0)
    so.rotation_euler = (Vector((0.0, 0.0, 0.0)) - Vector((-20.0, -30.0, 55.0))).to_track_quat('-Z', 'Y').to_euler()
    collection.objects.link(so)

    fd = bpy.data.lights.new('WorldFill', 'AREA')
    fd.energy = fill_e
    fd.color = fill_col
    fd.size = 30.0
    fo = bpy.data.objects.new('WorldFill', fd)
    fo.location = (ox + 26.0, oy - 28.0, oz + 24.0)
    fo.rotation_euler = (Vector((0.0, 0.0, 2.0)) - Vector((26.0, -28.0, 24.0))).to_track_quat('-Z', 'Y').to_euler()
    collection.objects.link(fo)


def build_world_in_scene(
    sc: Any,
    raw_world_spec: Dict[str, Any],
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    cache_dir: Optional[Path] = None,
) -> WorldRuntime:
    """Validate and build the complete persistent opt-in R3 world inside the active Blender scene."""
    import bmesh
    import bpy
    from mathutils.bvhtree import BVHTree

    ok, errs, _warns, wspec = validate_world_spec(raw_world_spec)
    if not ok:
        raise RuntimeError('World spec validation failed:\n  ' + '\n  '.join(errs))

    coll_name = f'World_{wspec["world_id"]}'
    coll = bpy.data.collections.get(coll_name)
    if coll is None:
        coll = bpy.data.collections.new(coll_name)
        sc.collection.children.link(coll)

    field = build_terrain_field(wspec, cache_dir=cache_dir)
    surfaces = compute_walkable_surfaces(wspec, field)
    terrain_mat = build_multi_biome_terrain_material(wspec)
    terrain_obj = build_terrain_mesh_blender(field, coll, origin=origin, material=terrain_mat)
    settlement_rep = build_settlement_blender(wspec, field, surfaces, coll, origin=origin)
    veg_rep = build_world_vegetation(wspec, terrain_obj, coll)
    water_info = build_world_water(wspec, field, coll, origin=origin)
    _build_world_lighting(coll, wspec, origin)

    weather_rig = WorldWeatherRig(
        world_spec=wspec,
        collection=coll,
        origin=origin,
        terrain_mat=terrain_mat,
        water_info=water_info,
        lantern_light_names=settlement_rep.get('lantern_lights'),
    )

    # Build lightweight BVH over static world buildings + terrain for camera clearance checks
    bm_bvh = bmesh.new()
    for ob in coll.objects:
        if ob.type == 'MESH' and (ob.name.startswith('BldgWall_') or ob.name.startswith('BldgRoof_') or ob.name == 'WorldTerrain'):
            bm_tmp = bmesh.new()
            bm_tmp.from_mesh(ob.data)
            bm_tmp.transform(ob.matrix_world)
            for f in bm_tmp.faces:
                try:
                    vs = [bm_bvh.verts.new(v.co) for v in f.verts]
                    bm_bvh.faces.new(vs)
                except ValueError:
                    pass
            bm_tmp.free()
    bvh = BVHTree.FromBMesh(bm_bvh) if len(bm_bvh.faces) else None
    bm_bvh.free()

    return WorldRuntime(
        spec=wspec,
        field=field,
        surfaces=surfaces,
        collection=coll,
        origin=origin,
        terrain_obj=terrain_obj,
        terrain_mat=terrain_mat,
        weather_rig=weather_rig,
        settlement_report=settlement_rep,
        veg_report=veg_rep,
        water_info=water_info,
        bvh=bvh,
    )
