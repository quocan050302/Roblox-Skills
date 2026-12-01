"""Unified Opt-In R3 / R3.R1 World Builder Orchestrator (called inside compile.py ONLY when spec['world'] is set).

Builds the complete persistent multi-biome/universal world (terrain + shader + Sketch3D modular
architecture & interiors + stairs + bridges + MIT Geometry Nodes instanced vegetation +
CIE optical water + region-scoped weather + lighting), computes evaluated BVH for camera
obstacle & inside-mesh avoidance, renders matched-camera causal event control probes, and writes
`WORLD_BUILD_REPORT.json`, `WORLD_CAMERA_TRACE.json`, `WORLD_REGION_MASKS.json`, and `EVENT_CAUSAL_PAIRS/`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .biome import build_multi_biome_terrain_material
from .geometry_library import canonical_graph_dump, lint_node_tree, validate_all_scene_node_trees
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
from .world_events import evaluate_world_events_at_time, export_world_event_trace_csv, sample_world_event_trace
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
        self.camera_truth_rows: List[Dict[str, Any]] = []
        self.repair_records: List[Dict[str, Any]] = []
        self.cut_reports: List[Dict[str, Any]] = []
        self.region_masks_rows: List[Dict[str, Any]] = []
        self.contact_summary: Dict[str, Any] = {}
        self._shot_cam_cache: Dict[int, Dict[str, Any]] = {}

        # World-space contact anchors dictionary `{anchor_id: (wx, wy, wz)}`
        self.contact_anchors_world: Dict[str, Tuple[float, float, float]] = {}
        ox, oy, oz = origin
        sr_anchors = settlement_report.get('contact_anchors') or []
        if isinstance(sr_anchors, dict):
            sr_iter = [{'id': k, **v} for k, v in sr_anchors.items() if isinstance(v, dict)]
        else:
            sr_iter = [ca for ca in sr_anchors if isinstance(ca, dict)]
        for ca in sr_iter:
            cid = str(ca.get('id') or '')
            at = ca.get('at') or [0.0, 0.0, 0.0]
            if cid and len(at) >= 3:
                self.contact_anchors_world[cid] = (float(at[0]), float(at[1]), float(at[2]))
        sp_anchors = spec.get('contact_anchors') or {}
        sp_items = sp_anchors.items() if isinstance(sp_anchors, dict) else [(c.get('id'), c) for c in sp_anchors if isinstance(c, dict)]
        for cid_raw, ca in sp_items:
            cid = str(cid_raw or '')
            if not cid or cid in self.contact_anchors_world or not isinstance(ca, dict):
                continue
            at = ca.get('at') or [0.0, 0.0]
            if len(at) >= 2:
                az = float(at[2]) if len(at) >= 3 else (self.walkable_z(float(at[0]), float(at[1])) + 2.5)
                self.contact_anchors_world[cid] = (ox + float(at[0]), oy + float(at[1]), oz + az)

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
                'intent': traj.get('intent', traj['mode']),
                'rig': traj['rig'],
                'lens': traj['lens'],
                'eye': [round(v, 3) for v in eye_safe],
                'target': [round(v, 3) for v in tgt_w],
                'bvh_adjusted': bvh_adjusted,
                'kinematics': traj.get('kinematics', {}),
                'rig_notes': traj['notes'],
            })
        fstop = float((shot.get('world_cam') or {}).get('fstop', 5.6 if traj['mode'] in ('aerial_establish', 'fly_through') else 3.2))
        return eye_safe, tgt_w, float(traj['lens']), tgt_w, fstop

    def render_causal_event_probes(self, sc: Any, ep_dir: str, probe_w: int = 270, probe_h: int = 480) -> Dict[str, Any]:
        """Render fixed-camera matched pre / post / event-disabled diagnostic pairs for every declared world event.

        MUST be invoked AFTER `scene.blend` is saved so the production `.blend` remains 100% untouched.
        Proves causally that each world event visually transforms the scene with zero camera motion!
        """
        import bpy
        from mathutils import Vector

        events = list(self.spec.get('world_events') or [])
        if not events:
            return {'enabled': False, 'events': []}

        out_dir = Path(ep_dir) / 'EVENT_CAUSAL_PAIRS'
        out_dir.mkdir(parents=True, exist_ok=True)
        ox, oy, oz = self.origin
        layout = str(self.spec.get('layout', 'two_biome_valley'))

        # Fixed wide diagnostic camera framing the hero world area cleanly (zero cuts!)
        if layout == 'underwater_habitat':
            cam_eye = (ox - 6.0, oy - 30.0, oz + 11.5)
            cam_tgt = (ox + 0.0, oy + 4.0, oz + 3.0)
        elif layout == 'urban_street_block':
            cam_eye = (ox - 22.0, oy - 2.0, oz + 10.5)
            cam_tgt = (ox + 2.0, oy + 8.0, oz + 3.2)
        elif layout == 'floating_islands':
            cam_eye = (ox - 4.0, oy - 42.0, oz + 24.0)
            cam_tgt = (ox + 1.0, oy + 6.0, oz + 7.0)
        elif layout == 'eternal_night_city':
            cam_eye = (ox - 4.0, oy - 34.0, oz + 14.0)
            cam_tgt = (ox + 0.0, oy + 6.0, oz + 4.0)
        else:
            cam_eye = (ox + 0.0, oy - 40.0, oz + 20.0)
            cam_tgt = (ox + 0.0, oy + 4.0, oz + 2.0)

        # Create a dedicated temporary probe camera (never touches main animation camera!)
        cd = bpy.data.cameras.new('ProbeCausalCam')
        cd.sensor_fit = 'VERTICAL'
        cd.lens = 24.0
        cd.clip_end = 1500.0
        co = bpy.data.objects.new('ProbeCausalCam', cd)
        sc.collection.objects.link(co)
        co.location = Vector(cam_eye)
        co.rotation_euler = (Vector(cam_tgt) - Vector(cam_eye)).to_track_quat('-Z', 'Y').to_euler()

        prev_cam = sc.camera
        prev_rx, prev_ry, prev_rp = sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage
        prev_fp = sc.render.filepath
        prev_fmt = sc.render.image_settings.file_format
        prev_samples = getattr(sc.eevee, 'taa_render_samples', 16)

        sc.camera = co
        sc.render.resolution_x = int(probe_w)
        sc.render.resolution_y = int(probe_h)
        sc.render.resolution_percentage = 100
        sc.render.image_settings.file_format = 'JPEG'
        sc.render.image_settings.quality = 90
        if hasattr(sc.eevee, 'taa_render_samples'):
            sc.eevee.taa_render_samples = 8

        # IMPORTANT: Clear in-memory timeline F-curves on world materials, lights, and weather particles
        # (scene.blend is already saved on disk before this post-save diagnostic runs!) so `apply_state_now`
        # values are NOT overwritten by keyframed animation data during `bpy.ops.render.render()`.
        if self.terrain_mat is not None and getattr(self.terrain_mat, 'node_tree', None):
            self.terrain_mat.node_tree.animation_data_clear()
        for mat in bpy.data.materials:
            if (mat.name.startswith('RBX_Arch_') or mat.name in ('RBX_WorldLanternEmit', 'RBX_Veg_SnowCap', (self.water_info or {}).get('material_name'))) and getattr(mat, 'node_tree', None):
                mat.node_tree.animation_data_clear()
        for lnm in list(self.weather_rig.base_light_energies.keys()) + ['WorldSun', 'WorldFill']:
            lo = bpy.data.objects.get(lnm)
            if lo is not None:
                lo.animation_data_clear()
                if lo.data is not None:
                    lo.data.animation_data_clear()
        for z in self.weather_rig.zones:
            for ob in z.get('objs') or []:
                ob.animation_data_clear()

        def _render_and_measure(path: Path) -> Dict[str, Any]:
            sc.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            img = bpy.data.images.load(str(path), check_existing=False)
            try:
                px = np.array(img.pixels[:], dtype=np.float32).reshape(-1, 4)[:, :3]
                luma = float(np.mean(0.2126 * px[:, 0] + 0.7152 * px[:, 1] + 0.0722 * px[:, 2]))
                r_m, g_m, b_m = float(np.mean(px[:, 0])), float(np.mean(px[:, 1])), float(np.mean(px[:, 2]))
                white_frac = float(np.mean((px[:, 0] > 0.72) & (px[:, 1] > 0.72) & (px[:, 2] > 0.72)))
                return {
                    'path': path.name,
                    'rgb': px,
                    'luma': round(luma, 5),
                    'mean_rgb': [round(r_m, 5), round(g_m, 5), round(b_m, 5)],
                    'warm_minus_cool': round(r_m - b_m, 5),
                    'white_frac': round(white_frac, 5),
                }
            finally:
                bpy.data.images.remove(img)

        results: List[Dict[str, Any]] = []
        try:
            for ev in events:
                eid = str(ev.get('id') or 'event')
                act = str(ev.get('action') or '')
                t0 = float(ev.get('t0', ev.get('t', 0.0)))
                t1 = float(ev.get('t1', t0 + max(0.5, float(ev.get('dur', 2.0)))))
                t_pre = max(0.0, t0 - 0.35)
                t_post = t1 + 0.35

                # 1. Pre-event render (exact fixed camera)
                st_pre = self.weather_rig.apply_state_now(t_pre)
                bpy.context.view_layer.update()
                m_pre = _render_and_measure(out_dir / f'{eid}_pre.jpg')

                # 2. Post-event render (event active, exact same fixed camera)
                st_post = self.weather_rig.apply_state_now(t_post)
                bpy.context.view_layer.update()
                m_post = _render_and_measure(out_dir / f'{eid}_post.jpg')

                # 3. Matched control render at EXACT t_post with THIS event disabled (proves causality!)
                st_dis = self.weather_rig.apply_state_now(t_post, disable_event_ids=[eid])
                bpy.context.view_layer.update()
                m_dis = _render_and_measure(out_dir / f'{eid}_disabled.jpg')

                diff_pre_post = float(np.mean(np.abs(m_post['rgb'] - m_pre['rgb'])))
                diff_post_dis = float(np.mean(np.abs(m_post['rgb'] - m_dis['rgb'])))
                luma_delta_causal = round(m_post['luma'] - m_dis['luma'], 5)
                warm_delta_causal = round(m_post['warm_minus_cool'] - m_dis['warm_minus_cool'], 5)
                white_delta_causal = round(m_post['white_frac'] - m_dis['white_frac'], 5)

                results.append({
                    'id': eid,
                    'action': act,
                    't0': t0,
                    't1': t1,
                    't_pre': round(t_pre, 3),
                    't_post': round(t_post, 3),
                    'fixed_cam_eye': [round(v, 3) for v in cam_eye],
                    'fixed_cam_target': [round(v, 3) for v in cam_tgt],
                    'files': {
                        'pre': m_pre['path'],
                        'post': m_post['path'],
                        'disabled': m_dis['path'],
                    },
                    'metrics': {
                        'luma_pre': m_pre['luma'],
                        'luma_post': m_post['luma'],
                        'luma_disabled': m_dis['luma'],
                        'warm_pre': m_pre['warm_minus_cool'],
                        'warm_post': m_post['warm_minus_cool'],
                        'warm_disabled': m_dis['warm_minus_cool'],
                        'white_pre': m_pre['white_frac'],
                        'white_post': m_post['white_frac'],
                        'white_disabled': m_dis['white_frac'],
                        'mean_abs_diff_pre_post': round(diff_pre_post, 5),
                        'mean_abs_diff_post_vs_disabled': round(diff_post_dis, 5),
                        'luma_delta_causal': luma_delta_causal,
                        'warm_delta_causal': warm_delta_causal,
                        'white_delta_causal': white_delta_causal,
                    },
                    'state_pre': {k: st_pre[k] for k in ('snow_cover_shift', 'thaw_progress', 'roof_snow_cover', 'sky_warmth', 'caustic_strength', 'weather_intensity', 'lantern_light_mult')},
                    'state_post': {k: st_post[k] for k in ('snow_cover_shift', 'thaw_progress', 'roof_snow_cover', 'sky_warmth', 'caustic_strength', 'weather_intensity', 'lantern_light_mult')},
                    'state_disabled': {k: st_dis[k] for k in ('snow_cover_shift', 'thaw_progress', 'roof_snow_cover', 'sky_warmth', 'caustic_strength', 'weather_intensity', 'lantern_light_mult')},
                })
        finally:
            sc.camera = prev_cam
            sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = prev_rx, prev_ry, prev_rp
            sc.render.filepath = prev_fp
            sc.render.image_settings.file_format = prev_fmt
            if hasattr(sc.eevee, 'taa_render_samples'):
                sc.eevee.taa_render_samples = prev_samples
            bpy.data.objects.remove(co, do_unlink=True)
            bpy.data.cameras.remove(cd, do_unlink=True)

        manifest = {
            'schema_version': '1.1',
            'world_id': self.spec.get('world_id'),
            'world_plan_sha256': compute_world_plan_hash(self.spec),
            'probe_resolution': [probe_w, probe_h],
            'events': results,
        }
        (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
        return manifest

    def export_build_report(self, ep_dir: str, dur_s: float, fps: int = 30) -> str:
        ng_dumps = {}
        lint_issues = []
        for md in self.terrain_obj.modifiers:
            if md.type == 'NODES' and md.node_group is not None:
                ng_dumps[md.node_group.name] = canonical_graph_dump(md.node_group)['canonical_sha256']
                lint_issues.extend(lint_node_tree(md.node_group))

        node_validation = validate_all_scene_node_trees()
        lint_issues = sorted(set(lint_issues + node_validation.get('lint_issues', [])))

        report = {
            'schema_version': '1.1',
            'world_id': self.spec.get('world_id'),
            'layout': self.spec.get('layout'),
            'architecture_mode': self.spec.get('architecture_mode'),
            'seed': self.spec.get('seed'),
            'world_plan_sha256': compute_world_plan_hash(self.spec),
            'terrain_hash': self.field.terrain_hash(),
            'terrain_upstream': self.field.upstream_meta,
            'region_ids': self.field.region_ids,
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
            'node_validation': node_validation,
            'event_trace': sample_world_event_trace(self.spec, dur_s=dur_s, fps=fps),
            'final_world_state': evaluate_world_events_at_time(self.spec, float(dur_s)),
            'camera_trace_count': len(self.camera_trace),
            'contact_summary': self.contact_summary,
            'cut_reports': self.cut_reports,
            'shot_repair_summary': {
                'shots_evaluated': len(self.repair_records),
                'shots_repaired': sum(1 for r in self.repair_records if r.get('repaired')),
                'blocked_shots': [r['shot_idx'] for r in self.repair_records if r.get('blocked_shot')],
            },
            'camera_truth_summary': {
                'samples': len(self.camera_truth_rows),
                'all_intent_pass': all(bool(r.get('intent_pass', True)) for r in self.camera_truth_rows) if self.camera_truth_rows else True,
                'failed_samples': sum(1 for r in self.camera_truth_rows if not r.get('intent_pass', True)),
                'any_inside_mesh': any(bool(r.get('camera_inside_mesh')) for r in self.camera_truth_rows),
                'any_behind_camera': any(bool(r.get('behind_camera')) for r in self.camera_truth_rows),
                'any_hair_occluded': any(bool(r.get('own_hair_occluded')) for r in self.camera_truth_rows),
                'any_dialogue_hair_occluded': any(
                    bool(r.get('own_hair_occluded')) and (r.get('intent_group') in ('dialogue_face', 'ots_face') or r.get('speaking_subject'))
                    for r in self.camera_truth_rows
                ),
                'min_face_vis': min((float(r['face_vis']) for r in self.camera_truth_rows if r.get('face_vis') is not None), default=1.0),
                'max_fg_blocked_frac': max((float(r['fg_blocked_frac']) for r in self.camera_truth_rows if r.get('fg_blocked_frac') is not None), default=0.0),
                'max_fg_actor_blocked_frac': max((float(r['fg_actor_blocked_frac']) for r in self.camera_truth_rows if r.get('fg_actor_blocked_frac') is not None), default=0.0),
                'max_fg_env_blocked_frac': max((float(r['fg_env_blocked_frac']) for r in self.camera_truth_rows if r.get('fg_env_blocked_frac') is not None), default=0.0),
                'jump_cut_warnings': sum(1 for c in self.cut_reports if c.get('jump_cut_warning')),
            },
        }
        ep = Path(ep_dir)
        rp = ep / 'WORLD_BUILD_REPORT.json'
        rp.write_text(json.dumps(report, indent=2), encoding='utf8')
        (ep / 'WORLD_CAMERA_TRACE.json').write_text(json.dumps(self.camera_trace, indent=2), encoding='utf8')
        export_world_event_trace_csv(self.spec, dur_s=dur_s, fps=fps, out_csv=ep / 'WORLD_EVENT_TRACE.csv')
        if self.region_masks_rows:
            (ep / 'WORLD_REGION_MASKS.json').write_text(
                json.dumps({
                    'schema_version': '1.1',
                    'world_id': self.spec.get('world_id'),
                    'world_plan_sha256': compute_world_plan_hash(self.spec),
                    'region_ids': self.field.region_ids,
                    'samples': self.region_masks_rows,
                }, indent=2),
                encoding='utf8',
            )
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
    elif layout == 'underwater_habitat':
        sun_e, sun_col = 3.2, (0.54, 0.92, 1.0)
        fill_e, fill_col = 5400.0, (0.36, 0.85, 0.96)
    elif layout == 'urban_street_block':
        sun_e, sun_col = 4.1, (1.0, 0.94, 0.82)
        fill_e, fill_col = 3600.0, (0.76, 0.88, 1.0)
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
    """Validate and build the complete persistent opt-in R3 / R3.R1 world inside the active Blender scene."""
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
        ambient_actors=settlement_rep.get('ambient_actors'),
    )

    # Build BVH over static world buildings (both legacy & Sketch3D modular) + terrain for camera clearance & parity checks
    bm_bvh = bmesh.new()
    for ob in coll.objects:
        if ob.type != 'MESH':
            continue
        sem = str(ob.get('rbx_semantic_class') or '')
        if (
            ob.name == 'WorldTerrain'
            or ob.name.startswith(('BldgWall_', 'BldgRoof_', 'ArchBldg_', 'ArchInterior_'))
            or sem in ('building', 'terrain')
        ):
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
