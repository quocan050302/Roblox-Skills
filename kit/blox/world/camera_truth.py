"""Cinematic Camera Truth, Visibility Raycasting & Semantic Region Projection (R3.R1.A6 + A7).

Portions of the camera visibility and continuity algorithms (`face_vis`, `eyes_vis`, `fg_void`,
Euler `_compat` unwrapping, `cut_report`) are adapted from `nocodehack/nocodehack-roblox-engine`
(commit `eb053344781fdfb97284d41c5232dba9d19a8a85`, Apache License 2.0).
Full license and NOTICE preserved at `kit/vendor/nocodehack_attribution/`.
The `+Z` raycast parity inside-mesh containment check follows `gokayfem/video-to-blender`
(`validate.py`, MIT License, commit `bfeca3ff77d1468f3f9c6a801342cb6286e3f6b1`).

Local modifications (2026):
  - Adapted raycast face/eye grids to our 15-bone stylized Roblox head (`HEAD_C`, `HEAD_R`, `-Y` forward).
  - Added smooth camera velocity/acceleration clamping, shot-intent coverage ledger (`SHOT_INTENT_COVERAGE.csv`),
    and real evaluated semantic region projection/mask exporter (`WORLD_REGION_MASKS.json`) for R3.R1 visual truth QA.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Euler `_compat` Continuity Unwrapper & Kinematic Clamping (Apache-2.0 adapted)
# ---------------------------------------------------------------------------

def compat_euler_sequence(eulers: Sequence[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
    """Unwrap consecutive XYZ Euler angles (radians) to prevent ±2π gimbal flips inside a shot."""
    if not eulers:
        return []
    out: List[Tuple[float, float, float]] = [tuple(float(v) for v in eulers[0])]
    for cur in eulers[1:]:
        px, py, pz = out[-1]
        cx, cy, cz = float(cur[0]), float(cur[1]), float(cur[2])
        adj = []
        for p, c in ((px, cx), (py, cy), (pz, cz)):
            while c - p > math.pi:
                c -= 2.0 * math.pi
            while c - p < -math.pi:
                c += 2.0 * math.pi
            adj.append(c)
        out.append((adj[0], adj[1], adj[2]))
    return out


def clamp_camera_kinematics(
    positions: np.ndarray,
    fps: float = 30.0,
    max_vel: float = 42.0,
    max_accel: float = 110.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Clamp per-frame camera velocity and acceleration within a shot to prevent whiplash pops."""
    P = np.asarray(positions, dtype=np.float64).copy()
    n = len(P)
    if n < 2:
        return P, {'max_vel': 0.0, 'max_accel': 0.0, 'clamped_steps': 0}
    dt = 1.0 / max(1.0, float(fps))
    clamped = 0
    prev_v = np.zeros(3, dtype=np.float64)
    peak_v = 0.0
    peak_a = 0.0
    for i in range(1, n):
        v = (P[i] - P[i - 1]) / dt
        spd = float(np.linalg.norm(v))
        if spd > max_vel:
            v = v * (max_vel / spd)
            clamped += 1
        if i >= 2:
            dv = (v - prev_v) / dt
            acc = float(np.linalg.norm(dv))
            if acc > max_accel:
                v = prev_v + dv * (max_accel / acc) * dt
                clamped += 1
            peak_a = max(peak_a, float(np.linalg.norm((v - prev_v) / dt)))
        P[i] = P[i - 1] + v * dt
        prev_v = v
        peak_v = max(peak_v, float(np.linalg.norm(v)))
    return P, {'max_vel': round(peak_v, 3), 'max_accel': round(peak_a, 3), 'clamped_steps': clamped}


def cut_report(
    cam_a_eye: Sequence[float],
    cam_a_target: Sequence[float],
    cam_b_eye: Sequence[float],
    cam_b_target: Sequence[float],
    *,
    angle_min_deg: float = 30.0,
    dist_ratio_min: float = 1.4,
    same_subject: bool = True,
) -> Dict[str, Any]:
    """Audit camera cut between two consecutive shots for jump-cut violations (30° angle or 1.4× distance rule)."""
    ea = np.asarray(cam_a_eye, dtype=np.float64)
    ta = np.asarray(cam_a_target, dtype=np.float64)
    eb = np.asarray(cam_b_eye, dtype=np.float64)
    tb = np.asarray(cam_b_target, dtype=np.float64)

    va = ea - ta
    vb = eb - tb
    da = float(np.linalg.norm(va))
    db = float(np.linalg.norm(vb))
    if da < 1e-5 or db < 1e-5:
        return {'angle_deg': 0.0, 'dist_ratio': 1.0, 'jump_cut_warning': False, 'same_subject': same_subject}
    cos_ang = float(np.clip(np.dot(va / da, vb / db), -1.0, 1.0))
    angle_deg = math.degrees(math.acos(cos_ang))
    dist_ratio = max(da, db) / max(min(da, db), 1e-5)
    is_jump = bool(same_subject and angle_deg < angle_min_deg and dist_ratio < dist_ratio_min)
    return {
        'angle_deg': round(angle_deg, 2),
        'dist_ratio': round(dist_ratio, 3),
        'jump_cut_warning': is_jump,
        'same_subject': same_subject,
    }


# ---------------------------------------------------------------------------
# +Z Parity Inside-Mesh Containment Check (MIT video-to-blender pattern)
# ---------------------------------------------------------------------------

def point_inside_mesh_parity(point: Sequence[float], bvh: Any, max_dist: float = 200.0) -> bool:
    """Count intersections along +Z ray against static world BVH; odd count indicates point inside a closed solid."""
    if bvh is None:
        return False
    from mathutils import Vector

    org = Vector((float(point[0]), float(point[1]), float(point[2])))
    up = Vector((0.0, 0.0, 1.0))
    hits = 0
    traveled = 0.0
    for _ in range(12):
        loc, _nrm, _idx, dist = bvh.ray_cast(org, up, max(0.1, max_dist - traveled))
        if loc is None:
            break
        hits += 1
        step = float(dist) + 0.02
        org = org + up * step
        traveled += step
        if traveled >= max_dist:
            break
    return (hits % 2) == 1


# ---------------------------------------------------------------------------
# Blender Visibility Raycasts: `face_vis`, `eyes_vis`, `fg_void` (Apache-2.0)
# ---------------------------------------------------------------------------

def _head_frame_world(arm: Any) -> Tuple[Any, Any, Any, Any]:
    """Return `(head_center, right_vec, fwd_vec, up_vec)` in world space for our Roblox rig (`-Y` front)."""
    from mathutils import Vector
    from kit.blox import chars

    pb = arm.pose.bones.get('head')
    if pb is not None:
        m = arm.matrix_world @ pb.matrix
        # Note: bone +Y runs along head bone (+Z in rest space), so transform rest offsets directly via arm + head delta
        head_c = arm.matrix_world @ pb.tail
        # Build orthonormal frame from head pose rotation
        q_w = (arm.matrix_world.to_3x3() @ pb.matrix.to_3x3() @ arm.data.bones['head'].matrix_local.to_3x3().inverted()).to_quaternion()
        right = (q_w @ Vector((1.0, 0.0, 0.0))).normalized()
        fwd = (q_w @ Vector((0.0, -1.0, 0.0))).normalized()
        up = (q_w @ Vector((0.0, 0.0, 1.0))).normalized()
        return head_c, right, fwd, up
    mw = arm.matrix_world
    h_s = float(arm.scale.z)
    head_c = mw @ Vector((0.0, 0.0, float(chars.HEAD_C.z)))
    r3 = mw.to_3x3().normalized()
    return head_c, (r3 @ Vector((1.0, 0.0, 0.0))).normalized(), (r3 @ Vector((0.0, -1.0, 0.0))).normalized(), (r3 @ Vector((0.0, 0.0, 1.0))).normalized()


def evaluate_face_vis(sc: Any, dg: Any, cam: Any, arm: Any, actor_name: str) -> Dict[str, Any]:
    """3×3 front-face visibility raycast from camera eye to actor's face plane (Apache-2.0 adapted)."""
    from mathutils import Vector
    from kit.blox import chars

    eye = cam.matrix_world.translation
    hc, right, fwd, up = _head_frame_world(arm)
    h_s = float(arm.scale.z)
    r_head = float(chars.HEAD_R) * h_s

    # Check if face is turned toward camera at all
    to_cam = (eye - hc).normalized()
    facing_dot = float(fwd.dot(to_cam))

    vis = 0
    occluders: List[str] = []
    total = 9
    for ix in (-0.36, 0.0, 0.36):
        for iz in (-0.30, 0.0, 0.30):
            pt = hc + fwd * (r_head * 1.02) + right * (ix * r_head) + up * (iz * r_head)
            dv = pt - eye
            dist = dv.length
            if dist < 1e-4:
                vis += 1
                continue
            ok, loc, _nrm, _idx, ob, _mtx = sc.ray_cast(dg, eye, dv.normalized(), distance=dist + 0.15)
            if not ok:
                vis += 1
            else:
                # Ray hitting actor's own head/face/acc before anything else counts as clear!
                ob_actor = ob.name.split('_')[0] if ob else ''
                if ob_actor == actor_name and (loc - pt).length <= r_head * 1.35:
                    vis += 1
                elif ob is not None:
                    occluders.append(ob.name)

    return {
        'face_vis': round(vis / float(total), 3),
        'facing_dot': round(facing_dot, 3),
        'occluders': sorted(set(occluders))[:5],
    }


def evaluate_eyes_vis(sc: Any, dg: Any, cam: Any, arm: Any, actor_name: str) -> Dict[str, Any]:
    """Check whether actor's left & right eyes are unoccluded by own hair or external obstacles (Apache-2.0 adapted)."""
    from kit.blox import chars

    eye = cam.matrix_world.translation
    hc, right, fwd, up = _head_frame_world(arm)
    h_s = float(arm.scale.z)
    r_head = float(chars.HEAD_R) * h_s

    clear = 0
    hair_blocked = 0
    for s in (-1.0, 1.0):
        pt = hc + fwd * (r_head * 1.04) + right * (s * float(chars.EYE_X) * h_s) + up * (float(chars.EYE_Y) * h_s)
        dv = pt - eye
        dist = dv.length
        if dist < 1e-4:
            clear += 1
            continue
        ok, loc, _nrm, _idx, ob, _mtx = sc.ray_cast(dg, eye, dv.normalized(), distance=dist + 0.12)
        if not ok:
            clear += 1
        else:
            role = ob.get('rbx_role', '') if ob else ''
            ob_actor = ob.name.split('_')[0] if ob else ''
            if ob_actor == actor_name and role == 'hair':
                hair_blocked += 1
            elif ob_actor == actor_name and role in ('head', 'face', 'acc'):
                clear += 1
    return {
        'eyes_vis': round(clear / 2.0, 3),
        'own_hair_occluded': hair_blocked > 0,
    }


def evaluate_fg_void(
    sc: Any,
    dg: Any,
    cam: Any,
    cast_names: Optional[set] = None,
    min_fg_dist: float = 1.6,
    grid_x: int = 6,
    grid_y: int = 10,
) -> Dict[str, Any]:
    """6×10 camera frustum ray grid detecting foreground near-lens blockage (`fg_blocked`) and empty void (`void_frac`)."""
    from mathutils import Vector

    frame_corners = [cam.matrix_world @ Vector(v) for v in cam.data.view_frame(scene=sc)]
    # Blender view_frame order: top-right, bottom-right, bottom-left, top-left
    tr, br, bl, tl = frame_corners[0], frame_corners[1], frame_corners[2], frame_corners[3]
    eye = cam.matrix_world.translation
    c_set = cast_names or set()

    fg_hits = 0
    void_hits = 0
    total = grid_x * grid_y
    for iy in range(grid_y):
        v = (iy + 0.5) / float(grid_y)
        left_p = bl.lerp(tl, v)
        right_p = br.lerp(tr, v)
        for ix in range(grid_x):
            u = (ix + 0.5) / float(grid_x)
            p_near = left_p.lerp(right_p, u)
            d_ray = (p_near - eye).normalized()
            ok, loc, _nrm, _idx, ob, _mtx = sc.ray_cast(dg, eye, d_ray, distance=400.0)
            if not ok:
                void_hits += 1
                continue
            dist = (loc - eye).length
            ob_actor = ob.name.split('_')[0] if ob else ''
            if dist < min_fg_dist and ob_actor not in c_set:
                fg_hits += 1

    return {
        'fg_blocked_frac': round(fg_hits / float(total), 4),
        'void_frac': round(void_hits / float(total), 4),
        'grid_rays': total,
    }


# ---------------------------------------------------------------------------
# Semantic Region ID Projection & Visibility Mask (R3.R1.A7 Visual Truth!)
# ---------------------------------------------------------------------------

def evaluate_semantic_region_masks(
    sc: Any,
    dg: Any,
    cam: Any,
    world_rt: Any,
    grid_w: int = 24,
    grid_h: int = 40,
) -> Dict[str, Any]:
    """Cast a 24×40 camera frustum ray grid into the evaluated Blender scene and label EVERY hit
    with its real 3D semantic `region_id` and `semantic_class` (`terrain`, `building`, `bridge`, `water`, `sky`).

    Proves visually & geometrically which semantic regions are truly visible in camera view —
    making fake colored light splits on a single-region terrain IMPOSSIBLE to pass!
    """
    from mathutils import Vector

    frame_corners = [cam.matrix_world @ Vector(v) for v in cam.data.view_frame(scene=sc)]
    tr, br, bl, tl = frame_corners[0], frame_corners[1], frame_corners[2], frame_corners[3]
    eye = cam.matrix_world.translation

    ox, oy, _oz = world_rt.origin
    region_ids = list(world_rt.field.region_ids)
    id_to_idx = {rid: i + 1 for i, rid in enumerate(region_ids)}  # 0 = sky/other

    region_counts: Dict[str, int] = {rid: 0 for rid in region_ids}
    region_x_sum: Dict[str, float] = {rid: 0.0 for rid in region_ids}
    class_counts: Dict[str, int] = {}
    grid = [[0] * grid_w for _ in range(grid_h)]
    total = grid_w * grid_h

    for iy in range(grid_h):
        # iy=0 top of image -> v near 1.0
        v = 1.0 - (iy + 0.5) / float(grid_h)
        left_p = bl.lerp(tl, v)
        right_p = br.lerp(tr, v)
        for ix in range(grid_w):
            u = (ix + 0.5) / float(grid_w)
            p_near = left_p.lerp(right_p, u)
            d_ray = (p_near - eye).normalized()
            ok, loc, _nrm, _idx, ob, _mtx = sc.ray_cast(dg, eye, d_ray, distance=500.0)
            if not ok or ob is None:
                class_counts['sky'] = class_counts.get('sky', 0) + 1
                continue
            sem_cls = str(ob.get('rbx_semantic_class') or ('terrain' if ob.name == 'WorldTerrain' else 'other'))
            class_counts[sem_cls] = class_counts.get(sem_cls, 0) + 1

            # Determine semantic region_id directly from object metadata or TerrainField world coordinates!
            rid = str(ob.get('rbx_region_id') or '')
            if not rid or rid not in id_to_idx:
                if sem_cls in ('terrain', 'building', 'road', 'stairs', 'prop', 'island_underside') or ob.name == 'WorldTerrain':
                    rid = world_rt.field.sample_region_id(float(loc.x - ox), float(loc.y - oy))
            if rid in id_to_idx:
                grid[iy][ix] = id_to_idx[rid]
                region_counts[rid] = region_counts.get(rid, 0) + 1
                region_x_sum[rid] = region_x_sum.get(rid, 0.0) + u

    region_coverage = {rid: round(cnt / float(total), 4) for rid, cnt in region_counts.items()}
    region_x_centroid = {
        rid: (round(region_x_sum[rid] / float(cnt), 4) if cnt > 0 else None)
        for rid, cnt in region_counts.items()
    }
    class_coverage = {cls: round(cnt / float(total), 4) for cls, cnt in sorted(class_counts.items())}

    return {
        'grid_w': grid_w,
        'grid_h': grid_h,
        'region_ids': region_ids,
        'region_coverage': region_coverage,
        'region_x_centroid': region_x_centroid,
        'class_coverage': class_coverage,
        'mask_grid': grid,
    }


def export_shot_intent_coverage_csv(
    shots: List[Dict[str, Any]],
    truth_rows: List[Dict[str, Any]],
    cut_rows: List[Dict[str, Any]],
    out_csv: Path,
) -> str:
    """Export per-shot camera intent, framing visibility, obstruction, and cut audit CSV."""
    p = Path(out_csv)
    p.parent.mkdir(parents=True, exist_ok=True)
    by_shot: Dict[int, List[Dict[str, Any]]] = {}
    for r in truth_rows:
        by_shot.setdefault(int(r['shot_idx']), []).append(r)
    cut_by_to = {int(c['to_shot']): c for c in cut_rows}

    fields = [
        'shot_idx', 't0', 't1', 'cam_mode', 'shot_intent', 'subject',
        'min_face_vis', 'min_eyes_vis', 'any_hair_occluded',
        'max_fg_blocked_frac', 'max_void_frac', 'any_inside_mesh',
        'cut_angle_deg', 'cut_dist_ratio', 'jump_cut_warning',
    ]
    with open(p, 'w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for si, sh in enumerate(shots):
            wc = sh.get('world_cam') or {}
            rows = by_shot.get(si, [])
            fv = [float(r['face_vis']) for r in rows if r.get('face_vis') is not None]
            ev = [float(r['eyes_vis']) for r in rows if r.get('eyes_vis') is not None]
            fg = [float(r['fg_blocked_frac']) for r in rows if r.get('fg_blocked_frac') is not None]
            vd = [float(r['void_frac']) for r in rows if r.get('void_frac') is not None]
            cut = cut_by_to.get(si, {})
            w.writerow({
                'shot_idx': si,
                't0': sh.get('t0', 0.0),
                't1': sh.get('t1', 0.0),
                'cam_mode': wc.get('mode') or sh.get('cam', 'ms'),
                'shot_intent': wc.get('intent') or sh.get('intent') or wc.get('mode') or sh.get('cam', 'ms'),
                'subject': wc.get('subject') or sh.get('subject', ''),
                'min_face_vis': round(min(fv), 3) if fv else '',
                'min_eyes_vis': round(min(ev), 3) if ev else '',
                'any_hair_occluded': any(bool(r.get('own_hair_occluded')) for r in rows),
                'max_fg_blocked_frac': round(max(fg), 4) if fg else '',
                'max_void_frac': round(max(vd), 4) if vd else '',
                'any_inside_mesh': any(bool(r.get('camera_inside_mesh')) for r in rows),
                'cut_angle_deg': cut.get('angle_deg', ''),
                'cut_dist_ratio': cut.get('dist_ratio', ''),
                'jump_cut_warning': cut.get('jump_cut_warning', False),
            })
    return str(p)
