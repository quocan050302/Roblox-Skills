"""Character Contact Solver, Grounding Truth, Foot-Slide Audit & Filleted Path (R3.R1.A5).

Portions of the non-combat contact, filleted path, yaw unwrapping, standoff distance, and
vectorized OBB penetration algorithms are adapted from `nocodehack/nocodehack-roblox-engine`
(commit `eb053344781fdfb97284d41c5232dba9d19a8a85`, Apache License 2.0).
Full license and NOTICE preserved at `kit/vendor/nocodehack_attribution/`.
Local modifications (2026):
  - Adapted from combat/R6 metric rig to our 15-bone stylized Roblox stud rig (`1 unit = 1 stud`, `-Y` forward, `+Z` up).
  - Replaced root-position tautology with independent evaluated sole-mesh / foot-bone height vs support surface raycast.
  - Added planted-foot horizontal drag/slide audit (`foot_slide`) and world-space 2-bone arm IK over `kit.blox.chars._arm_ik`.
  - Added `CONTACT_TRACE.csv` export for strict release visual truth gates.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Yaw unwrapping & Filleted Path (adapted from nocodehack Apache-2.0)
# ---------------------------------------------------------------------------

def unwrap_yaw_deg(yaws_deg: Sequence[float]) -> List[float]:
    """Unwrap consecutive yaw angles (degrees) to prevent ±360 deg spin discontinuities."""
    if not yaws_deg:
        return []
    out = [float(yaws_deg[0])]
    for y in yaws_deg[1:]:
        cur = float(y)
        prev = out[-1]
        while cur - prev > 180.0:
            cur -= 360.0
        while cur - prev < -180.0:
            cur += 360.0
        out.append(cur)
    return out


class FilletedPath:
    """Arc-length parameterized 2D path with smooth circular corner fillets and continuous tangent yaw.

    Matches our character convention where `yaw = 0 deg` faces `-Y` (`atan2(dx, -dy)`).
    """

    def __init__(self, waypoints: Sequence[Sequence[float]], fillet_radius: float = 1.6, arc_steps: int = 8):
        raw = [np.array([float(p[0]), float(p[1])], dtype=np.float64) for p in waypoints]
        if len(raw) < 2:
            self.pts = np.asarray(raw if raw else [[0.0, 0.0], [0.0, -1.0]], dtype=np.float64)
        else:
            poly: List[np.ndarray] = [raw[0]]
            for i in range(1, len(raw) - 1):
                p_prev, p_cur, p_next = raw[i - 1], raw[i], raw[i + 1]
                v_in = p_prev - p_cur
                v_out = p_next - p_cur
                l_in = float(np.linalg.norm(v_in))
                l_out = float(np.linalg.norm(v_out))
                if l_in < 1e-4 or l_out < 1e-4 or fillet_radius <= 1e-4:
                    poly.append(p_cur)
                    continue
                u_in = v_in / l_in
                u_out = v_out / l_out
                dot = float(np.clip(np.dot(u_in, u_out), -0.9999, 0.9999))
                ang = math.acos(dot)
                if ang > math.radians(172.0) or ang < math.radians(8.0):
                    poly.append(p_cur)
                    continue
                tan_half = math.tan(0.5 * ang)
                trim = min(fillet_radius / max(tan_half, 1e-4), 0.42 * l_in, 0.42 * l_out)
                p_a = p_cur + u_in * trim
                p_b = p_cur + u_out * trim
                # Quadratic Bezier fillet passing tangentially from p_a through corner p_cur to p_b
                for k in range(arc_steps + 1):
                    u = k / float(arc_steps)
                    q = (1.0 - u) ** 2 * p_a + 2.0 * (1.0 - u) * u * p_cur + (u ** 2) * p_b
                    poly.append(q)
            poly.append(raw[-1])
            # Deduplicate consecutive zero-length points
            clean = [poly[0]]
            for pt in poly[1:]:
                if float(np.linalg.norm(pt - clean[-1])) > 1e-5:
                    clean.append(pt)
            self.pts = np.asarray(clean if len(clean) >= 2 else [raw[0], raw[-1]], dtype=np.float64)

        diffs = np.diff(self.pts, axis=0)
        seg_lens = np.linalg.norm(diffs, axis=1)
        self.cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
        self.total_length = float(self.cum[-1])

    def sample(self, u: float) -> Tuple[float, float, float]:
        """Sample `(x, y, yaw_deg)` at normalized progress `u in [0, 1]`."""
        u_c = max(0.0, min(1.0, float(u)))
        s = u_c * self.total_length
        return self.sample_arc(s)

    def sample_arc(self, s: float) -> Tuple[float, float, float]:
        if self.total_length <= 1e-8 or len(self.pts) < 2:
            return float(self.pts[0, 0]), float(self.pts[0, 1]), 0.0
        sc = max(0.0, min(self.total_length, float(s)))
        idx = int(np.searchsorted(self.cum, sc, side='right')) - 1
        idx = max(0, min(len(self.pts) - 2, idx))
        seg_l = max(float(self.cum[idx + 1] - self.cum[idx]), 1e-9)
        t = (sc - float(self.cum[idx])) / seg_l
        p = (1.0 - t) * self.pts[idx] + t * self.pts[idx + 1]
        dv = self.pts[idx + 1] - self.pts[idx]
        yaw = math.degrees(math.atan2(float(dv[0]), -float(dv[1])))
        return float(p[0]), float(p[1]), float(yaw)


# ---------------------------------------------------------------------------
# Standoff & Vectorized 15-Axis OBB Penetration Depth (Apache-2.0 adapted)
# ---------------------------------------------------------------------------

def compute_standoff_point(
    anchor_xy: Tuple[float, float],
    approach_xy: Tuple[float, float],
    standoff_studs: float = 1.65,
) -> Tuple[float, float, float]:
    """Compute a clean non-penetrating standing point `(x, y, face_yaw_deg)` facing an interaction anchor."""
    ax, ay = float(anchor_xy[0]), float(anchor_xy[1])
    fx, fy = float(approach_xy[0]), float(approach_xy[1])
    dx, dy = fx - ax, fy - ay
    d = math.hypot(dx, dy)
    if d < 1e-5:
        ux, uy = 0.0, -1.0
    else:
        ux, uy = dx / d, dy / d
    sx = ax + ux * float(standoff_studs)
    sy = ay + uy * float(standoff_studs)
    # Character faces from standing point toward anchor (-Y is yaw=0)
    to_x, to_y = ax - sx, ay - sy
    yaw_deg = math.degrees(math.atan2(to_x, -to_y))
    return sx, sy, yaw_deg


def obb_depth(
    center_a: Sequence[float],
    axes_a: np.ndarray,
    half_a: Sequence[float],
    center_b: Sequence[float],
    axes_b: np.ndarray,
    half_b: Sequence[float],
) -> float:
    """Vectorized NumPy 15-axis SAT penetration depth between two 3D oriented bounding boxes.

    Returns > 0.0 when overlapping (exact minimum translation distance in studs), 0.0 when separated.
    `axes_a` and `axes_b` are (3, 3) orthonormal matrices whose columns are local X/Y/Z unit axes.
    """
    ca = np.asarray(center_a, dtype=np.float64)
    cb = np.asarray(center_b, dtype=np.float64)
    Aa = np.asarray(axes_a, dtype=np.float64)
    Ab = np.asarray(axes_b, dtype=np.float64)
    ha = np.asarray(half_a, dtype=np.float64)
    hb = np.asarray(half_b, dtype=np.float64)
    t_vec = cb - ca

    # Collect 15 candidate separating axes: 3 from A, 3 from B, 9 cross products
    cand = [Aa[:, 0], Aa[:, 1], Aa[:, 2], Ab[:, 0], Ab[:, 1], Ab[:, 2]]
    for i in range(3):
        for j in range(3):
            c = np.cross(Aa[:, i], Ab[:, j])
            n = float(np.linalg.norm(c))
            if n > 1e-7:
                cand.append(c / n)
    axes = np.asarray(cand, dtype=np.float64)  # (K, 3)

    # Project half-extents and center delta onto all axes in one vectorized pass
    proj_a = np.abs(axes @ Aa) @ ha
    proj_b = np.abs(axes @ Ab) @ hb
    dist = np.abs(axes @ t_vec)
    overlaps = (proj_a + proj_b) - dist
    min_ov = float(np.min(overlaps))
    return max(0.0, min_ov)


# ---------------------------------------------------------------------------
# World-Space 2-Bone Arm Reach over existing `chars._arm_ik`
# ---------------------------------------------------------------------------

def solve_world_arm_reach(
    arm: Any,
    frame: int,
    side: str,
    world_target: Tuple[float, float, float],
    weight: float = 1.0,
) -> Dict[str, Any]:
    """Blend our 15-bone character's arm toward a world-space contact anchor using `chars._arm_ik`.

    Works cleanly inside Blender without breaking existing poses; clamps to maximum reach
    and returns actual hand-to-target distance so contact truth can verify reach precision.
    """
    from mathutils import Quaternion, Vector
    from kit.blox import chars

    s_sign = 1 if str(side).upper() == 'L' else -1
    s_tag = 'L' if s_sign > 0 else 'R'
    w_clamped = max(0.0, min(1.0, float(weight)))

    inv_mw = arm.matrix_world.inverted()
    local_tgt = inv_mw @ Vector((float(world_target[0]), float(world_target[1]), float(world_target[2])))
    # Shoulder in rest space is `(1.5*s, 0, SHOULDER_Z)`
    shoulder = Vector((1.5 * s_sign, 0.0, chars.SHOULDER_Z))
    max_reach = chars.L_UP + chars.L_LO - 0.02
    dv = local_tgt - shoulder
    if dv.length > max_reach:
        local_tgt = shoulder + dv.normalized() * max_reach

    P_ik = chars._arm_ik(s_sign, local_tgt)
    for bn in (f'upper_arm.{s_tag}', f'lower_arm.{s_tag}', f'hand.{s_tag}'):
        pb = arm.pose.bones.get(bn)
        bone = arm.data.bones.get(bn)
        if pb is None or bone is None or bn not in P_ik:
            continue
        r3 = bone.matrix_local.to_3x3()
        q_ik = (r3.inverted() @ P_ik[bn] @ r3).to_quaternion()
        q_cur = pb.rotation_quaternion.copy()
        if q_cur.dot(q_ik) < 0:
            q_ik.negate()
        q_out = q_cur.slerp(q_ik, w_clamped)
        if q_out.w < 0:
            q_out.negate()
        pb.rotation_quaternion = q_out
        pb.keyframe_insert('rotation_quaternion', frame=frame)

    return {
        'side': s_tag,
        'weight': round(w_clamped, 3),
        'local_target': [round(float(local_tgt.x), 3), round(float(local_tgt.y), 3), round(float(local_tgt.z), 3)],
        'target_clamped': bool(dv.length > max_reach),
    }


# ---------------------------------------------------------------------------
# Real Independent Evaluated Foot Grounding & Foot-Slide Audit (Blender)
# ---------------------------------------------------------------------------

def _evaluated_mesh_sole_info(arm: Any, side: str, dg: Any) -> Tuple[float, float, float, str]:
    """Read actual evaluated sole contact point from `<name>_foot.{L,R}` mesh (NOT root loc!).

    Computes the mesh's true local bottom-sole centroid from its own vertices and transforms it
    through the depsgraph-evaluated world matrix `ev.matrix_world`. Independent of armature root Z.
    """
    from mathutils import Vector

    target_suffix = f'_foot.{side}'
    foot_obj = None
    for ch in arm.children:
        if ch.type == 'MESH' and ch.name.endswith(target_suffix):
            foot_obj = ch
            break
    if foot_obj is not None:
        ev = foot_obj.evaluated_get(dg) if dg is not None else foot_obj
        mw = ev.matrix_world
        bb = [Vector(c) for c in ev.bound_box]
        local_min_z = min(float(c.z) for c in bb)
        local_cx = sum(float(c.x) for c in bb) / float(len(bb))
        local_cy = sum(float(c.y) for c in bb) / float(len(bb))
        sole_w = mw @ Vector((local_cx, local_cy, local_min_z))
        return float(sole_w.x), float(sole_w.y), float(sole_w.z), 'evaluated_foot_mesh'

    # Fallback to evaluated pose bone `foot.{L,R}` if mesh missing
    pb = arm.pose.bones.get(f'foot.{side}')
    if pb is not None:
        p_h = arm.matrix_world @ pb.head
        p_t = arm.matrix_world @ pb.tail
        h_scale = float(arm.scale.z)
        # Foot bone sits at Z=0.25 above sole in rest space
        min_z = min(float(p_h.z), float(p_t.z)) - 0.25 * h_scale
        return 0.5 * (float(p_h.x) + float(p_t.x)), 0.5 * (float(p_h.y) + float(p_t.y)), min_z, 'evaluated_foot_bone'

    loc = arm.matrix_world.translation
    return float(loc.x), float(loc.y), float(loc.z), 'armature_fallback'


def build_static_support_cache(sc: Any, cast_names: Optional[set] = None) -> List[Tuple[Any, Any, Any, Any, float, float, float, float]]:
    """Pre-filter static non-actor support meshes & cache world/inverse transforms + XY AABBs ONCE per compile (R3.R2.A3).

    Exact same mesh raycasts & normal checks as uncached `_support_z_at`, eliminating O(F * Actors * SceneObjects) scans.
    """
    from mathutils import Vector

    entries: List[Tuple[Any, Any, Any, Any, float, float, float, float]] = []
    if sc is None:
        return entries
    c_set = cast_names or set()
    for ob in sc.objects:
        if ob.type != 'MESH' or ob.hide_viewport or ob.hide_render:
            continue
        pfx = ob.name.split('_')[0]
        cname = ob.users_collection[0].name if ob.users_collection else ''
        if (c_set and pfx in c_set) or cname in ('FX', 'AnimProps') or ob.name.startswith('WeatherP_'):
            continue
        # Only cache strictly static support meshes (no animation_data action)
        if getattr(ob, 'animation_data', None) and getattr(ob.animation_data, 'action', None):
            continue
        mw = ob.matrix_world.copy()
        bb_w = [mw @ Vector(c) for c in ob.bound_box]
        xs = [p.x for p in bb_w]
        ys = [p.y for p in bb_w]
        try:
            inv = mw.inverted()
        except Exception:
            continue
        entries.append((ob, mw, inv, mw.to_3x3(), min(xs) - 0.15, max(xs) + 0.15, min(ys) - 0.15, max(ys) + 0.15))
    return entries


def _support_z_at(
    wx: float,
    wy: float,
    approx_z: float,
    *,
    sc: Any = None,
    dg: Any = None,
    cast_names: Optional[set] = None,
    walkable_fn: Optional[Callable[[float, float], float]] = None,
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    support_cache: Optional[List[Tuple[Any, Any, Any, Any, float, float, float, float]]] = None,
) -> Tuple[float, str]:
    """Independently measure support surface Z below `(wx, wy)` via scene raycast (excluding actor meshes) + walkable_fn."""
    from mathutils import Vector

    ox, oy, oz = origin
    analytic_z = (oz + float(walkable_fn(wx - ox, wy - oy))) if walkable_fn is not None else None

    if sc is not None and dg is not None:
        best_hit_z: Optional[float] = None
        best_hit_name: str = ''
        w_org = Vector((wx, wy, approx_z + 0.85))
        w_dn = Vector((0.0, 0.0, -1.0))
        if support_cache is not None:
            for ob, mw, inv, mw3, min_x, max_x, min_y, max_y in support_cache:
                if wx < min_x or wx > max_x or wy < min_y or wy > max_y:
                    continue
                l_org = inv @ w_org
                l_dir = (inv.to_3x3() @ w_dn)
                if l_dir.length <= 1e-8:
                    continue
                l_dir.normalize()
                ok, l_loc, l_nrm, _idx = ob.ray_cast(l_org, l_dir, distance=12.0)
                if not ok:
                    continue
                w_loc = mw @ l_loc
                w_nrm = (mw3 @ l_nrm).normalized()
                if float(w_nrm.z) < 0.45:
                    continue
                hz = float(w_loc.z)
                if analytic_z is not None and abs(hz - analytic_z) > 2.2:
                    continue
                if best_hit_z is None or hz > best_hit_z:
                    best_hit_z = hz
                    best_hit_name = ob.name
        else:
            for ob in sc.objects:
                if ob.type != 'MESH' or ob.hide_viewport or ob.hide_render:
                    continue
                pfx = ob.name.split('_')[0]
                cname = ob.users_collection[0].name if ob.users_collection else ''
                if (cast_names and pfx in cast_names) or cname in ('FX', 'AnimProps') or ob.name.startswith('WeatherP_'):
                    continue
                mw = ob.matrix_world
                bb_w = [mw @ Vector(c) for c in ob.bound_box]
                xs = [p.x for p in bb_w]
                ys = [p.y for p in bb_w]
                if wx < min(xs) - 0.15 or wx > max(xs) + 0.15 or wy < min(ys) - 0.15 or wy > max(ys) + 0.15:
                    continue
                try:
                    inv = mw.inverted()
                except Exception:
                    continue
                l_org = inv @ w_org
                l_dir = (inv.to_3x3() @ w_dn)
                if l_dir.length <= 1e-8:
                    continue
                l_dir.normalize()
                ok, l_loc, l_nrm, _idx = ob.ray_cast(l_org, l_dir, distance=12.0)
                if not ok:
                    continue
                w_loc = mw @ l_loc
                w_nrm = (mw.to_3x3() @ l_nrm).normalized()
                if float(w_nrm.z) < 0.45:
                    continue
                hz = float(w_loc.z)
                if analytic_z is not None and abs(hz - analytic_z) > 2.2:
                    continue
                if best_hit_z is None or hz > best_hit_z:
                    best_hit_z = hz
                    best_hit_name = ob.name
        if best_hit_z is not None:
            return best_hit_z, f'raycast:{best_hit_name}'

    if analytic_z is not None:
        return analytic_z, 'walkable_field'
    return 0.0, 'fallback_zero'


def evaluate_actor_contacts_at_frame(
    sc: Any,
    dg: Any,
    frame: int,
    t: float,
    shot_idx: int,
    shot: Dict[str, Any],
    cast: Dict[str, Any],
    *,
    walkable_fn: Optional[Callable[[float, float], float]] = None,
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    contact_anchors: Optional[Dict[str, Tuple[float, float, float]]] = None,
    support_cache: Optional[List[Tuple[Any, Any, Any, Any, float, float, float, float]]] = None,
) -> List[Dict[str, Any]]:
    """Measure real evaluated left/right sole heights, support surface Z, and optional hand-to-anchor reach."""
    cast_names = set(cast.keys())
    rows: List[Dict[str, Any]] = []
    for a in shot.get('actors') or []:
        nm = str(a['who'])
        arm = cast.get(nm)
        if arm is None:
            continue
        anim = str(a.get('anim', 'idle'))
        is_seated = any(k in anim for k in ('sit', 'huddle_rain', 'reach_comfort', 'reach_shoulder', 'comfort_sit'))
        lx, ly, lz, l_src = _evaluated_mesh_sole_info(arm, 'L', dg)
        rx, ry, rz, r_src = _evaluated_mesh_sole_info(arm, 'R', dg)
        sup_l, sup_src_l = _support_z_at(lx, ly, lz, sc=sc, dg=dg, cast_names=cast_names, walkable_fn=walkable_fn, origin=origin, support_cache=support_cache)
        sup_r, sup_src_r = _support_z_at(rx, ry, rz, sc=sc, dg=dg, cast_names=cast_names, walkable_fn=walkable_fn, origin=origin, support_cache=support_cache)

        sd_l = lz - sup_l
        sd_r = rz - sup_r
        # Planted foot = foot closest to support surface (during walk stride, swing foot lifts while stance foot plants!)
        planted_sd = sd_l if abs(sd_l) <= abs(sd_r) else sd_r
        planted_side = 'L' if abs(sd_l) <= abs(sd_r) else 'R'

        # Optional hand-to-anchor distance measurement
        hand_dist = None
        anchor_id = a.get('reach_anchor')
        if anchor_id and contact_anchors and str(anchor_id) in contact_anchors:
            tx, ty, tz = contact_anchors[str(anchor_id)]
            best_d = 1e9
            for hside in ('L', 'R'):
                pb_h = arm.pose.bones.get(f'hand.{hside}')
                if pb_h is not None:
                    hw = arm.matrix_world @ pb_h.tail
                    d_h = math.sqrt((float(hw.x) - tx) ** 2 + (float(hw.y) - ty) ** 2 + (float(hw.z) - tz) ** 2)
                    best_d = min(best_d, d_h)
            if best_d < 1e8:
                hand_dist = round(best_d, 4)

        rows.append({
            'frame': int(frame),
            't': round(float(t), 4),
            'shot_idx': int(shot_idx),
            'actor': nm,
            'anim': anim,
            'seated': is_seated,
            'root_z': round(float(arm.matrix_world.translation.z), 4),
            'foot_l_xy': [round(lx, 4), round(ly, 4)],
            'foot_r_xy': [round(rx, 4), round(ry, 4)],
            'foot_l_sole_z': round(lz, 4),
            'foot_r_sole_z': round(rz, 4),
            'support_l_z': round(sup_l, 4),
            'support_r_z': round(sup_r, 4),
            'sole_signed_dist_l': round(sd_l, 4),
            'sole_signed_dist_r': round(sd_r, 4),
            'planted_side': planted_side,
            'planted_signed_dist': round(planted_sd, 4),
            'foot_contact_error_z': round(abs(planted_sd), 4),
            'sole_source': l_src,
            'support_source': sup_src_l if planted_side == 'L' else sup_src_r,
            'hand_anchor_id': str(anchor_id) if anchor_id else '',
            'hand_anchor_dist': hand_dist,
            'foot_slide_studs': 0.0,
            'foot_slide_rate': 0.0,
        })
    return rows


def annotate_foot_slide(contact_rows: List[Dict[str, Any]], planted_thresh: float = 0.16) -> Dict[str, Any]:
    """Compute per-actor planted-foot horizontal slide/drag across adjacent planted frames in the same shot."""
    by_actor_shot: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for r in contact_rows:
        by_actor_shot.setdefault((str(r['actor']), int(r['shot_idx'])), []).append(r)

    max_slide_rate = 0.0
    max_slide_studs = 0.0
    planted_intervals = 0

    for _key, seq in by_actor_shot.items():
        seq.sort(key=lambda x: int(x['frame']))
        has_adj = any((int(b['frame']) - int(a['frame'])) == 1 for a, b in zip(seq[:-1], seq[1:]))
        dt_cap = 0.07 if has_adj else 0.65
        for a, b in zip(seq[:-1], seq[1:]):
            dt = float(b['t']) - float(a['t'])
            if dt <= 1e-5 or dt > dt_cap:
                continue
            if a.get('seated') or b.get('seated'):
                continue
            # Evaluate continuously planted stance foot slip across adjacent frames
            # (must be near support surface AND low vertical speed — excludes fast heel-strike/toe-off swing!)
            cand_dists = []
            for side in ('l', 'r'):
                sd_a = abs(float(a[f'sole_signed_dist_{side}']))
                sd_b = abs(float(b[f'sole_signed_dist_{side}']))
                vz = abs(float(b[f'foot_{side}_sole_z']) - float(a[f'foot_{side}_sole_z'])) / dt
                if sd_a <= planted_thresh and sd_b <= planted_thresh and vz <= 1.25:
                    pa = a[f'foot_{side}_xy']
                    pb = b[f'foot_{side}_xy']
                    cand_dists.append(math.hypot(float(pb[0]) - float(pa[0]), float(pb[1]) - float(pa[1])))
            if cand_dists:
                dist = min(cand_dists)
                planted_intervals += 1
                rate = dist / dt
                b['foot_slide_studs'] = round(dist, 4)
                b['foot_slide_rate'] = round(rate, 4)
                max_slide_studs = max(max_slide_studs, dist)
                max_slide_rate = max(max_slide_rate, rate)

    standing_errs = [abs(float(r['planted_signed_dist'])) for r in contact_rows if not r.get('seated')]
    return {
        'sample_count': len(contact_rows),
        'planted_intervals': planted_intervals,
        'max_sole_error_z': round(max(standing_errs), 4) if standing_errs else 0.0,
        'median_sole_error_z': round(float(np.median(standing_errs)), 4) if standing_errs else 0.0,
        'max_foot_slide_studs': round(max_slide_studs, 4),
        'max_foot_slide_rate': round(max_slide_rate, 4),
    }


def export_contact_trace_csv(contact_rows: List[Dict[str, Any]], out_csv: Path) -> str:
    p = Path(out_csv)
    p.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        'frame', 't', 'shot_idx', 'actor', 'anim', 'seated', 'root_z',
        'foot_l_sole_z', 'foot_r_sole_z', 'support_l_z', 'support_r_z',
        'sole_signed_dist_l', 'sole_signed_dist_r', 'planted_side',
        'planted_signed_dist', 'foot_contact_error_z',
        'foot_slide_studs', 'foot_slide_rate',
        'sole_source', 'support_source', 'hand_anchor_id', 'hand_anchor_dist',
    ]
    with open(p, 'w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in contact_rows:
            w.writerow({k: r.get(k, '') for k in fields})
    return str(p)
