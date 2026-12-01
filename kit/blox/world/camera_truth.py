"""Cinematic Camera Truth, Strict Occlusion Raycasting & Semantic Region Projection (R3.R1 + HF1.A1).

Portions of the camera visibility and continuity algorithms (`face_vis`, `eyes_vis`, `fg_void`,
Euler `_compat` unwrapping, `cut_report`) are adapted from `nocodehack/nocodehack-roblox-engine`
(commit `eb053344781fdfb97284d41c5232dba9d19a8a85`, Apache License 2.0).
Full license and NOTICE preserved at `kit/vendor/nocodehack_attribution/`.
The `+Z` raycast parity inside-mesh containment check follows `gokayfem/video-to-blender`
(`validate.py`, MIT License, commit `bfeca3ff77d1468f3f9c6a801342cb6286e3f6b1`).

HF1.A1 Hardening (2026):
  - Ownership resolved via `rbx_owner` + armature parent traversal (never fragile prefix-only split).
  - `evaluate_fg_void` includes ALL cast/crowd actors in foreground near-lens blockage (catching
    arms/heads/torsos filling the frame!) unless explicitly inside an authorized `allowed_ots_zone`.
  - Distinguishes transparent glass/weather particles from solid opaque occluders.
  - Adds projected 2D screen-space framing bounds (`evaluate_subject_framing`: head pixels, on-screen
    fraction, behind-camera & near-clip checks) and declarative `shot_intent` contract rules.
  - Exports both per-frame `CAMERA_TRUTH_FRAME_TRACE.csv` and per-shot `SHOT_INTENT_COVERAGE.csv`.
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
# Object Ownership, Role & Transparency Classification (HF1.A1)
# ---------------------------------------------------------------------------

_TRANSPARENT_MAT_NAMES = frozenset({
    'RBX_Arch_ReefGlass',
    'RBX_WorldWaterMat',
    'RBX_WeatherSnow',
    'RBX_WeatherRain',
    'RBX_WeatherFirefly',
    'RBX_WeatherBubble',
    'rain_m',
    'smoke_m',
})


_ROLE_CACHE: Dict[Tuple[int, str, frozenset], Dict[str, Any]] = {}


def clear_role_cache() -> None:
    _ROLE_CACHE.clear()


def resolve_object_owner_and_role(ob: Any, cast_names: Optional[set] = None) -> Dict[str, Any]:
    """Resolve true evaluated actor ownership, anatomical/semantic role, and transparency without prefix-only fragility."""
    if ob is None:
        return {'owner': '', 'role': 'none', 'category': 'none', 'transparent': False}

    c_set = cast_names or set()
    cache_key = (id(ob), str(getattr(ob, 'name', '')), frozenset(c_set))
    cached = _ROLE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    owner = str(ob.get('rbx_owner') or '')
    role = str(ob.get('rbx_role') or '')
    sem_cls = str(ob.get('rbx_semantic_class') or '')

    # Walk parent chain (armature parent is authoritative for character parts even when actor names contain underscores!)
    cur = ob
    for _ in range(4):
        par = getattr(cur, 'parent', None)
        if par is None:
            break
        if getattr(par, 'type', '') == 'ARMATURE' or (c_set and par.name in c_set):
            owner = par.name
            break
        cur = par

    if not owner and c_set:
        nm = ob.name
        # Match longest cast name prefix followed by '_' (handles e.g. 'Villager_0_1_head')
        for cn in sorted(c_set, key=len, reverse=True):
            if nm == cn or nm.startswith(cn + '_'):
                owner = cn
                break
    if not owner and role in ('head', 'face', 'hair', 'torso', 'arm', 'leg', 'acc'):
        # Fallback for standalone test rigs where cast_names was omitted
        owner = ob.name.rsplit('_', 1)[0] if '_' in ob.name else ob.name

    # Determine transparent non-occluding glass/weather
    transparent = False
    cname = ob.users_collection[0].name if getattr(ob, 'users_collection', None) else ''
    if (
        ob.name.startswith(('WeatherP_', 'rain', 'wrain', 'smoke'))
        or sem_cls in ('weather', 'glass', 'water')
        or cname == 'FX'
    ):
        transparent = True
    else:
        mats = getattr(getattr(ob, 'data', None), 'materials', None) or ()
        if mats and all((m is not None and (m.name in _TRANSPARENT_MAT_NAMES or getattr(m, 'surface_render_method', '') == 'BLENDED')) for m in mats):
            # Only treat blended material as non-occluding if it's NOT a character body part
            if not owner:
                transparent = True

    if owner:
        cat = f'actor:{owner}:{role or "part"}'
    elif sem_cls:
        cat = sem_cls
    elif ob.name.startswith(('Bldg', 'ArchBldg', 'Awning')):
        cat = 'building'
    elif ob.name == 'WorldTerrain':
        cat = 'terrain'
    else:
        cat = 'prop'

    res = {
        'owner': owner,
        'role': role or sem_cls or 'other',
        'category': cat,
        'transparent': transparent,
    }
    if len(_ROLE_CACHE) > 4096:
        _ROLE_CACHE.clear()
    _ROLE_CACHE[cache_key] = res
    return res


def _raycast_first_opaque(
    sc: Any,
    dg: Any,
    origin: Any,
    direction: Any,
    max_dist: float,
    *,
    cast_names: Optional[set] = None,
    ignore_transparent: bool = True,
    max_steps: int = 8,
) -> Tuple[bool, Any, Any, Optional[Dict[str, Any]], float]:
    """Cast a ray skipping transparent glass/weather particles when requested; returns `(hit, loc, ob, meta, total_dist)`."""
    org = origin.copy()
    traveled = 0.0
    for _ in range(max_steps):
        rem = float(max_dist) - traveled
        if rem <= 1e-4:
            return False, None, None, None, float(max_dist)
        ok, loc, _nrm, _idx, ob, _mtx = sc.ray_cast(dg, org, direction, distance=rem)
        if not ok or ob is None:
            return False, None, None, None, float(max_dist)
        step_d = float((loc - org).length)
        total_d = traveled + step_d
        meta = resolve_object_owner_and_role(ob, cast_names=cast_names)
        if ignore_transparent and meta['transparent']:
            adv = step_d + 0.04
            org = org + direction * adv
            traveled += adv
            continue
        return True, loc, ob, meta, total_d
    return False, None, None, None, float(max_dist)


# ---------------------------------------------------------------------------
# Shot-Intent Contract & Rules (HF1.A1)
# ---------------------------------------------------------------------------

INTENT_GROUPS: Dict[str, str] = {
    # Dialogue / emotional portrait shots (require clear face & eyes, zero hair block, clear foreground)
    'dialogue_cu': 'dialogue_face',
    'emotional_hook': 'dialogue_face',
    'emotional_cu': 'dialogue_face',
    'reaction_cu': 'dialogue_face',
    'world_cu': 'dialogue_face',
    'world_mcu': 'dialogue_face',
    'cu': 'dialogue_face',
    'mcu': 'dialogue_face',
    'react': 'dialogue_face',
    # Over-the-shoulder dialogue (allows authorized edge shoulder ONLY, hero face must remain clear)
    'ots_dialogue': 'ots_face',
    'ots': 'ots_face',
    # Action / tracking medium shots (subject readable, zero near-lens occlusion; speaking subject needs face clear)
    'action_medium': 'action_medium',
    'bridge_track': 'action_medium',
    'street_dolly': 'action_medium',
    'interior_walk': 'action_medium',
    'reverse_angle': 'action_medium',
    'two_shot': 'action_medium',
    'two': 'action_medium',
    'ms': 'action_medium',
    'mls': 'action_medium',
    'ws_track': 'action_medium',
    # Intentional follow-from-behind (back of subject intentional; still forbid near-lens blockage/walls)
    'tracking_back': 'tracking_back',
    'pov': 'tracking_back',
    # Wide establishing / world reveal / aerial shots
    'establish_wide': 'establish_wide',
    'reveal_wide': 'establish_wide',
    'aerial_establish': 'establish_wide',
    'fly_through': 'establish_wide',
    'crane_descend': 'establish_wide',
    'ws': 'establish_wide',
    'est': 'establish_wide',
    'ews': 'establish_wide',
    'high': 'establish_wide',
    'top': 'establish_wide',
    # Prop / detail insert
    'action_insert': 'insert',
    'ins': 'insert',
    'ecu': 'insert',
}


def resolve_shot_intent(shot: Dict[str, Any]) -> Tuple[str, str]:
    """Return `(raw_intent, intent_group)` for a shot dictionary."""
    wc = shot.get('world_cam') or {}
    raw = str(wc.get('intent') or shot.get('intent') or wc.get('mode') or shot.get('cam') or 'ms').strip().lower()
    grp = INTENT_GROUPS.get(raw, 'action_medium')
    return raw, grp


def evaluate_intent_compliance(
    truth_row: Dict[str, Any],
    *,
    intent_group: str = 'action_medium',
    speaking_subject: bool = False,
    has_subject: bool = True,
) -> Tuple[bool, List[str], float]:
    """Evaluate whether a single frame's camera truth passes its declared shot intent contract.

    Returns `(passed, reasons, quality_score)` where higher quality_score indicates cleaner composition.
    """
    reasons: List[str] = []
    score = 100.0

    if truth_row.get('camera_inside_mesh'):
        reasons.append('camera_inside_mesh')
        score -= 80.0

    fg = float(truth_row.get('fg_blocked_frac') or 0.0)
    fg_act = float(truth_row.get('fg_actor_blocked_frac') or 0.0)
    fg_env = float(truth_row.get('fg_env_blocked_frac') or 0.0)
    void = float(truth_row.get('void_frac') or 0.0)
    fv = truth_row.get('face_vis')
    ev = truth_row.get('eyes_vis')
    fdot = truth_row.get('facing_dot')
    hair_occ = bool(truth_row.get('own_hair_occluded', False))
    behind = bool(truth_row.get('behind_camera', False))
    near_clip = bool(truth_row.get('near_clip_violation', False))
    head_in = truth_row.get('head_in_frame', True)
    body_on = truth_row.get('body_on_screen_frac')
    head_h_frac = truth_row.get('head_height_frac')

    fg_limit = 0.12 if intent_group in ('dialogue_face', 'establish_wide') else 0.15
    if fg > fg_limit:
        reasons.append(f'fg_blocked({fg:.3f}>{fg_limit:.2f};act={fg_act:.2f},env={fg_env:.2f})')
        score -= min(70.0, fg * 120.0)
    else:
        score -= fg * 40.0

    if near_clip:
        reasons.append('near_clip_violation')
        score -= 55.0

    if has_subject and behind:
        reasons.append('subject_behind_camera')
        score -= 75.0

    if intent_group in ('dialogue_face', 'ots_face') and has_subject:
        if not head_in:
            reasons.append('head_outside_safe_frame')
            score -= 40.0
        if fv is not None and float(fv) < 0.72:
            reasons.append(f'face_vis_low({float(fv):.2f}<0.72)')
            score -= (0.72 - float(fv)) * 75.0
        if ev is not None and float(ev) < 0.50:
            reasons.append(f'eyes_vis_low({float(ev):.2f}<0.50)')
            score -= (0.50 - float(ev)) * 55.0
        if hair_occ:
            reasons.append('own_hair_occluded_eyes')
            score -= 35.0
        if fdot is not None and float(fdot) < 0.15:
            reasons.append(f'subject_turned_away(facing_dot={float(fdot):.2f}<0.15)')
            score -= (0.15 - float(fdot)) * 45.0
        if head_h_frac is not None and float(head_h_frac) < 0.038:
            reasons.append(f'face_too_small_mobile({float(head_h_frac):.3f}<0.038)')
            score -= 22.0
        # Reward clean front-3/4 face visibility & balanced headroom
        if fv is not None:
            score += float(fv) * 12.0
        if fdot is not None and float(fdot) > 0.35:
            score += min(8.0, float(fdot) * 8.0)

    elif intent_group == 'action_medium' and has_subject:
        if body_on is not None and float(body_on) < 0.30:
            reasons.append(f'subject_offscreen(body_on={float(body_on):.2f}<0.30)')
            score -= 45.0
        if speaking_subject:
            if fv is not None and float(fv) < 0.55:
                reasons.append(f'speaking_face_occluded({float(fv):.2f}<0.55)')
                score -= (0.55 - float(fv)) * 60.0
            if fdot is not None and float(fdot) < 0.05:
                reasons.append(f'speaking_subject_back_facing(facing_dot={float(fdot):.2f}<0.05)')
                score -= 35.0
            if hair_occ:
                reasons.append('own_hair_occluded_eyes')
                score -= 25.0
        elif fv is not None and float(fv) < 0.11 and (fdot is not None and float(fdot) > 0.25):
            # Subject is facing camera yet face is completely blocked by an obstacle!
            reasons.append(f'subject_facing_camera_but_occluded(face_vis={float(fv):.2f})')
            score -= 40.0

    elif intent_group == 'tracking_back' and has_subject:
        if body_on is not None and float(body_on) < 0.30:
            reasons.append(f'tracking_subject_offscreen(body_on={float(body_on):.2f}<0.30)')
            score -= 45.0

    elif intent_group == 'establish_wide':
        if void > 0.82:
            reasons.append(f'excessive_sky_void({void:.2f}>0.82)')
            score -= 25.0

    return (len(reasons) == 0), reasons, round(score, 2)


# ---------------------------------------------------------------------------
# Blender Visibility Raycasts: `face_vis`, `eyes_vis`, `fg_void`, `framing`
# ---------------------------------------------------------------------------

def _head_frame_world(arm: Any) -> Tuple[Any, Any, Any, Any]:
    """Return `(head_center, right_vec, fwd_vec, up_vec)` in world space for our Roblox rig (`-Y` front)."""
    from mathutils import Vector
    from kit.blox import chars

    pb = arm.pose.bones.get('head')
    if pb is not None:
        head_c = arm.matrix_world @ pb.tail
        q_w = (arm.matrix_world.to_3x3() @ pb.matrix.to_3x3() @ arm.data.bones['head'].matrix_local.to_3x3().inverted()).to_quaternion()
        right = (q_w @ Vector((1.0, 0.0, 0.0))).normalized()
        fwd = (q_w @ Vector((0.0, -1.0, 0.0))).normalized()
        up = (q_w @ Vector((0.0, 0.0, 1.0))).normalized()
        return head_c, right, fwd, up
    mw = arm.matrix_world
    head_c = mw @ Vector((0.0, 0.0, float(chars.HEAD_C.z)))
    r3 = mw.to_3x3().normalized()
    return head_c, (r3 @ Vector((1.0, 0.0, 0.0))).normalized(), (r3 @ Vector((0.0, -1.0, 0.0))).normalized(), (r3 @ Vector((0.0, 0.0, 1.0))).normalized()


def evaluate_subject_framing(sc: Any, cam: Any, arm: Any, actor_name: str = '') -> Dict[str, Any]:
    """Project subject head and body bounding points into camera NDC to verify framing & mobile readability."""
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    from kit.blox import chars

    hc, right, _fwd, up = _head_frame_world(arm)
    h_s = float(arm.scale.z)
    r_head = float(chars.HEAD_R) * h_s
    clip_s = float(getattr(cam.data, 'clip_start', 0.1))

    ndc_c = world_to_camera_view(sc, cam, hc)
    ndc_top = world_to_camera_view(sc, cam, hc + up * r_head)
    ndc_bot = world_to_camera_view(sc, cam, hc - up * r_head)
    behind = bool(float(ndc_c.z) <= clip_s)
    near_clip = bool(0.0 < float(ndc_c.z) < max(0.35, clip_s * 2.5))
    head_in = bool((not behind) and (0.04 <= float(ndc_c.x) <= 0.96) and (0.06 <= float(ndc_c.y) <= 0.96))
    head_h_frac = abs(float(ndc_top.y) - float(ndc_bot.y)) if not behind else 0.0
    res_h = max(1, int(round(sc.render.resolution_y * sc.render.resolution_percentage / 100.0)))
    head_px_h = round(head_h_frac * res_h, 1)

    # Project 8 representative body keypoints (feet, hips, shoulders, head top/bottom)
    mw = arm.matrix_world
    local_pts = [
        Vector((-0.9, 0.0, 0.15)), Vector((0.9, 0.0, 0.15)),
        Vector((-1.0, 0.0, 2.2)), Vector((1.0, 0.0, 2.2)),
        Vector((-1.5, 0.0, 3.6)), Vector((1.5, 0.0, 3.6)),
        Vector((-0.6, 0.0, 5.2)), Vector((0.6, 0.0, 5.2)),
    ]
    in_cnt = 0
    ys = []
    min_z = float(ndc_c.z)
    for lp in local_pts:
        wp = mw @ lp
        v = world_to_camera_view(sc, cam, wp)
        min_z = min(min_z, float(v.z))
        if float(v.z) > clip_s and 0.0 <= float(v.x) <= 1.0 and 0.0 <= float(v.y) <= 1.0:
            in_cnt += 1
            ys.append(float(v.y))
    body_on = round(in_cnt / float(len(local_pts)), 3)
    body_h_frac = round(max(ys) - min(ys), 3) if len(ys) >= 2 else 0.0
    if 0.0 < min_z < max(0.35, clip_s * 2.5):
        near_clip = True

    return {
        'subject': actor_name or arm.name,
        'head_ndc': [round(float(ndc_c.x), 4), round(float(ndc_c.y), 4), round(float(ndc_c.z), 3)],
        'head_in_frame': head_in,
        'behind_camera': behind,
        'near_clip_violation': near_clip,
        'head_height_frac': round(head_h_frac, 4),
        'head_px_h': head_px_h,
        'body_on_screen_frac': body_on,
        'body_height_frac': body_h_frac,
    }


def evaluate_face_vis(
    sc: Any,
    dg: Any,
    cam: Any,
    arm: Any,
    actor_name: str,
    *,
    cast_names: Optional[set] = None,
) -> Dict[str, Any]:
    """3×3 front-face visibility raycast from camera eye to actor's face plane (Apache-2.0 adapted + HF1 hardened)."""
    from bpy_extras.object_utils import world_to_camera_view
    from kit.blox import chars

    eye = cam.matrix_world.translation
    hc, right, fwd, up = _head_frame_world(arm)
    h_s = float(arm.scale.z)
    r_head = float(chars.HEAD_R) * h_s
    c_set = set(cast_names or set()) | {actor_name, arm.name}

    ndc_h = world_to_camera_view(sc, cam, hc)
    clip_s = float(getattr(cam.data, 'clip_start', 0.1))
    to_cam = (eye - hc).normalized()
    facing_dot = float(fwd.dot(to_cam))

    if float(ndc_h.z) <= clip_s:
        return {
            'face_vis': 0.0,
            'facing_dot': round(facing_dot, 3),
            'occluders': ['behind_camera'],
        }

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
            ok, loc, ob, meta, _td = _raycast_first_opaque(
                sc, dg, eye, dv.normalized(), dist + 0.15, cast_names=c_set, ignore_transparent=True,
            )
            if not ok or ob is None:
                vis += 1
            else:
                ob_owner = meta['owner'] if meta else ''
                ob_role = meta['role'] if meta else ''
                # Clear ONLY if hitting actor's own head/face/acc near face plane (NOT own arm/torso, NOT other actors!)
                if ob_owner == actor_name and ob_role in ('head', 'face', 'acc') and (loc - pt).length <= r_head * 1.35:
                    vis += 1
                else:
                    occluders.append(meta['category'] if meta else ob.name)

    return {
        'face_vis': round(vis / float(total), 3),
        'facing_dot': round(facing_dot, 3),
        'occluders': sorted(set(occluders))[:6],
    }


def evaluate_eyes_vis(
    sc: Any,
    dg: Any,
    cam: Any,
    arm: Any,
    actor_name: str,
    *,
    cast_names: Optional[set] = None,
) -> Dict[str, Any]:
    """Check whether actor's left & right eyes are unoccluded by own hair or external obstacles (HF1 hardened)."""
    from bpy_extras.object_utils import world_to_camera_view
    from kit.blox import chars

    eye = cam.matrix_world.translation
    hc, right, fwd, up = _head_frame_world(arm)
    h_s = float(arm.scale.z)
    r_head = float(chars.HEAD_R) * h_s
    c_set = set(cast_names or set()) | {actor_name, arm.name}

    ndc_h = world_to_camera_view(sc, cam, hc)
    if float(ndc_h.z) <= float(getattr(cam.data, 'clip_start', 0.1)):
        return {'eyes_vis': 0.0, 'own_hair_occluded': False, 'eye_occluders': ['behind_camera']}

    clear = 0
    hair_blocked = 0
    eye_occs: List[str] = []
    for s in (-1.0, 1.0):
        pt = hc + fwd * (r_head * 1.04) + right * (s * float(chars.EYE_X) * h_s) + up * (float(chars.EYE_Y) * h_s)
        dv = pt - eye
        dist = dv.length
        if dist < 1e-4:
            clear += 1
            continue
        ok, _loc, ob, meta, _td = _raycast_first_opaque(
            sc, dg, eye, dv.normalized(), dist + 0.12, cast_names=c_set, ignore_transparent=True,
        )
        if not ok or ob is None:
            clear += 1
        else:
            ob_owner = meta['owner'] if meta else ''
            ob_role = meta['role'] if meta else ''
            if ob_owner == actor_name and ob_role == 'hair':
                hair_blocked += 1
                eye_occs.append(f'hair:{ob.name}')
            elif ob_owner == actor_name and ob_role in ('head', 'face', 'acc'):
                clear += 1
            else:
                eye_occs.append(meta['category'] if meta else ob.name)

    return {
        'eyes_vis': round(clear / 2.0, 3),
        'own_hair_occluded': hair_blocked > 0,
        'eye_occluders': sorted(set(eye_occs))[:4],
    }


def evaluate_fg_void(
    sc: Any,
    dg: Any,
    cam: Any,
    cast_names: Optional[set] = None,
    min_fg_dist: float = 2.0,
    grid_x: int = 6,
    grid_y: int = 10,
    *,
    subject_name: Optional[str] = None,
    allowed_ots_zone: Optional[str] = None,
    allowed_ots_actor: Optional[str] = None,
) -> Dict[str, Any]:
    """6×10 camera frustum ray grid detecting ALL unapproved near-lens blockage (including actor arms/heads/backs!)
    plus walls/roofs and empty sky void.

    HF1.A1 Critical Fix:
      - Cast actors are NO LONGER excluded from near-lens blockage! Any actor mesh closer than `min_fg_dist`
        (or non-subject actor closer than `min_fg_dist * 1.35` blocking the center corridor) is counted as
        `fg_actor_blocked_frac` and `fg_blocked_frac` UNLESS explicitly authorized inside `allowed_ots_zone`
        (`'left_edge'` u <= 0.34 or `'right_edge'` u >= 0.66) for `allowed_ots_actor`.
      - Transparent dome glass / snow / rain particles are skipped so they never cause false wall positives.
    """
    from mathutils import Vector

    frame_corners = [cam.matrix_world @ Vector(v) for v in cam.data.view_frame(scene=sc)]
    tr, br, bl, tl = frame_corners[0], frame_corners[1], frame_corners[2], frame_corners[3]
    eye = cam.matrix_world.translation
    c_set = cast_names or set()

    fg_hits = 0
    fg_actor_hits = 0
    fg_env_hits = 0
    ots_edge_hits = 0
    void_hits = 0
    occ_counts: Dict[str, int] = {}
    total = grid_x * grid_y

    for iy in range(grid_y):
        v = (iy + 0.5) / float(grid_y)
        left_p = bl.lerp(tl, v)
        right_p = br.lerp(tr, v)
        for ix in range(grid_x):
            u = (ix + 0.5) / float(grid_x)
            p_near = left_p.lerp(right_p, u)
            d_ray = (p_near - eye).normalized()
            ok, loc, ob, meta, dist = _raycast_first_opaque(
                sc, dg, eye, d_ray, 400.0, cast_names=c_set, ignore_transparent=True,
            )
            if not ok or ob is None or meta is None:
                void_hits += 1
                continue

            owner = meta['owner']
            is_actor = bool(owner)
            # Non-subject actor limbs/heads intruding right in front of the lens trigger out to 2.7 studs;
            # subject's own limbs or walls/roofs trigger within min_fg_dist (2.0 studs; 1.5 for subject's own face/head in close-ups)
            if is_actor:
                if subject_name and owner == subject_name:
                    thr = 1.45 if meta['role'] in ('head', 'face', 'hair') else min(1.85, min_fg_dist)
                else:
                    thr = max(min_fg_dist, 2.7)
            else:
                thr = min_fg_dist

            if dist < thr:
                # Check explicit authorized Over-The-Shoulder edge mask
                in_ots_mask = False
                if is_actor and allowed_ots_zone in ('left_edge', 'right_edge'):
                    actor_ok = (not allowed_ots_actor) or (owner == allowed_ots_actor)
                    edge_ok = (u <= 0.34) if allowed_ots_zone == 'left_edge' else (u >= 0.66)
                    if actor_ok and edge_ok:
                        in_ots_mask = True

                if in_ots_mask:
                    ots_edge_hits += 1
                else:
                    fg_hits += 1
                    if is_actor:
                        fg_actor_hits += 1
                    else:
                        fg_env_hits += 1
                    cat = meta['category']
                    occ_counts[cat] = occ_counts.get(cat, 0) + 1

    top_occs = [k for k, _ in sorted(occ_counts.items(), key=lambda kv: -kv[1])[:6]]
    return {
        'fg_blocked_frac': round(fg_hits / float(total), 4),
        'fg_actor_blocked_frac': round(fg_actor_hits / float(total), 4),
        'fg_env_blocked_frac': round(fg_env_hits / float(total), 4),
        'ots_edge_frac': round(ots_edge_hits / float(total), 4),
        'void_frac': round(void_hits / float(total), 4),
        'fg_occluders': top_occs,
        'grid_rays': total,
    }


def evaluate_frame_truth(
    sc: Any,
    dg: Any,
    cam: Any,
    shot: Dict[str, Any],
    shot_idx: int,
    frame: int,
    fps: int,
    cast: Dict[str, Any],
    bvh: Any = None,
) -> Dict[str, Any]:
    """Run complete HF1.A1 camera truth suite on a single evaluated frame."""
    wc = shot.get('world_cam') or {}
    raw_intent, intent_grp = resolve_shot_intent(shot)
    subj_nm = wc.get('subject') or shot.get('subject')
    if not subj_nm and shot.get('actors'):
        subj_nm = shot['actors'][0]['who']
    has_subj = bool(subj_nm and subj_nm in cast)
    cast_names = set(cast.keys())

    speaking_subj = False
    if has_subj:
        for a in (shot.get('actors') or []):
            if a.get('who') == subj_nm and a.get('talk'):
                speaking_subj = True
                break
        if str(shot.get('speaker') or '').lower() == str(subj_nm).lower():
            speaking_subj = True

    allowed_ots_zone = wc.get('allowed_ots_zone') or shot.get('allowed_ots_zone')
    allowed_ots_actor = wc.get('allowed_ots_actor') or shot.get('allowed_ots_actor')
    if not allowed_ots_zone and intent_grp == 'ots_face':
        allowed_ots_zone = 'left_edge' if int(shot.get('side', 1)) >= 0 else 'right_edge'

    fv_res = evaluate_face_vis(sc, dg, cam, cast[subj_nm], subj_nm, cast_names=cast_names) if has_subj else {}
    ev_res = evaluate_eyes_vis(sc, dg, cam, cast[subj_nm], subj_nm, cast_names=cast_names) if has_subj else {}
    fr_res = evaluate_subject_framing(sc, cam, cast[subj_nm], subj_nm) if has_subj else {}
    # Adaptive foreground-clearance horizon: wide/medium shots must reject close foreground trees/roofs/walls!
    base_fg = 5.5 if intent_grp == 'establish_wide' else (3.2 if intent_grp == 'action_medium' else 2.0)
    subj_z_dist = float((fr_res.get('head_ndc') or [0.0, 0.0, 0.0])[2]) if has_subj else 0.0
    dyn_fg_dist = min(base_fg, max(1.8, subj_z_dist * 0.45)) if subj_z_dist > 0.5 else base_fg
    fg_res = evaluate_fg_void(
        sc, dg, cam,
        cast_names=cast_names,
        min_fg_dist=dyn_fg_dist,
        subject_name=subj_nm if has_subj else None,
        allowed_ots_zone=allowed_ots_zone,
        allowed_ots_actor=allowed_ots_actor,
    )
    in_mesh = point_inside_mesh_parity(tuple(cam.matrix_world.translation), bvh)

    row: Dict[str, Any] = {
        'frame': int(frame),
        't': round(float(frame) / float(max(1, fps)), 4),
        'shot_idx': int(shot_idx),
        'shot_intent': raw_intent,
        'intent_group': intent_grp,
        'subject': subj_nm or '',
        'speaking_subject': speaking_subj,
        'face_vis': fv_res.get('face_vis'),
        'facing_dot': fv_res.get('facing_dot'),
        'face_occluders': fv_res.get('occluders', []),
        'eyes_vis': ev_res.get('eyes_vis'),
        'own_hair_occluded': bool(ev_res.get('own_hair_occluded', False)),
        'fg_blocked_frac': fg_res.get('fg_blocked_frac', 0.0),
        'fg_actor_blocked_frac': fg_res.get('fg_actor_blocked_frac', 0.0),
        'fg_env_blocked_frac': fg_res.get('fg_env_blocked_frac', 0.0),
        'ots_edge_frac': fg_res.get('ots_edge_frac', 0.0),
        'fg_occluders': fg_res.get('fg_occluders', []),
        'void_frac': fg_res.get('void_frac', 0.0),
        'camera_inside_mesh': bool(in_mesh),
        'head_in_frame': fr_res.get('head_in_frame', True),
        'behind_camera': bool(fr_res.get('behind_camera', False)),
        'near_clip_violation': bool(fr_res.get('near_clip_violation', False)),
        'head_height_frac': fr_res.get('head_height_frac'),
        'head_px_h': fr_res.get('head_px_h'),
        'body_on_screen_frac': fr_res.get('body_on_screen_frac'),
        'body_height_frac': fr_res.get('body_height_frac'),
    }
    passed, reasons, score = evaluate_intent_compliance(
        row, intent_group=intent_grp, speaking_subject=speaking_subj, has_subject=has_subj,
    )
    row['intent_pass'] = passed
    row['fail_reasons'] = reasons
    row['quality_score'] = score
    return row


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

            rid = str(ob.get('rbx_region_id') or '')
            if not rid or rid not in id_to_idx:
                if sem_cls in ('terrain', 'building', 'road', 'stairs', 'prop', 'island_underside', 'dressing') or ob.name == 'WorldTerrain':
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


# ---------------------------------------------------------------------------
# CSV Trace & Shot Intent Coverage Exporters (HF1.A1)
# ---------------------------------------------------------------------------

def export_camera_truth_frame_trace_csv(truth_rows: List[Dict[str, Any]], out_csv: Path) -> str:
    """Export per-sampled-frame camera truth diagnostics to `CAMERA_TRUTH_FRAME_TRACE.csv`."""
    p = Path(out_csv)
    p.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        'frame', 't', 'shot_idx', 'shot_intent', 'intent_group', 'subject', 'speaking_subject',
        'intent_pass', 'quality_score', 'face_vis', 'facing_dot', 'eyes_vis', 'own_hair_occluded',
        'fg_blocked_frac', 'fg_actor_blocked_frac', 'fg_env_blocked_frac', 'ots_edge_frac', 'void_frac',
        'camera_inside_mesh', 'head_in_frame', 'behind_camera', 'near_clip_violation',
        'head_px_h', 'body_on_screen_frac', 'fg_occluders', 'face_occluders', 'fail_reasons',
    ]
    with open(p, 'w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in truth_rows:
            row_out = {k: r.get(k, '') for k in fields}
            for lk in ('fg_occluders', 'face_occluders', 'fail_reasons'):
                if isinstance(row_out.get(lk), list):
                    row_out[lk] = ';'.join(map(str, row_out[lk]))
            w.writerow(row_out)
    return str(p)


def export_shot_intent_coverage_csv(
    shots: List[Dict[str, Any]],
    truth_rows: List[Dict[str, Any]],
    cut_rows: List[Dict[str, Any]],
    out_csv: Path,
    repair_log: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Export per-shot camera intent, framing visibility, obstruction, repair status, and cut audit CSV."""
    p = Path(out_csv)
    p.parent.mkdir(parents=True, exist_ok=True)
    by_shot: Dict[int, List[Dict[str, Any]]] = {}
    for r in truth_rows:
        by_shot.setdefault(int(r['shot_idx']), []).append(r)
    cut_by_to = {int(c['to_shot']): c for c in cut_rows}
    rep_by_shot = {int(x['shot_idx']): x for x in (repair_log or [])}

    fields = [
        'shot_idx', 't0', 't1', 'cam_mode', 'shot_intent', 'intent_group', 'subject',
        'all_frames_pass', 'repaired', 'repair_strategy', 'blocked_shot',
        'min_face_vis', 'min_eyes_vis', 'any_hair_occluded',
        'max_fg_blocked_frac', 'max_fg_actor_blocked_frac', 'max_fg_env_blocked_frac',
        'max_void_frac', 'any_inside_mesh', 'any_behind_camera', 'min_head_px_h',
        'cut_angle_deg', 'cut_dist_ratio', 'jump_cut_warning', 'fail_reasons',
    ]
    with open(p, 'w', encoding='utf8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for si, sh in enumerate(shots):
            wc = sh.get('world_cam') or {}
            raw_int, grp_int = resolve_shot_intent(sh)
            rows = by_shot.get(si, [])
            fv = [float(r['face_vis']) for r in rows if r.get('face_vis') is not None]
            ev = [float(r['eyes_vis']) for r in rows if r.get('eyes_vis') is not None]
            fg = [float(r['fg_blocked_frac']) for r in rows if r.get('fg_blocked_frac') is not None]
            fga = [float(r['fg_actor_blocked_frac']) for r in rows if r.get('fg_actor_blocked_frac') is not None]
            fge = [float(r['fg_env_blocked_frac']) for r in rows if r.get('fg_env_blocked_frac') is not None]
            vd = [float(r['void_frac']) for r in rows if r.get('void_frac') is not None]
            hpx = [float(r['head_px_h']) for r in rows if r.get('head_px_h') is not None]
            fails = sorted({rs for r in rows for rs in (r.get('fail_reasons') or [])})
            cut = cut_by_to.get(si, {})
            rep = rep_by_shot.get(si, {})
            w.writerow({
                'shot_idx': si,
                't0': sh.get('t0', 0.0),
                't1': sh.get('t1', 0.0),
                'cam_mode': wc.get('mode') or sh.get('cam', 'ms'),
                'shot_intent': raw_int,
                'intent_group': grp_int,
                'subject': wc.get('subject') or sh.get('subject', ''),
                'all_frames_pass': all(bool(r.get('intent_pass', True)) for r in rows) if rows else True,
                'repaired': bool(rep.get('repaired', False)),
                'repair_strategy': str(rep.get('selected_strategy') or ''),
                'blocked_shot': bool(rep.get('blocked_shot', False)),
                'min_face_vis': round(min(fv), 3) if fv else '',
                'min_eyes_vis': round(min(ev), 3) if ev else '',
                'any_hair_occluded': any(bool(r.get('own_hair_occluded')) for r in rows),
                'max_fg_blocked_frac': round(max(fg), 4) if fg else '',
                'max_fg_actor_blocked_frac': round(max(fga), 4) if fga else '',
                'max_fg_env_blocked_frac': round(max(fge), 4) if fge else '',
                'max_void_frac': round(max(vd), 4) if vd else '',
                'any_inside_mesh': any(bool(r.get('camera_inside_mesh')) for r in rows),
                'any_behind_camera': any(bool(r.get('behind_camera')) for r in rows),
                'min_head_px_h': round(min(hpx), 1) if hpx else '',
                'cut_angle_deg': cut.get('angle_deg', ''),
                'cut_dist_ratio': cut.get('dist_ratio', ''),
                'jump_cut_warning': cut.get('jump_cut_warning', False),
                'fail_reasons': ';'.join(fails),
            })
    return str(p)
