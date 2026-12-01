"""World-Scale Cinematography, Kinematic Clamping & Multi-Ray BVH/Parity-Safe Camera Solver (R3.A8 / R3.R1 / HF1.A2).

Reuses vendored MIT/CC0 `alexderbin/sketch3d-blender` pure-NumPy camera math
(`kit/vendor/camera_rig/frame.py`, `rig.py`, CC0 `data/shake.json`), plus R3.R1.A6
velocity/acceleration clamping, `+Z` parity inside-mesh avoidance (`camera_truth.py`),
and HF1.A2 multi-ray frustum clearance (preventing roofs/eaves cutting across the near plane).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kit.vendor.camera_rig import frame as sk_frame
from kit.vendor.camera_rig import rig as sk_rig

from .camera_truth import clamp_camera_kinematics, point_inside_mesh_parity
from .settlement_adapter import WalkableSurface, sample_walkable_z
from .terrain_adapter import TerrainField


class _TerrainRigField:
    """Adapter presenting our TerrainField + WalkableSurfaces to MIT Sketch3D `rig.project()`."""

    def __init__(self, field: TerrainField, surfaces: List[WalkableSurface]):
        self._field = field
        self._surfaces = surfaces
        self.G = None

    def ground(self, x: Any, y: Any) -> np.ndarray:
        xa = np.atleast_1d(np.asarray(x, dtype=float))
        ya = np.atleast_1d(np.asarray(y, dtype=float))
        return np.array([sample_walkable_z(float(xx), float(yy), self._field, self._surfaces) for xx, yy in zip(xa, ya)], dtype=float)

    def kind_at(self, x: Any, y: Any) -> np.ndarray:
        return np.zeros_like(np.atleast_1d(np.asarray(x, dtype=float)))

    def envelope(self, P: np.ndarray, r: float = 5.0, window: int = 3) -> np.ndarray:
        g = self.ground(P[:, 0], P[:, 1])
        return g + 9.5

    def clear(self, P: np.ndarray, r: float = 0.5) -> np.ndarray:
        g = self.ground(P[:, 0], P[:, 1])
        return P[:, 2] - g


def _ease(x: float) -> float:
    u = max(0.0, min(1.0, float(x)))
    return u * u * (3.0 - 2.0 * u)


def plan_world_shot_trajectory(
    shot: Dict[str, Any],
    n_frames: int,
    fps: int,
    field: TerrainField,
    surfaces: List[WalkableSurface],
    actor_heads_fn: Optional[Any] = None,
    aspect: float = 9.0 / 16.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Solve deterministic, kinematically clamped per-frame `(eye, target, lens, focus)` trajectory."""
    wc = dict(shot.get('world_cam') or {})
    mode = str(wc.get('mode') or 'aerial_establish')
    rig_kind = str(wc.get('rig') or ('drone' if mode in ('aerial_establish', 'fly_through') else ('crane' if mode == 'crane_descend' else 'virtual')))
    lens = float(wc.get('lens', 28.0 if mode in ('aerial_establish', 'fly_through', 'crane_descend') else (34.0 if mode in ('bridge_track', 'reverse_angle', 'street_dolly', 'interior_walk') else 44.0)))
    handheld_style = wc.get('handheld')
    handheld_amp = float(wc.get('handheld_amp', 0.35))
    min_clearance = float(wc.get('min_clearance', 2.0))

    n = max(1, int(n_frames))
    P = np.zeros((n, 3), dtype=float)
    L = np.zeros((n, 3), dtype=float)

    eye_a = wc.get('eye_start')
    eye_b = wc.get('eye_end')
    tgt_a = wc.get('target_start')
    tgt_b = wc.get('target_end')
    subj_name = wc.get('subject') or shot.get('subject')

    for i in range(n):
        u = _ease(i / float(max(n - 1, 1)))
        if eye_a is not None and eye_b is not None and tgt_a is not None and tgt_b is not None:
            e = (1.0 - u) * np.asarray(eye_a, float) + u * np.asarray(eye_b, float)
            tg = (1.0 - u) * np.asarray(tgt_a, float) + u * np.asarray(tgt_b, float)
        elif mode == 'aerial_establish':
            e = np.array([-18.0 + 34.0 * u, -42.0 + 14.0 * u, 26.0 - 6.0 * u], dtype=float)
            tg = np.array([0.0, 2.0, 2.5], dtype=float)
        elif mode == 'fly_through':
            ang = math.radians(-115.0 + 55.0 * u)
            rad = 38.0 - 10.0 * u
            e = np.array([math.cos(ang) * rad, math.sin(ang) * rad, 22.0 - 5.0 * u], dtype=float)
            tg = np.array([0.0, 4.0, 3.0], dtype=float)
        elif mode == 'crane_descend':
            subj_pt = np.asarray(actor_heads_fn(i, subj_name), float) if actor_heads_fn else np.array([0.0, 0.0, 5.0])
            e0 = subj_pt + np.array([-16.0, -24.0, 18.0])
            e1 = subj_pt + np.array([-7.5, -13.0, 4.2])
            e = (1.0 - u) * e0 + u * e1
            tg = subj_pt + np.array([0.0, 0.0, -0.4])
        elif mode in ('bridge_track', 'street_dolly'):
            subj_pt = np.asarray(actor_heads_fn(i, subj_name), float) if actor_heads_fn else np.array([0.0, 0.0, 5.0])
            off_a = np.asarray(wc.get('offset_start', [-6.5, -13.5, 3.2]), float)
            off_b = np.asarray(wc.get('offset_end', [6.5, -12.5, 2.8]), float)
            e = subj_pt + (1.0 - u) * off_a + u * off_b
            tg = subj_pt + np.array([0.0, 0.0, -0.4])
        elif mode == 'interior_walk':
            subj_pt = np.asarray(actor_heads_fn(i, subj_name), float) if actor_heads_fn else np.array([0.0, 0.0, 5.0])
            off_a = np.asarray(wc.get('offset_start', [-2.2, -10.5, 1.4]), float)
            off_b = np.asarray(wc.get('offset_end', [1.8, -8.8, 1.2]), float)
            e = subj_pt + (1.0 - u) * off_a + u * off_b
            tg = subj_pt + np.array([0.0, 0.4, -0.3])
        elif mode == 'reverse_angle':
            subj_pt = np.asarray(actor_heads_fn(i, subj_name), float) if actor_heads_fn else np.array([0.0, 0.0, 5.0])
            off = np.asarray(wc.get('offset', [9.5, 11.5, 2.6]), float)
            e = subj_pt + off + np.array([-1.5 * u, -0.8 * u, 0.0])
            tg = subj_pt + np.array([-3.0, -2.0, -0.3])
        else:
            # Front-facing 3/4 portrait framing (`world_mcu` / `world_cu`) derived from the subject's TRUE facing yaw!
            subj_pt = np.asarray(actor_heads_fn(i, subj_name), float) if actor_heads_fn else np.array([0.0, 0.0, 5.0])
            subj_yaw_deg = wc.get('subject_yaw')
            if subj_yaw_deg is None:
                for act in (shot.get('actors') or []):
                    if subj_name and str(act.get('who')) != str(subj_name):
                        continue
                    if act.get('walkTo'):
                        dx_a = float(act['walkTo'][0]) - float(act['at'][0])
                        dy_a = float(act['walkTo'][1]) - float(act['at'][1])
                        if math.hypot(dx_a, dy_a) > 0.05:
                            subj_yaw_deg = math.degrees(math.atan2(dx_a, -dy_a))
                            break
                    subj_yaw_deg = float(act.get('yaw', 0.0))
                    break
            if subj_yaw_deg is None:
                subj_yaw_deg = 0.0
            side_deg = float(wc.get('yaw', 26.0)) + 5.0 * u
            cam_ang = math.radians(float(subj_yaw_deg) + side_deg)
            dist_c = float(wc.get('dist', 5.6 if mode == 'world_cu' else 7.0))
            pitch_dz = float(wc.get('pitch_dz', 0.45))
            e = np.array([
                subj_pt[0] + math.sin(cam_ang) * dist_c,
                subj_pt[1] - math.cos(cam_ang) * dist_c,
                subj_pt[2] + pitch_dz,
            ], dtype=float)
            tg = np.array([subj_pt[0], subj_pt[1], subj_pt[2] - 0.55], dtype=float)
        P[i] = e
        L[i] = tg

    rig_field = _TerrainRigField(field, surfaces)
    notes: List[str] = []
    if rig_kind in sk_rig.RIGS and n >= 2:
        try:
            P_proj, notes = sk_rig.project(P, rig_kind, rig_field)
            if not wc.get('lock_exact_path', False):
                P = P_proj
        except Exception as exc:
            notes.append(f'rig_project_fallback: {exc}')

    if handheld_style and n >= 2:
        try:
            P_h, L_h = sk_rig.handheld(L, P, fps=float(fps), style=str(handheld_style), amp=handheld_amp, seed=seed)
            P, L = P_h, L_h
        except Exception as exc:
            notes.append(f'handheld_skipped: {exc}')

    P, kin_stats = clamp_camera_kinematics(
        P,
        fps=float(fps),
        max_vel=float(wc.get('max_vel', 42.0)),
        max_accel=float(wc.get('max_accel', 110.0)),
    )

    wcfg = field.spec.get('water') or {}
    layout = str(field.spec.get('layout', 'two_biome_valley'))
    w_mode = str(wcfg.get('mode') or ('underwater_canopy' if layout == 'underwater_habitat' else 'river'))
    water_floor_z = float(wcfg.get('water_z', -0.9)) if (wcfg.get('enabled', False) and w_mode != 'underwater_canopy') else -999.0

    clearance_lifts = 0
    for i in range(n):
        gz = max(water_floor_z, sample_walkable_z(P[i, 0], P[i, 1], field, surfaces))
        if P[i, 2] < gz + min_clearance:
            P[i, 2] = gz + min_clearance
            clearance_lifts += 1

    return {
        'mode': mode,
        'intent': str(wc.get('intent') or shot.get('intent') or mode),
        'rig': rig_kind,
        'lens': lens,
        'positions': P,
        'targets': L,
        'notes': notes,
        'clearance_lifts': clearance_lifts,
        'kinematics': kin_stats,
    }


def _bvh_frustum_clear(eye_v: Any, tgt_v: Any, bvh: Any, near_guard: float = 1.85) -> Tuple[bool, Optional[Any]]:
    """Test center sightline AND 4 near-frustum corner rays against static BVH so roofs/walls cannot slice the frame."""
    from mathutils import Vector

    dv = tgt_v - eye_v
    dist = dv.length
    if dist < 0.8:
        return True, None
    fwd = dv.normalized()
    up_ref = Vector((0.0, 0.0, 1.0)) if abs(fwd.z) < 0.95 else Vector((1.0, 0.0, 0.0))
    right = fwd.cross(up_ref).normalized()
    up = right.cross(fwd).normalized()

    # 1. Center sightline from target -> eye
    hit, loc, _nrm, _idx = bvh.ray_cast(tgt_v, -fwd, max(0.1, dist - 0.45))
    if hit is not None and (loc - tgt_v).length < dist - 0.55:
        return False, loc

    # 2. 4 near-frustum corner rays from eye forward (catches chalet roofs/eaves right below/above lens!)
    check_d = min(near_guard, dist * 0.72)
    for sx, sy in ((-0.32, -0.45), (0.32, -0.45), (-0.32, 0.40), (0.32, 0.40)):
        rdir = (fwd + right * sx + up * sy).normalized()
        h2, l2, _, _ = bvh.ray_cast(eye_v, rdir, check_d)
        if h2 is not None and (l2 - eye_v).length < check_d:
            return False, l2
    return True, None


def enforce_bvh_camera_clearance(
    eye: Tuple[float, float, float],
    target: Tuple[float, float, float],
    bvh: Any,
    min_margin: float = 0.85,
) -> Tuple[Tuple[float, float, float], bool]:
    """Check camera eye against inside-mesh parity (+Z) AND multi-ray frustum BVH obstruction."""
    if bvh is None:
        return eye, False
    from mathutils import Vector

    e = Vector(eye)
    t = Vector(target)
    adjusted = False

    if point_inside_mesh_parity((e.x, e.y, e.z), bvh):
        for dz in (2.5, 5.0, 9.0, 14.0):
            cand = Vector((e.x, e.y, e.z + dz))
            if not point_inside_mesh_parity((cand.x, cand.y, cand.z), bvh):
                e = cand
                adjusted = True
                break

    clear, loc = _bvh_frustum_clear(e, t, bvh)
    if not clear:
        dv = t - e
        for dz in (1.8, 3.8, 6.5, 10.0):
            cand = Vector((e.x, e.y, e.z + dz))
            c_ok, _ = _bvh_frustum_clear(cand, t, bvh)
            if c_ok and not point_inside_mesh_parity((cand.x, cand.y, cand.z), bvh):
                return (cand.x, cand.y, cand.z), True
        if loc is not None and dv.length > 1.2:
            safe = loc + dv.normalized() * min_margin
            return (safe.x, safe.y, max(safe.z, e.z + 0.6)), True
    return (e.x, e.y, e.z), adjusted
