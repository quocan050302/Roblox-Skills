"""World-Scale Cinematography & BVH-Safe Camera Solver (R3.A8).

Reuses vendored MIT/CC0 `alexderbin/sketch3d-blender` pure-NumPy camera math
(`kit/vendor/camera_rig/frame.py`, `rig.py`, CC0 `data/shake.json`) combined with
terrain heightfield clearance and Blender BVH obstacle avoidance.

Supports opt-in world-scale camera modes inside `shot['world_cam']`:
  - `aerial_establish`: high sweeping establishing view framing multi-biome river/bridge/village
  - `fly_through`: gliding spline/linear flight path over landscape/islands
  - `crane_descend`: Sketch3D `rig.project(..., 'crane', ...)` descending smoothly to ground/bridge
  - `bridge_track`: tracking actor across bridge/path with Sketch3D CC0 `handheld` micro-motion
  - `reverse_angle`: clean reverse angle keeping opposite climate zone visible in background
  - `world_mcu` / `world_cu`: actor close-up at exact walkable elevation with mobile 9:16 safe framing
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
        # Envelope = ground + clearance above stylized trees/roofs (~9.5 studs)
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
    """Solve deterministic per-frame `(eye, target, lens, focus)` trajectory for a world camera shot."""
    wc = dict(shot.get('world_cam') or {})
    mode = str(wc.get('mode') or 'aerial_establish')
    rig_kind = str(wc.get('rig') or ('drone' if mode in ('aerial_establish', 'fly_through') else ('crane' if mode == 'crane_descend' else 'virtual')))
    lens = float(wc.get('lens', 28.0 if mode in ('aerial_establish', 'fly_through', 'crane_descend') else (34.0 if mode in ('bridge_track', 'reverse_angle') else 46.0)))
    handheld_style = wc.get('handheld')  # e.g. 'the_closeup'
    handheld_amp = float(wc.get('handheld_amp', 0.35))
    min_clearance = float(wc.get('min_clearance', 2.2))

    n = max(1, int(n_frames))
    P = np.zeros((n, 3), dtype=float)
    L = np.zeros((n, 3), dtype=float)

    # Resolve start/end eye and look targets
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
            e = np.array([
                -18.0 + 34.0 * u,
                -42.0 + 14.0 * u,
                26.0 - 6.0 * u,
            ], dtype=float)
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
        elif mode == 'bridge_track':
            subj_pt = np.asarray(actor_heads_fn(i, subj_name), float) if actor_heads_fn else np.array([0.0, 0.0, 5.0])
            off_a = np.asarray(wc.get('offset_start', [-6.5, -13.5, 3.2]), float)
            off_b = np.asarray(wc.get('offset_end', [6.5, -12.5, 2.8]), float)
            e = subj_pt + (1.0 - u) * off_a + u * off_b
            tg = subj_pt + np.array([0.0, 0.0, -0.4])
        elif mode == 'reverse_angle':
            subj_pt = np.asarray(actor_heads_fn(i, subj_name), float) if actor_heads_fn else np.array([0.0, 0.0, 5.0])
            off = np.asarray(wc.get('offset', [9.5, 11.5, 2.6]), float)
            e = subj_pt + off + np.array([-1.5 * u, -0.8 * u, 0.0])
            tg = subj_pt + np.array([-3.0, -2.0, -0.3])
        else:
            # Sketch3D toric-space `frame.place()` for world_mcu / world_cu (adjusted for Roblox -Y facing)
            subj_pt = np.asarray(actor_heads_fn(i, subj_name), float) if actor_heads_fn else np.array([0.0, 0.0, 5.0])
            sz_key = 'close' if mode == 'world_cu' else 'medium'
            placed = sk_frame.place(
                {'pos': [subj_pt[0], subj_pt[1], subj_pt[2] - 4.6], 'h': 5.4, 'yaw': float(wc.get('subject_yaw', 180.0))},
                {'size': sz_key, 'yaw': float(wc.get('yaw', 24.0 + 6.0 * u)), 'pitch': float(wc.get('pitch', 8.0)), 'lens': lens},
                aspect=aspect,
            )
            e = np.asarray(placed['pos'], float)
            tg = np.asarray(placed['look'], float)
            # Guarantee camera stands clear outside stylized Roblox head/torso radius (>= 5.2 studs)
            dv_c = e - subj_pt
            dist_c = float(np.linalg.norm(dv_c))
            if dist_c < 5.2:
                dir_c = dv_c / max(dist_c, 1e-4) if dist_c > 1e-3 else np.array([0.0, -1.0, 0.15])
                e = subj_pt + dir_c * 5.2
        P[i] = e
        L[i] = tg

    # Apply MIT Sketch3D physical camera rig projection (`drone` / `crane` / `dolly` / `virtual`)
    rig_field = _TerrainRigField(field, surfaces)
    notes: List[str] = []
    if rig_kind in sk_rig.RIGS and n >= 2:
        try:
            P_proj, notes = sk_rig.project(P, rig_kind, rig_field)
            # Only apply drone/crane projection if explicit start/end wasn't strictly pinned
            if not wc.get('lock_exact_path', False):
                P = P_proj
        except Exception as exc:
            notes.append(f'rig_project_fallback: {exc}')

    # Optional CC0 Sketch3D handheld motion overlay (scaled to Roblox stud units)
    if handheld_style and n >= 2:
        try:
            P_h, L_h = sk_rig.handheld(L, P, fps=float(fps), style=str(handheld_style), amp=handheld_amp, seed=seed)
            P, L = P_h, L_h
        except Exception as exc:
            notes.append(f'handheld_skipped: {exc}')

    # Strict terrain/walkable minimum clearance clamp (camera NEVER dips below ground/water!)
    water_z = float((field.spec.get('water') or {}).get('water_z', -0.9))
    clearance_lifts = 0
    for i in range(n):
        gz = max(water_z, sample_walkable_z(P[i, 0], P[i, 1], field, surfaces))
        if P[i, 2] < gz + min_clearance:
            P[i, 2] = gz + min_clearance
            clearance_lifts += 1

    return {
        'mode': mode,
        'rig': rig_kind,
        'lens': lens,
        'positions': P,
        'targets': L,
        'notes': notes,
        'clearance_lifts': clearance_lifts,
    }


def enforce_bvh_camera_clearance(
    eye: Tuple[float, float, float],
    target: Tuple[float, float, float],
    bvh: Any,
    min_margin: float = 0.85,
) -> Tuple[Tuple[float, float, float], bool]:
    """Check camera-to-target ray against evaluated Blender world BVH; gently lift if obstructed."""
    if bvh is None:
        return eye, False
    from mathutils import Vector

    e = Vector(eye)
    t = Vector(target)
    dv = t - e
    dist = dv.length
    if dist < 1.0:
        return eye, False
    # Cast from target back toward eye (ignoring small margin right around target actor)
    hit, loc, _norm, _idx = bvh.ray_cast(t, (-dv).normalized(), max(0.1, dist - 0.5))
    if hit is not None and (loc - t).length < dist - 0.6:
        # Try lifting camera smoothly above obstacle along Z
        for dz in (2.0, 4.5, 8.0):
            cand = Vector((e.x, e.y, e.z + dz))
            d2 = t - cand
            h2, l2, _, _ = bvh.ray_cast(t, (-d2).normalized(), max(0.1, d2.length - 0.5))
            if h2 is None or (l2 - t).length >= d2.length - 0.6:
                return (cand.x, cand.y, cand.z), True
        # Fallback: step slightly in front of hit point along target->eye ray
        safe = loc + dv.normalized() * min_margin
        return (safe.x, safe.y, max(safe.z, e.z)), True
    return eye, False
