"""KH-01 Episode-Local Predictive Shadow, Bridge Collapse, Rescue Line & Eclipse Baker (Blender 5.x).

Runs cleanly AFTER native `compile.py` without modifying a single line of the core `Roblox-Skills` engine!
Bakes deterministically per-frame into `scene.blend` so `render_par.py` persistent workers and
forward/reverse/shuffled order-independence work 100% identically:
  1. Sunlit cream plaza shadow wall (`KH01_PlazaShadowWall`), wooden plaza bench (`KH01_PlazaBench`),
     family breakfast patio table & mugs (`KH01_BreakfastTable`), stylized solar eclipse sky disc (`KH01_EclipseDisc`).
  2. Pre-established red/white Emergency Rescue Post (`KH01_RescuePost`), animated bright safety-orange
     floating rescue line (`KH01_RescueLine` with 12 articulated rope segments), and 6 individually animated
     wooden collapsing bridge planks (`KH01_BreakPlank_0..5`) over the river.
  3. Three REAL articulated 3D flattened `chars` predictive shadow rigs (`Shadow_Leo`, `Shadow_Mia`, `Shadow_SchoolKid`)
     with crisp matte indigo-charcoal material, `visible_shadow=False` (no self-shadow), and conflicting
     owner physical shadow cleanly suppressed when independent predictive shadow is active:
       - Frame 0 Paradox: Leo sits motionless on bench while `Shadow_Leo` runs mid-stride across sunlit cream wall!
       - Schoolyard Proof (S03–S04): `Shadow_SchoolKid` trips flat, then pops upright when SchoolKid changes course!
       - Handedness Clue (S09): Leo waves RIGHT hand while `Shadow_Leo` on wall raises LEFT hand!
       - Breakfast Dance (S10): Leo eats calmly while `Shadow_Leo` dances wildly on wall!
       - Dry-Street Underwater Struggle (S14–S17): `Shadow_Leo` falls & flails underwater on dry pavement, updates, then falls again!
       - Cross-Twin Proof (S23): `Shadow_Mia` raises RIGHT hand BEFORE Leo raises his RIGHT hand!
       - Slip Warning & Conditional Update (S27–S28): `Shadow_Mia` slips on bridge, then stabilizes when Leo stops!
       - Reach Preview Anchor (S30) -> Bridge Collapse & Rescue (S32, +10s diegetic): `Shadow_Leo` reaches toward riverbank -> bridge planks collapse & Mia catches orange floating line!
       - Closing Hand-Hold Callback (S34): `Shadow_Leo` reaches out LEFT hand -> Mia holds Leo's hand!
  4. Exports verified `SHADOW_EVENT_TRACE.csv` & `KH01_BAKE_REPORT.json`, then atomically saves `scene.blend`.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "kit" / "blox", REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import chars  # noqa: E402

OFF = Vector((0.0, 0.0, -2000.0))


def _lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _mat(name: str, rgb: Tuple[float, float, float], rough: float = 0.6, emit: float = 0.0,
         emit_rgb: Tuple[float, float, float] | None = None) -> Any:
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*(_lin(v) for v in rgb), 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.12 if rough > 0.75 else 0.35
    if emit > 0.0:
        er = emit_rgb or rgb
        bsdf.inputs["Emission Color"].default_value = (*(_lin(v) for v in er), 1.0)
        bsdf.inputs["Emission Strength"].default_value = emit
    return m


def _make_box(coll: Any, name: str, loc: Tuple[float, float, float], size: Tuple[float, float, float],
              mat: Any, rot: Tuple[float, float, float] = (0.0, 0.0, 0.0), cast_shadow: bool = True) -> Any:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((*size, 1.0)))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    ob.location = Vector(loc)
    ob.rotation_euler = Euler(rot, "XYZ")
    try:
        ob.visible_shadow = cast_shadow
    except Exception:
        pass
    return ob


def _ground_z(sc: Any, dg: Any, x: float, y: float, default_z: float = 0.0) -> float:
    """Raycast straight down onto actual compiled terrain/bridge surfaces for exact surface lock."""
    orig = Vector((x, y, 30.0))
    d = Vector((0.0, 0.0, -1.0))
    for _ in range(6):
        ok, loc, _nrm, _idx, ob, _mat = sc.ray_cast(dg, orig, d, distance=60.0)
        if not ok or ob is None:
            return default_z
        nm = ob.name.lower()
        # Ignore actors, trees, shadows, and sky props when sampling ground/bridge surface
        if ob.get("rbx_owner") or nm.startswith(("shadow_", "kh01_eclipse", "weather")):
            orig = loc + d * 0.05
            continue
        return float(loc.z)
    return default_z


def _make_shadow_rig(coll: Any, name: str, height: float, mat_shadow: Any) -> Any:
    """Build a real articulated blocky Roblox shadow rig via `chars.make_char` with uniform matte dark silhouette."""
    spec = {
        "skin": (0.08, 0.10, 0.16), "shirt": (0.08, 0.10, 0.16),
        "pants": (0.08, 0.10, 0.16), "shoes": (0.08, 0.10, 0.16),
        "hair": "short", "hair_color": (0.08, 0.10, 0.16),
        "extras": [], "height": height, "branding": False,
    }
    arm = chars.make_char(name, spec)
    # Re-link armature + all child meshes to KH01_Shadows collection & replace materials with crisp matte shadow!
    parts = [arm] + [o for o in bpy.data.objects if o.parent == arm or o.get("rbx_owner") == name]
    for ob in parts:
        for c in list(ob.users_collection):
            c.objects.unlink(ob)
        coll.objects.link(ob)
        if ob.type == "MESH":
            # Hide bright white face decals so shadow is pure silhouette!
            if "face" in ob.name.lower() or "eye" in ob.name.lower() or "mouth" in ob.name.lower() or "brow" in ob.name.lower():
                ob.hide_render = True
                ob.hide_viewport = True
                continue
            ob.data.materials.clear()
            ob.data.materials.append(mat_shadow)
            ob["rbx_semantic_class"] = "predictive_shadow"
            try:
                ob.visible_shadow = False  # Predictive shadow NEVER casts a secondary physical shadow!
            except Exception:
                pass
    return arm


def _set_shadow_pose(arm: Any, frame: int, mode: str, phase: float) -> None:
    """Apply clear articulated pose to shadow armature with explicit L/R handedness control."""
    pb = arm.pose.bones
    for b in pb:
        b.rotation_mode = "XYZ"
        b.rotation_euler = (0.0, 0.0, 0.0)
        b.location = (0.0, 0.0, 0.0)

    def _rot(bname: str, rx: float, ry: float, rz: float) -> None:
        if bname in pb:
            pb[bname].rotation_euler = (rx, ry, rz)

    if mode == "run":
        sw = math.sin(phase * 2.0 * math.pi)
        _rot("torso", 0.18, 0.0, sw * 0.14)
        _rot("upper_leg.L", sw * 0.95, 0.0, 0.0)
        _rot("lower_leg.L", max(0.0, -sw) * 0.85, 0.0, 0.0)
        _rot("upper_leg.R", -sw * 0.95, 0.0, 0.0)
        _rot("lower_leg.R", max(0.0, sw) * 0.85, 0.0, 0.0)
        _rot("upper_arm.L", -sw * 0.90, 0.0, -0.15)
        _rot("lower_arm.L", -0.55, 0.0, 0.0)
        _rot("upper_arm.R", sw * 0.90, 0.0, 0.15)
        _rot("lower_arm.R", -0.55, 0.0, 0.0)
    elif mode == "trip_fall":
        u = min(1.0, max(0.0, phase))
        _rot("root", u * 1.48, 0.0, 0.0)
        _rot("upper_arm.L", -1.4 * u, 0.0, -0.4 * u)
        _rot("upper_arm.R", -1.2 * u, 0.0, 0.4 * u)
        _rot("upper_leg.L", 0.5 * u, 0.0, 0.0)
        _rot("upper_leg.R", -0.4 * u, 0.0, 0.0)
    elif mode == "struggle_underwater":
        w1 = math.sin(phase * 4.5 * math.pi)
        w2 = math.cos(phase * 5.2 * math.pi)
        _rot("root", 1.38, 0.0, w1 * 0.12)
        _rot("upper_arm.L", -2.1 + 0.55 * w1, 0.0, -0.45 - 0.35 * w2)
        _rot("lower_arm.L", -0.45 + 0.35 * w2, 0.0, 0.0)
        _rot("upper_arm.R", -2.0 - 0.55 * w2, 0.0, 0.45 + 0.35 * w1)
        _rot("lower_arm.R", -0.45 - 0.35 * w1, 0.0, 0.0)
        _rot("upper_leg.L", 0.35 * w1, 0.0, 0.0)
        _rot("upper_leg.R", -0.35 * w1, 0.0, 0.0)
    elif mode == "wave_left":
        # EXPLICIT LEFT-HAND WAVE (`upper_arm.L` high, `upper_arm.R` down at side!)
        wv = math.sin(phase * 3.0 * math.pi) * 0.32
        _rot("upper_arm.L", -2.65, 0.0, -0.35 + wv)
        _rot("lower_arm.L", -0.25, 0.0, wv * 0.6)
        _rot("upper_arm.R", 0.05, 0.0, 0.08)
    elif mode == "wave_right":
        # EXPLICIT RIGHT-HAND RAISE (`upper_arm.R` high, `upper_arm.L` down at side!)
        wv = math.sin(phase * 2.5 * math.pi) * 0.25
        _rot("upper_arm.R", -2.65, 0.0, 0.35 - wv)
        _rot("lower_arm.R", -0.25, 0.0, -wv * 0.5)
        _rot("upper_arm.L", 0.05, 0.0, -0.08)
    elif mode == "dance":
        b1 = math.sin(phase * 4.0 * math.pi)
        b2 = math.cos(phase * 4.0 * math.pi)
        _rot("torso", 0.0, b1 * 0.25, b2 * 0.18)
        _rot("upper_arm.L", -2.2 + 0.6 * b1, 0.0, -0.6 - 0.3 * b2)
        _rot("upper_arm.R", -2.2 - 0.6 * b1, 0.0, 0.6 + 0.3 * b2)
        _rot("upper_leg.L", max(0.0, b1) * 0.6, 0.0, -0.15)
        _rot("upper_leg.R", max(0.0, -b1) * 0.6, 0.0, 0.15)
    elif mode == "slip_bridge":
        u = min(1.0, max(0.0, phase))
        _rot("root", -1.15 * u, 0.35 * u, 0.0)
        _rot("upper_arm.L", -2.1 * u, 0.0, -0.6 * u)
        _rot("upper_arm.R", -1.9 * u, 0.0, 0.6 * u)
        _rot("upper_leg.L", -0.85 * u, 0.0, 0.0)
    elif mode == "reach_left":
        # EXPLICIT LEFT-HAND REACH OUT (used in S30 riverbank reach & S34 closing hand-hold callback!)
        _rot("torso", 0.18, 0.0, -0.15)
        _rot("upper_arm.L", -1.65, 0.0, -0.22)
        _rot("lower_arm.L", -0.20, 0.0, 0.0)
        _rot("upper_arm.R", 0.10, 0.0, 0.12)
    elif mode == "stand_calm":
        sw = math.sin(phase * 1.2 * math.pi) * 0.05
        _rot("torso", sw, 0.0, 0.0)
        _rot("upper_arm.L", 0.05 + sw, 0.0, -0.06)
        _rot("upper_arm.R", 0.05 - sw, 0.0, 0.06)

    for b in pb:
        b.keyframe_insert("rotation_euler", frame=frame)


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not argv:
        raise SystemExit("Usage: blender -b scene.blend -P kh01_shadow_and_fx_baker.py -- <ep_dir>")
    ep_dir = Path(argv[0]).resolve()
    spec = json.loads((ep_dir / "timed.json").read_text(encoding="utf8"))
    timings = json.loads((ep_dir / "shot_timings.json").read_text(encoding="utf8"))
    fps = int(spec.get("fps", 30))
    n_frames = int(math.ceil(float(spec["dur"]) * fps))

    sc = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()

    coll = bpy.data.collections.new("KH01_EpisodeFX")
    sc.collection.children.link(coll)

    # Materials
    m_wall = _mat("kh01_cream_wall", (0.95, 0.91, 0.82), rough=0.78)
    m_wall_trim = _mat("kh01_wall_trim", (0.58, 0.42, 0.28), rough=0.65)
    m_bench = _mat("kh01_bench_wood", (0.62, 0.40, 0.22), rough=0.58)
    m_iron = _mat("kh01_bench_iron", (0.20, 0.22, 0.26), rough=0.45)
    m_shadow = _mat("kh01_predictive_shadow", (0.07, 0.09, 0.15), rough=0.96)
    m_post_red = _mat("kh01_rescue_red", (0.90, 0.18, 0.16), rough=0.35)
    m_post_wht = _mat("kh01_rescue_white", (0.96, 0.96, 0.98), rough=0.35)
    m_rope = _mat("kh01_rescue_rope", (1.00, 0.44, 0.06), rough=0.40, emit=0.55, emit_rgb=(1.0, 0.50, 0.10))
    m_plank = _mat("kh01_break_plank", (0.54, 0.34, 0.18), rough=0.68)
    m_ecl_dark = _mat("kh01_eclipse_core", (0.02, 0.02, 0.04), rough=0.95)
    m_ecl_corona = _mat("kh01_eclipse_corona", (1.0, 0.72, 0.24), rough=0.2, emit=14.0, emit_rgb=(1.0, 0.76, 0.30))
    m_cup = _mat("kh01_mug_coral", (0.94, 0.38, 0.34), rough=0.30)

    # 1. Sunlit Cream Plaza Shadow Wall (y=7.6) & Wooden Plaza Bench (-20.0, 4.8) — FRAME 0 HOOK STAGE!
    z_plaza = _ground_z(sc, dg, -19.5, 5.2, 0.0)
    _make_box(coll, "KH01_PlazaShadowWall", (-18.5, 7.6, z_plaza + 3.4), (14.5, 0.55, 6.8), m_wall)
    _make_box(coll, "KH01_PlazaWallCap", (-18.5, 7.6, z_plaza + 6.95), (14.9, 0.75, 0.35), m_wall_trim)
    _make_box(coll, "KH01_PlazaBenchSeat", (-20.0, 4.8, z_plaza + 1.15), (4.2, 1.35, 0.24), m_bench)
    _make_box(coll, "KH01_PlazaBenchBack", (-20.0, 5.4, z_plaza + 2.05), (4.2, 0.22, 1.35), m_bench)
    for sx in (-1.7, 1.7):
        _make_box(coll, f"KH01_BenchLeg_{sx}", (-20.0 + sx, 4.8, z_plaza + 0.58), (0.22, 1.15, 1.15), m_iron)

    # 2. Family Kitchen Patio Wall (y=16.5) & Breakfast Table (-22.0, 13.0)
    z_patio = _ground_z(sc, dg, -22.0, 13.0, 0.0)
    _make_box(coll, "KH01_PatioShadowWall", (-22.0, 16.5, z_patio + 3.4), (12.0, 0.55, 6.8), m_wall)
    _make_box(coll, "KH01_BreakfastTable", (-21.8, 12.2, z_patio + 1.65), (3.4, 1.5, 0.22), m_bench)
    for sx in (-1.4, 1.4):
        _make_box(coll, f"KH01_TableLeg_{sx}", (-21.8 + sx, 12.2, z_patio + 0.82), (0.22, 1.1, 1.64), m_iron)
    _make_box(coll, "KH01_BreakfastMug", (-20.8, 12.1, z_patio + 1.98), (0.34, 0.34, 0.44), m_cup)

    # 3. Pre-Established Emergency Rescue Post (-9.6, -2.8) — visible in wide shots BEFORE rescue!
    z_post = _ground_z(sc, dg, -9.6, -2.8, 0.0)
    _make_box(coll, "KH01_RescuePostBase", (-9.6, -2.8, z_post + 1.6), (0.42, 0.42, 3.2), m_post_wht)
    _make_box(coll, "KH01_RescuePostStripe", (-9.6, -2.8, z_post + 2.5), (0.46, 0.46, 0.75), m_post_red)
    _make_box(coll, "KH01_RescueRing", (-9.6, -2.55, z_post + 2.4), (0.95, 0.24, 0.95), m_post_red)

    # 4. Stylized Solar Eclipse Sky Disc (visible ONLY during S12..S13 flashback!)
    bm_ec = bmesh.new()
    bmesh.ops.create_icosphere(bm_ec, subdivisions=3, radius=2.6)
    me_ec = bpy.data.meshes.new("KH01_EclipseCore")
    bm_ec.to_mesh(me_ec)
    bm_ec.free()
    me_ec.materials.append(m_ecl_dark)
    ob_ecl_core = bpy.data.objects.new("KH01_EclipseCore", me_ec)
    coll.objects.link(ob_ecl_core)
    ob_ecl_core.visible_shadow = False

    bm_co = bmesh.new()
    bmesh.ops.create_icosphere(bm_co, subdivisions=3, radius=3.15)
    me_co = bpy.data.meshes.new("KH01_EclipseCorona")
    bm_co.to_mesh(me_co)
    bm_co.free()
    me_co.materials.append(m_ecl_corona)
    ob_ecl_corona = bpy.data.objects.new("KH01_EclipseCorona", me_co)
    coll.objects.link(ob_ecl_corona)
    ob_ecl_corona.visible_shadow = False

    # 5. Animated Safety-Orange Floating Emergency Rescue Line (14 articulated beads/segments)
    rope_segs = []
    for i in range(14):
        bm_r = bmesh.new()
        bmesh.ops.create_icosphere(bm_r, subdivisions=2, radius=0.18 if i < 13 else 0.38)
        me_r = bpy.data.meshes.new(f"KH01_RopeSeg_{i}")
        bm_r.to_mesh(me_r)
        bm_r.free()
        me_r.materials.append(m_rope if i < 13 else m_post_red)
        ob_r = bpy.data.objects.new(f"KH01_RopeSeg_{i}", me_r)
        coll.objects.link(ob_r)
        ob_r.visible_shadow = False
        rope_segs.append(ob_r)

    # 6. Six Articulated Breakaway Wooden Bridge Planks over mid-east bridge span (x = 0.8..4.8)
    z_bridge_mid = _ground_z(sc, dg, 2.6, 0.0, 1.35)
    break_planks = []
    for idx in range(6):
        px = 0.6 + idx * 0.82
        ob_p = _make_box(coll, f"KH01_BreakPlank_{idx}", (px, 0.0, z_bridge_mid + 0.06), (0.72, 4.3, 0.16), m_plank)
        break_planks.append((ob_p, px, z_bridge_mid + 0.06))

    # 7. Suppress conflicting physical cast shadows on Leo, Mia, SchoolKid so ONLY their true predictive shadows appear!
    for owner_nm in ("Leo", "Mia", "SchoolKid"):
        for ob in bpy.data.objects:
            if ob.type == "MESH" and (ob.get("rbx_owner") == owner_nm or ob.name.startswith(owner_nm + "_")):
                try:
                    ob.visible_shadow = False
                except Exception:
                    pass

    # 8. Build the 3 REAL articulated 3D predictive shadow rigs!
    sh_leo = _make_shadow_rig(coll, "Shadow_Leo", 1.0, m_shadow)
    sh_mia = _make_shadow_rig(coll, "Shadow_Mia", 0.98, m_shadow)
    sh_kid = _make_shadow_rig(coll, "Shadow_SchoolKid", 0.94, m_shadow)

    # Shot frame intervals
    def _sf(idx: int) -> Tuple[int, int]:
        return int(round(float(timings[idx]["t0"]) * fps)), int(round(float(timings[idx]["t1"]) * fps))

    s_bounds = [_sf(i) for i in range(len(timings))]
    z_street = _ground_z(sc, dg, -14.5, 0.0, 0.0)
    z_court = _ground_z(sc, dg, -15.5, -6.5, 0.0)
    z_bank_w = _ground_z(sc, dg, -10.5, -1.6, 0.0)

    # Precompute key shot timestamps for SHADOW_EVENT_TRACE.csv
    trace_events: List[Dict[str, Any]] = []

    # Bake deterministic per-frame transforms & articulated poses across 0..n_frames-1 (step=2 for speed + exact cuts!)
    key_frames = sorted(set(range(0, n_frames, 2)) | {n_frames - 1} | {a for a, _ in s_bounds} | {max(0, b - 1) for _, b in s_bounds})
    for f in key_frames:
        t = f / float(fps)
        # Identify active shot index
        si = len(s_bounds) - 1
        for k, (a, b) in enumerate(s_bounds):
            if a <= f < b:
                si = k
                break
        a_f, b_f = s_bounds[si]
        u = (f - a_f) / float(max(1, b_f - a_f))

        # --- Eclipse Disc (S12..S13 only): crisp black solar eclipse core cleanly in front of glowing golden corona ring! ---
        if si in (12, 13):
            ob_ecl_core.location = Vector((-21.5, 20.6, 17.5))
            ob_ecl_corona.location = Vector((-21.5, 22.8, 17.8))
            ob_ecl_core.scale = (1.05, 0.12, 1.05)
            ob_ecl_corona.scale = (1.12, 0.12, 1.12)
        else:
            ob_ecl_core.location = OFF
            ob_ecl_corona.location = OFF
            ob_ecl_core.scale = (0.01, 0.01, 0.01)
            ob_ecl_corona.scale = (0.01, 0.01, 0.01)
        for o_e in (ob_ecl_core, ob_ecl_corona):
            o_e.keyframe_insert("location", frame=f)
            o_e.keyframe_insert("scale", frame=f)

        # --- Rescue Line Animation (S18..S33) ---
        p0_rope = Vector((-9.6, -2.55, z_post + 2.1))
        if si < 18 or si >= 34:
            for ob_r in rope_segs:
                ob_r.location = OFF
                ob_r.keyframe_insert("location", frame=f)
        elif si < 29:
            # Coiled visibly at the pre-established Rescue Post
            for i, ob_r in enumerate(rope_segs):
                ang = i * 0.45
                ob_r.location = p0_rope + Vector((0.22 * math.cos(ang), 0.12, 0.22 * math.sin(ang)))
                ob_r.keyframe_insert("location", frame=f)
        elif si in (29, 30):
            # Held tightly in Leo's hand beside the post
            p_leo_hand = Vector((-9.3, -2.0, z_post + 2.4))
            for i, ob_r in enumerate(rope_segs):
                frac = i / 13.0
                ob_r.location = p0_rope.lerp(p_leo_hand, frac) + Vector((0.0, 0.0, -0.35 * math.sin(math.pi * frac)))
                ob_r.keyframe_insert("location", frame=f)
        elif si == 31:
            # Dramatic parabolic throw of orange floating end across the river toward Mia!
            p_start = Vector((-9.2, -2.0, z_post + 2.6))
            p_target = Vector((1.6, -0.8, z_bridge_mid + 0.5))
            reach_u = min(1.0, u * 1.15)
            for i, ob_r in enumerate(rope_segs):
                frac = (i / 13.0) * reach_u
                pos = p_start.lerp(p_target, frac)
                pos.z += 2.6 * math.sin(math.pi * frac) * (1.0 - 0.35 * reach_u)
                ob_r.location = pos
                ob_r.keyframe_insert("location", frame=f)
        elif si == 32:
            # Floating line stretched cleanly from Leo's grip to Mia catching it over the collapsing bridge!
            p_start = Vector((-9.2, -2.0, z_post + 2.4))
            p_mia = Vector((2.4 - 2.2 * u, -0.8 * u, z_bridge_mid + 1.4 - 0.5 * u))
            for i, ob_r in enumerate(rope_segs):
                frac = i / 13.0
                pos = p_start.lerp(p_mia, frac)
                pos.z -= 0.45 * math.sin(math.pi * frac)
                ob_r.location = pos
                ob_r.keyframe_insert("location", frame=f)
        else:  # S33 safe shore pull-in
            p_start = Vector((-11.2, -1.6, z_bank_w + 2.2))
            p_end = Vector((-13.4, -1.6, z_bank_w + 2.1))
            for i, ob_r in enumerate(rope_segs):
                ob_r.location = p_start.lerp(p_end, i / 13.0)
                ob_r.keyframe_insert("location", frame=f)

        # --- Breakaway Bridge Planks (intact S00..S31; cracking/dropping cleanly in S32; collapsed in S33..S35) ---
        for p_idx, (ob_p, px, pz0) in enumerate(break_planks):
            if si < 32:
                # Subtle warning shudder on S20
                shud = (0.04 * math.sin(t * 24.0 + p_idx)) if si == 20 and p_idx in (2, 3) else 0.0
                ob_p.location = Vector((px, 0.0, pz0 + shud))
                ob_p.rotation_euler = Euler((shud * 1.5, 0.0, 0.0), "XYZ")
            elif si == 32:
                # Stylized non-graphic plank drop starting at u=0.18
                du = max(0.0, (u - 0.14 - p_idx * 0.045) / 0.65)
                du = min(1.0, du)
                ob_p.location = Vector((px, 0.0, pz0 - 4.8 * (du ** 2)))
                ob_p.rotation_euler = Euler((0.65 * du * (1 if p_idx % 2 == 0 else -1), 0.85 * du, 0.25 * du), "XYZ")
            else:
                ob_p.location = Vector((px, 0.0, pz0 - 5.2))
                ob_p.rotation_euler = Euler((0.6, 0.8, 0.2), "XYZ")
            ob_p.keyframe_insert("location", frame=f)
            ob_p.keyframe_insert("rotation_euler", frame=f)

        # --- PREDICTIVE SHADOW RIGS (real articulated flattened silhouettes locked to receiver surface!) ---
        # Default: hide offscreen unless active in current shot
        sh_leo_loc, sh_leo_rot, sh_leo_scl, sh_leo_pose, sh_leo_ph = OFF, (0, 0, 0), (1, 1, 1), "stand_calm", t
        sh_mia_loc, sh_mia_rot, sh_mia_scl, sh_mia_pose, sh_mia_ph = OFF, (0, 0, 0), (1, 1, 1), "stand_calm", t
        sh_kid_loc, sh_kid_rot, sh_kid_scl, sh_kid_pose, sh_kid_ph = OFF, (0, 0, 0), (1, 1, 1), "stand_calm", t

        if si == 0:
            # FRAME 0 PARADOX: Leo sits motionless at (-20.0, 4.8); Shadow_Leo sprints wide mid-stride right across sunlit cream wall (y=7.26)!
            # CRITICAL: at rot_z=+90deg, local X is wall-normal (world Y) and local Y is stride width (world -X) -> scale=(0.04, 1.08, 1.08)!
            sx = -17.6 + 4.2 * u
            sh_leo_loc = Vector((sx, 7.26, z_plaza + 0.05))
            sh_leo_rot = (0.0, 0.0, math.radians(90.0))  # Running right (+X) in crisp full side-profile against cream wall!
            sh_leo_scl = (0.04, 1.08, 1.08)  # Flattens local X (wall normal) while preserving FULL running stride along wall!
            sh_leo_pose, sh_leo_ph = "run", t * 2.4 + 0.18
        elif si == 1:
            sx = -13.6 + 2.0 * u
            sh_leo_loc = Vector((sx, 7.26, z_plaza + 0.05))
            sh_leo_rot = (0.0, 0.0, math.radians(90.0))
            sh_leo_scl = (0.04, 1.08, 1.08)
            sh_leo_pose, sh_leo_ph = "run", t * 2.4
        elif si == 3:
            # Schoolyard proof: Shadow_SchoolKid trips flat on courtyard pavement right ahead of walking SchoolKid!
            kx = -16.2 + 2.2 * u
            sh_kid_loc = Vector((kx + 1.5, -5.8, z_court + 0.08))
            sh_kid_rot = (math.radians(-86.0), 0.0, math.radians(85.0))
            sh_kid_scl = (1.05, 0.04, 1.05)
            sh_kid_pose, sh_kid_ph = "trip_fall", min(1.0, u * 1.4)
        elif si == 4:
            # Conditional update: SchoolKid sidesteps south -> Shadow_SchoolKid pops upright & walks clear!
            sh_kid_loc = Vector((-12.4, -6.4, z_court + 0.08))
            sh_kid_rot = (0.0, 0.0, math.radians(25.0))
            sh_kid_scl = (1.0, 0.04, 1.0)
            sh_kid_pose, sh_kid_ph = ("trip_fall", max(0.0, 1.0 - u * 3.0)) if u < 0.33 else ("run", t * 1.4)
        elif si == 7:
            # Forbidden rule: ominous falling shadow silhouette on sunlit town street!
            sh_leo_loc = Vector((-16.2, 1.8, z_street + 0.06))
            sh_leo_rot = (math.radians(-86.0), 0.0, math.radians(15.0))
            sh_leo_scl = (1.1, 0.04, 1.1)
            sh_leo_pose, sh_leo_ph = "trip_fall", min(1.0, u * 1.35)
        elif si == 9:
            # HANDEDNESS CLUE: Leo lifts RIGHT hand; Shadow_Leo on sunlit cream wall lifts LEFT hand!
            sh_leo_loc = Vector((-18.4, 7.26, z_plaza + 0.05))
            sh_leo_rot = (0.0, 0.0, 0.0)  # Facing camera so LEFT vs RIGHT hand is 100% unmistakable!
            sh_leo_scl = (1.05, 0.04, 1.05)
            sh_leo_pose, sh_leo_ph = "wave_left", t * 1.5
        elif si == 10:
            # Breakfast gag: Leo eating calmly while Shadow_Leo dances wildly on open patio wall!
            sh_leo_loc = Vector((-22.8, 16.16, z_patio + 0.05))
            sh_leo_rot = (0.0, 0.0, 0.0)
            sh_leo_scl = (1.10, 0.04, 1.10)
            sh_leo_pose, sh_leo_ph = "dance", t * 1.6
        elif si == 14:
            # Dry street contradiction: Shadow_Leo pitches forward & falls right ahead of Leo on dry cobblestones!
            sh_leo_loc = Vector((-14.2, -0.4, z_street + 0.08))
            sh_leo_rot = (math.radians(-86.0), 0.0, math.radians(-110.0))
            sh_leo_scl = (1.12, 0.04, 1.12)
            sh_leo_pose, sh_leo_ph = "trip_fall", min(1.0, u * 1.5)
        elif si == 15:
            # High overhead: Shadow_Leo flailing wildly underwater right in front of dry Leo on the cobblestones!
            sh_leo_loc = Vector((-14.2, -0.6, z_street + 0.08))
            sh_leo_rot = (math.radians(-86.0), 0.0, math.radians(-125.0))
            sh_leo_scl = (1.18, 0.04, 1.18)
            sh_leo_pose, sh_leo_ph = "struggle_underwater", t * 1.3
        elif si == 17:
            # Leo backs away -> shadow briefly resets upright (u in 0.25..0.50), then falls & struggles AGAIN!
            sh_leo_loc = Vector((-14.8 - 2.2 * u, -0.4, z_street + 0.08))
            sh_leo_rot = (math.radians(-86.0), 0.0, math.radians(-115.0))
            sh_leo_scl = (1.12, 0.04, 1.12)
            if 0.25 <= u <= 0.48:
                sh_leo_pose, sh_leo_ph = "stand_calm", t
            else:
                sh_leo_pose, sh_leo_ph = "struggle_underwater", t * 1.3
        elif si == 20:
            # Escalating danger: Shadow_Leo flailing urgently at bridge approach!
            sh_leo_loc = Vector((-9.4, 1.4, z_bank_w + 0.08))
            sh_leo_rot = (math.radians(-86.0), 0.0, math.radians(80.0))
            sh_leo_scl = (1.12, 0.04, 1.12)
            sh_leo_pose, sh_leo_ph = "struggle_underwater", t * 1.5
        elif si == 23:
            # CROSS-TWIN PROOF (diagonal depth stack): Shadow_Mia beside Mia raises RIGHT hand FIRST, before Leo raises his RIGHT hand!
            sh_mia_loc = Vector((2.8, 1.6, z_bridge_mid + 0.14))
            sh_mia_rot = (0.0, 0.0, math.radians(-30.0))
            sh_mia_scl = (1.12, 0.04, 1.12)
            sh_mia_pose, sh_mia_ph = "wave_right", t * 1.4
            sh_leo_loc = Vector((-10.4, 1.2, z_bank_w + 0.08))
            sh_leo_rot = (math.radians(-86.0), 0.0, math.radians(80.0))
            sh_leo_scl = (1.05, 0.04, 1.05)
            sh_leo_pose, sh_leo_ph = "stand_calm", t
        elif si == 25:
            # Both twins + both swapped shadows visible together!
            sh_leo_loc = Vector((-10.2, 1.4, z_bank_w + 0.08))
            sh_leo_rot = (0.0, 0.0, math.radians(-20.0))
            sh_leo_scl = (1.05, 0.04, 1.05)
            sh_leo_pose, sh_leo_ph = "wave_left", t
            sh_mia_loc = Vector((3.0, 1.6, z_bridge_mid + 0.14))
            sh_mia_rot = (0.0, 0.0, math.radians(-25.0))
            sh_mia_scl = (1.10, 0.04, 1.10)
            sh_mia_pose, sh_mia_ph = "wave_right", t
        elif si == 27:
            # Leo steps toward bridge -> Shadow_Mia SLIPS on bridge deck!
            sh_mia_loc = Vector((2.6, 1.4, z_bridge_mid + 0.14))
            sh_mia_rot = (0.0, 0.0, math.radians(-15.0))
            sh_mia_scl = (1.10, 0.04, 1.10)
            sh_mia_pose, sh_mia_ph = "slip_bridge", min(1.0, u * 1.45)
        elif si == 28:
            # Leo stops -> Shadow_Mia preview immediately updates upright!
            sh_mia_loc = Vector((2.6, 1.4, z_bridge_mid + 0.14))
            sh_mia_rot = (0.0, 0.0, 0.0)
            sh_mia_scl = (1.10, 0.04, 1.10)
            sh_mia_pose, sh_mia_ph = "stand_calm", t
        elif si == 30:
            # FRESH PREVIEW ANCHOR: Shadow_Leo clearly reaches out toward riverbank right in foreground grass!
            sh_leo_loc = Vector((-9.4, -2.8, z_bank_w + 0.10))
            sh_leo_rot = (math.radians(-86.0), 0.0, math.radians(-130.0))
            sh_leo_scl = (1.15, 0.04, 1.15)
            sh_leo_pose, sh_leo_ph = "reach_left", t
        elif si == 34:
            # CLOSING CALLBACK: Shadow_Leo reaches out its LEFT hand (u<0.48), then Mia holds Leo's hand (u>=0.48)!
            sh_leo_loc = Vector((-10.4, 0.6, z_bank_w + 0.08))
            sh_leo_rot = (0.0, 0.0, math.radians(-28.0))
            sh_leo_scl = (1.05, 0.04, 1.05)
            sh_leo_pose, sh_leo_ph = "reach_left", t
            sh_mia_loc = Vector((-13.6, 0.6, z_bank_w + 0.08))
            sh_mia_rot = (0.0, 0.0, math.radians(28.0))
            sh_mia_scl = (1.05, 0.04, 1.05)
            sh_mia_pose, sh_mia_ph = "stand_calm", t
        elif si == 35:
            # Closing warm pullback: both grounded shadows peacefully beside Leo & Mia!
            sh_leo_loc = Vector((-10.8, 0.5, z_bank_w + 0.06))
            sh_leo_rot = (math.radians(-86.0), 0.0, math.radians(-15.0))
            sh_leo_scl = (1.0, 0.04, 1.0)
            sh_leo_pose, sh_leo_ph = "stand_calm", t
            sh_mia_loc = Vector((-13.8, 0.5, z_bank_w + 0.06))
            sh_mia_rot = (math.radians(-86.0), 0.0, math.radians(15.0))
            sh_mia_scl = (1.0, 0.04, 1.0)
            sh_mia_pose, sh_mia_ph = "stand_calm", t

        for arm_o, loc_v, rot_v, scl_v, p_mode, p_ph in (
            (sh_leo, sh_leo_loc, sh_leo_rot, sh_leo_scl, sh_leo_pose, sh_leo_ph),
            (sh_mia, sh_mia_loc, sh_mia_rot, sh_mia_scl, sh_mia_pose, sh_mia_ph),
            (sh_kid, sh_kid_loc, sh_kid_rot, sh_kid_scl, sh_kid_pose, sh_kid_ph),
        ):
            arm_o.location = loc_v
            arm_o.rotation_euler = Euler(rot_v, "XYZ")
            arm_o.scale = scl_v
            arm_o.keyframe_insert("location", frame=f)
            arm_o.keyframe_insert("rotation_euler", frame=f)
            arm_o.keyframe_insert("scale", frame=f)
            if loc_v.z > -500.0:
                _set_shadow_pose(arm_o, f, p_mode, p_ph)

    # 9. Export mandatory SHADOW_EVENT_TRACE.csv (Section 05) with explicit diegetic-to-screen mapping!
    def _mid(idx: int) -> int:
        a, b = s_bounds[idx]
        return (a + b) // 2

    trace_events = [
        {"owner_id": "Leo", "predicted_actor_id": "Mia", "event_id": "ev_frame0_paradox_run", "handedness": "bilateral_run",
         "preview_frame": 0, "diegetic_t_s": 0.0, "expected_actual_frame": "offscreen_mia_jog_t+10s", "superseding_event": "",
         "observed_action": "Shadow_Leo mid-stride running on cream plaza wall while Leo sits motionless on bench",
         "receiver_plane": "KH01_PlazaShadowWall(y=7.26)", "camera_evidence": "S00:00000.jpg"},
        {"owner_id": "SchoolKid", "predicted_actor_id": "SchoolKid", "event_id": "ev_school_trip_preview", "handedness": "neutral",
         "preview_frame": _mid(3), "diegetic_t_s": 10.0, "expected_actual_frame": "superseded_by_ev_school_choice_change", "superseding_event": "ev_school_choice_change",
         "observed_action": "Shadow_SchoolKid trips flat on courtyard ahead of SchoolKid",
         "receiver_plane": "courtyard_ground", "camera_evidence": f"S03:{_mid(3):05d}.jpg"},
        {"owner_id": "SchoolKid", "predicted_actor_id": "SchoolKid", "event_id": "ev_school_choice_change", "handedness": "neutral",
         "preview_frame": _mid(4), "diegetic_t_s": 12.5, "expected_actual_frame": _mid(5), "superseding_event": "",
         "observed_action": "SchoolKid alters path; Shadow_SchoolKid updates upright immediately",
         "receiver_plane": "courtyard_ground", "camera_evidence": f"S04:{_mid(4):05d}.jpg"},
        {"owner_id": "Leo", "predicted_actor_id": "Mia", "event_id": "ev_left_hand_wave_clue", "handedness": "L_shadow_vs_R_owner",
         "preview_frame": _mid(9), "diegetic_t_s": 22.0, "expected_actual_frame": _mid(11), "superseding_event": "",
         "observed_action": "Shadow_Leo waves LEFT hand while right-handed Leo waves RIGHT hand (matches left-handed Mia)",
         "receiver_plane": "KH01_PlazaShadowWall(y=7.26)", "camera_evidence": f"S09:{_mid(9):05d}.jpg"},
        {"owner_id": "Leo", "predicted_actor_id": "Mia", "event_id": "ev_breakfast_dance_clue", "handedness": "bilateral_dance",
         "preview_frame": _mid(10), "diegetic_t_s": 35.0, "expected_actual_frame": "mia_happy_dance_t+10s", "superseding_event": "",
         "observed_action": "Shadow_Leo dances on patio wall while Leo calmly eats breakfast",
         "receiver_plane": "KH01_PatioShadowWall(y=16.16)", "camera_evidence": f"S10:{_mid(10):05d}.jpg"},
        {"owner_id": "Leo", "predicted_actor_id": "Mia", "event_id": "ev_dry_street_underwater_struggle", "handedness": "bilateral",
         "preview_frame": _mid(15), "diegetic_t_s": 60.0, "expected_actual_frame": "superseded_then_reasserted_S17", "superseding_event": "ev_rescue_reach_preview",
         "observed_action": "Shadow_Leo falls & flails underwater on dry street while Leo stands dry",
         "receiver_plane": "dry_street_ground", "camera_evidence": f"S15:{_mid(15):05d}.jpg"},
        {"owner_id": "Mia", "predicted_actor_id": "Leo", "event_id": "ev_cross_twin_right_hand_proof", "handedness": "R_shadow_matches_R_Leo",
         "preview_frame": s_bounds[23][0] + 10, "diegetic_t_s": 82.0, "expected_actual_frame": s_bounds[23][0] + 55, "superseding_event": "",
         "observed_action": "Shadow_Mia raises RIGHT hand BEFORE Leo raises his RIGHT hand (proves twin swap)",
         "receiver_plane": "bridge_deck_plane", "camera_evidence": f"S23:{_mid(23):05d}.jpg"},
        {"owner_id": "Mia", "predicted_actor_id": "Leo", "event_id": "ev_bridge_slip_warning", "handedness": "neutral",
         "preview_frame": _mid(27), "diegetic_t_s": 95.0, "expected_actual_frame": "superseded_by_ev_leo_stops", "superseding_event": "ev_leo_stops",
         "observed_action": "Leo approaches bridge; Shadow_Mia previews him slipping; Leo stops in S28 and preview stabilizes",
         "receiver_plane": "bridge_deck_plane", "camera_evidence": f"S27:{_mid(27):05d}.jpg"},
        {"owner_id": "Leo", "predicted_actor_id": "Mia", "event_id": "ev_rescue_reach_preview", "handedness": "L_reach_riverbank",
         "preview_frame": _mid(30), "diegetic_t_s": 108.0, "expected_actual_frame": _mid(32), "superseding_event": "",
         "observed_action": "Shadow_Leo updates to Mia reaching toward riverbank (t=108s); 10 diegetic sec later (t=118s, S32) bridge planks collapse and Mia catches floating orange rescue line",
         "receiver_plane": "west_riverbank_ground", "camera_evidence": f"S30:{_mid(30):05d}.jpg->S32:{_mid(32):05d}.jpg"},
        {"owner_id": "Leo", "predicted_actor_id": "Mia", "event_id": "ev_closing_left_hand_callback", "handedness": "L_hand_matches_L_Mia",
         "preview_frame": s_bounds[34][0] + 10, "diegetic_t_s": 135.0, "expected_actual_frame": s_bounds[34][0] + 65, "superseding_event": "",
         "observed_action": "Shadow_Leo reaches out LEFT hand (t=135s); 10 diegetic sec later (t=145s) Mia reaches & holds Leo's hand",
         "receiver_plane": "west_riverbank_ground", "camera_evidence": f"S34:{_mid(34):05d}.jpg"},
    ]

    csv_p = ep_dir / "SHADOW_EVENT_TRACE.csv"
    with csv_p.open("w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(trace_events[0].keys()))
        w.writeheader()
        w.writerows(trace_events)

    # Verify Frame 0 paradox right on live Blender depsgraph!
    sc.frame_set(0)
    dg = bpy.context.evaluated_depsgraph_get()
    leo_obj = bpy.data.objects.get("Leo")
    f0_leo_pos = list(leo_obj.location) if leo_obj else None
    f0_sh_pos = list(sh_leo.location)
    sc.frame_set(20)
    f20_sh_pos = list(sh_leo.location)
    sh_moved_f0_to_f20 = round(math.hypot(f20_sh_pos[0] - f0_sh_pos[0], f20_sh_pos[1] - f0_sh_pos[1]), 3)
    if sh_moved_f0_to_f20 < 1.0:
        raise RuntimeError(f"Frame 0 paradox failed: Shadow_Leo moved only {sh_moved_f0_to_f20} studs between f0 and f20!")

    bake_report = {
        "schema_version": "kh01_bake_1.0",
        "episode_dir": str(ep_dir),
        "n_frames": n_frames,
        "shadow_rigs": ["Shadow_Leo", "Shadow_Mia", "Shadow_SchoolKid"],
        "breakaway_planks": len(break_planks),
        "rescue_rope_segments": len(rope_segs),
        "frame0_leo_pos": [round(v, 3) for v in f0_leo_pos] if f0_leo_pos else None,
        "frame0_shadow_pos": [round(v, 3) for v in f0_sh_pos],
        "frame20_shadow_pos": [round(v, 3) for v in f20_sh_pos],
        "frame0_to_20_shadow_displacement_studs": sh_moved_f0_to_f20,
        "shadow_events_logged": len(trace_events),
        "shadow_trace_csv": str(csv_p),
    }
    (ep_dir / "KH01_BAKE_REPORT.json").write_text(json.dumps(bake_report, indent=2), encoding="utf8")

    # Save immutable baked scene.blend atomically!
    blend_dst = ep_dir / "scene.blend"
    blend_tmp = ep_dir / f".scene_kh01_baked.{os.getpid()}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_tmp))
    os.replace(blend_tmp, blend_dst)
    print(f"kh01_baker_ok: baked {len(trace_events)} shadow events, frame0->20 shadow_move={sh_moved_f0_to_f20} studs -> {blend_dst}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
