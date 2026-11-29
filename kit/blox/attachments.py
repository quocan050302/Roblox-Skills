"""Blender bone-attachment evaluation & 3D diegetic display geometry builder (A3).

- `resolve_attachment(arm, bone_name, offset, frame)` evaluates the actual posed
  Blender bone world matrix (`arm.matrix_world @ pb.matrix`) at the keyed frame
  so floating counters, symbols, and handheld props track real head/hand/torso
  motion (leaning, sitting, walking, jumping) with zero drift.
- Builds crisp extruded 3D text using SIL OFL `LilitaOne-Regular.ttf` + subtle
  dark-glass backing plate + 3D particle dissolve burst (never a 2D post caption).
"""
import math
import os
import random
from pathlib import Path
import bpy
import bmesh
from mathutils import Matrix, Vector, Euler

BRAND_FONT = Path(__file__).resolve().parents[1] / 'assets' / 'brand' / 'fonts' / 'LilitaOne-Regular.ttf'
OFF = Vector((0.0, 0.0, -2000.0))


def _lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _hex(h):
    h = str(h or '#ffffff').lstrip('#')
    if len(h) == 3:
        h = ''.join(ch * 2 for ch in h)
    return tuple(_lin(int(h[i:i + 2], 16) / 255.0) for i in (0, 2, 4))


def _load_font():
    nm = 'BloxDiegeticFont'
    for f in bpy.data.fonts:
        if f.name == nm or (f.filepath and os.path.basename(f.filepath) == 'LilitaOne-Regular.ttf'):
            return f
    if BRAND_FONT.is_file():
        f = bpy.data.fonts.load(str(BRAND_FONT))
        f.name = nm
        return f
    return bpy.data.fonts.get('Bfont Regular') or bpy.data.fonts[0]


def _emissive_mat(name, hex_col, emit_strength=2.6, rough=0.25, alpha=1.0):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    b = m.node_tree.nodes.get('Principled BSDF')
    col = _hex(hex_col)
    b.inputs['Base Color'].default_value = (*col, 1.0)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Emission Color'].default_value = (*col, 1.0)
    b.inputs['Emission Strength'].default_value = emit_strength
    if alpha < 1.0:
        b.inputs['Alpha'].default_value = alpha
        try:
            m.surface_render_method = 'BLENDED'
        except Exception:
            pass
    return m


def resolve_attachment(arm, bone_name='head', offset=(0.0, 0.0, 1.45), world_up_offset=True):
    """Evaluate actual world position of a posed bone on `arm` after scene/view_layer update.

    Parameters
    ----------
    arm : bpy.types.Object (ARMATURE)
    bone_name : str (e.g., 'head', 'hand.R', 'hand.L', 'torso')
    offset : 3-tuple offset in armature-scaled units
    world_up_offset : if True, apply offset along world +Z and character-horizontal plane
                      (ideal for floating above-head timers/symbols so they stay upright
                      while still following head bob/lean/sit!); if False, apply fully in
                      the bone's local rotated frame (ideal for handheld props).
    """
    pb = arm.pose.bones.get(bone_name)
    if pb is None:
        return arm.matrix_world.translation + Vector(offset), arm.matrix_world.to_euler()
    # Bone tail in world space (for 'head' tail = HEAD_C; for 'hand.*' tail = fingertip)
    bone_tail_world = arm.matrix_world @ pb.tail
    bone_head_world = arm.matrix_world @ pb.head
    anchor_pt = bone_tail_world if bone_name in ('head', 'hand.L', 'hand.R') else bone_head_world
    scale_k = float(arm.scale.z) if arm.scale.z else 1.0
    off = Vector(offset) * scale_k
    if world_up_offset:
        # Rotate horizontal XY offset by armature yaw, keep Z straight world-up
        yaw = arm.rotation_euler.z
        cy, sy = math.cos(yaw), math.sin(yaw)
        w_off = Vector((off.x * cy - off.y * sy, off.x * sy + off.y * cy, off.z))
        return anchor_pt + w_off, Euler((0.0, 0.0, yaw), 'XYZ')
    bone_mat = arm.matrix_world @ pb.matrix
    rot_m = bone_mat.to_3x3().normalized()
    return anchor_pt + (rot_m @ off), bone_mat.to_euler()


def build_3d_text_object(coll, name, text, color_hex, size=0.68, extrude=0.055,
                         emit_strength=2.4, with_backing=True, parent=None):
    """Build crisp 3D extruded font geometry (+ optional dark-glass pill backing) facing -Y."""
    font = _load_font()
    root = bpy.data.objects.new(name + '_grp', None)
    coll.objects.link(root)
    if parent is not None:
        root.parent = parent

    cu = bpy.data.curves.new(name + '_cu', type='FONT')
    cu.body = str(text)
    cu.font = font
    cu.size = float(size)
    cu.extrude = float(extrude)
    cu.bevel_depth = 0.012
    cu.bevel_resolution = 1
    cu.align_x = 'CENTER'
    cu.align_y = 'CENTER'

    mat_txt = _emissive_mat(f'diegetic_txt_{color_hex.lstrip("#")}_{emit_strength:.1f}', color_hex, emit_strength=emit_strength)
    cu.materials.append(mat_txt)

    ob_txt = bpy.data.objects.new(name, cu)
    coll.objects.link(ob_txt)
    ob_txt.parent = root
    # Rotate +90 deg around X so text stands upright facing -Y (toward camera)
    ob_txt.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    ob_txt.location = (0.0, -0.06, 0.0)
    ob_txt.visible_shadow = False

    if with_backing:
        est_w = max(1.15, len(str(text)) * size * 0.54 + 0.42)
        est_h = size * 1.18 + 0.24
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((est_w, 0.09, est_h, 1.0)))
        bmesh.ops.bevel(bm, geom=list(bm.edges) + list(bm.verts), offset=min(0.08, est_h * 0.22),
                        segments=2, affect='EDGES', profile=0.5)
        me = bpy.data.meshes.new(name + '_bg_me')
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = True
        mat_bg = _emissive_mat('diegetic_backing_dark', '#0b101d', emit_strength=0.15, rough=0.32, alpha=0.86)
        me.materials.append(mat_bg)
        ob_bg = bpy.data.objects.new(name + '_bg', me)
        coll.objects.link(ob_bg)
        ob_bg.parent = root
        ob_bg.location = (0.0, 0.04, 0.0)
        ob_bg.visible_shadow = False

        # Subtle rim accent bar at bottom matching text color
        bm2 = bmesh.new()
        bmesh.ops.create_cube(bm2, size=1.0, matrix=Matrix.Diagonal((est_w * 0.86, 0.06, 0.055, 1.0)))
        me2 = bpy.data.meshes.new(name + '_rim_me')
        bm2.to_mesh(me2)
        bm2.free()
        me2.materials.append(mat_txt)
        ob_rim = bpy.data.objects.new(name + '_rim', me2)
        coll.objects.link(ob_rim)
        ob_rim.parent = root
        ob_rim.location = (0.0, -0.01, -est_h * 0.48)
        ob_rim.visible_shadow = False

    return root


def build_dissolve_particles(coll, name, count=22, color_hex='#93c5fd', seed=13):
    """Build deterministic 3D luminous particles for shimmering dissolve/reveal bursts."""
    rng = random.Random(seed)
    mat_p = _emissive_mat(f'diegetic_part_{color_hex.lstrip("#")}', color_hex, emit_strength=5.8)
    parts = []
    for i in range(count):
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=rng.uniform(0.055, 0.115))
        me = bpy.data.meshes.new(f'{name}_p{i}')
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = True
        me.materials.append(mat_p)
        ob = bpy.data.objects.new(f'{name}_p{i}', me)
        coll.objects.link(ob)
        ob.location = OFF
        ob.visible_shadow = False
        ang = 2.0 * math.pi * i / max(1, count) + rng.uniform(-0.25, 0.25)
        rad_spd = rng.uniform(0.7, 1.85)
        vel = Vector((math.cos(ang) * rad_spd, math.sin(ang) * rad_spd * 0.55, rng.uniform(0.95, 2.6)))
        parts.append((ob, vel, rng.uniform(0.0, 0.18)))
    return parts
