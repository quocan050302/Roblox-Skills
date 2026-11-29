"""[ENHANCED] Procedural animated 3D props & physics/science VFX engine for roblox-animation.

Solves upstream Blox Studio's static-things limitation by providing:
  1. `magnet_pipe_rig`: Hero physics workbench with front-cutaway metallic copper pipe,
     twin drop rail, gravity-falling steel bolt with bounce, slow-motion terminal-velocity
     neodymium N/S magnet, counter-rotating glowing cyan eddy current rings + orbiting
     electron sparks, and pulsing amber-gold upward Lenz's-law braking chevrons.
  2. `generic_track`: Reusable animated blocky assemblies for any story (falling, sliding,
     spinning, pulsing, or orbiting custom `parts`).
"""
import math
import bpy
import bmesh
from mathutils import Vector, Matrix, Euler


def _lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _hex(h):
    h = h.lstrip('#')
    return tuple(_lin(int(h[i:i + 2], 16) / 255.0) for i in (0, 2, 4))


def _mat(name, hexcol, rough=0.35, metal=0.0, emit=0.0, emit_col=None, coat=0.0, alpha=1.0):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    b = m.node_tree.nodes.get('Principled BSDF')
    col = _hex(hexcol)
    b.inputs['Base Color'].default_value = (*col, 1.0)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    if 'Coat Weight' in b.inputs:
        b.inputs['Coat Weight'].default_value = coat
    if emit > 0.0 or emit_col:
        ec = _hex(emit_col or hexcol)
        b.inputs['Emission Color'].default_value = (*ec, 1.0)
        b.inputs['Emission Strength'].default_value = emit
    if alpha < 1.0:
        b.inputs['Alpha'].default_value = alpha
        try:
            m.surface_render_method = 'BLENDED'
        except Exception:
            pass
    return m


def _link(coll, ob):
    coll.objects.link(ob)
    return ob


def _mesh_obj(coll, name, bm, mat, loc=(0, 0, 0), parent=None, bevel=0.0, smooth=True):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
        try:
            me.set_sharp_from_angle(angle=math.radians(38))
        except Exception:
            pass
    if isinstance(mat, list):
        for m in mat:
            me.materials.append(m)
    else:
        me.materials.append(mat)
    ob = _link(coll, bpy.data.objects.new(name, me))
    ob.location = Vector(loc)
    if parent:
        ob.parent = parent
    if bevel > 0:
        md = ob.modifiers.new('bevel', 'BEVEL')
        md.width = bevel
        md.segments = 2
        md.limit_method = 'ANGLE'
        md.angle_limit = math.radians(40)
    return ob


def _box_obj(coll, name, size, loc, mat, parent=None, bevel=0.03):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((*size, 1.0)))
    return _mesh_obj(coll, name, bm, mat, loc=loc, parent=parent, bevel=bevel, smooth=False)


def _cyl_obj(coll, name, r, depth, loc, mat, parent=None, seg=24, r2=None, axis='Z', bevel=0.015):
    bm = bmesh.new()
    R = {'Z': Matrix(), 'X': Matrix.Rotation(math.pi / 2, 4, 'Y'), 'Y': Matrix.Rotation(math.pi / 2, 4, 'X')}[axis]
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=r if r2 is None else r2, depth=depth, matrix=R)
    return _mesh_obj(coll, name, bm, mat, loc=loc, parent=parent, bevel=bevel, smooth=True)


def _torus_obj(coll, name, R_maj, r_min, loc, mat, parent=None, seg_maj=36, seg_min=10):
    bm = bmesh.new()
    rings = []
    for i in range(seg_maj):
        a = 2 * math.pi * i / seg_maj
        ca, sa = math.cos(a), math.sin(a)
        ring = []
        for j in range(seg_min):
            b = 2 * math.pi * j / seg_min
            rr = R_maj + r_min * math.cos(b)
            z = r_min * math.sin(b)
            ring.append(bm.verts.new((rr * ca, rr * sa, z)))
        rings.append(ring)
    for i in range(seg_maj):
        r0 = rings[i]
        r1 = rings[(i + 1) % seg_maj]
        for j in range(seg_min):
            jn = (j + 1) % seg_min
            bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return _mesh_obj(coll, name, bm, mat, loc=loc, parent=parent, smooth=True)


def _cutaway_pipe_obj(coll, name, r_in, r_out, height, loc, mat_outer, mat_inner, parent=None, seg=36, gap_deg=108):
    """True thick-walled C-shaped hollow copper pipe open toward -Y so viewers see inside clearly."""
    bm = bmesh.new()
    # Front is -Y (angle = -pi/2). Keep arc from (-90 + gap/2) around back to (270 - gap/2).
    a_start = math.radians(-90.0 + gap_deg / 2.0)
    a_end = math.radians(270.0 - gap_deg / 2.0)
    n = max(12, seg)
    z0, z1 = -height / 2.0, height / 2.0
    v_in_b, v_in_t, v_out_b, v_out_t = [], [], [], []
    for i in range(n + 1):
        a = a_start + (a_end - a_start) * i / n
        ca, sa = math.cos(a), math.sin(a)
        v_in_b.append(bm.verts.new((r_in * ca, r_in * sa, z0)))
        v_in_t.append(bm.verts.new((r_in * ca, r_in * sa, z1)))
        v_out_b.append(bm.verts.new((r_out * ca, r_out * sa, z0)))
        v_out_t.append(bm.verts.new((r_out * ca, r_out * sa, z1)))
    for i in range(n):
        f_out = bm.faces.new((v_out_b[i], v_out_b[i + 1], v_out_t[i + 1], v_out_t[i]))
        f_out.material_index = 0
        f_in = bm.faces.new((v_in_b[i + 1], v_in_b[i], v_in_t[i], v_in_t[i + 1]))
        f_in.material_index = 1
        f_top = bm.faces.new((v_in_t[i], v_out_t[i], v_out_t[i + 1], v_in_t[i + 1]))
        f_top.material_index = 0
        f_bot = bm.faces.new((v_out_b[i], v_in_b[i], v_in_b[i + 1], v_out_b[i + 1]))
        f_bot.material_index = 0
    # Cutaway end-walls (left & right exposed copper cross-sections)
    for idx in (0, n):
        if idx == 0:
            f = bm.faces.new((v_in_b[0], v_out_b[0], v_out_t[0], v_in_t[0]))
        else:
            f = bm.faces.new((v_out_b[n], v_in_b[n], v_in_t[n], v_out_t[n]))
        f.material_index = 0
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return _mesh_obj(coll, name, bm, [mat_outer, mat_inner], loc=loc, parent=parent, smooth=True)


def _chevron_arrow_obj(coll, name, radius, height, loc, mat, parent=None):
    """Upward-pointing 3D neon arrow/cone indicating Lenz's law repulsive braking force."""
    bm = bmesh.new()
    # Arrow head (cone pointing +Z) + short glowing shaft
    bmesh.ops.create_cone(
        bm, cap_ends=True, segments=12, radius1=radius, radius2=0.0, depth=height * 0.65,
        matrix=Matrix.Translation((0, 0, height * 0.25))
    )
    bmesh.ops.create_cone(
        bm, cap_ends=True, segments=10, radius1=radius * 0.36, radius2=radius * 0.36, depth=height * 0.45,
        matrix=Matrix.Translation((0, 0, -height * 0.28))
    )
    return _mesh_obj(coll, name, bm, mat, loc=loc, parent=parent, smooth=True)


def _sphere_obj(coll, name, r, loc, mat, parent=None, sub=2):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=r)
    return _mesh_obj(coll, name, bm, mat, loc=loc, parent=parent, smooth=True)


class MagnetPipeRig:
    """Animated central workbench with cutaway copper pipe, control drop bolt, N/S neodymium magnet,
    swirling cyan eddy rings, orbiting electric charge particles, and amber upward brake arrows."""

    def __init__(self, coll, name, origin, local_at=(0.0, 0.35, 0.0), yaw=0.0):
        self.name = name
        self.origin = Vector(origin)
        self.base = self.origin + Vector(local_at)
        self.root = _link(coll, bpy.data.objects.new(f'ap_{name}_root', None))
        self.root.location = self.base
        self.root.rotation_euler = (0.0, 0.0, math.radians(yaw))

        # Materials
        m_wood = _mat('ap_bench_wood', '#c49562', rough=0.58)
        m_leg = _mat('ap_bench_steel', '#2b313b', rough=0.38, metal=0.7)
        m_pad = _mat('ap_catch_pad', '#3d4552', rough=0.75)
        m_cu_out = _mat('ap_copper_out', '#d97642', rough=0.22, metal=0.95, coat=0.25)
        m_cu_in = _mat('ap_copper_in', '#7a3b1e', rough=0.38, metal=0.88)
        m_cu_rim = _mat('ap_copper_rim', '#e88b55', rough=0.18, metal=0.96)
        m_rail = _mat('ap_chrome_rail', '#aeb8c6', rough=0.24, metal=0.9)
        m_bolt = _mat('ap_steel_bolt', '#6f7987', rough=0.30, metal=0.88)
        m_mag_mid = _mat('ap_mag_silver', '#edf2f8', rough=0.12, metal=0.98, coat=0.4)
        m_mag_n = _mat('ap_mag_north', '#e63939', rough=0.28, metal=0.25, coat=0.35)
        m_mag_s = _mat('ap_mag_south', '#266ce6', rough=0.28, metal=0.25, coat=0.35)
        m_eddy = _mat('ap_eddy_cyan', '#18f0ff', rough=0.15, emit=9.5, emit_col='#1ae8ff')
        m_spark = _mat('ap_eddy_spark', '#9efaff', rough=0.1, emit=14.0, emit_col='#6bf0ff')
        m_brake = _mat('ap_brake_amber', '#ffb82e', rough=0.18, emit=10.5, emit_col='#ffaa1a')
        m_field = _mat('ap_field_ring', '#ffd05c', rough=0.2, emit=6.0, emit_col='#ffbb33')

        # Static workbench geometry
        _box_obj(coll, f'{name}_top', (2.35, 1.15, 0.22), (0.0, 0.0, 2.45), m_wood, self.root, bevel=0.04)
        for sx in (-0.98, 0.98):
            for sy in (-0.42, 0.42):
                _box_obj(coll, f'{name}_leg_{sx}_{sy}', (0.18, 0.18, 2.34), (sx, sy, 1.17), m_leg, self.root, bevel=0.02)
        _box_obj(coll, f'{name}_base', (1.90, 0.84, 0.16), (0.0, 0.0, 2.64), m_leg, self.root, bevel=0.03)
        _box_obj(coll, f'{name}_padL', (0.52, 0.52, 0.08), (-0.46, 0.0, 2.76), m_pad, self.root, bevel=0.02)
        _box_obj(coll, f'{name}_padR', (0.56, 0.56, 0.08), (0.42, 0.0, 2.76), m_pad, self.root, bevel=0.02)

        # Support post & clamp + control drop guide rail
        _cyl_obj(coll, f'{name}_post', 0.055, 2.95, (0.86, 0.16, 4.18), m_leg, self.root, seg=14)
        _box_obj(coll, f'{name}_clampT', (0.42, 0.14, 0.12), (0.66, 0.12, 5.20), m_leg, self.root, bevel=0.02)
        _box_obj(coll, f'{name}_clampB', (0.42, 0.14, 0.12), (0.66, 0.12, 3.25), m_leg, self.root, bevel=0.02)
        _cyl_obj(coll, f'{name}_rail', 0.045, 2.72, (-0.46, 0.22, 4.16), m_rail, self.root, seg=14)
        _box_obj(coll, f'{name}_rail_top', (0.30, 0.30, 0.08), (-0.46, 0.10, 5.52), m_leg, self.root, bevel=0.02)

        # True cutaway copper pipe on right side (x=0.42, z=2.92..5.48, center z=4.20, height=2.56)
        self.pipe_x = 0.42
        self.bolt_x = -0.46
        self.z_top = 5.45
        self.z_bot = 2.94
        _cutaway_pipe_obj(coll, f'{name}_copper_pipe', 0.215, 0.305, 2.52, (self.pipe_x, 0.0, 4.20),
                          m_cu_out, m_cu_in, self.root, seg=36, gap_deg=116)
        # Solid copper collar rings at top & bottom of pipe for clean silhouette
        _torus_obj(coll, f'{name}_cu_rimT', 0.275, 0.042, (self.pipe_x, 0.0, 5.44), m_cu_rim, self.root, 32, 10)
        _torus_obj(coll, f'{name}_cu_rimB', 0.275, 0.042, (self.pipe_x, 0.0, 2.96), m_cu_rim, self.root, 32, 10)

        # Animated Steel Control Bolt (left side)
        self.bolt = _link(coll, bpy.data.objects.new(f'{name}_bolt_root', None))
        self.bolt.parent = self.root
        self.bolt.location = (self.bolt_x, 0.0, self.z_top)
        _cyl_obj(coll, f'{name}_bolt_shaft', 0.10, 0.24, (0, 0, 0.0), m_bolt, self.bolt, seg=16)
        _cyl_obj(coll, f'{name}_bolt_head', 0.16, 0.10, (0, 0, 0.14), m_bolt, self.bolt, seg=6)

        # Animated Neodymium Magnet (inside copper pipe, chrome core + Red N / Blue S poles)
        self.magnet = _link(coll, bpy.data.objects.new(f'{name}_magnet_root', None))
        self.magnet.parent = self.root
        self.magnet.location = (self.pipe_x, 0.0, 4.60)
        _cyl_obj(coll, f'{name}_mag_core', 0.165, 0.14, (0, 0, 0.0), m_mag_mid, self.magnet, seg=24, bevel=0.01)
        _cyl_obj(coll, f'{name}_mag_N', 0.168, 0.11, (0, 0, 0.125), m_mag_n, self.magnet, seg=24, bevel=0.012)
        _cyl_obj(coll, f'{name}_mag_S', 0.168, 0.11, (0, 0, -0.125), m_mag_s, self.magnet, seg=24, bevel=0.012)

        # Animated Glowing Cyan Eddy Current Rings (3 torus coils wrapping copper wall around magnet)
        self.eddy_rings = []
        for idx, dz in enumerate((0.40, 0.0, -0.40)):
            r = _torus_obj(coll, f'{name}_eddy_{idx}', 0.365, 0.032, (self.pipe_x, 0.0, 4.2 + dz), m_eddy, self.root, 36, 10)
            self.eddy_rings.append((r, dz))

        # Orbiting Electric Charge Sparks (10 luminous beads swirling around the upper & lower eddy loops)
        self.sparks = []
        for idx in range(10):
            sp = _sphere_obj(coll, f'{name}_spark_{idx}', 0.048, (self.pipe_x, 0.0, 4.2), m_spark, self.root, sub=2)
            self.sparks.append(sp)

        # Animated Amber-Gold Upward Lenz's Law Braking Arrows & Repulsion Cushion Ring
        self.brake_arrows = []
        for idx, ax in enumerate((-0.16, 0.0, 0.16)):
            ar = _chevron_arrow_obj(coll, f'{name}_brake_{idx}', 0.095, 0.34,
                                    (self.pipe_x + ax, -0.18 if ax == 0 else -0.12, 3.6), m_brake, self.root)
            self.brake_arrows.append((ar, ax))
        self.brake_ring = _torus_obj(coll, f'{name}_brake_ring', 0.25, 0.026, (self.pipe_x, 0.0, 3.8), m_field, self.root, 32, 10)

        # Point light tracking the eddy glow so the copper pipe & characters catch real cyan bounce light!
        ld = bpy.data.lights.new(f'{name}_eddy_light', 'POINT')
        ld.color = (0.15, 0.88, 1.0)
        ld.energy = 0.0
        ld.shadow_soft_size = 0.4
        ld.use_custom_distance = True
        ld.cutoff_distance = 12.0
        self.eddy_light = _link(coll, bpy.data.objects.new(f'{name}_eddy_light', ld))
        self.eddy_light.parent = self.root
        self.eddy_light.location = (self.pipe_x, -0.55, 4.2)

        self._cur_mag_z = 4.6

    def key_frame(self, f, t, tl, dur, s):
        st = s.get('anim_state') or {}
        mode = st.get('mode', 'idle_hover')
        z_top, z_bot = self.z_top, self.z_bot

        # 1. Steel control bolt trajectory (fast gravity drop with crisp bounce!)
        b_mode = st.get('bolt', 'landed')
        if b_mode == 'drop':
            t_rel = float(st.get('bolt_t0', 0.12))
            dt = max(0.0, tl - t_rel)
            g = 62.0  # crisp visual gravity (2.5 studs in ~0.28s)
            zb = z_top - 0.5 * g * dt * dt
            if zb <= z_bot:
                t_hit = math.sqrt(2.0 * (z_top - z_bot) / g)
                bt = dt - t_hit
                if bt < 0.16:
                    zb = z_bot + 0.22 * math.sin(math.pi * bt / 0.16)
                else:
                    zb = z_bot
        elif b_mode == 'top':
            zb = z_top
        else:
            zb = z_bot
        self.bolt.location = (self.bolt_x, 0.0, zb)
        self.bolt.keyframe_insert('location', frame=f)

        # 2. Neodymium magnet trajectory (slow terminal velocity through copper pipe!)
        m_start = float(st.get('mag_z0', 5.25))
        m_end = float(st.get('mag_z1', 3.35))
        t_m0 = float(st.get('mag_t0', 0.0))
        if mode == 'drop_and_land':
            # Slow glide inside pipe until last 0.45s, then free-fall once clear of bottom lip!
            t_exit = max(0.5, dur - 0.55)
            if tl <= t_exit:
                u = max(0.0, min(1.0, (tl - t_m0) / max(t_exit - t_m0, 0.1)))
                zm = m_start + (3.12 - m_start) * u
            else:
                dt = tl - t_exit
                zm = max(z_bot, 3.12 - 0.5 * 45.0 * dt * dt)
        elif mode == 'hover_pulse':
            u = max(0.0, min(1.0, (tl - t_m0) / max(dur - t_m0, 0.1)))
            zm = m_start + (m_end - m_start) * u + 0.03 * math.sin(2 * math.pi * 2.5 * tl)
        else:
            u = max(0.0, min(1.0, (tl - t_m0) / max(dur - t_m0, 0.1)))
            zm = m_start + (m_end - m_start) * u

        self._cur_mag_z = zm
        wobble = 0.06 * math.sin(2 * math.pi * 1.8 * t) if st.get('eddy', 0) > 0 else 0.02 * math.sin(2 * math.pi * 1.2 * t)
        self.magnet.location = (self.pipe_x, 0.0, zm)
        self.magnet.rotation_euler = (wobble, 0.04 * math.cos(2 * math.pi * 1.5 * t), t * 0.8)
        self.magnet.keyframe_insert('location', frame=f)
        self.magnet.keyframe_insert('rotation_euler', frame=f)

        # 3. Eddy current cyan rings & orbiting charge sparks
        eddy_vis = float(st.get('eddy', 0.0))
        # Fade smoothly in if requested
        if eddy_vis > 0.0:
            fade = min(1.0, tl / 0.25) if st.get('eddy_fade', False) else 1.0
            es = eddy_vis * fade
        else:
            es = 0.0

        for idx, (ring, dz) in enumerate(self.eddy_rings):
            rz = max(3.05, min(5.36, zm + dz))
            pulse = 1.0 + 0.08 * math.sin(2 * math.pi * 3.0 * t + idx * 1.2)
            sc_v = max(0.001, es * pulse) if es > 0.01 else 0.001
            ring.location = (self.pipe_x, 0.0, rz if es > 0.01 else -50.0)
            ring.scale = (sc_v, sc_v, sc_v)
            ring.rotation_euler = (0.0, 0.0, (1 if idx == 0 else -1) * t * 4.2)
            ring.keyframe_insert('location', frame=f)
            ring.keyframe_insert('scale', frame=f)
            ring.keyframe_insert('rotation_euler', frame=f)

        for idx, sp in enumerate(self.sparks):
            layer = 0 if idx < 5 else 1
            dz = 0.38 if layer == 0 else -0.38
            direction = 1.0 if layer == 0 else -1.0  # Counter-rotating currents above vs below!
            ang = direction * (t * 5.8) + (2 * math.pi * (idx % 5) / 5.0)
            rad = 0.39 + 0.025 * math.sin(t * 7.0 + idx)
            sz = max(3.05, min(5.36, zm + dz + 0.04 * math.sin(t * 5.0 + idx)))
            if es > 0.05:
                sp.location = (self.pipe_x + rad * math.cos(ang), rad * math.sin(ang), sz)
                sp.scale = (es, es, es)
            else:
                sp.location = (self.pipe_x, 0.0, -50.0)
                sp.scale = (0.001, 0.001, 0.001)
            sp.keyframe_insert('location', frame=f)
            sp.keyframe_insert('scale', frame=f)

        # 4. Upward Lenz's-law braking arrows & amber cushion ring below the magnet
        brake_vis = float(st.get('brake', 0.0))
        bs = brake_vis * (min(1.0, tl / 0.25) if st.get('brake_fade', False) else 1.0) if brake_vis > 0 else 0.0
        for idx, (ar, ax) in enumerate(self.brake_arrows):
            if bs > 0.05:
                lift = ((t * 1.4 + idx * 0.33) % 1.0) * 0.42
                az = max(3.02, zm - 0.68 + lift)
                fade_z = math.sin(math.pi * min(1.0, lift / 0.42))
                s_cur = max(0.001, bs * (0.65 + 0.45 * fade_z))
                ar.location = (self.pipe_x + ax, -0.22 if ax == 0 else -0.15, az)
                ar.scale = (s_cur, s_cur, s_cur)
            else:
                ar.location = (self.pipe_x, 0.0, -50.0)
                ar.scale = (0.001, 0.001, 0.001)
            ar.keyframe_insert('location', frame=f)
            ar.keyframe_insert('scale', frame=f)

        if bs > 0.05:
            rp = 1.0 + 0.14 * math.sin(2 * math.pi * 4.0 * t)
            self.brake_ring.location = (self.pipe_x, 0.0, max(3.02, zm - 0.30))
            self.brake_ring.scale = (bs * rp, bs * rp, bs)
        else:
            self.brake_ring.location = (self.pipe_x, 0.0, -50.0)
            self.brake_ring.scale = (0.001, 0.001, 0.001)
        self.brake_ring.keyframe_insert('location', frame=f)
        self.brake_ring.keyframe_insert('scale', frame=f)

        # 5. Dynamic point light for authentic bounce illumination on copper & actors
        self.eddy_light.location = (self.pipe_x, -0.58, zm)
        self.eddy_light.data.energy = 110.0 * es + 65.0 * bs
        self.eddy_light.keyframe_insert('location', frame=f)
        self.eddy_light.data.keyframe_insert('energy', frame=f)

    def focus_point(self, focus_name):
        if focus_name in (self.name + '_magnet', 'magnet_core'):
            return self.base + Vector((self.pipe_x, 0.0, self._cur_mag_z))
        if focus_name in (self.name + '_eddy', 'eddy_core'):
            return self.base + Vector((self.pipe_x, 0.0, max(3.45, min(4.95, self._cur_mag_z - 0.08))))
        return self.base + Vector((0.0, 0.0, 4.10))


def build_anim_props(sc, spec, orig_map):
    """Instantiate all `anim_props` declared in timed.json and return a dict of rig controllers."""
    rigs = {}
    items = spec.get('anim_props') or {}
    if not items:
        return rigs
    coll = bpy.data.collections.new('AnimProps')
    sc.collection.children.link(coll)
    for name, cfg in items.items():
        set_nm = cfg.get('set')
        if set_nm not in orig_map:
            continue
        kind = cfg.get('kind', 'magnet_pipe_rig')
        at = cfg.get('at', [0.0, 0.35, 0.0])
        yaw = float(cfg.get('yaw', 0.0))
        if kind == 'magnet_pipe_rig':
            rigs[name] = MagnetPipeRig(coll, name, orig_map[set_nm], at, yaw)
    return rigs
