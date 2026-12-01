"""Roblox-look blocky characters for Blender 5.x (rigid parts parented to bones).

API (see bottom of file docstring for details):
  make_char(name, spec) -> armature
  place(arm, frame, loc, yaw_deg)
  pose(arm, frame, anim, phase=0.0, amount=1.0)
  face(arm, frame, expr, viseme=None, blink=0.0, look=(0,0), mix_from=None, mix=1.0)
  body_parts(arm) -> [mesh objects]
Units: adult (height 1.0) is ~5.5 tall, feet on Z=0 at the armature origin, facing -Y.
Walk: 1.0 s cycle, stride 2.6*height per cycle. Run: 0.6 s cycle, stride 4.0*height per cycle.
"""
import bpy, bmesh, math, os
from mathutils import Matrix, Vector, Euler, Quaternion

ANIMS = ['idle', 'talk', 'walk', 'run', 'point', 'shrug', 'shock', 'scared', 'cheer', 'eat',
         'cross_arms', 'think', 'sad', 'angry', 'wave', 'sit', 'facepalm',
         # [ENHANCED] expressive one-shot & acting gestures
         'nod', 'headshake', 'flinch', 'slump', 'jump_joy', 'surrender', 'head_tilt', 'what', 'clap', 'lean_in',
         # [A4] contact-aware & emotional acting poses
         'sit_bench', 'sit_scared', 'comfort_sit', 'reach_shoulder', 'look_up',
         'walk_isolated', 'hesitate', 'warm_smile_stand',
         # [R2.A2] snappy motivated storytelling acting poses
         'check_overhead', 'point_shock', 'recoil', 'whisper_gossip', 'huddle_rain', 'reach_comfort']
EXPRS = ['neutral', 'smile', 'grin', 'laugh', 'shock', 'scared', 'sad', 'worried', 'angry',
         'smug', 'think', 'blink',
         # [A4] emotional acting states
         'curious', 'isolated', 'fear', 'compassion', 'relief',
         # [R2.A2] expressive classic Roblox storytelling faces
         'suspicion', 'shame', 'empathy', 'joy']
VISEMES = ['A', 'O', 'E', 'M']
HAIR_STYLES = ['short', 'curly', 'spiky', 'cap', 'long', 'pigtails', 'bald', 'bun', 'grey_old',
               'messy', 'beanie', 'cap_backwards', 'side_sweep']

# ---------------------------------------------------------------- rig layout (adult, rest)
HEAD_C = Vector((0, 0, 4.66))
HEAD_R = 0.62
HEAD_H = 1.22
HEAD_BEV = 0.2
FACE_SX, FACE_SY = 1.45, 1.15
BONES = [  # name, head, tail, parent
    ('root', (0, 0, 0), (0, 0, 0.5), None),
    ('torso', (0, 0, 2.0), (0, 0, 4.0), 'root'),
    ('head', (0, 0, 4.0), tuple(HEAD_C), 'torso'),
    ('upper_arm.L', (1.5, 0, 3.75), (1.5, 0, 3.0), 'torso'),
    ('lower_arm.L', (1.5, 0, 3.0), (1.5, 0, 2.3), 'upper_arm.L'),
    ('hand.L', (1.5, 0, 2.3), (1.5, 0, 2.0), 'lower_arm.L'),
    ('upper_arm.R', (-1.5, 0, 3.75), (-1.5, 0, 3.0), 'torso'),
    ('lower_arm.R', (-1.5, 0, 3.0), (-1.5, 0, 2.3), 'upper_arm.R'),
    ('hand.R', (-1.5, 0, 2.3), (-1.5, 0, 2.0), 'lower_arm.R'),
    ('upper_leg.L', (0.5, 0, 1.75), (0.5, 0, 1.0), 'root'),
    ('lower_leg.L', (0.5, 0, 1.0), (0.5, 0, 0.25), 'upper_leg.L'),
    ('foot.L', (0.5, 0, 0.25), (0.5, -0.5, 0.25), 'lower_leg.L'),
    ('upper_leg.R', (-0.5, 0, 1.75), (-0.5, 0, 1.0), 'root'),
    ('lower_leg.R', (-0.5, 0, 1.0), (-0.5, 0, 0.25), 'upper_leg.R'),
    ('foot.R', (-0.5, 0, 0.25), (-0.5, -0.5, 0.25), 'lower_leg.R'),
]
BONE_NAMES = [b[0] for b in BONES]
SHOULDER_Z, L_UP, L_LO = 3.75, 0.75, 0.7
HIP_Z = 1.75


# ---------------------------------------------------------------- materials
def _mat(name, rgb, rough=0.42, sheen=0.0, emit=False):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = (*rgb, 1)
    b.inputs['Roughness'].default_value = rough
    for k, v in (('Specular IOR Level', 0.35), ('Coat Weight', 0.12), ('Coat Roughness', 0.3),
                 ('Sheen Weight', sheen), ('Subsurface Weight', 0.0)):
        if k in b.inputs:
            b.inputs[k].default_value = v
    if emit:
        b.inputs['Emission Color'].default_value = (*rgb, 1)
        b.inputs['Emission Strength'].default_value = 1.0
    return m


def _lin(c):
    return ((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92


def _cmat(rgb, tag, **kw):
    """rgb given as display (sRGB) colour, like a colour picker"""
    return _mat('rbx_%s_%.3f_%.3f_%.3f' % (tag, *rgb), tuple(_lin(c) for c in rgb), **kw)


def _shade(me, ang=35):
    for p in me.polygons:
        p.use_smooth = True
    try:
        me.set_sharp_from_angle(angle=math.radians(ang))
    except Exception:
        pass


# ---------------------------------------------------------------- mesh builders
def _rbox(name, center, size, mat, bevel=0.1, seg=3):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2])) + Vector(center)
    bev = min(bevel, min(size) * 0.45)
    bmesh.ops.bevel(bm, geom=list(bm.edges) + list(bm.verts), offset=bev, segments=seg,
                    affect='EDGES', profile=0.5)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    _shade(me)
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _join_meshes(name, parts):
    """parts: list of (bmesh-builder-callable(bm)) -> single object; each builder adds geometry."""
    bm = bmesh.new()
    for f in parts:
        f(bm)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    return me


def _add_rbox(bm, center, size, bevel=0.1, seg=2, rot=None):
    tmp = bmesh.new()
    bmesh.ops.create_cube(tmp, size=1.0)
    for v in tmp.verts:
        v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2]))
    bmesh.ops.bevel(tmp, geom=list(tmp.edges) + list(tmp.verts), offset=min(bevel, min(size) * 0.45),
                    segments=seg, affect='EDGES', profile=0.5)
    M = Matrix.Translation(Vector(center)) @ (rot.to_matrix().to_4x4() if rot else Matrix())
    _merge(bm, tmp, M)


def _add_ico(bm, center, r, scale=(1, 1, 1), sub=1):
    tmp = bmesh.new()
    bmesh.ops.create_icosphere(tmp, subdivisions=sub, radius=r)
    M = Matrix.Translation(Vector(center)) @ Matrix.Diagonal((*scale, 1))
    _merge(bm, tmp, M)


def _add_cone(bm, base, tip_dir, r, length, seg=6):
    tmp = bmesh.new()
    bmesh.ops.create_cone(tmp, cap_ends=True, segments=seg, radius1=r, radius2=0.0, depth=length)
    d = Vector(tip_dir).normalized()
    q = Vector((0, 0, 1)).rotation_difference(d)
    M = Matrix.Translation(Vector(base) + d * length * 0.5) @ q.to_matrix().to_4x4()
    _merge(bm, tmp, M)


def _add_cyl(bm, center, r, depth, seg=24, bevel=0.0, scale=(1, 1, 1)):
    tmp = bmesh.new()
    bmesh.ops.create_cone(tmp, cap_ends=True, segments=seg, radius1=r, radius2=r, depth=depth)
    if bevel:
        cap_edges = [e for e in tmp.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-6]
        bmesh.ops.bevel(tmp, geom=cap_edges, offset=bevel, segments=3, affect='EDGES', profile=0.5)
    M = Matrix.Translation(Vector(center)) @ Matrix.Diagonal((*scale, 1))
    _merge(bm, tmp, M)


def _merge(bm, tmp, M):
    tmp.transform(M)
    me = bpy.data.meshes.new('_tmp')
    tmp.to_mesh(me); tmp.free()
    bm.from_mesh(me)
    bpy.data.meshes.remove(me)


def _obj(name, me, mat, smooth=True, ang=35):
    if smooth:
        _shade(me, ang)
    if mat is not None:
        me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _head_mesh(name, mat):
    bm = bmesh.new()
    # classic Roblox head: cylinder with strongly rounded top/bottom, slight barrel bulge
    bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=HEAD_R, radius2=HEAD_R, depth=HEAD_H)
    cap_edges = [e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-6]
    bmesh.ops.bevel(bm, geom=cap_edges, offset=HEAD_BEV, segments=6, affect='EDGES', profile=0.5)
    for v in bm.verts:
        v.co += HEAD_C
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


# ---------------------------------------------------------------- face geometry (strips wrapped on the head cylinder)
NCOL = 14
EPS_FACE, EPS_GLINT = 0.012, 0.022
EYE_X, EYE_Y, MOUTH_Y = 0.2, 0.04, -0.27


def _us():
    return [-math.cos(math.pi * i / (NCOL - 1)) for i in range(NCOL)]


def _sq(u):
    return math.sqrt(max(0.0, 1 - u * u))


def _eye(side, kind='oval', w=0.06, h=0.085, dx=0.0, dy=0.0, lid=None, lslant=0.0):
    """returns (eye strip, glint strip). u=+1 is the outer corner."""
    cx, cy = side * EYE_X + side * dx * 0 + dx, EYE_Y + dy
    top, bot = [], []
    for u in _us():
        x = cx + side * u * w
        s = _sq(u)
        if kind == 'oval':
            t, b = h * s, -h * s
            if lid is not None:
                t = max(b, min(t, lid * h + lslant * u * h))
        elif kind == 'happy':
            c = h * 0.9 * (1 - u * u) - h * 0.2
            th = 0.026 * (0.55 + 0.45 * s)
            t, b = c + th, c - th
        else:  # line
            th = 0.017 * (0.6 + 0.4 * s)
            t, b = th, -th
        top.append((x, cy + t)); bot.append((x, cy + b))
    # glint (viewer upper-right, same for both eyes)
    gtop, gbot = [], []
    open_ = kind == 'oval'
    g = 0.022 if open_ else 0.0
    if open_ and lid is not None and lid < 0.6:
        g = 0.0
    gx, gy = cx + w * 0.32, cy + (h * 0.38 if open_ else 0)
    for u in _us():
        s = _sq(u)
        gtop.append((gx + u * g, gy + g * s)); gbot.append((gx + u * g, gy - g * s))
    return (top, bot), (gtop, gbot)


def _brow(side, by=0.27, tilt=0.0, curve=0.012, bw=0.075):
    top, bot = [], []
    cx = side * (EYE_X + 0.005)
    for u in _us():
        x = cx + side * u * bw
        c = by + tilt * (u + 1) / 2 - tilt / 2 + curve * (1 - u * u)
        th = 0.031 * (0.65 + 0.35 * _sq(u))
        top.append((x, c + th)); bot.append((x, c - th))
    return top, bot


def _mouth(kind, w=0.13, cx=0.0, cy=MOUTH_Y, a=0.0, d=0.0, t=0.018):
    top, bot = [], []
    for u in _us():
        x = cx + u * w
        s = _sq(u)
        if kind == 'line':      # a = slant
            c = a * u; th = t * (0.6 + 0.4 * s); T, B = c + th, c - th
        elif kind == 'arc':     # a = corner lift (+ smile / - frown)
            c = a * u * u - a * 0.35; th = t * (0.5 + 0.5 * s); T, B = c + th, c - th
        elif kind == 'D':       # d = depth, a = corner lift
            T = a * u * u + 0.012 * s; B = a * u * u - d * s
        elif kind == 'O':       # d = half height
            T, B = d * s, -d * s
        elif kind == 'open':    # a = top half, d = bottom half
            T, B = a * s, -d * s
        elif kind == 'wave':
            c = a * math.sin(2.5 * math.pi * u); th = t * (0.6 + 0.4 * s); T, B = c + th, c - th
        elif kind == 'lop':     # one-sided smirk
            c = a * ((u + 1) / 2) ** 2 - a * 0.3; th = t * (0.55 + 0.45 * s); T, B = c + th, c - th
        top.append((x, cy + T)); bot.append((x, cy + B))
    return top, bot


def _expr_shapes(e):
    """returns dict region -> list of strips. regions: eyes (eyeL, eyeR, glintL, glintR), brows, mouth"""
    E = lambda **k: (_eye(1, **k), _eye(-1, **k))
    if e == 'neutral':
        eyes = E(); br = dict(); m = _mouth('line', w=0.11)
    elif e == 'smile':
        eyes = E(h=0.08); br = dict(by=0.28, curve=0.02); m = _mouth('arc', w=0.15, a=0.055, t=0.02)
    elif e == 'grin':
        eyes = E(kind='happy', w=0.072, h=0.05); br = dict(by=0.3, curve=0.025)
        m = _mouth('D', w=0.17, cy=-0.215, a=0.025, d=0.13)
    elif e == 'laugh':
        eyes = E(kind='happy', w=0.078, h=0.058); br = dict(by=0.32, curve=0.03)
        m = _mouth('D', w=0.2, cy=-0.195, a=0.03, d=0.175)
    elif e == 'shock':
        eyes = E(w=0.078, h=0.112); br = dict(by=0.36, curve=0.03); m = _mouth('O', w=0.065, cy=-0.29, d=0.085)
    elif e == 'scared':
        eyes = E(w=0.072, h=0.1); br = dict(by=0.34, tilt=-0.06, curve=0.01)
        m = _mouth('open', w=0.15, cy=-0.29, a=0.025, d=0.05)
    elif e == 'sad':
        eyes = E(h=0.072, lid=0.75, lslant=-0.35); br = dict(by=0.29, tilt=-0.075, curve=0.0)
        m = _mouth('arc', w=0.12, cy=-0.29, a=-0.045, t=0.02)
    elif e == 'worried':
        eyes = E(w=0.064, h=0.09); br = dict(by=0.31, tilt=-0.06, curve=0.005)
        m = _mouth('wave', w=0.12, cy=-0.28, a=0.012, t=0.017)
    elif e == 'angry':
        eyes = E(w=0.064, h=0.075, lid=0.55, lslant=0.45); br = dict(by=0.225, tilt=0.09, curve=-0.005)
        m = _mouth('arc', w=0.12, cy=-0.29, a=-0.04, t=0.027)
    elif e == 'smug':
        eyes = E(w=0.064, h=0.075, lid=0.3, lslant=0.0)
        br = {'L': dict(by=0.31, tilt=0.02, curve=0.02), 'R': dict(by=0.255, tilt=0.0, curve=0.0)}
        m = _mouth('lop', w=0.12, cx=0.02, a=0.06, t=0.02)
    elif e == 'think':
        eyes = E(dx=0.025, dy=0.025)
        br = {'L': dict(by=0.33, tilt=0.0, curve=0.02), 'R': dict(by=0.255, tilt=0.03, curve=0.0)}
        m = _mouth('line', w=0.075, cx=0.05, a=0.018)
    elif e == 'blink':
        eyes = E(kind='line', w=0.062); br = dict(); m = _mouth('line', w=0.11)
    elif e == 'curious':
        eyes = E(w=0.068, h=0.092, dy=0.01)
        br = {'L': dict(by=0.33, tilt=0.02, curve=0.025), 'R': dict(by=0.28, tilt=-0.01, curve=0.015)}
        m = _mouth('O', w=0.048, cy=-0.28, d=0.045)
    elif e == 'isolated':
        eyes = E(h=0.068, lid=0.70, lslant=-0.22, dy=-0.015)
        br = dict(by=0.285, tilt=-0.055, curve=0.0)
        m = _mouth('arc', w=0.105, cy=-0.29, a=-0.032, t=0.018)
    elif e == 'fear':
        eyes = E(w=0.078, h=0.108)
        br = dict(by=0.35, tilt=-0.08, curve=0.012)
        m = _mouth('open', w=0.135, cy=-0.29, a=0.022, d=0.058)
    elif e == 'compassion':
        eyes = E(h=0.082, lid=0.88, lslant=-0.12)
        br = dict(by=0.305, tilt=-0.035, curve=0.024)
        m = _mouth('arc', w=0.14, cy=-0.265, a=0.048, t=0.02)
    elif e == 'relief':
        eyes = E(kind='happy', w=0.070, h=0.048)
        br = dict(by=0.315, tilt=-0.015, curve=0.028)
        m = _mouth('arc', w=0.165, cy=-0.255, a=0.068, t=0.022)
    elif e == 'suspicion':
        eyes = E(w=0.066, h=0.072, lid=0.45, lslant=0.18, dx=0.022)
        br = {'L': dict(by=0.25, tilt=0.06, curve=-0.004), 'R': dict(by=0.31, tilt=-0.02, curve=0.016)}
        m = _mouth('line', w=0.11, cx=0.01, a=-0.015, t=0.022)
    elif e == 'shame':
        eyes = E(h=0.066, lid=0.62, lslant=-0.28, dy=-0.028)
        br = dict(by=0.28, tilt=-0.07, curve=0.008)
        m = _mouth('arc', w=0.10, cy=-0.295, a=-0.04, t=0.018)
    elif e == 'empathy':
        eyes = E(w=0.070, h=0.092, lid=0.90, lslant=-0.10)
        br = dict(by=0.31, tilt=-0.04, curve=0.026)
        m = _mouth('arc', w=0.15, cy=-0.262, a=0.055, t=0.021)
    elif e == 'joy':
        eyes = E(kind='happy', w=0.078, h=0.056)
        br = dict(by=0.325, curve=0.032)
        m = _mouth('D', w=0.18, cy=-0.21, a=0.032, d=0.14)
    else:
        raise ValueError(e)
    if 'L' in br:
        bl, brr = _brow(1, **br['L']), _brow(-1, **br['R'])
    else:
        bl, brr = _brow(1, **br), _brow(-1, **br)
    (eL, gL), (eR, gR) = eyes
    return {'eyes': [eL, eR], 'glint': [gL, gR], 'brows': [bl, brr], 'mouth': [m]}


def _vis_mouth(v):
    return {'A': _mouth('D', w=0.13, cy=-0.225, a=0.008, d=0.13),
            'O': _mouth('O', w=0.06, cy=-0.28, d=0.075),
            'E': _mouth('open', w=0.16, cy=-0.27, a=0.025, d=0.045),
            'M': _mouth('line', w=0.1, t=0.024)}[v]


REGION_ORDER = ['eyes', 'brows', 'mouth', 'glint']


def _wrap(p, eps, face_scale=1.0):
    x, z = p[0] * FACE_SX * face_scale, p[1] * FACE_SY * face_scale
    zs = HEAD_H / 2 - HEAD_BEV
    r = HEAD_R
    if abs(z) > zs:  # follow the rounded top/bottom (circular bevel profile)
        dz = min(abs(z) - zs, HEAD_BEV * 0.97)
        r = HEAD_R - HEAD_BEV + math.sqrt(HEAD_BEV ** 2 - dz * dz)
        eps = eps / max(0.25, (r - HEAD_R + HEAD_BEV) / HEAD_BEV)
    r += eps
    th = x / r
    return Vector((r * math.sin(th), -r * math.cos(th), z)) + HEAD_C


def _flatten(shapes):
    """ordered list of (point2d, eps) for the mesh verts"""
    out = []
    for reg in REGION_ORDER:
        eps = EPS_GLINT if reg == 'glint' else EPS_FACE
        for top, bot in shapes[reg]:
            for i in range(NCOL):
                out.append((top[i], eps)); out.append((bot[i], eps))
    return out


def _face_object(name, mats, face_scale=1.0):
    base = _expr_shapes('neutral')
    flat = _flatten(base)
    verts = [_wrap(p, e, face_scale=face_scale) for p, e in flat]
    faces, fmat = [], []
    k = 0
    for ri, reg in enumerate(REGION_ORDER):
        mi = {'eyes': 0, 'brows': 0, 'mouth': 1, 'glint': 2}[reg]
        for _ in base[reg]:
            for i in range(NCOL - 1):
                a = k + 2 * i
                faces.append((a, a + 2, a + 3, a + 1)); fmat.append(mi)
            k += 2 * NCOL
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    for p, mi in zip(me.polygons, fmat):
        p.material_index = mi
    for m in mats:
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.shape_key_add(name='Basis', from_mix=False)
    # region index ranges
    ranges, k = {}, 0
    for reg in REGION_ORDER:
        n = len(base[reg]) * 2 * NCOL
        ranges[reg] = (k, k + n); k += n

    def add_key(kname, shapes, regions):
        sk = ob.shape_key_add(name=kname, from_mix=False)
        fl = _flatten(shapes)
        for reg in regions:
            a, b = ranges[reg]
            for i in range(a, b):
                sk.data[i].co = _wrap(fl[i][0], fl[i][1], face_scale=face_scale)
        return sk

    for e in EXPRS:
        if e == 'neutral':
            continue
        sh = _expr_shapes(e)
        add_key('eyes_' + e, sh, ['eyes', 'glint'])
        add_key('brows_' + e, sh, ['brows'])
        add_key('mouth_' + e, sh, ['mouth'])
    for v in VISEMES:
        sh = dict(base); sh['mouth'] = [_vis_mouth(v)]
        add_key('vis_' + v, sh, ['mouth'])
    for axis, d in (('look_x', (0.032, 0)), ('look_y', (0, 0.026))):
        sh = {}
        for reg in REGION_ORDER:
            if reg in ('eyes', 'glint'):
                sh[reg] = [([(p[0] + d[0], p[1] + d[1]) for p in t], [(p[0] + d[0], p[1] + d[1]) for p in b])
                           for t, b in base[reg]]
            else:
                sh[reg] = base[reg]
        sk = add_key(axis, sh, ['eyes', 'glint'])
        sk.slider_min = -1.0
    return ob


def _glasses(name, mat):
    bm = bmesh.new()
    eps = 0.05
    rects = []
    for side in (1, -1):
        cx, cy, hw, hh, t = side * EYE_X, EYE_Y, 0.12, 0.1, 0.024
        rects += [((cx - hw, cy + hh - t), (cx + hw, cy + hh)), ((cx - hw, cy - hh), (cx + hw, cy - hh + t)),
                  ((cx - hw, cy - hh), (cx - hw + t, cy + hh)), ((cx + hw - t, cy - hh), (cx + hw, cy + hh))]
    rects.append(((-0.08, EYE_Y + 0.03), (0.08, EYE_Y + 0.055)))
    for (x0, y0), (x1, y1) in rects:
        n = max(2, int((x1 - x0) / 0.02) + 1)
        vs = []
        for i in range(n):
            x = x0 + (x1 - x0) * i / (n - 1)
            for y in (y0, y1):
                for e in (eps, eps + 0.03):
                    vs.append(bm.verts.new(_wrap((x, y), e)))
        for i in range(n - 1):
            a = [vs[4 * i + j] for j in range(4)]; b = [vs[4 * (i + 1) + j] for j in range(4)]
            # 0:(y0,in) 1:(y0,out) 2:(y1,in) 3:(y1,out)
            for q in ((0, 1, 3, 2), (2, 3, 3, 2), (0, 2, 2, 0), (1, 3, 3, 1)):
                pass
            bm.faces.new((a[1], b[1], b[3], a[3]))   # front
            bm.faces.new((a[0], a[2], b[2], b[0]))   # back
            bm.faces.new((a[0], b[0], b[1], a[1]))   # bottom
            bm.faces.new((a[2], a[3], b[3], b[2]))   # top
    # temples
    for side in (1, -1):
        x = side * (EYE_X + 0.12)
        p = _wrap((x, EYE_Y + 0.07), eps + 0.015)
        tmp_c = Vector((side * (HEAD_R + 0.03), (p.y - HEAD_C.y + 0.15) / 2 - 0.05, 0)) + HEAD_C
        _add_rbox(bm, (side * (HEAD_R * 0.93 + 0.03), -0.2, HEAD_C.z + EYE_Y + 0.06), (0.03, 0.5, 0.03), bevel=0.01, seg=1)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    return _obj(name, me, mat, smooth=False)


# ---------------------------------------------------------------- hair (head-local coords, offset to HEAD_C)
def _hair(name, style, mat, mat2=None):
    if style == 'bald':
        return []
    H = HEAD_C
    P = lambda x, y, z: (H.x + x, H.y + y, H.z + z)
    obs = []
    bm = bmesh.new()

    def base(top=0.4):
        _add_rbox(bm, P(0, 0.03, 0.66), (1.36, 1.34, 0.4), bevel=0.16, seg=3)            # crown block
        _add_rbox(bm, P(0, 0.42, 0.22), (1.34, 0.5, 0.78), bevel=0.15, seg=3)            # back
        for s in (1, -1):
            _add_rbox(bm, P(s * 0.6, 0.12, 0.33), (0.18, 0.95, 0.58), bevel=0.07, seg=2)  # sides
        _add_rbox(bm, P(0.08, -0.6, 0.55), (1.1, 0.16, 0.16), bevel=0.07, seg=2)        # fringe edge

    if style == 'short':
        base()
        for i, x in enumerate((-0.42, -0.14, 0.14, 0.42)):  # chunky tufts on top
            _add_rbox(bm, P(x, -0.38 + 0.05 * (i % 2), 0.82), (0.36, 0.42, 0.18), bevel=0.08, seg=2,
                      rot=Euler((math.radians(-15), 0, math.radians(8 * (i - 1.5)))))
    elif style == 'curly':
        base()
        for el, n, rr in ((20, 12, 0.27), (46, 10, 0.28), (70, 6, 0.27), (90, 1, 0.28)):
            for k in range(n):
                az = 2 * math.pi * k / n + el * 0.05
                e = math.radians(el)
                v = Vector((math.cos(e) * math.sin(az), -math.cos(e) * math.cos(az), math.sin(e)))
                c = Vector((0, 0.05, 0.3)) + Vector((v.x * 0.66, v.y * 0.68, v.z * 0.52))
                if c.y < -0.2 and c.z - rr < 0.42:
                    continue
                _add_ico(bm, P(*c), rr, scale=(1, 1, 0.8), sub=1)
    elif style == 'spiky':
        base()
        for k in range(9):
            az = 2 * math.pi * k / 9
            d = Vector((0.45 * math.sin(az), -0.45 * math.cos(az) * 0.9 + 0.05, 1.0))
            b = Vector((0.42 * math.sin(az), -0.42 * math.cos(az) + 0.05, 0.7))
            _add_cone(bm, P(*b), d, 0.2, 0.5)
        _add_cone(bm, P(0, 0.05, 0.75), (0, -0.2, 1), 0.24, 0.55)
    elif style == 'cap':
        for s in (1, -1):
            _add_rbox(bm, P(s * 0.6, 0.12, 0.3), (0.18, 0.9, 0.5), bevel=0.07, seg=2)
        _add_rbox(bm, P(0, 0.42, 0.22), (1.3, 0.5, 0.6), bevel=0.15, seg=3)
        cb = bmesh.new()
        _add_cyl(cb, P(0, 0.02, 0.6), HEAD_R + 0.07, 0.48, seg=32, bevel=0.2)
        _add_rbox(cb, P(0, -0.86, 0.43), (1.0, 0.62, 0.07), bevel=0.03, seg=2)
        _add_cyl(cb, P(0, 0.02, 0.85), 0.07, 0.05, seg=12)
        me = bpy.data.meshes.new(name + '_cap'); cb.to_mesh(me); cb.free()
        obs.append(_obj(name + '_cap', me, mat2 or mat))
    elif style == 'long':
        base()
        _add_rbox(bm, P(0, 0.6, -0.25), (1.34, 0.3, 1.4), bevel=0.12, seg=3)
        for s in (1, -1):
            _add_rbox(bm, P(s * 0.66, 0.15, -0.02), (0.16, 0.85, 1.05), bevel=0.07, seg=2)
    elif style == 'pigtails':
        base()
        for s in (1, -1):
            _add_ico(bm, P(s * 0.8, 0.25, 0.1), 0.26, scale=(0.9, 0.9, 1.25), sub=2)
            _add_ico(bm, P(s * 0.68, 0.22, 0.32), 0.1, sub=1)
    elif style == 'bun':
        base()
        _add_ico(bm, P(0, 0.42, 0.88), 0.3, sub=2)
    elif style == 'grey_old':
        _add_rbox(bm, P(0, 0.42, 0.18), (1.34, 0.5, 0.55), bevel=0.15, seg=3)
        for s in (1, -1):
            _add_rbox(bm, P(s * 0.6, 0.15, 0.22), (0.18, 0.8, 0.45), bevel=0.07, seg=2)
    elif style == 'messy':
        # Iconic Roblox fluffy/layered swept teen hair (distinct protagonist silhouette)
        base()
        for x, y, z, sx, sy, sz, rx, ry, rz in (
            (-0.42, -0.52, 0.72, 0.46, 0.44, 0.24, -22, 12, -16),
            (-0.08, -0.58, 0.74, 0.50, 0.48, 0.25, -26, 6, -8),
            (0.28, -0.54, 0.70, 0.48, 0.44, 0.24, -24, -10, 12),
            (0.52, -0.30, 0.62, 0.34, 0.52, 0.24, -10, -18, 16),
            (-0.52, -0.26, 0.64, 0.34, 0.50, 0.24, -10, 18, -14),
            (0.0, 0.10, 0.88, 1.18, 1.05, 0.26, 4, 0, 0),
        ):
            _add_rbox(bm, P(x, y, z), (sx, sy, sz), bevel=0.08, seg=2,
                      rot=Euler((math.radians(rx), math.radians(ry), math.radians(rz))))
    elif style == 'side_sweep':
        # Clean classic Roblox side-parted swept hair
        base()
        _add_rbox(bm, P(0.14, -0.54, 0.68), (1.05, 0.34, 0.24), bevel=0.09, seg=2,
                  rot=Euler((math.radians(-18), math.radians(-8), math.radians(10))))
        _add_rbox(bm, P(-0.42, -0.42, 0.74), (0.48, 0.46, 0.22), bevel=0.09, seg=2,
                  rot=Euler((math.radians(-10), math.radians(10), math.radians(-12))))
    elif style == 'beanie':
        # Cozy blocky Roblox knit beanie + fringe tufts peeking out
        for s in (1, -1):
            _add_rbox(bm, P(s * 0.58, 0.14, 0.24), (0.18, 0.82, 0.46), bevel=0.07, seg=2)
        _add_rbox(bm, P(0, 0.42, 0.18), (1.28, 0.46, 0.52), bevel=0.14, seg=2)
        _add_rbox(bm, P(-0.18, -0.58, 0.46), (0.56, 0.18, 0.18), bevel=0.06, seg=2,
                  rot=Euler((math.radians(-15), 0, math.radians(-10))))
        cb = bmesh.new()
        _add_cyl(cb, P(0, 0.04, 0.66), HEAD_R + 0.08, 0.60, seg=32, bevel=0.22)
        _add_cyl(cb, P(0, 0.03, 0.42), HEAD_R + 0.11, 0.20, seg=32, bevel=0.06)
        _add_ico(cb, P(0, 0.08, 0.98), 0.18, sub=2)
        me = bpy.data.meshes.new(name + '_beanie'); cb.to_mesh(me); cb.free()
        obs.append(_obj(name + '_beanie', me, mat2 or mat))
    elif style == 'cap_backwards':
        # Backwards Roblox baseball cap + front spiky fringe
        for s in (1, -1):
            _add_rbox(bm, P(s * 0.58, 0.10, 0.26), (0.18, 0.86, 0.48), bevel=0.07, seg=2)
        for x, rz in ((-0.32, -14), (0.0, 0), (0.32, 14)):
            _add_rbox(bm, P(x, -0.58, 0.48), (0.34, 0.26, 0.18), bevel=0.06, seg=2,
                      rot=Euler((math.radians(-22), 0, math.radians(rz))))
        cb = bmesh.new()
        _add_cyl(cb, P(0, 0.02, 0.62), HEAD_R + 0.07, 0.48, seg=32, bevel=0.20)
        _add_rbox(cb, P(0, 0.84, 0.46), (0.96, 0.58, 0.08), bevel=0.03, seg=2)
        _add_cyl(cb, P(0, 0.02, 0.86), 0.07, 0.05, seg=12)
        me = bpy.data.meshes.new(name + '_cap_back'); cb.to_mesh(me); cb.free()
        obs.append(_obj(name + '_cap_back', me, mat2 or mat))
    else:
        raise ValueError(style)
    if len(bm.verts):
        me = bpy.data.meshes.new(name); bm.to_mesh(me)
        obs.append(_obj(name, me, mat, smooth=style not in ('curly', 'spiky'), ang=40))
    bm.free()
    return obs


# ---------------------------------------------------------------- build
def _parent(ob, arm, bname):
    bone = arm.data.bones[bname]
    mw = ob.matrix_basis.copy()
    ob.parent = arm
    ob.parent_type = 'BONE'
    ob.parent_bone = bname
    ob.matrix_parent_inverse = (bone.matrix_local @ Matrix.Translation((0, bone.length, 0))).inverted()
    ob.matrix_basis = mw


def _shade_col(rgb, f):
    return tuple(max(0, min(1, c * f)) for c in rgb)



# ---------------------------------------------------------------- shirt prints (Beta Version)
from pathlib import Path as _Path
_WM = _Path(__file__).resolve().parents[1] / 'assets' / 'brand' / 'bv-wordmark-transparent.png'
_WMB = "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"
def _wm_image():
    im = bpy.data.images.get('bv_print')
    if im: return im
    if _WM.exists():
        im = bpy.data.images.load(str(_WM)); im.name = 'bv_print'
    else:
        import base64, tempfile, os
        p = os.path.join(tempfile.gettempdir(), 'bv_print.png'); open(p, 'wb').write(base64.b64decode(_WMB))
        im = bpy.data.images.load(p); im.name = 'bv_print'
    im.pack(); return im

def _print_mat(plate):
    nm = 'rbx_print_plate' if plate else 'rbx_print'
    m = bpy.data.materials.get(nm)
    if m: return m
    m = bpy.data.materials.new(nm); m.use_nodes = True; nt = m.node_tree
    b = nt.nodes.get('Principled BSDF'); tx = nt.nodes.new('ShaderNodeTexImage'); tx.image = _wm_image()
    tx.interpolation = 'Cubic'
    b.inputs['Roughness'].default_value = 0.6
    if plate:  # light print on a dark printed patch: reads on any shirt colour
        mx = nt.nodes.new('ShaderNodeMix'); mx.data_type = 'RGBA'
        mx.inputs[6].default_value = (0.012, 0.016, 0.03, 1)
        nt.links.new(tx.outputs['Alpha'], mx.inputs[0]); nt.links.new(tx.outputs['Color'], mx.inputs[7])
        nt.links.new(mx.outputs[2], b.inputs['Base Color'])
    else:
        nt.links.new(tx.outputs['Color'], b.inputs['Base Color']); nt.links.new(tx.outputs['Alpha'], b.inputs['Alpha'])
        try: m.surface_render_method = 'BLENDED'
        except Exception: pass
    return m

def _print_plane(name, center, width, back=False, plate=True):
    """Flat print on a body surface. Front faces -Y; back=True faces +Y. Aspect follows the wordmark."""
    im = _wm_image(); w = width; h = width * im.size[1] / max(1, im.size[0])
    if plate: w, h = w * 1.08, h * 1.25
    me = bpy.data.meshes.new(name); x0, x1, z0, z1 = -w / 2, w / 2, -h / 2, h / 2
    if back: vs = [(x1, 0, z0), (x0, 0, z0), (x0, 0, z1), (x1, 0, z1)]
    else: vs = [(x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1)]
    me.from_pydata(vs, [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new(); su = 0.04 if plate else 0.0; sv = 0.1 if plate else 0.0
    for i, (u, v) in enumerate(((0 - su, 0 - sv), (1 + su, 0 - sv), (1 + su, 1 + sv), (0 - su, 1 + sv))): uv.data[i].uv = (u, v)
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.append(_print_mat(plate)); ob.location = center
    for img_node in ob.data.materials[0].node_tree.nodes:
        if img_node.type == 'TEX_IMAGE': img_node.extension = 'CLIP'
    return ob

def make_char(name, spec):
    sc = bpy.context.scene
    skin = spec.get('skin', (1.0, 0.8, 0.6))
    shirt = spec.get('shirt', (0.2, 0.5, 0.9))
    pants = spec.get('pants', (0.15, 0.2, 0.5))
    shoes = spec.get('shoes', (0.12, 0.12, 0.14))
    hcol = spec.get('hair_color', (0.3, 0.18, 0.08))
    extras = spec.get('extras', [])
    sleeves = spec.get('sleeves', 'long' if ({'cardigan', 'hoodie', 'varsity'} & set(extras)) else 'short')
    style_id = spec.get('style')
    face_scale = float(spec.get('face_scale', 1.22 if style_id == 'ROBLOX_CLASSIC_STORY_R2' else 1.0))
    cloth_rough = 0.42 if style_id == 'ROBLOX_CLASSIC_STORY_R2' else 0.50
    skin_rough = 0.36 if style_id == 'ROBLOX_CLASSIC_STORY_R2' else 0.40

    ad = bpy.data.armatures.new(name + '_rig')
    arm = bpy.data.objects.new(name, ad)
    sc.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    for o in bpy.context.selected_objects:
        o.select_set(False)
    arm.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    for bn, h, t, p in BONES:
        eb = ad.edit_bones.new(bn)
        eb.head, eb.tail = h, t
        if p:
            eb.parent = ad.edit_bones[p]
            eb.use_connect = False
    bpy.ops.object.mode_set(mode='OBJECT')
    for pb in arm.pose.bones:
        pb.rotation_mode = 'QUATERNION'
    ad.display_type = 'STICK'
    arm.show_in_front = False
    arm.hide_render = True

    M_skin = _cmat(skin, 'skin', rough=skin_rough)
    M_shirt = _cmat(shirt, 'cloth', rough=cloth_rough, sheen=0.22)
    M_sleeve = _cmat(spec.get('sleeve_color', (0.95, 0.94, 0.90) if 'varsity' in extras else shirt),
                     'sleeve', rough=cloth_rough, sheen=0.22)
    M_pants = _cmat(pants, 'cloth', rough=cloth_rough + 0.04, sheen=0.20)
    M_shoes = _cmat(shoes, 'shoe', rough=0.42)
    M_hair = _cmat(hcol, 'hair', rough=0.46, sheen=0.28)
    parts = []

    def add(ob, bone, role):
        ob['rbx_role'] = role
        ob['rbx_owner'] = name
        _parent(ob, arm, bone)
        parts.append(ob)

    add(_rbox(name + '_torso', (0, 0, 3.2), (2.0, 1.0, 1.6), M_shirt, bevel=0.1), 'torso', 'torso')
    add(_rbox(name + '_hips', (0, 0, 2.2), (1.98, 0.98, 0.42), M_pants, bevel=0.1), 'torso', 'torso')
    add(_head_mesh(name + '_head', M_skin), 'head', 'head')
    for s, sd in ((1, 'L'), (-1, 'R')):
        add(_rbox(name + '_upper_arm.' + sd, (1.5 * s, 0, 3.5), (0.96, 0.96, 1.0), M_sleeve, bevel=0.1), 'upper_arm.' + sd, 'arm')
        add(_rbox(name + '_lower_arm.' + sd, (1.5 * s, 0, 2.66), (0.94, 0.94, 0.68),
                  M_sleeve if sleeves == 'long' else M_skin, bevel=0.1), 'lower_arm.' + sd, 'arm')
        add(_rbox(name + '_hand.' + sd, (1.5 * s, 0, 2.15), (0.92, 0.92, 0.3), M_skin, bevel=0.1), 'hand.' + sd, 'arm')
        add(_rbox(name + '_upper_leg.' + sd, (0.5 * s, 0, 1.5), (0.97, 0.97, 1.0), M_pants, bevel=0.1), 'upper_leg.' + sd, 'leg')
        add(_rbox(name + '_lower_leg.' + sd, (0.5 * s, 0, 0.64), (0.96, 0.96, 0.72), M_pants, bevel=0.1), 'lower_leg.' + sd, 'leg')
        add(_rbox(name + '_foot.' + sd, (0.5 * s, -0.06, 0.13), (0.96, 1.1, 0.26), M_shoes, bevel=0.08), 'foot.' + sd, 'leg')

    # face
    M_ink = _mat('rbx_face_ink', (0.012, 0.012, 0.018), rough=0.50)
    M_mouth = _mat('rbx_face_mouth', (0.06, 0.012, 0.015), rough=0.52)
    M_glint = _mat('rbx_face_glint', (1, 1, 1), rough=0.35, emit=True)
    fo = _face_object(name + '_face', [M_ink, M_mouth, M_glint], face_scale=face_scale)
    fo['rbx_role'] = 'face'
    fo['rbx_owner'] = name
    _parent(fo, arm, 'head')
    # hair
    for ob in _hair(name + '_hair', spec.get('hair', 'short'), M_hair,
                    _cmat(spec.get('cap_color', spec.get('accent_color', (0.1, 0.3, 0.85))), 'cap', rough=0.48)):
        ob['rbx_role'] = 'hair'
        ob['rbx_owner'] = name
        _parent(ob, arm, 'head')
    # extras
    if 'glasses' in extras:
        g = _glasses(name + '_glasses', _mat('rbx_glasses', (0.05, 0.05, 0.06), rough=0.35))
        g['rbx_role'] = 'acc'; g['rbx_owner'] = name; _parent(g, arm, 'head')
    acc = []
    accent_rgb = spec.get('accent_color', (0.96, 0.96, 0.98))
    M_acc = _cmat(accent_rgb, 'accent', rough=cloth_rough)
    if 'hoodie' in extras:
        # Layered classic Roblox hoodie: hood collar behind neck, front kangaroo pouch, drawstrings, chest stripe
        M_hood = _cmat(_shade_col(shirt, 0.86), 'hood', rough=cloth_rough)
        acc.append(_rbox(name + '_hood_back', (0, 0.54, 3.82), (1.36, 0.42, 0.52), M_hood, bevel=0.10))
        acc.append(_rbox(name + '_hood_collar', (0, 0.0, 3.96), (1.42, 0.96, 0.22), M_hood, bevel=0.08))
        acc.append(_rbox(name + '_pouch', (0, -0.525, 2.74), (1.32, 0.12, 0.48), M_hood, bevel=0.05))
        acc.append(_rbox(name + '_hood_stripe', (0, -0.515, 3.38), (2.02, 0.06, 0.24), M_acc, bevel=0.02))
        for s in (-0.24, 0.24):
            acc.append(_rbox(name + f'_draw_{s:+.2f}', (s, -0.54, 3.62), (0.07, 0.06, 0.46), M_acc, bevel=0.02))
    if 'varsity' in extras:
        # Classic Roblox varsity/letterman jacket with hem trim, snap placket, and chest patch
        acc.append(_rbox(name + '_v_collar', (0, 0.0, 3.98), (1.32, 0.98, 0.16), M_acc, bevel=0.05))
        acc.append(_rbox(name + '_v_hem', (0, 0.0, 2.48), (2.04, 1.04, 0.18), M_acc, bevel=0.04))
        acc.append(_rbox(name + '_v_placket', (0, -0.515, 3.22), (0.16, 0.06, 1.38), M_acc, bevel=0.02))
        acc.append(_rbox(name + '_v_patch', (-0.48, -0.52, 3.48), (0.42, 0.06, 0.42), M_acc, bevel=0.04))
    if 'stripe' in extras:
        acc.append(_rbox(name + '_stripe_main', (0, 0.0, 3.36), (2.03, 1.03, 0.26), M_acc, bevel=0.02))
        acc.append(_rbox(name + '_stripe_sub', (0, 0.0, 3.04), (2.03, 1.03, 0.10), M_acc, bevel=0.01))
    if 'scarf' in extras:
        M_sc = _cmat(spec.get('scarf_color', accent_rgb), 'scarf', rough=0.55)
        acc.append(_rbox(name + '_scarf_ring', (0, -0.02, 3.98), (1.46, 1.12, 0.30), M_sc, bevel=0.10))
        acc.append(_rbox(name + '_scarf_tail', (0.34, -0.56, 3.36), (0.36, 0.14, 0.95), M_sc, bevel=0.06))
    if 'headphones' in extras:
        M_hp = _cmat(spec.get('headphones_color', (0.12, 0.14, 0.18)), 'hp', rough=0.35)
        M_hpa = _cmat(spec.get('accent_color', (0.20, 0.78, 0.98)), 'hpa', rough=0.35)
        acc.append(_rbox(name + '_hp_band', (0, 0.38, 3.96), (1.32, 0.22, 0.18), M_hp, bevel=0.06))
        for s in (-1, 1):
            acc.append(_rbox(name + f'_hp_cup_{s}', (s * 0.62, -0.20, 3.88), (0.24, 0.42, 0.42), M_hp, bevel=0.08))
            acc.append(_rbox(name + f'_hp_trim_{s}', (s * 0.72, -0.20, 3.88), (0.06, 0.30, 0.30), M_hpa, bevel=0.04))
    if 'backpack' in extras:
        M_bp = _cmat(spec.get('backpack_color', (0.18, 0.22, 0.30)), 'bp', rough=0.52)
        M_bpa = _cmat(accent_rgb, 'bpa', rough=0.45)
        acc.append(_rbox(name + '_bp_main', (0, 0.78, 3.24), (1.44, 0.62, 1.38), M_bp, bevel=0.12))
        acc.append(_rbox(name + '_bp_pouch', (0, 1.10, 2.94), (1.06, 0.24, 0.62), M_bpa, bevel=0.07))
        for s in (-0.64, 0.64):
            acc.append(_rbox(name + f'_bp_strap_{s:+.2f}', (s, -0.51, 3.30), (0.22, 0.08, 1.32), M_bp, bevel=0.03))
    if 'collar' in extras or 'tie' in extras:
        cc = _cmat(_shade_col(shirt, 0.92), 'collar', rough=0.5)
        for s in (1, -1):
            bmc = bmesh.new()
            _add_rbox(bmc, (0.25 * s, -0.51, 3.86), (0.42, 0.08, 0.2), bevel=0.03, seg=2,
                      rot=Euler((0, math.radians(-28 * s), 0)))
            me = bpy.data.meshes.new(name + '_collar' + str(s)); bmc.to_mesh(me); bmc.free()
            acc.append(_obj(name + '_collar' + str(s), me, cc))
    if 'tie' in extras:
        tc = _cmat(spec.get('tie_color', (0.8, 0.08, 0.08)), 'tie', rough=0.45)
        acc.append(_rbox(name + '_tieknot', (0, -0.53, 3.85), (0.2, 0.08, 0.17), tc, bevel=0.03))
        acc.append(_rbox(name + '_tie', (0, -0.525, 3.25), (0.24, 0.06, 1.0), tc, bevel=0.03))
    if 'pocket' in extras:
        acc.append(_rbox(name + '_pocket', (0.52, -0.51, 3.45), (0.38, 0.04, 0.34),
                         _cmat(_shade_col(shirt, 0.82), 'pocket', rough=0.5), bevel=0.03))
    if 'apron' in extras:
        ac = _cmat(spec.get('apron_color', (0.97, 0.97, 0.95)), 'apron', rough=0.55)
        acc.append(_rbox(name + '_apron', (0, -0.525, 2.75), (1.4, 0.06, 1.5), ac, bevel=0.04))
        acc.append(_rbox(name + '_apron_bib', (0, -0.525, 3.65), (0.9, 0.06, 0.45), ac, bevel=0.04))
        acc.append(_rbox(name + '_apron_pocket', (0, -0.565, 2.45), (0.7, 0.04, 0.32),
                         _cmat((0.9, 0.55, 0.6), 'apronpk', rough=0.5), bevel=0.03))
    if 'cardigan' in extras:
        inner = _cmat(spec.get('inner_color', (0.96, 0.95, 0.9)), 'inner', rough=0.5)
        acc.append(_rbox(name + '_inner', (0, -0.505, 3.35), (0.42, 0.04, 1.3), inner, bevel=0.02))
        bc = _cmat(_shade_col(shirt, 0.6), 'button', rough=0.4)
        for z in (3.5, 3.15, 2.8):
            acc.append(_rbox(name + '_btn%.1f' % z, (0.27, -0.53, z), (0.08, 0.04, 0.08), bc, bevel=0.02))
    for ob in acc:
        ob['rbx_role'] = 'acc'
        ob['rbx_owner'] = name
        _parent(ob, arm, 'torso')
        parts.append(ob)

    # Beta Version prints: optional via spec['branding'] or env BLOX_BRANDING=1 (clean by default; fixed pocket overlap)
    use_branding = spec.get('branding')
    if use_branding is None:
        use_branding = os.environ.get('BLOX_BRANDING', '0') == '1'
    if use_branding:
        prints = []
        if not ({'tie', 'apron', 'cardigan', 'pocket'} & set(extras)):
            prints.append(_print_plane(name + '_print_chest', (0, -0.512, 3.3), 1.45))
        prints.append(_print_plane(name + '_print_back', (0, 0.512, 3.35), 1.6, back=True))
        for ob in prints:
            ob['rbx_role'] = 'acc'; _parent(ob, arm, 'torso'); parts.append(ob)
        if spec.get('hair') == 'cap':
            cp = _print_plane(name + '_print_cap', (HEAD_C.x, HEAD_C.y - 0.735, HEAD_C.z + 0.62), 0.62, plate=False)
            cp['rbx_role'] = 'hair'; _parent(cp, arm, 'head')

    h = spec.get('height', 1.0)
    arm.scale = (h, h, h)
    arm['rbx_height'] = h
    arm['rbx_face'] = fo.name
    arm.rotation_mode = 'XYZ'
    return arm


def body_parts(arm):
    return [c for c in arm.children if c.type == 'MESH']


# ---------------------------------------------------------------- animation helpers
def _key(dp_owner, path, frame, interp='LINEAR'):
    dp_owner.keyframe_insert(path, frame=frame)


def _set_interp(arm_or_key, interp='LINEAR'):
    pass


def place(arm, frame, loc, yaw_deg):
    arm.location = loc
    arm.rotation_euler = (0, 0, math.radians(yaw_deg))
    arm.keyframe_insert('location', frame=frame)
    arm.keyframe_insert('rotation_euler', frame=frame)


def _R(x=0, y=0, z=0):
    return Euler((math.radians(x), math.radians(y), math.radians(z)), 'XYZ').to_matrix()


def _arm_fk(side, fwd=0, out=0, elbow=0, spread=0, wrist=0):
    """side +1 = L (+X), -1 = R. fwd: raise forward, out: raise sideways, elbow: forearm bend forward,
    spread: forearm swing outward (+) / across body (-)."""
    s = 'L' if side > 0 else 'R'
    return {'upper_arm.' + s: _R(-fwd, -side * out, 0),
            'lower_arm.' + s: _R(-elbow, 0, side * spread),
            'hand.' + s: _R(-wrist, 0, 0)}


def _arm_ik(side, target, pole=(0, 0.3, -1)):
    """two-bone IK in rest armature space. target = wrist point."""
    s = 'L' if side > 0 else 'R'
    S = Vector((1.5 * side, 0, SHOULDER_Z))
    T = Vector(target)
    d = T - S
    D = min(d.length, L_UP + L_LO - 1e-3)
    dn = d.normalized()
    a = (L_UP ** 2 + D ** 2 - L_LO ** 2) / (2 * D)
    h = math.sqrt(max(0, L_UP ** 2 - a * a))
    p = Vector((pole[0] * side, pole[1], pole[2]))
    p = (p - p.dot(dn) * dn).normalized()
    E = S + dn * a + p * h
    T2 = S + dn * D
    u = (E - S).normalized()
    f = (T2 - E).normalized()
    nperp = f - f.dot(u) * u
    if nperp.length < 1e-4:
        nperp = Vector((0, -1, 0)) - Vector((0, -1, 0)).dot(u) * u
    n = nperp.normalized()
    Rm = Matrix((n.cross(u), -n, -u)).transposed()  # columns
    e = math.degrees(u.angle(f))
    return {'upper_arm.' + s: Rm, 'lower_arm.' + s: _R(-e, 0, 0), 'hand.' + s: _R()}


def _leg(side, fwd=0, knee=0, foot=0, out=0):
    s = 'L' if side > 0 else 'R'
    return {'upper_leg.' + s: _R(-fwd, -side * out, 0), 'lower_leg.' + s: _R(knee, 0, 0),
            'foot.' + s: _R(foot, 0, 0)}


def _idle(t, talk=False):
    br = math.sin(2 * math.pi * t / 3.2)
    sh = math.sin(2 * math.pi * t / 6.0)
    dx = 0.045 * sh
    beta = math.degrees(math.asin(dx / HIP_Z))
    P = {'torso': _R(0.8 * br, -1.2 * sh, 1.5 * math.sin(2 * math.pi * t / 7.3)),
         'head': _R(-1.0 * br + (2 * math.sin(2 * math.pi * t * 0.7) if talk else 0),
                    1.5 * sh, 3 * math.sin(2 * math.pi * t / 5.1) + (4 * math.sin(2 * math.pi * t * 0.31) if talk else 0))}
    P.update(_arm_fk(1, fwd=2, out=3 + 1.2 * br, elbow=6))
    P.update(_arm_fk(-1, fwd=2, out=3 + 1.2 * br, elbow=6))
    for s in (1, -1):
        P['upper_leg.' + ('L' if s > 0 else 'R')] = _R(0, beta, 0)
    root = Vector((dx, 0, 0.012 * br - 0.012))
    if talk:
        g1 = 0.5 + 0.5 * math.sin(2 * math.pi * 0.85 * t)
        g2 = 0.5 + 0.5 * math.sin(2 * math.pi * 0.6 * t + 1.3)
        P.update(_arm_fk(-1, fwd=14 + 10 * g1, out=6, elbow=30 + 35 * g1, spread=12 * g2))
        P.update(_arm_fk(1, fwd=6 + 6 * g2, out=5, elbow=12 + 30 * g2 * (1 - g1 * 0.5), spread=8 * g1))
    return P, root


def _walk(t, run=False):
    T = 0.6 if run else 1.0
    c = (t / T) % 1.0
    w = 2 * math.pi * c
    A = 38 if run else 21.8
    K = 95 if run else 45
    B = 50 if run else 24
    th = A * math.sin(w)
    P = {}
    for s, ph in ((1, 0), (-1, math.pi)):
        thl = A * math.sin(w + ph)
        sw = max(0.0, math.cos(w + ph))
        knee = K * sw ** 1.3 + (8 if run else 3)
        P.update(_leg(s, fwd=thl, knee=knee, foot=0.85 * (thl - knee)))
        aphase = -math.sin(w + ph)
        P.update(_arm_fk(s, fwd=B * aphase, out=4, elbow=(80 if run else 14) + (10 if run else 12) * max(0, aphase)))
    lean = 12 if run else 2
    P['torso'] = _R(lean + (2 if run else 1) * math.cos(2 * w), 0, (8 if run else 5) * math.sin(w))
    P['head'] = _R(-lean * 0.6, 0, -(6 if run else 4) * math.sin(w))
    dz = HIP_Z * math.cos(math.radians(th)) - HIP_Z
    if run:
        dz += 0.18 * abs(math.sin(w)) - 0.1
    return P, Vector((0, 0, dz))


def _static(anim, t):
    P, root = {}, Vector()
    osc = math.sin(2 * math.pi * t)
    if anim == 'point':
        P.update(_arm_fk(-1, fwd=88, out=6, elbow=0))
        P.update(_arm_fk(1, fwd=3, out=4, elbow=10))
        P['torso'] = _R(2, 0, -6); P['head'] = _R(0, 0, -4)
    elif anim == 'shrug':
        for s in (1, -1):
            P.update(_arm_fk(s, fwd=8, out=22, elbow=78, spread=40))
        P['head'] = _R(-4, 10, 0); P['torso'] = _R(-3, 0, 0)
    elif anim == 'shock':
        for s in (1, -1):
            P.update(_arm_fk(s, fwd=90, out=10, elbow=130, spread=30))  # hands up beside/behind head
        P['torso'] = _R(-9, 0, 0); P['head'] = _R(-8, 0, 0)
        root = Vector((0, 0.08, 0))
    elif anim == 'scared':
        for s in (1, -1):
            P.update(_arm_fk(s, fwd=80, out=-10, elbow=130, spread=-30))  # hands beside the head, behind face plane
        P['torso'] = _R(6, 0, 0); P['head'] = _R(6, 0, 0)
        tr = 0.6 * math.sin(2 * math.pi * 9 * t)
        P['torso'] = _R(6 + tr, 0, tr)
        root = Vector((0, 0, -0.04))
    elif anim == 'cheer':
        pump = 0.5 + 0.5 * math.sin(2 * math.pi * 1.6 * t)
        for s in (1, -1):
            P.update(_arm_fk(s, fwd=12, out=150 + 12 * pump, elbow=12 + 15 * (1 - pump)))
        P['torso'] = _R(-4, 0, 0); P['head'] = _R(-10, 0, 0)
        root = Vector((0, 0, 0.12 * pump))
    elif anim == 'eat':
        k = 0.5 - 0.5 * math.cos(2 * math.pi * 0.7 * t)
        P.update(_arm_fk(-1, fwd=70 + 50 * k, out=20 * k, elbow=50 + 10 * k, spread=-100 + 10 * k))
        P.update(_arm_fk(1, fwd=42, out=6, elbow=50, spread=-10))
        P['head'] = _R(8 - 6 * k, 0, -4 * k)
    elif anim == 'cross_arms':
        P.update(_arm_fk(1, fwd=70, out=0, elbow=60, spread=-90))
        P.update(_arm_fk(-1, fwd=80, out=0, elbow=72, spread=-90))
        P['torso'] = _R(-2, 0, 0); P['head'] = _R(-3, 4, 0)
    elif anim == 'think':
        P.update(_arm_fk(-1, fwd=120, out=20, elbow=60, spread=-90))
        P.update(_arm_fk(1, fwd=70, out=0, elbow=60, spread=-90))
        P['head'] = _R(-6, -6, -10 + 3 * math.sin(2 * math.pi * 0.3 * t))
    elif anim == 'sad':
        for s in (1, -1):
            P.update(_arm_fk(s, fwd=6, out=1, elbow=6))
        P['torso'] = _R(13, 0, 0); P['head'] = _R(22, 0, 0)
        root = Vector((0, 0, -0.04))
    elif anim == 'angry':
        sh = math.sin(2 * math.pi * 6 * t) * 1.2
        for s in (1, -1):
            P.update(_arm_fk(s, fwd=-6, out=14 + sh, elbow=40, spread=-8))
        P['torso'] = _R(9, 0, sh); P['head'] = _R(6, 0, 0)
    elif anim == 'wave':
        P.update(_arm_fk(-1, fwd=10, out=145 + 15 * math.sin(2 * math.pi * 1.8 * t), elbow=18))
        P.update(_arm_fk(1, fwd=2, out=4, elbow=8))
        P['torso'] = _R(0, -4, 0); P['head'] = _R(-3, 5, 0)
    elif anim == 'sit':
        for s in (1, -1):
            P.update(_leg(s, fwd=90, knee=90, out=2))
            P.update(_arm_fk(s, fwd=28, out=4, elbow=38))
        P['torso'] = _R(-3, 0, 0)
        root = Vector((0, 0, 1.6 + 0.485 - HIP_Z))
    elif anim == 'facepalm':
        P.update(_arm_fk(-1, fwd=120, out=20, elbow=50, spread=-70))
        P.update(_arm_fk(1, fwd=4, out=3, elbow=10))
        P['torso'] = _R(8, 0, -6); P['head'] = _R(14, 8, -10)
    elif anim == 'nod':
        k = math.sin(2 * math.pi * min(1.0, t * 1.4)) * math.exp(-t * 0.6)
        P.update(_arm_fk(1, fwd=8, out=5, elbow=18))
        P.update(_arm_fk(-1, fwd=12, out=6, elbow=24))
        P['torso'] = _R(3 * k, 0, 0); P['head'] = _R(18 * k, 0, 0)
    elif anim == 'headshake':
        k = math.sin(2 * math.pi * min(1.5, t * 2.2)) * math.exp(-t * 0.5)
        P.update(_arm_fk(1, fwd=6, out=8, elbow=22))
        P.update(_arm_fk(-1, fwd=10, out=10, elbow=26))
        P['torso'] = _R(0, 0, -3 * k); P['head'] = _R(2, 0, 24 * k)
    elif anim == 'flinch':
        k = math.sin(math.pi * min(1.0, t / 0.45))
        for s in (1, -1):
            P.update(_arm_fk(s, fwd=40 * k + 12, out=18 * k + 6, elbow=75 * k + 20, spread=18 * k))
        P['torso'] = _R(-10 * k, 0, 0); P['head'] = _R(-12 * k, 0, 0)
        root = Vector((0, 0.16 * k, -0.05 * k))
    elif anim == 'slump':
        k = min(1.0, t / 0.45)
        for s in (1, -1):
            P.update(_arm_fk(s, fwd=8 * k, out=2, elbow=8 * k))
        P['torso'] = _R(16 * k, 0, 0); P['head'] = _R(20 * k, 0, 0)
        root = Vector((0, 0, -0.08 * k))
    elif anim == 'jump_joy':
        u = min(1.0, t / 0.65)
        hop = math.sin(math.pi * u)
        for s in (1, -1):
            P.update(_arm_fk(s, fwd=15, out=140 + 20 * hop, elbow=12))
            P.update(_leg(s, fwd=-12 * hop, knee=28 * hop, foot=-10 * hop))
        P['torso'] = _R(-6 * hop, 0, 0); P['head'] = _R(-10 * hop, 0, 0)
        root = Vector((0, 0, 0.55 * hop))
    elif anim == 'surrender':
        for s in (1, -1):
            P.update(_arm_fk(s, fwd=25, out=115, elbow=55, spread=15))
        P['torso'] = _R(-4, 0, 0); P['head'] = _R(-4, 0, 0)
    elif anim == 'head_tilt':
        k = min(1.0, t / 0.25)
        P.update(_arm_fk(1, fwd=8, out=5, elbow=20))
        P.update(_arm_fk(-1, fwd=16, out=8, elbow=35))
        P['torso'] = _R(3 * k, 4 * k, 0); P['head'] = _R(-3 * k, 18 * k, -6 * k)
    elif anim == 'what':
        k = min(1.0, t / 0.3)
        for s in (1, -1):
            P.update(_arm_fk(s, fwd=32 * k, out=34 * k, elbow=72 * k, spread=42 * k))
        P['torso'] = _R(-4 * k, 0, 0); P['head'] = _R(-6 * k, 8 * k, 0)
    elif anim == 'clap':
        c = 0.5 - 0.5 * math.cos(2 * math.pi * 3.0 * t)
        for s in (1, -1):
            P.update(_arm_fk(s, fwd=62, out=-6 + 14 * c, elbow=68, spread=-72 + 28 * c))
        P['torso'] = _R(2, 0, 0); P['head'] = _R(-4, 0, 3 * math.sin(2 * math.pi * 1.5 * t))
    elif anim == 'lean_in':
        br = math.sin(2 * math.pi * t / 3.0)
        P.update(_arm_fk(1, fwd=18, out=10, elbow=32, spread=-15))
        P.update(_arm_fk(-1, fwd=24, out=12, elbow=40, spread=-15))
        P['torso'] = _R(14 + 1.5 * br, 0, 0); P['head'] = _R(-12 - 1.0 * br, 4 * math.sin(2 * math.pi * t / 4.2), 0)
        root = Vector((0, -0.14, -0.04))
    elif anim == 'sit_bench':
        # Calibrated to props.bench / park_bench_wide seat_top=1.45, backrest y=+0.62
        br = math.sin(2 * math.pi * t / 3.4)
        for s in (1, -1):
            P.update(_leg(s, fwd=90, knee=88, foot=4, out=2))
            P.update(_arm_fk(s, fwd=22, out=4, elbow=34, spread=-6))
        P['torso'] = _R(-2 + 0.8 * br, 0, 0)
        P['head'] = _R(2 - 0.8 * br, 0, 2 * math.sin(2 * math.pi * t / 5.2))
        root = Vector((0, -0.16, 1.45 + 0.49 - HIP_Z))
    elif anim == 'sit_scared':
        tr = 0.7 * math.sin(2 * math.pi * 7.5 * t)
        for s in (1, -1):
            P.update(_leg(s, fwd=90, knee=92, foot=6, out=1))
            P.update(_arm_fk(s, fwd=36, out=-4, elbow=58, spread=-22))
        P['torso'] = _R(11 + tr, 0, tr * 0.5)
        P['head'] = _R(14, -4, 4 * math.sin(2 * math.pi * t / 3.5))
        root = Vector((0, -0.16, 1.45 + 0.48 - HIP_Z))
    elif anim == 'comfort_sit':
        br = math.sin(2 * math.pi * t / 3.6)
        for s in (1, -1):
            P.update(_leg(s, fwd=90, knee=88, foot=4, out=2))
        P.update(_arm_fk(1, fwd=20, out=5, elbow=32, spread=-6))
        P.update(_arm_fk(-1, fwd=26, out=10, elbow=40, spread=-10))
        P['torso'] = _R(3 + 0.7 * br, 0, -10)
        P['head'] = _R(3 - 0.6 * br, 4, -12 + 2 * math.sin(2 * math.pi * t / 4.4))
        root = Vector((0, -0.16, 1.45 + 0.49 - HIP_Z))
    elif anim == 'reach_shoulder':
        # Calibrated comforting reach with character-left (+X) arm toward companion on viewer-right without torso clipping
        u = min(1.0, max(0.0, t / 0.55))
        e = u * u * (3 - 2 * u)
        for s in (1, -1):
            P.update(_leg(s, fwd=90, knee=88, foot=4, out=2))
        P.update(_arm_fk(-1, fwd=20, out=5, elbow=32))
        P.update(_arm_fk(1, fwd=24 + 26 * e, out=8 + 30 * e, elbow=28 + 14 * e, spread=-10 * e))
        P['torso'] = _R(3 * e, 3 * e, 10 * e)
        P['head'] = _R(2, -4 * e, 12 * e)
        root = Vector((0, -0.16, 1.45 + 0.49 - HIP_Z))
    elif anim == 'look_up':
        u = min(1.0, max(0.0, t / 0.4))
        e = u * u * (3 - 2 * u)
        for s in (1, -1):
            P.update(_arm_fk(s, fwd=6, out=5 + 3 * e, elbow=14))
        P['torso'] = _R(-4 * e, 0, 0)
        P['head'] = _R(-26 * e, 4 * e, 3 * math.sin(2 * math.pi * t / 3.8))
    elif anim == 'hesitate':
        u = min(1.0, max(0.0, t / 0.45))
        e = u * u * (3 - 2 * u)
        P.update(_arm_fk(1, fwd=10, out=4, elbow=20))
        P.update(_arm_fk(-1, fwd=26 * e, out=10 * e, elbow=48 * e))
        P['torso'] = _R(5 * e, 0, -4 * e)
        P['head'] = _R(4 * e, 8 * e, -5 * e)
        root = Vector((0, -0.06 * e, 0))
    elif anim == 'warm_smile_stand':
        br = math.sin(2 * math.pi * t / 3.4)
        for s in (1, -1):
            P.update(_arm_fk(s, fwd=6, out=5 + 1.5 * br, elbow=14))
        P['torso'] = _R(-1 + 0.8 * br, 0, 2 * math.sin(2 * math.pi * t / 6.0))
        P['head'] = _R(-2 + 2.5 * math.sin(2 * math.pi * t / 3.2), 3 * math.sin(2 * math.pi * t / 5.0), 0)
    elif anim == 'check_overhead':
        # Snappy anticipation -> raise right arm high to side of empty headspace (never blocking face!)
        u = min(1.0, max(0.0, t / 0.30))
        e = u * u * (3 - 2 * u)
        sw = math.sin(2 * math.pi * 1.8 * max(0.0, t - 0.25)) * 12.0 * e
        P.update(_arm_fk(-1, fwd=24 * e, out=142 * e, elbow=38 * e + sw, spread=-18 * e))
        P.update(_arm_fk(1, fwd=12, out=10, elbow=24))
        P['torso'] = _R(-5 * e, -4 * e, 5 * e)
        P['head'] = _R(-24 * e, 8 * e, -4 * e + 0.25 * sw)
    elif anim == 'point_shock':
        # Anticipation dip -> sharp upward point toward anomaly above another actor's head
        u = min(1.0, max(0.0, t / 0.22))
        e = u * u * (3 - 2 * u)
        P.update(_arm_fk(-1, fwd=112 * e, out=16 * e, elbow=8 * (1 - e)))
        P.update(_arm_fk(1, fwd=18 * e, out=14 * e, elbow=46 * e))
        P['torso'] = _R(8 * e, 0, -10 * e)
        P['head'] = _R(-10 * e, -5 * e, -8 * e)
        root = Vector((0, -0.14 * e, 0.04 * math.sin(math.pi * u)))
    elif anim == 'recoil':
        # Snappy step-back recoil with defensive raised forearms
        u = min(1.0, max(0.0, t / 0.24))
        e = u * u * (3 - 2 * u)
        for s in (1, -1):
            P.update(_arm_fk(s, fwd=48 * e, out=16 * e, elbow=88 * e, spread=18 * e))
        P['torso'] = _R(-12 * e, 0, 5 * e)
        P['head'] = _R(-10 * e, 6 * e, 4 * e)
        root = Vector((0, 0.24 * e, -0.05 * e))
    elif anim == 'whisper_gossip':
        # Leaning sideways whispering with hand near mouth + side glance
        u = min(1.0, max(0.0, t / 0.30))
        e = u * u * (3 - 2 * u)
        P.update(_arm_fk(-1, fwd=88 * e, out=8 * e, elbow=92 * e, spread=-65 * e))
        P.update(_arm_fk(1, fwd=10, out=6, elbow=18))
        P['torso'] = _R(8 * e, 8 * e, -12 * e)
        P['head'] = _R(4 * e, 6 * e, -16 * e + 3 * math.sin(2 * math.pi * 1.4 * t))
    elif anim == 'huddle_rain':
        # Seated on bench hunched tight hugging knees with subtle shiver in rain
        tr = 0.9 * math.sin(2 * math.pi * 8.0 * t)
        for s in (1, -1):
            P.update(_leg(s, fwd=90, knee=94, foot=8, out=-2))
            P.update(_arm_fk(s, fwd=54, out=-8, elbow=82, spread=-44))
        P['torso'] = _R(16 + tr, 0, tr * 0.4)
        P['head'] = _R(18, -5, 3 * math.sin(2 * math.pi * t / 3.0))
        root = Vector((0, -0.16, 1.45 + 0.48 - HIP_Z))
    elif anim == 'reach_comfort':
        # Seated beside friend leaning gently toward viewer-right with warm reassuring gesture (no torso clip)
        u = min(1.0, max(0.0, t / 0.45))
        e = u * u * (3 - 2 * u)
        for s in (1, -1):
            P.update(_leg(s, fwd=90, knee=88, foot=4, out=2))
        P.update(_arm_fk(-1, fwd=22, out=6, elbow=34))
        P.update(_arm_fk(1, fwd=36 * e + 16, out=24 * e + 6, elbow=40 * e + 14, spread=-12 * e))
        P['torso'] = _R(5 * e, 5 * e, 14 * e)
        P['head'] = _R(2, -5 * e, 16 * e)
        root = Vector((0, -0.16, 1.45 + 0.49 - HIP_Z))
    elif anim == 'offer_hand':
        # Standing/seated gentle hand offer toward viewer-right (+X) companion with calm empathy
        u = min(1.0, max(0.0, t / 0.50))
        e = u * u * (3 - 2 * u)
        P.update(_arm_fk(-1, fwd=10, out=5, elbow=18))
        P.update(_arm_fk(1, fwd=48 * e + 10, out=28 * e + 6, elbow=24 * e + 10, spread=-8 * e))
        P['torso'] = _R(4 * e, 3 * e, 12 * e)
        P['head'] = _R(2 * e, -4 * e, 14 * e)
    elif anim == 'accept_hand':
        # Humbled apologetic nod reaching gently toward viewer-left (-X) companion's offered hand
        u = min(1.0, max(0.0, t / 0.55))
        e = u * u * (3 - 2 * u)
        nod = 8.0 * math.sin(math.pi * min(1.0, t / 0.85))
        P.update(_arm_fk(1, fwd=12, out=4, elbow=20))
        P.update(_arm_fk(-1, fwd=48 * e + 10, out=28 * e + 6, elbow=24 * e + 10, spread=-8 * e))
        P['torso'] = _R(6 * e, -3 * e, -12 * e)
        P['head'] = _R(6 * e + nod, 4 * e, -14 * e)
    elif anim == 'shiver_cold':
        # HF1.A5: Freezing shiver — hugged arms low across chest (100% clear of face!) + crisp cold tremble
        tr = 1.45 * math.sin(2 * math.pi * 8.5 * t)
        br = math.sin(2 * math.pi * t / 2.2)
        P.update(_arm_fk(1, fwd=56, out=-6, elbow=68, spread=-72))
        P.update(_arm_fk(-1, fwd=62, out=-6, elbow=74, spread=-74))
        P['torso'] = _R(11 + 1.2 * br + 0.5 * tr, 0.7 * tr, 0.5 * tr)
        P['head'] = _R(6 - 0.8 * br, -3 + 0.5 * tr, 2.5 * math.sin(2 * math.pi * t / 2.6))
        root = Vector((0, 0, -0.04))
    elif anim == 'plead_reach':
        # HF1.A5: Emotional fearful/hopeful pleading reach with low open hands (face completely unobstructed!)
        u = min(1.0, max(0.0, t / 0.42))
        e = u * u * (3 - 2 * u)
        tr = 0.75 * math.sin(2 * math.pi * 6.5 * t)
        P.update(_arm_fk(1, fwd=42 * e + 10, out=10 * e + 4, elbow=28 * e + 12, spread=12 * e))
        P.update(_arm_fk(-1, fwd=48 * e + 12, out=12 * e + 4, elbow=32 * e + 14, spread=14 * e))
        P['torso'] = _R(8 * e + 0.4 * tr, 0, 0)
        P['head'] = _R(-4 * e, 6 * e, 2.0 * math.sin(2 * math.pi * t / 3.0))
        root = Vector((0, -0.10 * e, -0.02 * e))
    elif anim == 'refuse_block':
        # HF1.A5: Villager stern refusal / warning stance (crossed arms + disapproving slow headshake)
        shk = 14.0 * math.sin(2 * math.pi * 0.75 * t)
        P.update(_arm_fk(1, fwd=70, out=0, elbow=62, spread=-88))
        P.update(_arm_fk(-1, fwd=78, out=0, elbow=70, spread=-88))
        P['torso'] = _R(-3, 0, -2.5 * math.sin(2 * math.pi * 0.35 * t))
        P['head'] = _R(2, -3, shk)
    elif anim == 'reach_partner':
        # HF1.A5: Brave concerned reach forward toward partner with empathetic torso lean (face clear)
        u = min(1.0, max(0.0, t / 0.45))
        e = u * u * (3 - 2 * u)
        P.update(_arm_fk(-1, fwd=68 * e + 10, out=14 * e + 4, elbow=18 * e + 10, spread=6 * e))
        P.update(_arm_fk(1, fwd=22 * e + 6, out=8 * e + 4, elbow=26 * e + 8))
        P['torso'] = _R(9 * e, 0, -6 * e)
        P['head'] = _R(-2 * e, -3 * e, -4 * e)
        root = Vector((0, -0.16 * e, 0))
    elif anim == 'relief_warm':
        # HF1.A5: Warm thaw relief — relaxed open shoulders, gentle happy breath & upward gaze at melting snow
        u = min(1.0, max(0.0, t / 0.55))
        e = u * u * (3 - 2 * u)
        br = math.sin(2 * math.pi * t / 3.0)
        for s in (1, -1):
            P.update(_arm_fk(s, fwd=10 * e + 4, out=16 * e + 4 + 2 * br, elbow=18 * e + 8, spread=12 * e))
        P['torso'] = _R(-3 * e + 1.0 * br, 0, 2.5 * math.sin(2 * math.pi * t / 4.8))
        P['head'] = _R(-10 * e - 1.5 * br, 4 * math.sin(2 * math.pi * t / 4.2), 3 * math.sin(2 * math.pi * t / 5.2))
    else:
        raise ValueError(anim)
    return P, root


def _pose_dict(anim, phase):
    if anim in ('idle', 'talk'):
        return _idle(phase, anim == 'talk')
    if anim in ('walk', 'run'):
        return _walk(phase, anim == 'run')
    if anim == 'walk_isolated':
        P, root = _walk(phase * 0.78, run=False)
        P['torso'] = _R(8, 0, 2 * math.sin(2 * math.pi * phase * 0.78))
        P['head'] = _R(16, 0, -2 * math.sin(2 * math.pi * phase * 0.78))
        for s in (1, -1):
            P.update(_arm_fk(s, fwd=6, out=1, elbow=12))
        return P, root
    P, root = _static(anim, phase)
    # breathing on top of static poses
    br = math.sin(2 * math.pi * phase / 3.2)
    if 'head' in P:
        P['head'] = _R(-0.8 * br) @ P['head']
    return P, root


def pose(arm, frame, anim, phase=0.0, amount=1.0, head_bias=None):
    P, root = _pose_dict(anim, phase)
    if head_bias and any(abs(v) > 1e-4 for v in head_bias):
        P['head'] = _R(head_bias[0], head_bias[1], head_bias[2]) @ P.get('head', Matrix.Identity(3))
    I = Quaternion()
    for bn in BONE_NAMES:
        pb = arm.pose.bones[bn]
        bone = arm.data.bones[bn]
        r3 = bone.matrix_local.to_3x3()
        if bn == 'root':
            pb.location = r3.inverted() @ (root * amount)
            pb.rotation_quaternion = I
            pb.keyframe_insert('location', frame=frame)
        else:
            R = P.get(bn, Matrix.Identity(3))
            q = (r3.inverted() @ R @ r3).to_quaternion()
            if amount != 1.0:
                q = I.slerp(q, amount)
            if q.w < 0:
                q.negate()
            pb.rotation_quaternion = q
        pb.keyframe_insert('rotation_quaternion', frame=frame)


def pose_mix(arm, frame, anim_a, phase_a, anim_b, phase_b, w, head_bias=None):
    """[ENHANCED] Smoothly blend between two animations (quaternion slerp + root lerp) with independent phases."""
    Pa, ra = _pose_dict(anim_a, phase_a)
    Pb, rb = _pose_dict(anim_b, phase_b)
    if head_bias and any(abs(v) > 1e-4 for v in head_bias):
        hb = _R(head_bias[0], head_bias[1], head_bias[2])
        Pa['head'] = hb @ Pa.get('head', Matrix.Identity(3))
        Pb['head'] = hb @ Pb.get('head', Matrix.Identity(3))
    wc = max(0.0, min(1.0, float(w)))
    I = Quaternion()
    for bn in BONE_NAMES:
        pb = arm.pose.bones[bn]
        bone = arm.data.bones[bn]
        r3 = bone.matrix_local.to_3x3()
        if bn == 'root':
            r_mix = ra.lerp(rb, wc)
            pb.location = r3.inverted() @ r_mix
            pb.rotation_quaternion = I
            pb.keyframe_insert('location', frame=frame)
        else:
            Ra = Pa.get(bn, Matrix.Identity(3))
            Rb = Pb.get(bn, Matrix.Identity(3))
            qa = (r3.inverted() @ Ra @ r3).to_quaternion()
            qb = (r3.inverted() @ Rb @ r3).to_quaternion()
            if qa.dot(qb) < 0:
                qb.negate()
            q = qa.slerp(qb, wc)
            if q.w < 0:
                q.negate()
            pb.rotation_quaternion = q
        pb.keyframe_insert('rotation_quaternion', frame=frame)


def face(arm, frame, expr, viseme=None, blink=0.0, look=(0, 0), mix_from=None, mix=1.0):
    fo = bpy.data.objects[arm['rbx_face']]
    kb = fo.data.shape_keys.key_blocks
    w = {e: 0.0 for e in EXPRS}
    w[expr] += mix
    if mix_from is not None:
        w[mix_from] += 1.0 - mix
    else:
        w['neutral'] += 1.0 - mix
    blink = max(0.0, min(1.0, blink))
    vs = 0.8 if viseme else 0.0
    for e in EXPRS:
        if e == 'neutral':
            continue
        ew = w[e] * (1 - blink) + (blink if e == 'blink' else 0.0)
        kb['eyes_' + e].value = ew
        kb['brows_' + e].value = w[e]
        kb['mouth_' + e].value = w[e] * (1 - vs)
    for v in VISEMES:
        kb['vis_' + v].value = vs if v == viseme else 0.0
    kb['look_x'].value = max(-1, min(1, look[0]))
    kb['look_y'].value = max(-1, min(1, look[1]))
    for k in kb[1:]:
        k.keyframe_insert('value', frame=frame)


def set_linear(*ids):
    """optional: make all fcurves LINEAR on given ids (armatures / shape key datablocks)."""
    for idb in ids:
        ad = getattr(idb, 'animation_data', None)
        if not ad or not ad.action:
            continue
        for fc in _fcurves(ad.action):
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'


def _fcurves(action):
    try:
        return list(action.fcurves)
    except Exception:
        out = []
        for layer in action.layers:
            for strip in layer.strips:
                for cb in strip.channelbags:
                    out += list(cb.fcurves)
        return out


try:  # new keys default to linear
    bpy.context.preferences.edit.keyframe_new_interpolation_type = 'LINEAR'
except Exception:
    pass
