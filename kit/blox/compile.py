"""Compile an episode (timed.json) into a keyframed .blend.
[ORIGINAL + ENHANCED] Preserves 100% of upstream Beta Version Blox Studio compilation while adding:
  - Aspect-aware camera math for both 9:16 (1080x1920) and 16:9 (1920x1080)
  - Animated procedural props & physics VFX via anim_fx.py (`anim_props`, `anim_state`)
  - Dynamic camera moves (`orbit`, `track_down`, `pull_out`, `whip_push`) and `ecu`/`cu` prop focus
  - Smooth pose blending via chars.pose_mix + full ONE_SHOT gesture set
  - Fixed sun/light rotation_euler keyframing bug on Object (not Light data)
  - Optional branding toggle (clean by default unless spec['branding'] or BLOX_BRANDING=1)
"""
import bpy, sys, os, json, math, random, re
from mathutils import Vector, Matrix, Euler
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
SCRIPTS_DIR = os.path.join(REPO_ROOT, 'scripts')
for _p in (HERE, SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import sets, chars, anim_fx, spec_validation, world_rules

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
EP = os.path.abspath(argv[0])
SPEC = spec_validation.normalize_legacy_spec(json.load(open(os.path.join(EP, 'timed.json'), encoding='utf8')))
if SPEC.get('strict_validation') or SPEC.get('world_rules') or os.environ.get('BLOX_STRICT_SPEC') == '1':
    _ok, _errs, _warns = spec_validation.validate_spec(SPEC, strict=True)
    if not _ok:
        raise RuntimeError('Spec validation failed:\n  ' + '\n  '.join(_errs))
WORDS = json.load(open(os.path.join(EP, 'words.json'), encoding='utf8'))
_vt_path = os.path.join(EP, 'voice_timing.json')
VOICE_TIMING = json.load(open(_vt_path, encoding='utf8')) if os.path.exists(_vt_path) else []
FPS = int(SPEC.get('fps', 30))
N = int(math.ceil(float(SPEC['dur']) * FPS))

# Resolve aspect & resolution (env overrides timed.json)
ASPECT_STR = os.environ.get('BLOX_ASPECT') or SPEC.get('aspect', '9:16')
if ASPECT_STR == '16:9':
    RES_W, RES_H = 1920, 1080
else:
    RES_W, RES_H = 1080, 1920
if 'resolution' in SPEC and not os.environ.get('BLOX_ASPECT'):
    RES_W, RES_H = int(SPEC['resolution'][0]), int(SPEC['resolution'][1])
RES_PCT = int(os.environ.get('BLOX_RES_PERCENT', str(SPEC.get('res_percent', 100))))
SAMPLES = int(os.environ.get('BLOX_SAMPLES', str(SPEC.get('samples', 20))))

USE_BRANDING = SPEC.get('branding')
if USE_BRANDING is None:
    USE_BRANDING = os.environ.get('BLOX_BRANDING', '0') == '1'

import places as _places
_places.register_things(SPEC.get('things', {}))
PLACES = SPEC.get('places', {})
_used = []
for _s in SPEC['shots']:
    if _s['set'] not in _used:
        _used.append(_s['set'])
ORIG = {nm: Vector((i * 400, 0, 0)) for i, nm in enumerate(_used)}
OFF = Vector((0, 0, -2000))
H = chars.HEAD_C[2] if hasattr(chars, 'HEAD_C') else 4.5


def ease(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def lerp(a, b, x):
    return a + (b - a) * x


def yawdir(yaw):
    r = math.radians(yaw)
    return Vector((math.sin(r), -math.cos(r), 0))


import style_registry
STYLE_PROFILE = style_registry.resolve_style_profile(SPEC.get('style'))

# ---------- scene ----------
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
sc = bpy.context.scene
sets.setup_render(sc, width=RES_W, height=RES_H, res_percent=RES_PCT, samples=SAMPLES, style_profile=STYLE_PROFILE)
sc.render.fps = FPS
sc.frame_start = 0
sc.frame_end = N - 1
for nm, o in ORIG.items():
    if SPEC.get('world') and nm == str((SPEC.get('world') or {}).get('set_name') or (_used[0] if _used else '')):
        sets._world()
        continue
    sets.build_set(nm, origin=tuple(o), spec=PLACES.get(nm))

# ---------- optional R3 persistent world engine (100% opt-in; zero effect on legacy R2 projects) ----------
WORLD_RT = None
WORLD_SET_NAME = None
WORLD_LIGHT_NAMES = set()
_CONTACT_SOLVER = None
_CAMERA_TRUTH = None
_SHOT_REPAIR = None
if SPEC.get('world'):
    from world import builder as _world_builder
    from world import contact_solver as _CONTACT_SOLVER
    from world import camera_truth as _CAMERA_TRUTH
    from world import shot_repair as _SHOT_REPAIR
    from world import world_schema as _WORLD_SCHEMA
    WORLD_SET_NAME = str((SPEC.get('world') or {}).get('set_name') or (_used[0] if _used else ''))
    _w_orig = tuple(ORIG.get(WORLD_SET_NAME, Vector((0, 0, 0))))
    WORLD_RT = _world_builder.build_world_in_scene(sc, SPEC['world'], origin=_w_orig, cache_dir=EP)
    WORLD_LIGHT_NAMES = set((WORLD_RT.settlement_report or {}).get('lantern_lights') or []) | {'WorldSun', 'WorldFill'}
    # R3.R1 World EEVEE Performance Tuning: world outdoor scenes do not use dense interior volumetric fog;
    # trimming unused volumetric shadow marching & heavy multi-bounce screen GI cuts iGPU frame time 3x-5x
    # while keeping real EEVEE shadows, PBR materials, AgX, DOF, motion blur, and bloom 100% intact!
    _ee = sc.eevee
    for _ek, _ev in (
        ('use_volumetric_shadows', False),
        ('volumetric_samples', 16),
        ('volumetric_ray_depth', 1),
        ('fast_gi_step_count', 3),
        ('fast_gi_ray_count', 1),
        ('fast_gi_resolution', '4'),
        ('shadow_step_count', 4),
    ):
        try:
            setattr(_ee, _ek, _ev)
        except Exception:
            pass
    try:
        _ee.ray_tracing_options.resolution_scale = '4'
        _ee.ray_tracing_options.screen_trace_quality = 0.15
    except Exception:
        pass
    print(
        f'world_built: id={WORLD_RT.spec["world_id"]} layout={WORLD_RT.spec["layout"]} '
        f'verts={len(WORLD_RT.terrain_obj.data.vertices)} walkables={len(WORLD_RT.surfaces)}',
        flush=True,
    )

if not USE_BRANDING:
    import props as _props_mod
    for _bo in list(_props_mod.brand_objects()):
        bpy.data.objects.remove(_bo, do_unlink=True)

# ---------- animated procedural props & VFX ----------
ANIM_RIGS = anim_fx.build_anim_props(sc, SPEC, ORIG)

# ---------- cast + seeded background crowd ----------
CAST = {}
for nm, spec in SPEC['cast'].items():
    spec = dict(spec)
    spec['skin'] = tuple(spec['skin'])
    spec['shirt'] = tuple(spec['shirt'])
    spec['pants'] = tuple(spec['pants'])
    spec['shoes'] = tuple(spec.get('shoes', (0.9, 0.9, 0.9)))
    spec['hair_color'] = tuple(spec.get('hair_color', (0.2, 0.1, 0.05)))
    spec.setdefault('branding', USE_BRANDING)
    spec.setdefault('style', STYLE_PROFILE['id'])
    CAST[nm] = chars.make_char(nm, spec)

CROWD_ACTORS = []
_CROWD_SHIRTS = [
    (0.24, 0.44, 0.68), (0.64, 0.34, 0.30), (0.30, 0.56, 0.44),
    (0.56, 0.46, 0.68), (0.72, 0.58, 0.28), (0.38, 0.42, 0.48),
]
_CROWD_SKINS = [(0.92, 0.74, 0.58), (0.84, 0.60, 0.42), (0.64, 0.42, 0.28), (0.95, 0.80, 0.66)]
_CROWD_HAIRS = ['short', 'curly', 'spiky', 'bun', 'long', 'cap']
for _ci, _cspec in enumerate(SPEC.get('crowd') or []):
    _rnd = random.Random(int(_cspec.get('seed', 100 + _ci)))
    _set_nm = _cspec.get('set')
    if _set_nm not in ORIG:
        continue
    _slots = _cspec.get('slots') or []
    for _si, _slot in enumerate(_slots):
        _cnm = _slot.get('id') or f"{_cspec.get('prefix', 'Crowd')}_{_ci}_{_si}"
        _cs = {
            'skin': tuple(_slot.get('skin', _rnd.choice(_CROWD_SKINS))),
            'shirt': tuple(_slot.get('shirt', _rnd.choice(_CROWD_SHIRTS))),
            'pants': tuple(_slot.get('pants', (0.14, 0.16, 0.22))),
            'shoes': tuple(_slot.get('shoes', (0.18, 0.18, 0.20))),
            'hair': _slot.get('hair', _rnd.choice(_CROWD_HAIRS)),
            'hair_color': tuple(_slot.get('hair_color', (0.16, 0.11, 0.08))),
            'height': float(_slot.get('height', _rnd.uniform(0.90, 1.05))),
            'branding': False,
            'style': STYLE_PROFILE['id'],
            'extras': list(_slot.get('extras', [])),
            'accent_color': tuple(_slot.get('accent_color', (0.95, 0.95, 0.96))),
        }
        _arm = chars.make_char(_cnm, _cs)
        CAST[_cnm] = _arm
        CROWD_ACTORS.append({
            'id': _cnm,
            'arm': _arm,
            'set': _set_nm,
            'at': list(_slot.get('at', [0.0, 4.0])),
            'walkTo': list(_slot['walkTo']) if _slot.get('walkTo') else None,
            'yaw': float(_slot.get('yaw', 0.0)),
            'anim': _slot.get('anim', 'idle'),
            'face': _slot.get('face', 'neutral'),
            'phase_offset': float(_slot.get('phase_offset', _rnd.uniform(0.0, 5.0))),
            'height': _cs['height'],
        })
        # Optional diegetic world-rule badge attached above crowd member!
        if _slot.get('rule_badge') is not None:
            _rb = dict(_slot['rule_badge']) if isinstance(_slot['rule_badge'], dict) else {'initial_value': _slot['rule_badge'], 'mode': 'countdown', 'format': 'mm:ss'}
            _rb.setdefault('id', f'{_cnm}_rule')
            _rb.setdefault('set', _set_nm)
            _rb.setdefault('attach', {'actor': _cnm, 'bone': 'head', 'offset': [0.0, 0.0, 1.42], 'world_up': True})
            _rb.setdefault('size', 0.56)
            _coll = bpy.data.collections.get('AnimProps')
            if _coll is None:
                _coll = bpy.data.collections.new('AnimProps')
                sc.collection.children.link(_coll)
            ANIM_RIGS[_rb['id']] = anim_fx.RuleDisplayRig(
                _coll, _rb, [], ORIG, SPEC, dur=float(SPEC.get('dur', 5.0)), fps=FPS,
            )


# ---------- materials / fx objects ----------
def mat(name, col, emit=0.0, alpha=1.0, rough=0.5):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    try:
        if not m.use_nodes:
            m.use_nodes = True
    except Exception:
        pass
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = (*col, 1)
    b.inputs['Roughness'].default_value = rough
    if emit:
        b.inputs['Emission Color'].default_value = (*col, 1)
        b.inputs['Emission Strength'].default_value = emit
    if alpha < 1:
        b.inputs['Alpha'].default_value = alpha
        try:
            m.surface_render_method = 'BLENDED'
        except Exception:
            pass
    return m


FXC = bpy.data.collections.new('FX')
sc.collection.children.link(FXC)


def link(o):
    FXC.objects.link(o)
    return o


def sphere(name, r, m, loc=(0, 0, 0), parent=None):
    import bmesh
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=r)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    o = link(bpy.data.objects.new(name, me))
    o.data.materials.append(m)
    o.location = loc
    if parent:
        o.parent = parent
    return o


def make_cloud(name, col):
    root = link(bpy.data.objects.new(name, None))
    m = mat(name + '_m', col, rough=0.9)
    for i, (x, y, z, r) in enumerate([
        (0, 0, 0, 1.0), (-1.1, 0, -0.15, 0.8), (1.1, 0, -0.1, 0.85),
        (-0.5, 0.35, 0.45, 0.75), (0.55, -0.2, 0.4, 0.7),
        (-1.8, 0.1, -0.35, 0.55), (1.85, 0.05, -0.3, 0.55),
        (0, -0.55, -0.2, 0.75), (0.1, 0.6, -0.1, 0.7),
    ]):
        sphere(f'{name}_p{i}', r, m, (x, y, z), root)
    root.location = OFF
    return root


def make_rain(name, n):
    import bmesh
    m = mat('rain_m', (0.6, 0.8, 1.0), emit=0.6, alpha=0.75)
    out = []
    for i in range(n):
        me = bpy.data.meshes.new(f'{name}{i}')
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=0.035, radius2=0.035, depth=0.55)
        bm.to_mesh(me)
        bm.free()
        o = link(bpy.data.objects.new(f'{name}{i}', me))
        o.data.materials.append(m)
        o.location = OFF
        out.append(o)
    return out


def make_bolt(name):
    rnd = random.Random(7)
    pts = [Vector((0, 0, 0))]
    for _ in range(9):
        pts.append(pts[-1] + Vector((rnd.uniform(-0.7, 0.7), rnd.uniform(-0.2, 0.2), -1.3)))
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions = '3D'
    cu.bevel_depth = 0.11
    cu.bevel_resolution = 2
    sp = cu.splines.new('POLY')
    sp.points.add(len(pts) - 1)
    for p, v in zip(sp.points, pts):
        p.co = (*v, 1)
    o = link(bpy.data.objects.new(name, cu))
    o.data.materials.append(mat('bolt_m', (1.0, 0.95, 0.55), emit=40))
    o.location = OFF
    return o, (pts[0] - pts[-1]).length


CLOUD_W = make_cloud('cloud_white', (0.92, 0.94, 1.0))
CLOUD_G = make_cloud('cloud_grey', (0.45, 0.48, 0.56))
CLOUD_D = make_cloud('cloud_dark', (0.12, 0.13, 0.17))
RAIN = make_rain('rain', 46)
WEATHER_RAIN = make_rain('wrain', 64)
for _wr_drop in WEATHER_RAIN:
    _wr_drop.scale = (0.52, 0.52, 1.35)
    _wr_drop.rotation_euler = (0.0, math.radians(10.0), 0.0)
    _wr_drop.visible_shadow = False
BOLT, BOLT_LEN = make_bolt('bolt')
fl = bpy.data.lights.new('flash', 'POINT')
fl.energy = 0
fl.shadow_soft_size = 3
fl.color = (0.85, 0.9, 1.0)
FLASH = link(bpy.data.objects.new('flash', fl))
FLASH.location = OFF
SMOKE = [sphere(f'smoke{i}', 0.5, mat('smoke_m', (0.3, 0.3, 0.32), alpha=0.6, rough=1)) for i in range(6)]
for s in SMOKE:
    s.location = OFF
CRUMB = [sphere(f'crumb{i}', 0.028, mat('crumb_m', (0.62, 0.4, 0.18), rough=0.9)) for i in range(3)]
for c in CRUMB:
    c.location = OFF
    c.visible_shadow = False

cam_data = bpy.data.cameras.new('cam')
cam_data.sensor_fit = 'VERTICAL'
cam_data.clip_start = 0.1
cam_data.clip_end = 1500 if WORLD_RT is not None else 900
CAM = bpy.data.objects.new('cam', cam_data)
sc.collection.objects.link(CAM)
sc.camera = CAM

# ---------- helpers ----------
VOW = {'a': 'A', 'e': 'E', 'i': 'E', 'o': 'O', 'u': 'O', 'y': 'E'}
MOUTH = []
_MOUTH_SRC = (
    [(it['word'], float(it['start']), float(it['end']), str(it.get('speaker') or '')) for it in VOICE_TIMING]
    if VOICE_TIMING
    else [(w, float(a), float(b), '') for w, a, b in WORDS]
)
for w, a, b, spk in _MOUTH_SRC:
    ww = re.sub(r'[^a-z]', '', str(w).lower()) or 'm'
    syl = re.findall(r'[^aeiouy]*[aeiouy]+', ww) or [ww]
    n = max(1, min(len(syl), int((b - a) * FPS // 4)))
    groups = [syl[i * len(syl) // n:(i + 1) * len(syl) // n] for i in range(n)]
    for i, g in enumerate(groups):
        s_ = ''.join(g)
        v = re.search(r'[aeiouy]', s_)
        shp = 'M' if s_[:1] in ('m', 'b', 'p') and i == 0 and len(groups) > 1 else VOW.get(v.group(0) if v else 'a', 'A')
        MOUTH.append((a + (b - a) * i / n, a + (b - a) * (i + 1) / n, shp, spk))


def viseme(t, actor_name=None, legacy_talking=False):
    """Speaker-attributed viseme lookup: listeners stay closed-mouth on other speakers' or narrator lines."""
    for a, b, shp, spk in MOUTH:
        if a <= t < b:
            if spk:
                if actor_name and spk.lower() == str(actor_name).lower():
                    return shp
                return None
            return shp if legacy_talking else None
    return None


def at_list(base, lst, tl):
    cur = base
    for tt, v in (lst or []):
        if tl >= tt:
            cur = v
    return cur


def fx_list(a):
    out = []
    for f in a.get('fx', []):
        nm, _, t = f.partition('@')
        out.append((nm, float(t) if t else 0.0))
    return out


def shot_at(t):
    for s in SPEC['shots']:
        if s['t0'] <= t < s['t1']:
            return s
    return SPEC['shots'][-1]


_FILLET_PATH_CACHE = {}


def actor_pos(s, a, tl):
    o = ORIG[s['set']]
    p0 = Vector((a['at'][0], a['at'][1], 0))
    yaw = a.get('yaw', 0)
    if a.get('walk_path') and _CONTACT_SOLVER is not None:
        key = (id(s), a['who'])
        fp = _FILLET_PATH_CACHE.get(key)
        if fp is None:
            fp = _CONTACT_SOLVER.FilletedPath(a['walk_path'], fillet_radius=float(a.get('fillet_radius', 1.6)))
            _FILLET_PATH_CACHE[key] = fp
        dur_s = max(s['t1'] - s['t0'], 0.1)
        x_u = max(0.0, min(1.0, tl / dur_s))
        px, py, yaw = fp.sample(x_u)
        p = Vector((px, py, 0.0))
        if WORLD_RT is not None and s['set'] == WORLD_SET_NAME:
            p.z = WORLD_RT.walkable_z(p.x, p.y)
        return o + p, yaw, fp.total_length / dur_s
    if a.get('walkTo'):
        p1 = Vector((a['walkTo'][0], a['walkTo'][1], 0))
        x = tl / max(s['t1'] - s['t0'], 0.1)
        p = p0.lerp(p1, x)
        d = p1 - p0
        if d.length > 0.05:
            yaw = math.degrees(math.atan2(d.x, -d.y))
        if WORLD_RT is not None and s['set'] == WORLD_SET_NAME:
            p.z = WORLD_RT.walkable_z(p.x, p.y)
        return o + p, yaw, d.length / max(s['t1'] - s['t0'], 0.1)
    if WORLD_RT is not None and s['set'] == WORLD_SET_NAME:
        p0.z = WORLD_RT.walkable_z(p0.x, p0.y)
    return o + p0, yaw, 0


CAMS = {
    'ecu': (1.5, 30, -0.3, 0.42, 50, 0.9, 'lock'),
    'cu': (2.4, 30, -0.6, 0.38, 35, 1.1, 'lock'),
    'mcu': (3.2, 30, -1.2, 0.36, 30, 1.4, 'creep'),
    'react': (2.7, 24, -0.8, 0.38, 36, 1.25, 'creep'),
    'ms': (4.6, 35, -1.6, 0.33, 26, 2.0, 'creep'),
    'mls': (6.0, 40, -2.4, 0.30, 22, 2.8, 'lock'),
    'ws': (12.0, 25, 1.0, 0.45, 18, 4.0, 'lock'),
    'ws_track': (9.5, 18, 0.4, 0.40, 22, 3.2, 'creep'),
    'est': (14.5, 22, 1.4, 0.48, 18, 4.8, 'push'),
    'ews': (16.0, 20, 'ground:0.6', 0.55, 16, 5.6, 'creep'),
    'ots': (3.6, 150, -0.8, 0.36, 30, 1.4, 'lock'),
    'low': (4.2, 30, -3.0, 0.30, 24, 1.8, 'lock'),
    'worm': (3.4, 10, 'ground:0.5', 0.30, 18, 1.4, 'lock'),
    'ground': (5.0, 30, 'ground:0.4', 0.50, 18, 1.4, 'lock'),
    'high': (8.0, 20, 4.0, 0.40, 20, 3.5, 'lock'),
    'top': (10.0, 0, 9.0, 0.50, 18, 4.0, 'lock'),
    'ins': (1.4, 18, 'obj', 0.50, 42, 1.2, 'lock'),
    'pov': (3.4, 180, 0.0, 0.40, 24, 1.6, 'drift'),
    'two': (5.4, 24, -1.1, 0.36, 24, 2.2, 'creep'),
}
SET_FRONT = {'ws', 'ws_track', 'est', 'ews', 'top', 'high'}
CLOUDY = ('raincloud', 'drizzle', 'storm', 'bigstorm')


def bell(x):
    return (1 - math.cos(math.pi * max(0, min(1, x)))) / 2


def _resolve_anim_focus(focus_name):
    return anim_fx.resolve_focus(ANIM_RIGS, focus_name)


def solve_cam(s, tl, heads):
    """[ENHANCED] Aspect-aware camera solver supporting 9:16 & 16:9, prop focus on ins/ecu/cu,
    and dynamic moves (orbit, track_down, pull_out, whip_push)."""
    dur = max(0.1, s['t1'] - s['t0'])
    kind = s.get('cam', 'ms')
    kind = kind if kind in CAMS else 'ms'
    fw, sdeg, edz, eyy, lens, fst, mv0 = CAMS[kind]
    side = s.get('side', 1)
    o = ORIG[s['set']]
    aspect = float(sc.render.resolution_x) / float(max(1, sc.render.resolution_y))
    landscape = aspect > 1.0

    focus_nm = s.get('focus')
    prop_shot = (kind == 'ins') or (bool(focus_nm) and kind in ('ecu', 'cu')) or (not heads)
    if prop_shot:
        af = _resolve_anim_focus(focus_nm) if focus_nm else None
        if af is not None:
            foc = af
            hp = af
            if kind == 'ecu':
                k = 0.88
                edz = 0.08
                sdeg = 14
            elif kind == 'cu':
                k = 1.15
                edz = 0.15
                sdeg = 20
            else:
                k = 2.05
                edz = 0.35
                sdeg = 22
        else:
            anc = sets.ANCHORS.get(s['set'], {}).get(focus_nm or '', (0, 0, 2.6))
            foc = o + Vector(anc)
            hp = foc
            k = max(1.0, _places.SIZES.get((s['set'], focus_nm or ''), 0) * 1.4 / fw)
        F = Vector((0, -1, 0))
    elif kind == 'two':
        pts = [h[0] for h in heads.values()]
        foc = sum(pts, Vector()) / len(pts)
        spread = max((p - foc).length for p in pts) if len(pts) > 1 else 1
        hp = foc
        k = max(h[2] for h in heads.values())
        F = Vector((0, -1, 0))
        fw = max(fw * k, spread * 2.1 + 2.4) / k
        sub = s.get('subject')
        if sub in heads:
            foc = heads[sub][0]
    else:
        sub = s.get('subject') if s.get('subject') in heads else next(iter(heads))
        hp, yaw, k = heads[sub]
        foc = hp
        F = Vector((0, -1, 0)) if kind in SET_FRONT else yawdir(yaw)

    # Aspect-aware framing (sensor_fit = VERTICAL, default sensor_height = 24 mm -> half = 12 mm)
    if landscape:
        # Preserve vertical framing height comparable to portrait so heads/torsos aren't cropped in 16:9
        fh = fw * k * 1.15
        fw_eff = fh * aspect
        d = (fh / 2.0) / (12.0 / lens)
    else:
        fw_eff = fw * k
        fh = fw_eff / aspect
        d = (fw_eff / 2.0) / ((12.0 / lens) * aspect)

    # Auto-headroom guard evaluated at shot start so dissolving a rule mid-shot never causes a 1-frame camera pop
    _active_rule_actors = set()
    _shot_f0 = int(round(float(s['t0']) * FPS))
    _cur_f = int(round((s['t0'] + tl) * FPS))
    for _rnm, _rig in ANIM_RIGS.items():
        if isinstance(_rig, anim_fx.RuleDisplayRig) and _rig.attach and _rig.attach.get('bone') == 'head':
            _st_r0 = world_rules.evaluate_countdown_at_frame(_rig.entity_cfg, _rig.events, _shot_f0, fps=FPS, timeline=SPEC)
            _st_rc = world_rules.evaluate_countdown_at_frame(_rig.entity_cfg, _rig.events, _cur_f, fps=FPS, timeline=SPEC)
            if (_st_r0.get('present') and not _st_r0.get('dissolved')) or (_st_rc.get('present') and not _st_rc.get('dissolved')):
                _active_rule_actors.add(_rig.attach.get('actor'))
    has_rule_headroom = (not prop_shot) and bool(set(heads.keys()) & _active_rule_actors) and (kind not in ('ecu',))

    cloud = s.get('aimUp') or any(f.split('@')[0] in CLOUDY for a in s['actors'] for f in a.get('fx', []))
    mv = s.get('move', mv0)
    x = max(0.0, min(1.0, tl / dur))

    # Dynamic azimuth angle for orbit & real focus-tracking track_down moves
    az_deg = sdeg * side
    if mv == 'orbit':
        orb_span = float(s.get('orbit_deg', 42.0))
        az_deg = (-orb_span * 0.55 + orb_span * ease(x)) * side
    elif mv == 'track_down':
        az_deg = (sdeg * 0.75 - 10.0 * ease(x)) * side

    r = math.radians(az_deg)
    dirv = Vector((F.x * math.cos(r) - F.y * math.sin(r), F.x * math.sin(r) + F.y * math.cos(r), 0))
    tgt = hp - Vector((0, 0, (0.5 - eyy) * fh))
    if has_rule_headroom:
        # Keep floating above-head timers cleanly inside mobile 9:16 & 16:9 safe area
        tgt = tgt + Vector((0, 0, 0.56 * k))
        d *= (1.16 if not landscape else 1.12)
    if mv == 'track_down':
        # True moving-focus vertical tracking (replaces azimuth-only approximation)
        tgt = tgt.lerp(foc, 0.65)
    if s.get('target_offset'):
        tgt = tgt + Vector(s['target_offset'])
    if cloud and not prop_shot:
        tgt = tgt + Vector((0, 0, 1.6 * k))
        d *= 1.3
    eye = tgt + dirv * d
    if isinstance(edz, str) and edz.startswith('ground'):
        eye.z = o.z + float(edz.split(':')[1])
    elif edz == 'obj':
        eye.z = foc.z + d * 0.42
    else:
        eye.z = hp.z + float(edz) * k
    if mv == 'track_down':
        eye.z = foc.z + 0.35 * k
    if s.get('cam_offset'):
        eye = eye + Vector(s['cam_offset'])

    def blocked(e):
        dd = e - tgt
        if dd.length < 1e-4:
            return None
        dn = dd.normalized()
        org = tgt.copy()
        left = dd.length
        for _ in range(8):
            ok, loc, nrm, idx, ob, mtx = sc.ray_cast(DG, org, dn, distance=left)
            if not ok:
                return None
            cname = ob.users_collection[0].name if ob.users_collection else ''
            if (ob.name.split('_')[0] in CAST
                    or cname in ('FX', 'AnimProps')
                    or (focus_nm and ob.name.split('.')[:2] == [s['set'], focus_nm])):
                st = (loc - org).length + 0.05
                org = org + dn * st
                left -= st
                continue
            return (loc - tgt).length
        return None

    def _clear_obstruction(e):
        if blocked(e) is None:
            return e
        for up in (0.8, 1.6, 2.4, 3.2):
            e2 = e + Vector((0, 0, up))
            e2 = tgt + (e2 - tgt).normalized() * (e - tgt).length
            if blocked(e2) is None:
                return e2
        h_blk = blocked(e)
        return tgt + (e - tgt).normalized() * max(1.2 if prop_shot else 3.0, h_blk - 0.7)

    eye = _clear_obstruction(eye)

    # Camera dolly / scale moves
    sc_ = 1.0
    if mv == 'creep':
        sc_ = 1.0 + 0.06 * x
    elif mv == 'push':
        sc_ = 1.0 + 0.16 * ease(min(1.0, tl / min(1.3, dur)))
    elif mv == 'whip_push':
        sc_ = 1.0 + 0.22 * (1.0 - (1.0 - min(1.0, tl / 0.45)) ** 3)
    elif mv == 'pull_out':
        sc_ = 1.18 - 0.18 * ease(x)
    elif mv == 'reveal_push':
        sc_ = 1.0 + 0.26 * bell(x)
    elif mv == 'orbit':
        sc_ = 1.0 + 0.12 * ease(x)
    elif mv == 'track_down':
        sc_ = 1.0 + 0.10 * ease(x)
    elif mv == 'crash_in':
        ti = s.get('impact', 0.0) + 1 / FPS
        u = max(0.0, min(1.0, (tl - ti) / (5 / FPS)))
        sc_ = 1.0 + 0.16 * (1.0 - (1.0 - u) ** 2)
    elif mv == 'drift':
        tgt = tgt + Vector((math.sin(tl * 2.6) * 0.008 * fw_eff, 0, math.sin(tl * 2.0 + 1) * 0.006 * fw_eff))
    eye = tgt + (eye - tgt) / sc_

    # Post-dolly / post-drift final obstruction re-check (A5)
    eye = _clear_obstruction(eye)

    # Motivated DOF rack focus (`rack_to: '<actor_or_rig>'`)
    rack_nm = s.get('rack_to')
    if rack_nm:
        rt0, rt1 = s.get('rack_t', [0.30, 0.80])
        ru = ease((x - float(rt0)) / max(float(rt1) - float(rt0), 0.05))
        rack_pt = heads[rack_nm][0] if rack_nm in heads else _resolve_anim_focus(rack_nm)
        if rack_pt is not None:
            foc = foc.lerp(rack_pt, ru)

    if s.get('flash') or mv == 'crash_in':
        bolts = [float(f.split('@')[1]) for a in s['actors'] for f in a.get('fx', []) if f.startswith('bolt@')]
        ti = s.get('impact', min(bolts) if bolts else 0.0) + 1 / FPS
        fi = int(round((tl - ti) * FPS))
        if 0 <= fi < 4:
            off = [0.014, -0.008, 0.003, 0][fi] * fw_eff
            Rv = Vector((dirv.y, -dirv.x, 0))
            eye = eye + Rv * off
            tgt = tgt + Rv * off
    return eye, tgt, lens, foc, s.get('fstop', fst)


def key_obj(o, f, loc=None, scale=None):
    if loc is not None:
        o.location = loc
        o.keyframe_insert('location', frame=f)
    if scale is not None:
        o.scale = (scale, scale, scale)
        o.keyframe_insert('scale', frame=f)


# ---------- acting schedulers ----------
SHOTS = SPEC['shots']
CUTF = [int(round(s_['t0'] * FPS)) for s_ in SHOTS] + [N]
# Unified integer-frame shot lookup: guarantees 100% agreement between CUTF, LASTF (CONSTANT interp),
# and per-frame scene keying — eliminating cut-boundary EEVEE motion-blur smears!
SHOT_INDEX_BY_FRAME = [0] * max(1, N)
for _si in range(len(SHOTS)):
    _fa = max(0, min(N, CUTF[_si]))
    _fb = max(_fa, min(N, CUTF[_si + 1]))
    for _ff in range(_fa, _fb):
        SHOT_INDEX_BY_FRAME[_ff] = _si
if len(SHOTS) > 0 and CUTF[-1] < N:
    for _ff in range(CUTF[-1], N):
        SHOT_INDEX_BY_FRAME[_ff] = len(SHOTS) - 1


def shot_index_at_frame(f):
    if not SHOTS:
        return 0
    return SHOT_INDEX_BY_FRAME[max(0, min(len(SHOT_INDEX_BY_FRAME) - 1, int(f)))]

BLINK = {nm: set() for nm in CAST}
for si, s_ in enumerate(SHOTS):
    for a in s_['actors']:
        for tt, _ in a.get('faceAt', []):
            f0 = int(round((s_['t0'] + tt) * FPS)) - 1
            BLINK[a['who']].update(range(f0, f0 + 3))
for nm in CAST:
    r = random.Random('blink' + nm)
    tb = r.uniform(0.6, 2.5)
    while tb < SPEC['dur']:
        f0 = int(tb * FPS)
        if all(abs(f0 - c) > 6 and abs(f0 + 2 - c) > 6 for c in CUTF):
            BLINK[nm].update(range(f0, f0 + 3))
        tb += r.uniform(2.5, 5.0)
DART_FACES = {'scared', 'worried', 'think', 'shock'}


def dart(nm, si, fl):
    r = random.Random(f'dart{nm}{si}')
    acc = r.randint(4, 13)
    dx = dy = 0.0
    while acc <= fl:
        dx, dy = r.uniform(-0.35, 0.35), r.uniform(-0.12, 0.15)
        acc += r.randint(4, 13)
    return dx, dy


BLEND_W = [0.14, 0.34, 0.56, 0.78, 0.92, 1.0]
MISSING = set()


def safe_pose(arm, f, anim, phase, amt=1.0, head_bias=None):
    try:
        chars.pose(arm, f, anim, phase, amt, head_bias=head_bias)
    except Exception:
        chars.pose(arm, f, 'idle', phase, amt)
        MISSING.add(anim)


ONE_SHOT = {'nod', 'headshake', 'flinch', 'slump', 'jump_joy', 'shock', 'surrender',
            'head_tilt', 'what', 'facepalm', 'clap', 'reach_shoulder', 'look_up', 'hesitate',
            'plead_reach', 'reach_partner', 'relief_warm'}
cam_data.dof.use_dof = True
try:
    sc.render.motion_blur_position = 'START'
except Exception:
    pass

# ---------- per-frame keying (Two-Pass: O(N) armature/env pass -> O(1) evaluated bone camera/rule pass) ----------
DG = bpy.context.evaluated_depsgraph_get()
CLASH = []
CROWD_IDS = {c['id'] for c in CROWD_ACTORS}
FRAME_HEADS_META = []
for f in range(N):
    t = f / FPS
    si = shot_index_at_frame(f)
    s = SHOTS[si]
    lf = f - CUTF[si]
    tl = max(0.0, lf / FPS)
    dur = max(1 / FPS, (CUTF[si + 1] - CUTF[si]) / FPS)
    inshot = {a['who']: a for a in s['actors']}
    heads = {}

    # Pre-compute actor rough world positions so `look_at` eye-line solver knows target coords
    _rough_pos = {}
    for _a0 in s['actors']:
        _p0, _y0, _ = actor_pos(s, _a0, tl)
        _k0 = SPEC['cast'][_a0['who']].get('height', 1.0)
        _rough_pos[_a0['who']] = _p0 + Vector((0, 0, H * _k0))

    # 1. Pose hero cast first
    for nm, arm in CAST.items():
        if nm in CROWD_IDS:
            continue
        a = inshot.get(nm)
        if not a:
            chars.place(arm, f, tuple(OFF), 0)
            continue
        p, yaw, v = actor_pos(s, a, tl)
        k = SPEC['cast'][nm].get('height', 1.0)
        chars.place(arm, f, tuple(p), yaw)

        def eff(x):
            an = at_list(a.get('anim', 'idle'), a.get('animAt'), x)
            if an == 'idle' and a.get('talk') and a['talk'][0] <= x <= a['talk'][1]:
                an = 'talk'
            return an

        def _anim_phase(an_name, local_t):
            if an_name in ('walk', 'run', 'walk_isolated'):
                stride = (4.0 if an_name == 'run' else 2.6) * k
                cyc = 0.6 if an_name == 'run' else 1.0
                return (v * local_t) / max(stride, 0.1) * cyc if v > 0.05 else (t + (sum(map(ord, nm)) % 7) * 0.31)
            if an_name in ONE_SHOT:
                st_t = 0.0
                for tt, an2 in (a.get('animAt') or []):
                    if tt <= local_t and an2 == an_name:
                        st_t = tt
                return max(0.0, local_t - st_t)
            return t + (sum(map(ord, nm)) % 7) * 0.31

        anim = eff(tl)
        talking = a.get('talk') and a['talk'][0] <= tl <= a['talk'][1]
        phase = _anim_phase(anim, tl)

        # Solve motivated `look_at` eye-line + subtle head-turn bias (independent of lip sync!)
        lk = list(a.get('look', (0.0, 0.0)))
        head_bias = None
        look_target = a.get('look_at')
        if look_target:
            tgt_pt = _rough_pos.get(look_target) or _resolve_anim_focus(look_target)
            if tgt_pt is not None:
                my_h = p + Vector((0, 0, H * k))
                dv = tgt_pt - my_h
                if dv.length > 0.2:
                    fwd = yawdir(yaw)
                    right = Vector((fwd.y, -fwd.x, 0.0))
                    horiz = Vector((dv.x, dv.y, 0.0))
                    if horiz.length > 0.1:
                        hn = horiz.normalized()
                        side_ang = math.degrees(math.atan2(hn.dot(right), max(-1.0, min(1.0, hn.dot(fwd)))))
                        pitch_ang = math.degrees(math.atan2(-dv.z, max(0.2, horiz.length)))
                        lk[0] = max(-1.0, min(1.0, lk[0] + side_ang / 45.0))
                        lk[1] = max(-1.0, min(1.0, lk[1] - pitch_ang / 35.0))
                        head_bias = (max(-14.0, min(14.0, pitch_ang * 0.38)), 0.0, max(-22.0, min(22.0, -side_ang * 0.35)))
        elif anim == 'look_up':
            lk[1] = max(-1.0, min(1.0, lk[1] + 0.72))

        prev = None
        w_blend = 1.0
        for j in range(1, len(BLEND_W) + 1):
            if lf - j < 0:
                break
            if eff(tl - j / FPS) != anim:
                prev = eff(tl - j / FPS)
                w_blend = BLEND_W[j - 1]
                break
        if prev and hasattr(chars, 'pose_mix'):
            phase_prev = _anim_phase(prev, max(0.0, tl - 1.0 / FPS))
            try:
                chars.pose_mix(arm, f, prev, phase_prev, anim, phase, w_blend, head_bias=head_bias)
            except Exception:
                safe_pose(arm, f, anim, phase, head_bias=head_bias)
                MISSING.add('mix:' + prev + '>' + anim)
        else:
            safe_pose(arm, f, anim, phase, head_bias=head_bias)

        # Optional R3.R1.A5 world-space 2-bone arm IK reach onto a declared prop/door/handrail contact anchor
        if WORLD_RT is not None and _CONTACT_SOLVER is not None and a.get('reach_anchor'):
            _anc_id = str(a['reach_anchor'])
            if _anc_id in WORLD_RT.contact_anchors_world:
                _rt0 = float(a.get('reach_t0', 0.25))
                _rt1 = float(a.get('reach_t1', max(_rt0 + 0.4, dur - 0.1)))
                if _rt0 <= tl <= _rt1:
                    _rw = min(1.0, max(0.0, (tl - _rt0) / max(0.25, float(a.get('reach_blend', 0.35)))))
                    _CONTACT_SOLVER.solve_world_arm_reach(
                        arm, f,
                        side=str(a.get('reach_side', 'R')),
                        world_target=WORLD_RT.contact_anchors_world[_anc_id],
                        weight=_rw,
                    )

        expr = at_list(a.get('face', 'neutral'), a.get('faceAt'), tl)
        vis = viseme(t, actor_name=nm, legacy_talking=bool(talking))
        if expr in DART_FACES or expr == 'fear':
            dx, dy = dart(nm, si, lf)
            lk = [max(-1, min(1, lk[0] + dx)), max(-1, min(1, lk[1] + dy))]
        chars.face(arm, f, expr, viseme=vis, blink=1.0 if f in BLINK[nm] else 0.0, look=(lk[0], lk[1]))
        heads[nm] = (p + Vector((0, 0, H * k)), yaw, k)

    # 2. Pose deterministic background crowd for active set (desynchronized phases)
    for cinfo in CROWD_ACTORS:
        carm = cinfo['arm']
        if cinfo['set'] != s['set']:
            chars.place(carm, f, tuple(OFF), 0)
            continue
        o_set = ORIG[cinfo['set']]
        cp0 = Vector((cinfo['at'][0], cinfo['at'][1], 0.0))
        cyaw = cinfo['yaw']
        canim = cinfo['anim']
        if cinfo['walkTo']:
            cp1 = Vector((cinfo['walkTo'][0], cinfo['walkTo'][1], 0.0))
            u_c = ((t + cinfo['phase_offset']) % max(dur, 4.0)) / max(dur, 4.0)
            cp = cp0.lerp(cp1, u_c)
            cd = cp1 - cp0
            if cd.length > 0.05:
                cyaw = math.degrees(math.atan2(cd.x, -cd.y))
        else:
            cp = cp0
        if WORLD_RT is not None and cinfo['set'] == WORLD_SET_NAME:
            cp.z = WORLD_RT.walkable_z(cp.x, cp.y)
        chars.place(carm, f, tuple(o_set + cp), cyaw)
        safe_pose(carm, f, canim, t + cinfo['phase_offset'])
        chars.face(carm, f, cinfo['face'], viseme=None, blink=0.0, look=(0, 0))

    # Save shot metadata for Pass 2 exact evaluated bone transforms (avoids O(N^2) view_layer.update inside Pass 1)
    FRAME_HEADS_META.append((t, s, tl, dur, dict(heads)))

    # 3. Key non-rule animated props (MagnetPipeRig / GenericTrackRig)
    for rig in ANIM_RIGS.values():
        if isinstance(rig, anim_fx.RuleDisplayRig):
            continue
        elif isinstance(rig, anim_fx.GenericTrackRig):
            rig.key_frame(f, t, tl, dur, s, cast=CAST)
        else:
            rig.key_frame(f, t, tl, dur, s)

    # Original weather/cartoon FX
    cloud_on = {}
    rain_on = None
    bolt_on = None
    smoke_on = None
    crumbs_on = None
    for a in s['actors']:
        if a['who'] not in heads:
            continue
        hp, yaw, k = heads[a['who']]
        for nm, t0 in fx_list(a):
            if tl < t0:
                continue
            age = tl - t0
            if nm in ('raincloud', 'drizzle', 'storm', 'bigstorm'):
                big = {'drizzle': 0.55, 'raincloud': 0.8, 'storm': 1.15, 'bigstorm': 2.6}[nm]
                pop = min(1.0, age / 0.22)
                pop = pop * (1 + 0.18 * math.sin(pop * math.pi))
                obj = {'drizzle': CLOUD_W, 'raincloud': CLOUD_G, 'storm': CLOUD_D, 'bigstorm': CLOUD_D}[nm]
                zc = hp.z + (2.6 if nm != 'bigstorm' else 4.2) * max(k, 0.8)
                c = Vector((hp.x + 0.15 * math.sin(t * 1.7), hp.y + 0.1 * math.cos(t * 1.3), zc))
                cloud_on[obj] = (c, big * max(pop, 0.01))
                if age > 0.25:
                    rain_on = (c, big, {'drizzle': 0.35, 'raincloud': 0.7, 'storm': 1.0, 'bigstorm': 1.0}[nm], hp.z - 4.9 * k)
            elif nm == 'bolt' and age < 0.32:
                bolt_on = (hp, age)
            elif nm == 'smoke':
                smoke_on = (hp, age)
            elif nm == 'crumbs':
                crumbs_on = (hp, yaw, k)
    for obj in (CLOUD_W, CLOUD_G, CLOUD_D):
        if obj in cloud_on:
            key_obj(obj, f, cloud_on[obj][0], cloud_on[obj][1])
        else:
            key_obj(obj, f, OFF, 0.01)
    rnd = random.Random(3)
    for i, r in enumerate(RAIN):
        sx, sy, sp = rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(0, 1)
        if rain_on and i < int(len(RAIN) * rain_on[2]):
            c, big, dens, floor = rain_on
            fall = c.z - 0.6 - floor
            z = c.z - 0.6 - ((t * 11 + sp * fall) % max(fall, 0.5))
            key_obj(r, f, Vector((c.x + sx * 1.5 * big, c.y + sy * 0.9 * big, z)))
        else:
            key_obj(r, f, OFF)
    if bolt_on:
        hp, age = bolt_on
        on = age < 0.08 or 0.14 < age < 0.22
        key_obj(BOLT, f, hp + Vector((0.1, 0, BOLT_LEN + 0.2)) if on else OFF)
        FLASH.location = hp + Vector((1.5, -3, 3))
        fl.energy = 2500 if on else 0
    else:
        key_obj(BOLT, f, OFF)
        FLASH.location = OFF
        fl.energy = 0
    FLASH.keyframe_insert('location', frame=f)
    fl.keyframe_insert('energy', frame=f)
    for i, sm in enumerate(SMOKE):
        if smoke_on:
            hp, age = smoke_on
            a2 = (age + i * 0.12) % 1.2
            key_obj(sm, f, hp + Vector((math.sin(i * 2.1) * 0.6, math.cos(i * 1.7) * 0.4, 0.9 + a2 * 2.2)), 0.4 + a2 * 0.7)
        else:
            key_obj(sm, f, OFF, 0.4)
    for i, cb in enumerate(CRUMB):
        if crumbs_on:
            hp, yaw, k = crumbs_on
            F = yawdir(yaw)
            R = Vector((F.y, -F.x, 0))
            ox, oz = [(-0.17, -0.24), (0.15, -0.3), (0.03, -0.36)][i]
            key_obj(cb, f, hp + F * 0.64 * k + R * ox * k + Vector((0, 0, oz * k)))
        else:
            key_obj(cb, f, OFF)

    # Scene-wide atmospheric story rain (`weather: 'rain'` or `'rain_light'` / `rain_density`, distinct from cartoon cloud!)
    rnd_w = random.Random(91)
    w_kind = s.get('weather')
    w_rain = (w_kind in ('rain', 'rain_light')) or (s.get('mood') in ('rainy', 'rainy_r2') and s.get('weather', 'rain') != 'none')
    rain_frac = float(s.get('rain_density', 0.35 if w_kind == 'rain_light' else 1.0))
    if isinstance(s.get('rain_fade'), (list, tuple)) and len(s['rain_fade']) == 2:
        rf0, rf1 = float(s['rain_fade'][0]), float(s['rain_fade'][1])
        rain_frac = lerp(rf0, rf1, ease(tl / max(dur, 0.1)))
    rain_lim = int(round(len(WEATHER_RAIN) * max(0.0, min(1.0, rain_frac))))
    _o_set = ORIG[s['set']]
    for i, rw in enumerate(WEATHER_RAIN):
        rx = rnd_w.uniform(-11.0, 11.0)
        ry = rnd_w.uniform(-5.5, 9.0)
        sp_w = rnd_w.uniform(0.0, 1.0)
        if w_rain and i < rain_lim:
            h_span = 14.0
            rz = h_span - ((t * 16.0 + sp_w * h_span) % h_span)
            key_obj(rw, f, Vector((_o_set.x + rx - (h_span - rz) * 0.14, _o_set.y + ry, _o_set.z + rz)))
        else:
            key_obj(rw, f, OFF)

    # Mood & lights (FIXED upstream bug: rotation_euler keyed on Object lo, not lo.data!)
    mx = s.get('moodx', [1.0, 1.0])
    sets.set_mood(s.get('mood', 'sunny'), lerp(mx[0], mx[1], ease(tl / max(dur, 0.1))))
    try:
        w = sc.world
        w.keyframe_insert('color', frame=f)
        if getattr(w, 'node_tree', None):
            for nd in w.node_tree.nodes:
                for inp in nd.inputs:
                    if hasattr(inp, 'default_value') and not inp.is_linked:
                        try:
                            inp.keyframe_insert('default_value', frame=f)
                        except Exception:
                            pass
        anim_lights = {rig.eddy_light for rig in ANIM_RIGS.values() if hasattr(rig, 'eddy_light')}
        for lo in bpy.data.objects:
            if lo.type == 'LIGHT' and lo is not FLASH and lo not in anim_lights and lo.name not in WORLD_LIGHT_NAMES:
                lo.data.keyframe_insert('energy', frame=f)
                lo.data.keyframe_insert('color', frame=f)
                lo.keyframe_insert('rotation_euler', frame=f)
    except Exception:
        pass

    if WORLD_RT is not None:
        WORLD_RT.key_frame(f, t)

# ---------- Pass 2A (read-only evaluation — ZERO keyframe_insert so sc.frame_set is O(1)!) ----------
# R3.R2.A3: Temporarily mute time-driven WorldTerrain scatter Geometry Nodes ONLY during pure armature/clash
# sweeps (Pass 2A & Clash Gate) that never read terrain/vegetation, restoring True immediately before shot_repair/metrics/save!
def _set_terrain_scatter_viewport(enabled: bool):
    if WORLD_RT is None or getattr(WORLD_RT, 'terrain_obj', None) is None:
        return
    for mod in WORLD_RT.terrain_obj.modifiers:
        if mod.type == 'NODES' and mod.name.startswith('RBX_WorldScatter_'):
            mod.show_viewport = bool(enabled)


RULE_RIGS = [rig for rig in ANIM_RIGS.values() if isinstance(rig, anim_fx.RuleDisplayRig)]
PASS2_EVAL = []
_set_terrain_scatter_viewport(False)
try:
    for f in range(N):
        t, s, tl, dur, heads = FRAME_HEADS_META[f]
        sc.frame_set(f)
        eval_heads = {}
        for nm, (hp_old, yaw, k) in heads.items():
            arm = CAST[nm]
            pb_h = arm.pose.bones.get('head')
            eval_h = (arm.matrix_world @ pb_h.tail).copy() if pb_h is not None else hp_old
            eval_heads[nm] = (eval_h, yaw, k)
        rig_pos = {}
        for rig in RULE_RIGS:
            wp, byaw = rig._resolve_pos(t, s, cast=CAST)
            rig_pos[rig.name] = (wp.copy() if wp is not None else None, byaw)
        PASS2_EVAL.append((eval_heads, rig_pos))
finally:
    _set_terrain_scatter_viewport(True)

if _CAMERA_TRUTH is not None and hasattr(_CAMERA_TRUTH, 'clear_role_cache'):
    _CAMERA_TRUTH.clear_role_cache()

# ---------- Pass 2A.5 (HF1.A2: Pre-verify & auto-repair world camera trajectories on real evaluated frames!) ----------
if WORLD_RT is not None and _SHOT_REPAIR is not None:
    _aspect_sr = float(sc.render.resolution_x) / float(max(1, sc.render.resolution_y))
    _enable_rep = os.environ.get('RBX_DISABLE_SHOT_REPAIR', '0') != '1'
    _wseed = int(WORLD_RT.spec.get('seed', 42))
    for _si_r, _sh_r in enumerate(SHOTS):
        if _sh_r.get('set') != WORLD_SET_NAME or not _sh_r.get('world_cam'):
            continue
        _fa_r = max(0, min(N - 1, CUTF[_si_r]))
        _fb_r = max(_fa_r + 1, min(N, CUTF[_si_r + 1]))
        _shot_heads_r = [PASS2_EVAL[_ff][0] for _ff in range(_fa_r, _fb_r)]
        _traj_r, _rec_r = _SHOT_REPAIR.verify_and_repair_world_shot(
            sc, CAM, WORLD_RT, _si_r, _sh_r, _fa_r, _fb_r, FPS, _shot_heads_r, CAST,
            aspect=_aspect_sr, seed=_wseed, enable_repair=_enable_rep,
        )
        WORLD_RT._shot_cam_cache[_si_r] = _traj_r
        WORLD_RT.repair_records.append(_rec_r)
        if _rec_r.get('repaired'):
            print(
                f'shot_repair: S{_si_r} repaired via {_rec_r["selected_strategy"]} '
                f'(orig={_rec_r["original_fail_reasons"]} -> pass={_rec_r["final_pass"]})',
                flush=True,
            )
        elif _rec_r.get('blocked_shot'):
            print(
                f'shot_repair: S{_si_r} BLOCKED_SHOT (reasons={_rec_r["final_fail_reasons"]})',
                flush=True,
            )

# ---------- Pass 2B (pure keying — ZERO sc.frame_set / view_layer.update!) ----------
_PREV_CAM_EULER = None
_PREV_CAM_SHOT = -1
_SHOT_CAM_BOUNDS = {}
# Hoist per-shot head slices once (avoids O(shot_len^2) list rebuild inside per-frame loop!)
_SHOT_HEADS_BY_SI = {
    _si_h: [PASS2_EVAL[_ff][0] for _ff in range(CUTF[_si_h], min(N, CUTF[_si_h + 1]))]
    for _si_h in range(len(SHOTS))
}
for f in range(N):
    t, s, tl, dur, _ = FRAME_HEADS_META[f]
    heads, rig_pos = PASS2_EVAL[f]
    for rig in RULE_RIGS:
        wp, _ = rig_pos[rig.name]
        if wp is not None:
            rig._world_pos = wp

    _si_cam = shot_index_at_frame(f)
    # Camera solved with exact evaluated head & rule positions (or opt-in R3 world camera)
    if WORLD_RT is not None and s['set'] == WORLD_SET_NAME and s.get('world_cam'):
        _lf_cam = f - CUTF[_si_cam]
        _sn_cam = max(1, CUTF[_si_cam + 1] - CUTF[_si_cam])
        _shot_heads = _SHOT_HEADS_BY_SI[_si_cam]
        _aspect = float(sc.render.resolution_x) / float(max(1, sc.render.resolution_y))
        _e_t, _t_t, lens, _f_t, fst = WORLD_RT.solve_world_cam_frame(
            _si_cam, s, _lf_cam, _sn_cam, FPS, _shot_heads, aspect=_aspect,
        )
        eye, tgt, foc = Vector(_e_t), Vector(_t_t), Vector(_f_t)
    else:
        eye, tgt, lens, foc, fst = solve_cam(s, tl, heads)
    CAM.location = eye
    _raw_eul = (tgt - eye).to_track_quat('-Z', 'Y').to_euler()
    if _CAMERA_TRUTH is not None and _si_cam == _PREV_CAM_SHOT and _PREV_CAM_EULER is not None:
        _unw = _CAMERA_TRUTH.compat_euler_sequence([_PREV_CAM_EULER, (float(_raw_eul.x), float(_raw_eul.y), float(_raw_eul.z))])[1]
        CAM.rotation_euler = Euler(_unw, 'XYZ')
    else:
        CAM.rotation_euler = _raw_eul
    _PREV_CAM_EULER = (float(CAM.rotation_euler.x), float(CAM.rotation_euler.y), float(CAM.rotation_euler.z))
    _PREV_CAM_SHOT = _si_cam
    _subj_c = (s.get('world_cam') or {}).get('subject') or s.get('subject') or ''
    if _si_cam not in _SHOT_CAM_BOUNDS:
        _SHOT_CAM_BOUNDS[_si_cam] = {'start': (tuple(eye), tuple(tgt), _subj_c), 'end': (tuple(eye), tuple(tgt), _subj_c)}
    else:
        _SHOT_CAM_BOUNDS[_si_cam]['end'] = (tuple(eye), tuple(tgt), _subj_c)

    CAM.keyframe_insert('location', frame=f)
    CAM.keyframe_insert('rotation_euler', frame=f)
    cam_data.lens = lens
    cam_data.keyframe_insert('lens', frame=f)
    cam_data.dof.focus_distance = (foc - eye).length
    cam_data.dof.aperture_fstop = fst
    cam_data.dof.keyframe_insert('focus_distance', frame=f)
    cam_data.dof.keyframe_insert('aperture_fstop', frame=f)

    for rig in RULE_RIGS:
        rig.key_frame(f, t, tl, dur, s, cast=CAST, cam_eye=eye, precomputed_pos=rig_pos[rig.name])

# Keyframe interpolation: LINEAR inside shots, CONSTANT on shot boundary frames
LASTF = set(c - 1 for c in CUTF[1:])


def all_fcurves(ad):
    act = ad.action
    if hasattr(act, 'fcurves') and len(act.fcurves):
        return list(act.fcurves)
    out = []
    for ly in getattr(act, 'layers', []):
        for st in ly.strips:
            for cb in st.channelbags:
                out += list(cb.fcurves)
    return out


ids = list(bpy.data.objects) + list(bpy.data.lights) + list(bpy.data.cameras) + list(bpy.data.worlds) + list(bpy.data.materials) + list(bpy.data.node_groups)
ids += [w.node_tree for w in bpy.data.worlds if w.node_tree]
ids += [m.node_tree for m in bpy.data.materials if getattr(m, 'node_tree', None)]
for o in ids:
    ad = getattr(o, 'animation_data', None)
    if ad and ad.action:
        try:
            for fc in all_fcurves(ad):
                for kp in fc.keyframe_points:
                    kp.interpolation = 'CONSTANT' if int(round(kp.co.x)) in LASTF else 'LINEAR'
        except Exception as e:
            print('interp', o.name, e)
# RuleDisplayRig variant switches & hide/dissolve teleports must ALWAYS be CONSTANT so EEVEE motion blur
# never smears 3D digits across tick swaps (e.g. 00:10->00:09) or dissolve transitions (00:00->OFF)!
for _rig in RULE_RIGS:
    for _vroot in _rig.variants.values():
        _ad = getattr(_vroot, 'animation_data', None)
        if _ad and _ad.action:
            for _fc in all_fcurves(_ad):
                for _kp in _fc.keyframe_points:
                    _kp.interpolation = 'CONSTANT'
    _rad = getattr(_rig.root, 'animation_data', None)
    if _rad and _rad.action:
        for _fc in all_fcurves(_rad):
            if _fc.data_path == 'location' and _fc.array_index == 2:
                _kps = list(_fc.keyframe_points)
                _jump_frames = {
                    int(round(_kps[i].co.x))
                    for i in range(len(_kps) - 1)
                    if abs(_kps[i + 1].co.y - _kps[i].co.y) > 100.0
                }
                if _jump_frames:
                    for _fc2 in all_fcurves(_rad):
                        for _kp2 in _fc2.keyframe_points:
                            if int(round(_kp2.co.x)) in _jump_frames:
                                _kp2.interpolation = 'CONSTANT'
print('MISSING anims', sorted(MISSING))


# ---------- clash gate ----------
def aabb(o):
    cs = [o.matrix_world @ Vector(c) for c in o.bound_box]
    lo = Vector((min(c.x for c in cs), min(c.y for c in cs), min(c.z for c in cs)))
    hi = Vector((max(c.x for c in cs), max(c.y for c in cs), max(c.z for c in cs)))
    m = (hi - lo) * 0.1
    return lo + m, hi - m


def hit(a, b):
    return all(a[0][i] < b[1][i] and b[0][i] < a[1][i] for i in range(3))


INTENTIONAL_CONTACTS = []
step = 2
_check_frames = sorted(set(list(range(0, N, step)) + [min(N - 1, max(0, c)) for c in CUTF[:-1]]))
_BODY_PARTS_CACHE = {
    nm: [o for o in chars.body_parts(CAST[nm]) if o.type == 'MESH' and max(o.dimensions) > 0.3]
    for nm in CAST
}
_set_terrain_scatter_viewport(False)
try:
    for f in _check_frames:
        s = SHOTS[shot_index_at_frame(f)]
        names = [a['who'] for a in s['actors']]
        if len(names) < 2:
            continue
        sc.frame_set(f)
        contact_allow = {}
        for a in s['actors']:
            ca = a.get('contact_ok')
            if ca is True:
                contact_allow[a['who']] = set(names)
            elif isinstance(ca, (list, tuple, set)):
                contact_allow[a['who']] = set(ca)
        boxes = {nm: [(o, aabb(o)) for o in _BODY_PARTS_CACHE.get(nm, ())] for nm in names}
        bvh_cache = {}
        dg = None
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                ni, nj = names[i], names[j]
                pairs = [(x, y) for x in boxes[ni] for y in boxes[nj] if hit(x[1], y[1])]
                if pairs:
                    if dg is None:
                        dg = bpy.context.evaluated_depsgraph_get()
                    for x, y in pairs:
                        bx = bvh_cache.get(x[0].name)
                        if bx is None:
                            bx = BVHTree.FromObject(x[0], dg)
                            bvh_cache[x[0].name] = bx
                        by = bvh_cache.get(y[0].name)
                        if by is None:
                            by = BVHTree.FromObject(y[0], dg)
                            bvh_cache[y[0].name] = by
                        if bx.overlap(by):
                            is_allowed = (nj in contact_allow.get(ni, ())) or (ni in contact_allow.get(nj, ()))
                            if is_allowed:
                                INTENTIONAL_CONTACTS.append(f'{f}:{x[0].name}/{y[0].name}')
                            else:
                                CLASH.append(f'{f}:{x[0].name}/{y[0].name}')
                            break
finally:
    _set_terrain_scatter_viewport(True)
_clash_tmp = os.path.join(EP, f'.clash.tmp.{os.getpid()}.txt')
with open(_clash_tmp, 'w', encoding='utf8') as _fh:
    _fh.write('\n'.join(CLASH))
os.replace(_clash_tmp, os.path.join(EP, 'clash.txt'))
print('CLASH frames', len(CLASH), 'intentional_contacts', len(INTENTIONAL_CONTACTS))

# ---------- scene metrics + full Blender-evaluated rule trace ----------
_sample_frames = set(
    [0, max(0, N - 1)]
    + [min(N - 1, max(0, (CUTF[si] + CUTF[si + 1]) // 2)) for si in range(len(SHOTS))]
    + [min(N - 1, max(0, c)) for c in CUTF[:-1]]
    + [min(N - 1, max(0, c - 1)) for c in CUTF[1:]]
)
_shot_key_frames = set(_sample_frames)
if WORLD_RT is not None:
    for _rr in WORLD_RT.repair_records:
        for _rf in (_rr.get('sample_frames') or []):
            if 0 <= int(_rf) < N:
                _sample_frames.add(int(_rf))
                _shot_key_frames.add(int(_rf))
    # Add adjacent frame pairs (f, f+1) inside walking/acting shots for Nyquist-clean planted-foot slide audits!
    for _si_w, _sh_w in enumerate(SHOTS):
        if any(a.get('walkTo') or a.get('walk_path') or a.get('reach_anchor') for a in (_sh_w.get('actors') or [])):
            _f0_w = max(0, CUTF[_si_w])
            _f1_w = min(N - 1, CUTF[_si_w + 1] - 1)
            for _fw in range(_f0_w, _f1_w, 8):
                _sample_frames.add(_fw)
                if _fw + 1 <= _f1_w:
                    _sample_frames.add(_fw + 1)
_wr = SPEC.get('world_rules') or {}
_rule_ticks = []
for _ent in (_wr.get('entities') or []):
    _ticks = world_rules.extract_rule_tick_events(_ent, _wr.get('events') or [], float(SPEC['dur']), fps=FPS, timeline=SPEC)
    _rule_ticks.extend(_ticks)
    for _tk in _ticks:
        for _off in (-1, 0, 1):
            _ff = _tk['frame'] + _off
            if 0 <= _ff < N:
                _sample_frames.add(_ff)
# Also sample EVERY frame across active crisis countdown windows so actual Blender objects are verified 1:1
_, _, _wr_pre_qa = world_rules.validate_countdown_schedule(SPEC, fps=FPS)
for _eid, _einfo in (_wr_pre_qa.get('entities') or {}).items():
    if _einfo.get('crisis_start_frame') is not None:
        _f_lo = max(0, int(_einfo['crisis_start_frame']) - 3)
        _f_hi = min(N - 1, int(_einfo.get('dissolve_frame') or _einfo.get('zero_frame') or (int(_einfo['crisis_start_frame']) + 10 * FPS)) + 6)
        _sample_frames.update(range(_f_lo, _f_hi + 1))
_sample_frames = sorted(_sample_frames)

_metrics_frames = []
_all_contact_rows = []
_cast_name_set = set(CAST.keys())
_mid_frames = {0, max(0, N - 1)} | {min(N - 1, max(0, (CUTF[si] + CUTF[si + 1]) // 2)) for si in range(len(SHOTS))}
_support_cache = (
    _CONTACT_SOLVER.build_static_support_cache(sc, _cast_name_set)
    if (WORLD_RT is not None and _CONTACT_SOLVER is not None and hasattr(_CONTACT_SOLVER, 'build_static_support_cache'))
    else None
)
for _sf in _sample_frames:
    sc.frame_set(_sf)
    _dg_ev = bpy.context.evaluated_depsgraph_get()
    _si = shot_index_at_frame(_sf)
    _s = SHOTS[_si]
    _row = {'frame': _sf, 'shot_idx': _si, 't': round(_sf / FPS, 4), 'set': _s['set'], 'actors': {}, 'rules': {}}

    _frame_contacts = {}
    if WORLD_RT is not None and _CONTACT_SOLVER is not None and _s['set'] == WORLD_SET_NAME:
        _c_rows = _CONTACT_SOLVER.evaluate_actor_contacts_at_frame(
            sc, _dg_ev, _sf, _sf / float(FPS), _si, _s, CAST,
            walkable_fn=WORLD_RT.walkable_z,
            origin=WORLD_RT.origin,
            contact_anchors=WORLD_RT.contact_anchors_world,
            support_cache=_support_cache,
        )
        _all_contact_rows.extend(_c_rows)
        _frame_contacts = {cr['actor']: cr for cr in _c_rows}

    for _a in _s['actors']:
        _nm = _a['who']
        _arm = CAST[_nm]
        _pb = _arm.pose.bones.get('head')
        _hw = (_arm.matrix_world @ _pb.tail) if _pb else _arm.location
        _ndc = world_to_camera_view(sc, CAM, _hw)
        _row['actors'][_nm] = {
            'head_world': [round(float(v), 3) for v in _hw],
            'head_screen': [round(float(_ndc.x), 4), round(float(_ndc.y), 4), round(float(_ndc.z), 3)],
            'in_frame': bool(0.0 <= _ndc.x <= 1.0 and 0.0 <= _ndc.y <= 1.0 and _ndc.z > 0.0),
        }
        if _nm in _frame_contacts:
            _fc = _frame_contacts[_nm]
            _row['actors'][_nm].update({
                'foot_world_z': _fc['root_z'],
                'foot_l_sole_z': _fc['foot_l_sole_z'],
                'foot_r_sole_z': _fc['foot_r_sole_z'],
                'expected_walkable_z': _fc['support_l_z'] if _fc['planted_side'] == 'L' else _fc['support_r_z'],
                'planted_signed_dist': _fc['planted_signed_dist'],
                'foot_contact_error_z': _fc['foot_contact_error_z'],
                'sole_source': _fc['sole_source'],
                'support_source': _fc['support_source'],
                'seated': _fc['seated'],
                'hand_anchor_dist': _fc['hand_anchor_dist'],
            })

    # R3.R1.A6 + HF1.A1: Strict Camera Truth & Semantic Region Projection on shot key frames
    if WORLD_RT is not None and _CAMERA_TRUTH is not None and _s['set'] == WORLD_SET_NAME and _sf in _shot_key_frames:
        _ct_row = _CAMERA_TRUTH.evaluate_frame_truth(
            sc, _dg_ev, CAM, _s, _si, _sf, FPS, CAST, bvh=WORLD_RT.bvh,
        )
        WORLD_RT.camera_truth_rows.append(_ct_row)
        _row['camera_truth'] = _ct_row

        # Evaluate semantic region masks on shot midpoints + frame 0 + final frame
        if _sf in _mid_frames:
            _rm = _CAMERA_TRUTH.evaluate_semantic_region_masks(sc, _dg_ev, CAM, WORLD_RT)
            _rm['frame'] = _sf
            _rm['t'] = round(_sf / float(FPS), 4)
            _rm['shot_idx'] = _si
            WORLD_RT.region_masks_rows.append(_rm)

    for _rnm, _rig in ANIM_RIGS.items():
        if isinstance(_rig, anim_fx.RuleDisplayRig):
            _rl = _rig.root.location
            _bl_eval = _rig.read_evaluated_state()
            _vis = bool(_bl_eval['visible'])
            _ndc = world_to_camera_view(sc, CAM, _rl) if _vis else Vector((0, 0, -1))
            _st = world_rules.evaluate_countdown_at_frame(_rig.entity_cfg, _rig.events, _sf, fps=FPS, timeline=SPEC)
            _exp_lbl = world_rules.format_rule_display(_st)
            _row['rules'][_rnm] = {
                'visible': _vis,
                'present': bool(_st.get('present')),
                'dissolved': bool(_st.get('dissolved')),
                'label': _exp_lbl,
                'blender_label': _bl_eval['blender_label'],
                'blender_color': _bl_eval['blender_color'],
                'particles_active': _bl_eval['particles_active'],
                'matches_expected': bool((_bl_eval['blender_label'] == _exp_lbl) if _vis else (not _vis)),
                'world': [round(float(v), 3) for v in _rl] if _vis else None,
                'screen': [round(float(_ndc.x), 4), round(float(_ndc.y), 4), round(float(_ndc.z), 3)] if _vis else None,
                'in_frame': bool(_vis and 0.0 <= _ndc.x <= 1.0 and 0.0 <= _ndc.y <= 1.0 and _ndc.z > 0.0),
            }
    _metrics_frames.append(_row)

if WORLD_RT is not None and _CONTACT_SOLVER is not None:
    WORLD_RT.contact_summary = _CONTACT_SOLVER.annotate_foot_slide(_all_contact_rows)
    _CONTACT_SOLVER.export_contact_trace_csv(_all_contact_rows, os.path.join(EP, 'CONTACT_TRACE.csv'))
if WORLD_RT is not None and _CAMERA_TRUTH is not None:
    for _si_c in range(len(SHOTS) - 1):
        if _si_c in _SHOT_CAM_BOUNDS and (_si_c + 1) in _SHOT_CAM_BOUNDS:
            _ea, _ta, _sa = _SHOT_CAM_BOUNDS[_si_c]['end']
            _eb, _tb, _sb = _SHOT_CAM_BOUNDS[_si_c + 1]['start']
            _cr = _CAMERA_TRUTH.cut_report(_ea, _ta, _eb, _tb, same_subject=bool(_sa and _sa == _sb))
            _cr['from_shot'] = _si_c
            _cr['to_shot'] = _si_c + 1
            WORLD_RT.cut_reports.append(_cr)
    _CAMERA_TRUTH.export_camera_truth_frame_trace_csv(WORLD_RT.camera_truth_rows, os.path.join(EP, 'CAMERA_TRUTH_FRAME_TRACE.csv'))
    _CAMERA_TRUTH.export_shot_intent_coverage_csv(
        SHOTS, WORLD_RT.camera_truth_rows, WORLD_RT.cut_reports, os.path.join(EP, 'SHOT_INTENT_COVERAGE.csv'),
        repair_log=WORLD_RT.repair_records,
    )
    if _SHOT_REPAIR is not None:
        _SHOT_REPAIR.export_shot_repair_log_json(WORLD_RT.repair_records, os.path.join(EP, 'SHOT_REPAIR_LOG.json'))

_m_tmp = os.path.join(EP, f'.scene_metrics.tmp.{os.getpid()}.json')
with open(_m_tmp, 'w', encoding='utf8') as _mf:
    json.dump({
        'fps': FPS, 'frames': N, 'resolution': [RES_W, RES_H], 'res_percent': RES_PCT,
        'world_plan_sha256': _WORLD_SCHEMA.compute_world_plan_hash(WORLD_RT.spec) if WORLD_RT is not None else None,
        'contact_summary': WORLD_RT.contact_summary if WORLD_RT is not None else None,
        'rule_ticks': _rule_ticks, 'samples': _metrics_frames,
    }, _mf, indent=2)
os.replace(_m_tmp, os.path.join(EP, 'scene_metrics.json'))

if _wr.get('entities'):
    _wr_qa = world_rules.export_rule_event_trace(
        SPEC,
        out_csv=os.path.join(EP, 'RULE_EVENT_TRACE.csv'),
        out_qa_json=os.path.join(EP, 'WORLD_RULES_QA.json'),
        blender_eval_rows=_metrics_frames,
        voice_timing=VOICE_TIMING,
        fps=FPS,
    )
    print(f'world_rules_qa: ok={_wr_qa["ok"]} trace_rows={_wr_qa["trace_rows"]} errors={len(_wr_qa["errors"])}')
    if SPEC.get('strict_countdown_gate') and not _wr_qa['ok']:
        raise RuntimeError('World rules countdown gate failed:\n  ' + '\n  '.join(_wr_qa['errors']))

if WORLD_RT is not None:
    _wrep = WORLD_RT.export_build_report(EP, dur_s=float(SPEC['dur']), fps=FPS)
    print(f'world_build_report: {_wrep}', flush=True)

sc.render.filepath = os.path.join(EP, 'frames', '#####')
sc.render.image_settings.file_format = 'JPEG'
sc.render.image_settings.quality = 93
_blend_tmp = os.path.join(EP, f'.scene.tmp.{os.getpid()}.blend')
_blend_dst = os.path.join(EP, 'scene.blend')
bpy.ops.wm.save_as_mainfile(filepath=_blend_tmp)
os.replace(_blend_tmp, _blend_dst)
print(f'saved {_blend_dst} frames {N} res {RES_W}x{RES_H}@{RES_PCT}%')

# Render fixed-camera matched causal event control pairs AFTER scene.blend is cleanly saved
if WORLD_RT is not None and not os.environ.get('RBX_SKIP_CAUSAL_PROBES') and (WORLD_RT.spec.get('world_events') or []):
    _c_man = WORLD_RT.render_causal_event_probes(sc, EP)
    print(f'causal_event_probes: count={len(_c_man.get("events", []))}', flush=True)
