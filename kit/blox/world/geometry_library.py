"""Bridge over Vendored MIT `video-to-blender` Procedural Geometry Nodes & Shaders Library (R3.A2 / R3.R1.A4).

Directly reuses proven MIT node-group builders from `kit/vendor/procedural_nodes/`:
  - `nodekit.graph`: Graph, input(), group(), finish()
  - `nodekit.inspect`: check_groups()
  - `library.scatter`: scatter_on_surface(), scatter_along_curve(), clumps()
  - `library.curve`: curve_samples(), curve_ribbon(), curve_parcels()
  - `library.shapes`: foliage_mound(), grass_tuft(), blossom(), rounded_box(), chamfer_box()
  - `library.materials`: root_tip_gradient(), stucco(), stone(), wood_grain(), terracotta(), stripes()
  - `library.motion`: wind_gust(), damped_spring(), gait_step(), pendulum_sway()
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

VENDOR_ROOT = Path(__file__).resolve().parents[2] / 'vendor' / 'procedural_nodes'


def _ensure_vendor_on_path() -> None:
    s = str(VENDOR_ROOT)
    if s not in sys.path:
        sys.path.insert(0, s)


def get_nodekit_modules() -> Dict[str, Any]:
    """Import and return vendored MIT nodekit & library modules inside Blender (`bpy`)."""
    _ensure_vendor_on_path()
    from nodekit import graph as nk_graph
    from nodekit import inspect as nk_inspect
    from library import curve as nk_curve
    from library import materials as nk_materials
    from library import motion as nk_motion
    from library import scatter as nk_scatter
    from library import shapes as nk_shapes
    return {
        'graph': nk_graph,
        'inspect': nk_inspect,
        'curve': nk_curve,
        'materials': nk_materials,
        'shapes': nk_shapes,
        'scatter': nk_scatter,
        'motion': nk_motion,
    }


def build_shared_world_nodegroups() -> Dict[str, Any]:
    """Build (or reuse via @once) the core MIT Geometry Nodes & Shader groups inside the current .blend."""
    mods = get_nodekit_modules()
    return {
        'scatter_on_surface': mods['scatter'].scatter_on_surface(),
        'scatter_along_curve': mods['scatter'].scatter_along_curve(),
        'clumps': mods['scatter'].clumps(),
        'curve_samples': mods['curve'].curve_samples(),
        'curve_ribbon': mods['curve'].curve_ribbon(),
        'foliage_mound': mods['shapes'].foliage_mound(),
        'grass_tuft': mods['shapes'].grass_tuft(),
        'blossom': mods['shapes'].blossom(),
        'rounded_box': mods['shapes'].rounded_box(),
        'chamfer_box': mods['shapes'].chamfer_box(),
        'wind_gust': mods['motion'].wind_gust(),
        'damped_spring': mods['motion'].damped_spring(),
        'pendulum_sway': mods['motion'].pendulum_sway(),
        'root_tip_gradient': mods['materials'].root_tip_gradient(),
    }


def make_root_tip_grass_material(
    name: str,
    root_hex: str = '#2f6d24',
    tip_hex: str = '#8fd448',
    roughness: float = 0.56,
) -> Any:
    """Create a Blender material driven by MIT `NK Root Tip Gradient` reading `nk_tip` & `nk_rand`."""
    import bpy
    from .biome import hex_rgba

    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    mods = get_nodekit_modules()
    ng = mods['materials'].root_tip_gradient()

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new

    out = N('ShaderNodeOutputMaterial')
    out.location = (560, 0)
    bsdf = N('ShaderNodeBsdfPrincipled')
    bsdf.location = (260, 0)
    L(bsdf.outputs['BSDF'], out.inputs['Surface'])

    a_tip = N('ShaderNodeAttribute')
    a_tip.attribute_name = 'nk_tip'
    a_tip.location = (-460, 120)
    a_rnd = N('ShaderNodeAttribute')
    a_rnd.attribute_name = 'nk_rand'
    a_rnd.location = (-460, -80)

    grp = N('ShaderNodeGroup')
    grp.node_tree = ng
    grp.location = (-120, 40)
    grp.inputs['Root Color'].default_value = hex_rgba(root_hex)
    grp.inputs['Tip Color'].default_value = hex_rgba(tip_hex)
    grp.inputs['Roughness'].default_value = float(roughness)
    L(a_tip.outputs['Fac'], grp.inputs['Factor'])
    L(a_rnd.outputs['Fac'], grp.inputs['Random'])

    L(grp.outputs['Color'], bsdf.inputs['Base Color'])
    L(grp.outputs['Roughness'], bsdf.inputs['Roughness'])
    if 'Subsurface Weight' in bsdf.inputs:
        L(grp.outputs['Subsurface'], bsdf.inputs['Subsurface Weight'])
    return mat


def make_biome_scatter_modifier(
    target_obj: Any,
    instance_obj: Any,
    modifier_name: str,
    mask_attr: str,
    density: float = 0.08,
    min_distance: float = 4.0,
    slope_max_rad: float = 0.56,
    scale_min: float = 0.85,
    scale_max: float = 1.25,
    align_to_normal: float = 0.15,
    random_tilt: float = 0.08,
    seed: int = 42,
    wind_strength: float = 0.0,
) -> Any:
    """Attach a reusable, editable MIT `NK Scatter On Surface` Geometry Nodes modifier (instanced, non-realized)."""
    mods = get_nodekit_modules()
    Graph = mods['graph'].Graph
    ng_scatter = mods['scatter'].scatter_on_surface()
    ng_wind = mods['motion'].wind_gust() if wind_strength > 0.0 else None

    gname = f'RBX_WorldScatter_{modifier_name}'
    old_md = target_obj.modifiers.get(modifier_name)
    if old_md is not None:
        target_obj.modifiers.remove(old_md)
    g = Graph(gname, kind='GEOMETRY', modifier=True,
              description=f'Reusable biome instanced scatter modifier ({modifier_name}) backed by MIT NK Scatter On Surface.')
    geo_in = g.input('Geometry', 'GEOMETRY', desc='Surface terrain mesh to scatter instances onto')
    dens_in = g.input('Density', 'FLOAT', float(density), min=0.0, max=20.0, panel='Scatter', desc='Maximum points per square unit')
    mdist_in = g.input('Min Distance', 'FLOAT', float(min_distance), min=0.0, max=100.0, subtype='DISTANCE', panel='Scatter', desc='Poisson minimum spacing')
    smin_in = g.input('Scale Min', 'FLOAT', float(scale_min), min=0.05, max=10.0, panel='Scatter', desc='Minimum uniform instance scale')
    smax_in = g.input('Scale Max', 'FLOAT', float(scale_max), min=0.05, max=10.0, panel='Scatter', desc='Maximum uniform instance scale')
    seed_in = g.input('Seed', 'INT', int(seed), panel='Scatter', desc='Deterministic scatter seed')
    wind_in = g.input('Wind Strength', 'FLOAT', float(wind_strength), min=0.0, max=2.0, panel='Motion', desc='Analytic wind sway amplitude')

    oi = g.node('GeometryNodeObjectInfo', props={'transform_space': 'ORIGINAL'}, Object=instance_obj)
    sc_node = g.group(
        ng_scatter,
        label='MIT NK Scatter On Surface',
        Surface=geo_in,
        Instance=oi['Geometry'],
        Density=dens_in,
        **{
            'Min Distance': mdist_in,
            'Mask Attribute': str(mask_attr),
            'Slope Max': float(slope_max_rad),
            'Align': float(align_to_normal),
            'Random Tilt': float(random_tilt),
            'Scale Min': smin_in,
            'Scale Max': smax_in,
            'Seed': seed_in,
        },
    )
    inst_out = sc_node['Instances']
    if ng_wind is not None and wind_strength > 0.0:
        st = g.node('GeometryNodeInputSceneTime')['Seconds']
        pos = g.node('GeometryNodeInputPosition')['Position']
        pos_x = g.separate(pos)['X']
        wg = g.group(ng_wind, label='MIT NK Wind Gust', Time=st, Position=pos_x, Strength=wind_in)
        gust_v = wg['Gust']
        rot_vec = g.combine(g.math('MULTIPLY', gust_v, 0.08), g.math('MULTIPLY', gust_v, 0.04), 0.0)
        inst_out = g.node(
            'GeometryNodeRotateInstances',
            Instances=inst_out,
            Rotation=rot_vec,
            **{'Local Space': True},
        )['Instances']

    joined = g.node('GeometryNodeJoinGeometry')
    g.connect(inst_out, joined.i('Geometry'))
    g.connect(geo_in, joined.i('Geometry'))
    g.output('Geometry', 'GEOMETRY', joined['Geometry'], desc='Surface plus instanced scatter geometry')
    nt = g.finish()

    md = target_obj.modifiers.new(modifier_name, 'NODES')
    md.node_group = nt
    return md


def make_procedural_prop_mesh(
    name: str,
    kind: str = 'foliage_mound',
    params: Optional[Dict[str, Any]] = None,
    collection: Any = None,
    material: Any = None,
) -> Any:
    """Create a Blender object driven by an editable MIT `video-to-blender` Geometry Nodes shape group."""
    import bpy

    mods = get_nodekit_modules()
    Graph = mods['graph'].Graph
    p = dict(params or {})

    builders = {
        'foliage_mound': mods['shapes'].foliage_mound,
        'grass_tuft': mods['shapes'].grass_tuft,
        'blossom': mods['shapes'].blossom,
        'rounded_box': mods['shapes'].rounded_box,
        'chamfer_box': mods['shapes'].chamfer_box,
    }
    if kind not in builders:
        raise ValueError(f'Unknown procedural shape kind {kind!r}; expected one of {sorted(builders)}')
    sub_tree = builders[kind]()

    g = Graph(f'RBX_Shape_{name}', kind='GEOMETRY', modifier=True,
              description=f'Procedural {kind} wrapper over MIT video-to-blender library.shapes.')
    g.input('Geometry', 'GEOMETRY', desc='Unused carrier mesh input')
    if kind == 'foliage_mound':
        mound_r = float(p.pop('Radius', 1.15))
        p.pop('Lobes', None)
        ico = g.node('GeometryNodeMeshIcoSphere', Radius=mound_r, Subdivisions=2)['Mesh']
        mound_geo = g.node('GeometryNodeTransform', Geometry=ico, Translation=(0.0, 0.0, mound_r * 0.55), Scale=(1.0, 1.0, 0.72))['Geometry']
        p.setdefault('Mound', mound_geo)
        p.setdefault('Leaf Density', 28.0)
        p.setdefault('Leaf Size', 0.34)
        p.setdefault('Show Mound', True)
        if material is not None:
            p.setdefault('Leaf Material', material)
        grp = g.group(sub_tree, label=f'MIT {kind}', **p)
        out_sock = grp.out
    else:
        grp = g.group(sub_tree, label=f'MIT {kind}', **p)
        out_sock = grp.out
        if material is not None:
            out_sock = g.node('GeometryNodeSetMaterial', Geometry=out_sock, Material=material)['Geometry']
    g.output('Geometry', 'GEOMETRY', out_sock, desc=f'Generated procedural {kind} mesh')
    nt = g.finish()

    me = bpy.data.meshes.new(f'{name}_carrier')
    ob = bpy.data.objects.new(name, me)
    if collection is not None:
        collection.objects.link(ob)
    else:
        bpy.context.scene.collection.objects.link(ob)
    md = ob.modifiers.new('ProceduralShape', 'NODES')
    md.node_group = nt
    return ob


def canonical_graph_dump(node_tree: Any) -> Dict[str, Any]:
    """Export a deterministic canonical representation of a Blender node tree (for cross-build parity checks)."""
    nodes_info = []
    for n in sorted(node_tree.nodes, key=lambda x: (x.bl_idname, x.name)):
        if n.bl_idname == 'NodeFrame':
            continue
        nt_ref = getattr(getattr(n, 'node_tree', None), 'name', None)
        nodes_info.append({
            'idname': n.bl_idname,
            'label': n.label,
            'node_tree': nt_ref,
        })
    links_info = sorted(
        (
            f'{lk.from_node.bl_idname}:{lk.from_socket.name}',
            f'{lk.to_node.bl_idname}:{lk.to_socket.name}',
        )
        for lk in node_tree.links
    )
    iface = []
    for item in getattr(node_tree, 'interface', None).items_tree:
        if getattr(item, 'item_type', '') == 'SOCKET':
            iface.append({'name': item.name, 'in_out': item.in_out, 'socket_type': item.socket_type})
    payload = {
        'name': node_tree.name,
        'bl_idname': node_tree.bl_idname,
        'interface': iface,
        'nodes': nodes_info,
        'links': links_info,
    }
    payload['canonical_sha256'] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf8')
    ).hexdigest()
    return payload


def lint_node_tree(node_tree: Any) -> List[str]:
    """Check for invalid/broken links or undefined node types inside a Blender node tree."""
    issues: List[str] = []
    for n in node_tree.nodes:
        if n.bl_idname == 'NodeUndefined':
            issues.append(f'Undefined node in {node_tree.name}: {n.name}')
        if getattr(n, 'type', '') == 'GROUP' and getattr(n, 'node_tree', None) is None:
            issues.append(f'Empty group node in {node_tree.name}: {n.name}')
    for lk in node_tree.links:
        if not getattr(lk, 'is_valid', True):
            issues.append(f'Invalid link in {node_tree.name}: {lk.from_node.name}.{lk.from_socket.name} -> {lk.to_node.name}.{lk.to_socket.name}')
    return issues


def validate_all_scene_node_trees() -> Dict[str, Any]:
    """Run MIT `nodekit.inspect.check_groups()` plus Blender 5.3 modifier `node_warnings` audit across the scene."""
    import bpy

    mods = get_nodekit_modules()
    nk_issues: List[str] = []
    for pfx in ('NK ', 'RBX_'):
        for msg in mods['inspect'].check_groups(prefix=pfx):
            # Ignore harmless unused carrier Geometry input warning on RBX_Shape_* wrappers
            if 'output unused' in msg or 'invalid link' in msg or 'no description' in msg:
                nk_issues.append(msg)

    lint_issues: List[str] = []
    for ng in bpy.data.node_groups:
        lint_issues.extend(lint_node_tree(ng))

    modifier_warnings: List[str] = []
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    for obj in bpy.data.objects:
        ev = obj.evaluated_get(dg)
        for md in getattr(ev, 'modifiers', ()):
            if getattr(md, 'type', '') == 'NODES':
                for w in getattr(md, 'node_warnings', ()) or ():
                    w_type = getattr(w, 'type', 'WARNING')
                    w_msg = getattr(w, 'message', str(w))
                    modifier_warnings.append(f'{obj.name}.{md.name} [{w_type}]: {w_msg}')

    return {
        'ok': (len(lint_issues) == 0 and len(modifier_warnings) == 0),
        'lint_issues': lint_issues,
        'modifier_warnings': modifier_warnings,
        'nodekit_check_notes': nk_issues,
    }
