"""Bridge over Vendored MIT `video-to-blender` Procedural Geometry Nodes Library (R3.A2).

Directly reuses proven MIT node-group builders from `kit/vendor/procedural_nodes/`:
  - `nodekit.graph`: Graph, input(), group(), finish()
  - `library.scatter`: scatter_on_surface(), scatter_along_curve(), clumps()
  - `library.curve`: curve_samples(), curve_ribbon(), curve_parcels()
  - `library.shapes`: foliage_mound(), grass_tuft(), blossom(), rounded_box(), chamfer_box()
  - `library.motion`: wind_gust(), damped_spring(), gait_step(), pendulum_sway()

Guarantees:
  - Never calls demo factory resets or mutates unrelated scene state.
  - Exposes canonical deterministic node-tree dump (`canonical_graph_dump`) for regression tests.
  - Keeps Geometry Nodes instanced (never forces instance realization unless caller requests export/contact).
  - Evaluates motion strictly from analytic `Time` (100% deterministic across distributed workers).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

VENDOR_ROOT = Path(__file__).resolve().parents[2] / 'vendor' / 'procedural_nodes'


def _ensure_vendor_on_path() -> None:
    s = str(VENDOR_ROOT)
    if s not in sys.path:
        sys.path.insert(0, s)


def get_nodekit_modules() -> Dict[str, Any]:
    """Import and return vendored MIT nodekit & library modules inside Blender (`bpy`)."""
    _ensure_vendor_on_path()
    from nodekit import graph as nk_graph
    from library import curve as nk_curve
    from library import motion as nk_motion
    from library import scatter as nk_scatter
    from library import shapes as nk_shapes
    return {
        'graph': nk_graph,
        'curve': nk_curve,
        'shapes': nk_shapes,
        'scatter': nk_scatter,
        'motion': nk_motion,
    }


def build_shared_world_nodegroups() -> Dict[str, Any]:
    """Build (or reuse via @once) the core MIT Geometry Nodes groups inside the current .blend."""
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
    }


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
    """Attach a reusable, editable MIT `NK Scatter On Surface` Geometry Nodes modifier (instanced, non-realized).

    Optionally applies analytic `NK Wind Gust` phase-sway driven by Scene Time (zero simulation zone state!).
    """
    import bpy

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
    geo_in = g.input('Geometry', 'GEOMETRY')
    dens_in = g.input('Density', 'FLOAT', float(density), min=0.0, max=20.0, panel='Scatter')
    mdist_in = g.input('Min Distance', 'FLOAT', float(min_distance), min=0.0, max=100.0, subtype='DISTANCE', panel='Scatter')
    smin_in = g.input('Scale Min', 'FLOAT', float(scale_min), min=0.05, max=10.0, panel='Scatter')
    smax_in = g.input('Scale Max', 'FLOAT', float(scale_max), min=0.05, max=10.0, panel='Scatter')
    seed_in = g.input('Seed', 'INT', int(seed), panel='Scatter')
    wind_in = g.input('Wind Strength', 'FLOAT', float(wind_strength), min=0.0, max=2.0, panel='Motion')

    oi = g.node('GeometryNodeObjectInfo', props={'transform_space': 'ORIGINAL'}, Object=instance_obj)
    # Use GeometryNodeObjectInfo geometry directly as instanced prototype (no Realize Instances!)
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
    g.output('Geometry', 'GEOMETRY', joined['Geometry'])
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
    g.input('Geometry', 'GEOMETRY')
    grp = g.group(sub_tree, label=f'MIT {kind}', **p)
    out_sock = grp.out
    if material is not None:
        out_sock = g.node('GeometryNodeSetMaterial', Geometry=out_sock, Material=material)['Geometry']
    g.output('Geometry', 'GEOMETRY', out_sock)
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
