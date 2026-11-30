"""MIT Blender bridge, street stair, curtain wall & cubic-UV builders.
Extracted from alexderbin/sketch3d-blender (commit 099dbe58):
  - components/buildings/ensembles/bl_ensemble.py: _dense, water_bridges, stairs, city_wall (L27-153)
  - components/site/bl_relief.py: box_uv, bridge_mesh (L296-359)
Zero factory resets, zero cv2/shapely.
"""
import math
import bpy
import numpy as np
from mathutils import Vector
from mathutils import geometry as MG
from . import arch_core as BA

def C(rgb, role): return BA.rc(tuple(rgb), role)


def _dense(P, step, closed=True):
    """Polyline with points spaced no more than step apart."""
    P = [np.asarray(p, float) for p in P]; out = []
    n = len(P) if closed else len(P) - 1
    for i in range(n):
        a, b = P[i], P[(i + 1) % len(P)]; k = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out += [a + (b - a) * j / k for j in range(k)]
    if not closed: out.append(P[-1])
    return out


def tag_field(ob, folder, R):
    """Faces of an object → influence field at their centers (the plan's influences.npz): sk_P, sk_T, sk_W (FLOAT;
    hive — tier by the face's height)."""
    f = os.path.join(folder, (R.get("influence") or {}).get("field") or FD.FILE)
    if ob is None or not os.path.exists(f) or not len(ob.data.polygons): return
    F = FD.load(f); me = ob.data; n = len(me.polygons); C_ = np.empty(n * 3, np.float32); me.polygons.foreach_get("center", C_); C_ = C_.reshape(-1, 3)
    P, T, W = FD.sample(F, C_[:, :2], z=C_[:, 2] if F["P"].shape[0] > 1 else None)
    for nm, v in (("sk_P", P), ("sk_T", T), ("sk_W", W)): me.attributes.new(nm, "FLOAT", "FACE").data.foreach_set("value", v.astype(np.float32))



def water_bridges(R, rel, col=(0.6, 0.57, 0.52)):
    """Street bridges over water: a deck at bank level, parapets along, supports at the channel edges."""
    a = BA.Acc("finish"); cb = C(col, "finish"); n = 0
    for P in R.get("water_bridges") or []:
        P = np.asarray(P, float)
        if len(P) < 3: continue
        zs = rel.height(P[:, 0], P[:, 1]); zd = float(np.max(zs)) + 0.25; zb = float(np.min(zs))
        a.prism([tuple(p) for p in P], zd - 1.1, zd, cb)
        E_ = np.roll(P, -1, 0) - P; L = np.linalg.norm(E_, axis=1); i = int(np.argmax(L)); u = E_[i] / L[i]
        for k in range(len(P)):                                                 # parapets — along the edges of the bridge
            if L[k] < 2.5 or abs(float(E_[k] @ u)) / L[k] < 0.8: continue
            a.box(((P[k] + P[(k + 1) % len(P)]) / 2).tolist(), (E_[k] / L[k]).tolist(), 0.45, L[k], zd, zd + 1.0, cb)
        c = P.mean(0); w = float(np.max(np.abs((P - c) @ np.array([-u[1], u[0]])))); Lb = float(np.max(np.abs((P - c) @ u)))
        for sgn in (-1, 1):                                                     # supports at the channel edges
            q = c + u * sgn * (Lb - 1.6); a.box(q.tolist(), u.tolist(), 2 * w + 0.6, 2.2, zb - 1.5, zd - 1.0, cb)
        n += 1
    print(f"bridges over water: {n}")
    return a.obj("bridges", BA.coll("streets")) if a.f else None


def stairs(R, rel, rise=0.15):
    """Steps on steep street segments: rise ~15 cm, tread — by the slope (0.3–1.4 m), a stone across the full width."""
    a = BA.Acc("finish"); col = C(tuple(min(1.0, c * 1.12) for c in (R.get("paving") or (0.5, 0.47, 0.42))), "finish"); n = 0
    for e in R["streets"]["edges"]:
        if not e.get("stairs"): continue
        P = np.asarray(e["pts"], float); seg = np.linalg.norm(np.diff(P, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
        def at(s):
            i = int(np.clip(np.searchsorted(cum, s) - 1, 0, len(seg) - 1)); t = (s - cum[i]) / max(seg[i], 1e-9)
            return P[i] + (P[i + 1] - P[i]) * t, (P[i + 1] - P[i]) / max(seg[i], 1e-9)
        for s0, s1 in e["stairs"]:
            s = s0
            while s < s1 - 0.2:
                p, d = at(s); z = float(rel.height(p[0], p[1])); q, _ = at(min(s1, s + 0.5)); g = abs(float(rel.height(q[0], q[1])) - z) / 0.5
                tread = float(np.clip(rise / max(g, 1e-3), 0.32, 1.4)); s2 = min(s1, s + tread)
                pa, _ = at(s); pb, _ = at(s2); m = (pa + pb) / 2
                za = float(rel.height(pa[0], pa[1])); zb = float(rel.height(pb[0], pb[1])); top = max(za, zb) + 0.1
                a.box(m.tolist(), d.tolist(), e["w"] * 0.98, s2 - s + 0.02, top - 0.55, top, col); n += 1
                s = s2
    print(f"steps: {n}")
    return a.obj("stairs", BA.coll("streets")) if a.f else None


def city_wall(R, rel, col=(0.62, 0.58, 0.52), W=None, gates=None, gap=None, every=42.0, name="wall", towers=True, merlons=True):
    """Wall following the ground: 6 m segments (top — ground + height), the gate is an arch in the body of the wall, merlons,
    towers every `every` m and at the gates; gap — (point, radius): the wall segment near the propylon is skipped (the
    passage is the propylon itself); without towers and merlons — a retaining wall with a smooth parapet (acropolis)."""
    W = W or R["wall"]; t, h = W.get("t", 2.4), W.get("h", 8.5); a = BA.Acc("wall"); cw = C(col, "wall"); ct = C(tuple(c * 0.92 for c in col), "finish")
    ring = _dense(W["line"], 6.0); gates = [np.asarray(g, float) for g in (R.get("gates") or [] if gates is None else gates)]; n = len(ring)
    cen = np.mean(np.asarray(W["line"], float), 0)
    def gz(p): return float(rel.height(p[0], p[1]))
    skip = lambda m: gap is not None and float(np.linalg.norm(m - np.asarray(gap[0], float))) < gap[1]
    for i in range(n):
        p, q = ring[i], ring[(i + 1) % n]; L = float(np.linalg.norm(q - p))
        if L < 0.3 or skip((p + q) / 2): continue
        d = (q - p) / L; nrm = np.array([d[1], -d[0]])
        if float(nrm @ ((p + q) / 2 - cen)) < 0: nrm = -nrm
        c0 = p + nrm * 0.0; c1 = q + nrm * 0.0
        base = min(gz(p), gz(q)) - 1.2; holes = []
        for g in gates:
            s = float((g - p) @ d)
            if -0.5 < s < L + 0.5 and abs(float((g - p) @ nrm)) < 3.0:
                s = float(np.clip(s, 2.2, L - 2.2)) if L > 4.6 else L / 2
                holes.append((s, gz(p + d * s) + 0.02, 3.6, 4.6, "round"))
        BA.wall_panel(a, c0, c1, base, gz(p) + h, t, [hh for hh in holes if L > 4.6], cw, col_jamb=ct, z1_end=gz(q) + h)
        k = max(1, int(L / 1.7)) if merlons else 0                               # merlons — on the outer half
        for j in range(k):
            s = (j + 0.5) * L / k; m = p + d * s + nrm * (t * 0.25); zt = gz(p) + h + (gz(q) - gz(p)) * s / L
            a.box(m.tolist(), d.tolist(), t * 0.45, min(0.95, L / k * 0.55), zt, zt + 1.05, cw)
    # towers
    cum = 0.0; last = -1e9; spots = []
    for i in range(n):
        p, q = ring[i], ring[(i + 1) % n]
        if cum - last > every and not skip(p): spots.append(p); last = cum
        cum += float(np.linalg.norm(q - p))
    for g in gates:
        k = int(np.argmin([np.linalg.norm(r - g) for r in ring])); d = ring[(k + 1) % n] - ring[k - 1]; d /= max(np.linalg.norm(d), 1e-9)
        spots += [g + d * 4.4, g - d * 4.4]
    spots = [s_ for s_ in spots if all(np.linalg.norm(s_ - g) > 3.5 for g in gates)] if towers else []
    for s_ in spots:
        z0 = gz(s_) - 1.2; zt = gz(s_) + h + 4.0; r = 3.2
        k = int(np.argmin([np.linalg.norm(r_ - s_) for r_ in ring])); d = ring[(k + 1) % n] - ring[k - 1]; d /= max(np.linalg.norm(d), 1e-9)
        nrm = np.array([d[1], -d[0]])
        if float(nrm @ (s_ - cen)) < 0: nrm = -nrm
        c = s_ + nrm * 1.2
        sq = [c + d * r - nrm * r, c + d * r + nrm * r, c - d * r + nrm * r, c - d * r - nrm * r]
        a.prism(sq, z0, zt, cw)
        for j in range(4):
            u = sq[(j + 1) % 4] - sq[j]; L = float(np.linalg.norm(u)); u /= L; m_ = 3
            for kk in range(m_):
                m = sq[j] + u * (L * (kk + 0.5) / m_); a.box(m.tolist(), u.tolist(), 0.7, 1.0, zt, zt + 1.1, cw)
    return a.obj(name, BA.coll("walls"))


def box_uv(me, period=6.0):
    """UV by cubic projection per face: a face takes the axis of the nearest normal — walls do not stretch into stripes (Workbench has no triplanar projection)."""
    nP = len(me.polygons); N = np.empty(nP * 3); me.polygons.foreach_get("normal", N); N = np.abs(N.reshape(-1, 3)); ax = N.argmax(1)
    ls = np.empty(nP, np.int32); me.polygons.foreach_get("loop_start", ls); lt = np.empty(nP, np.int32); me.polygons.foreach_get("loop_total", lt)
    pid = np.repeat(np.arange(nP), lt); li = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", li)
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)[li]; a = ax[pid]
    u = np.where(a == 0, co[:, 1], co[:, 0]); v = np.where(a == 2, co[:, 1], co[:, 2])
    uv = me.uv_layers.new(name="box"); uv.data.foreach_set("uv", (np.stack([u, v], 1) / period).ravel().astype(np.float32))



def bridge_mesh(B, G):
    """A bridge (location.json → bridges, a deck path from dry land to dry land): a deck with parapets — a "trough" cross-section along the path, piers in the riverbed
    every ~8 m, abutments in the banks. Vertices are in world metres."""
    P = np.asarray(B["path"], float); w = float(B.get("w", 5.2)) / 2; lv = float(B.get("level", P[:, 2].min() - 2))
    T_ = np.gradient(P[:, :2], axis=0); T_ /= np.linalg.norm(T_, axis=1, keepdims=True) + 1e-9; N_ = np.column_stack([-T_[:, 1], T_[:, 0]])
    sec = [(-w, -0.7), (w, -0.7), (w, 0.75), (w - 0.35, 0.75), (w - 0.35, 0.05), (-w + 0.35, 0.05), (-w + 0.35, 0.75), (-w, 0.75)]   # (across, height)
    m = len(sec); V = [[P[k, 0] + N_[k, 0] * u, P[k, 1] + N_[k, 1] * u, P[k, 2] + z] for k in range(len(P)) for u, z in sec]
    F = [[k * m + q, k * m + (q + 1) % m, (k + 1) * m + (q + 1) % m, (k + 1) * m + q] for k in range(len(P) - 1) for q in range(m)]
    F += [list(range(m))[::-1], [(len(P) - 1) * m + q for q in range(m)]]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]; n_p = max(0, int(L[-1] / 8))
    parts = [(np.interp(s_, L, P[:, 0]), np.interp(s_, L, P[:, 1]), np.interp(s_, L, P[:, 2]), 0.6, lv - 2.5) for s_ in L[-1] * np.arange(1, n_p + 1) / (n_p + 1)]
    for k, out in ((0, -1), (len(P) - 1, 1)):                       # abutments: from the deck into the bank, one metre outward
        parts.append((P[k, 0] + T_[k, 0] * out, P[k, 1] + T_[k, 1] * out, P[k, 2], 1.6, min(float(G.height(P[k, 0], P[k, 1])), P[k, 2]) - 2.0))
    for x, y, z, hx, zb in parts:
        k_ = int(np.argmin(np.hypot(P[:, 0] - x, P[:, 1] - y))); Vb, Fb = _box((x, y), T_[k_], N_[k_], hx, w + 0.25, zb, z - 0.05)
        F += [[len(V) + q for q in f] for f in Fb]; V += Vb
    return np.array(V), F

