"""The form of the teeth: longer or worn crowns, crooked, pointed, chipped and missing teeth, braces and grills.

Works in metres on the unposed character. Everything stays tied to the base model, so jaw and expressions keep working."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .. import geom, model, tiers
from ..eyes.bind import follow
from ..scene import Mesh
from . import atlas

F = np.float32
LONGER = np.tile(np.array([1.35, .95, 1.05, .55, .3, .1, 0, 0]), 4) * np.repeat([1, 1, .55, .55], 8)  # mm the crowns gain toward the gum


def _ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def frames(V):
    """Place and turn of every tooth of this character: dict c (32, 3), a, f, t (unit vectors), length, width, depth in metres."""
    T, b = atlas.teeth(), model.base()
    out = {k: np.zeros((32, 3)) for k in ("c", "a", "f", "t")} | {k: np.zeros(32) for k in ("length", "width", "depth")}
    for k in range(32):
        v = np.nonzero(T["of_vertex"] == k)[0]
        A, B = b.V[v].astype(np.float64), V[v].astype(np.float64)
        ca, cb = A.mean(0), B.mean(0)
        U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        q0 = B - cb
        for n in ("a", "f", "t"):
            out[n][k] = R @ T[n][k]
        q = q0 @ out["a"][k]
        out["c"][k] = cb + out["a"][k] * q.min()
        out["length"][k], out["width"][k], out["depth"][k] = np.ptp(q), np.ptp(q0 @ out["t"][k]) / 2, np.ptp(q0 @ out["f"][k]) / 2
        out["c"][k] += out["t"][k] * (q0 @ out["t"][k]).max() - out["t"][k] * out["width"][k]
    return out


def to_local(X, T, k):
    q = X - T["c"][k]
    return np.stack([np.einsum("ni,ni->n", q, T[n][k]) for n in ("t", "f", "a")], 1)


def to_world(Q, T, k):
    return T["c"][k] + Q[:, :1] * T["t"][k] + Q[:, 1:2] * T["f"][k] + Q[:, 2:] * T["a"][k]


def plan(ch):
    """What happens to each tooth, as plain numbers: dict of arrays with 32 entries, plus `metal` (name or "")."""
    v, r = ch.values, ch.rng("teeth", "form")
    kind, up = np.tile(np.arange(8), 4), np.arange(32) < 16
    front = np.where(kind <= 2, 1.0, np.where(kind <= 4, .55, .2))
    N = lambda s=1: np.clip(r.standard_normal(32 * s).reshape(32, s) if s > 1 else r.standard_normal(32), -2, 2)
    crooked = .10 + v["teeth.crooked"] * 1.0
    twist, tilt, push, drop = N(), N(), N(), N()
    out = dict(kind=kind, longer=LONGER * 1e-3 * (1 + .5 * v["teeth.length"]) + np.maximum(v["teeth.length"], 0) * .8e-3 * front, twist=np.radians(13) * twist * crooked * front * np.where(up, .8, 1.2), tilt=np.radians(7) * tilt * crooked * front,
               push=.75e-3 * push * crooked * front, drop=-.45e-3 * np.abs(drop) * crooked * front + .10e-3 * N() * front, wear=np.full(32, v["teeth.wear"] * .85 + .30 * min(ch.aging, 1.0)) * np.clip(1 + .25 * N(), .4, 1.5) * np.where(kind <= 2, 1, .5),
               sharp=np.full(32, v["teeth.sharp"]) * np.where(kind <= 4, 1, .5), chip=np.zeros(32), chip_side=np.where(r.random(32) < .5, 1.0, -1.0), broken=np.zeros(32), gone=np.zeros(32, bool), decay=np.zeros(32), metal=np.full(32, "", dtype=object), pale=np.zeros(32))
    # chosen teeth
    order = np.argsort(np.where(kind == 0, .30, np.where(kind == 1, .05, 0)) + r.random(32))
    m = v["teeth.missing"]
    if m > .005:
        out["gone"][order[:max(int(round(m * 32)), 1)]] = True
    if v["teeth.chipped"] > .005:
        i = r.permutation(np.nonzero((kind <= 1) & up)[0])
        n = 1 + int(v["teeth.chipped"] > .55) + int(v["teeth.chipped"] > .85)
        out["chip"][i[:n]] = (.35 + .65 * v["teeth.chipped"]) * np.array([1, .7, .8])[:n]
    if v["teeth.decay"] > .005:
        w = r.random(32)
        out["decay"] = np.clip((v["teeth.decay"] * 1.25 - w) * 1.6 + .25, 0, 1) * (w < v["teeth.decay"] * 1.25)
    sets = {"one": [2 if r.random() < .5 else 10], "canines": [2, 10], "front": [0, 1, 2, 8, 9, 10], "premolar": [3 if r.random() < .5 else 11], "lower_front": [16, 17, 18, 24, 25, 26], "all": range(32)}
    if v["teeth.metal"] != "none":
        out["metal"][list(sets[v["teeth.metal"]])] = v["teeth.metal_kind"]
    for e in v["teeth.special"]:
        e = {"tooth": e} if isinstance(e, str) else e
        k = tooth_id(e.get("tooth"))
        if k is None:
            continue
        s, a = str(e.get("state", "missing")).lower(), float(e.get("amount", .7))
        if s == "missing":
            out["gone"][k] = True
        elif s in ("gold", "silver", "rose_gold", "steel", "black"):
            out["metal"][k] = s
        elif s in ("chipped", "broken"):
            out["chip" if s == "chipped" else "broken"][k] = a
        elif s == "decayed":
            out["decay"][k] = a
        elif s == "pointed":
            out["sharp"][k] = max(a, .7)
        elif s == "whole":
            out["gone"][k], out["chip"][k], out["decay"][k], out["metal"][k] = False, 0, 0, ""
    return out


def tooth_id(name):
    """ "UL3", "upper left 3", "upper_left_canine" or a dentist's number such as 23 -> index, or None"""
    s = str(name or "").upper().replace("_", " ").replace("-", " ").strip()
    if s.isdigit() and len(s) == 2 and "1" <= s[0] <= "4" and "1" <= s[1] <= "8":
        return {"1": 8, "2": 0, "3": 16, "4": 24}[s[0]] + int(s[1]) - 1
    s = s.replace("UPPER", "U").replace("TOP", "U").replace("LOWER", "L").replace("BOTTOM", "L").replace("LEFT", "L").replace("RIGHT", "R").replace(" ", "")
    for a, b in (("CENTRALINCISOR", "1"), ("LATERALINCISOR", "2"), ("INCISOR", "1"), ("CANINE", "3"), ("FANG", "3"), ("PREMOLAR", "4"), ("WISDOMTOOTH", "8"), ("WISDOM", "8"), ("MOLAR", "6")):
        s = s.replace(a, b)
    return atlas.NAMES.index(s) if s in atlas.NAMES else None


def shape_teeth(X, tooth, T, D):
    """New positions for tooth points X (n, 3)."""
    q = to_local(X, T, tooth)
    L, w, d = T["length"][tooth], T["width"][tooth], T["depth"][tooth]
    t, s = q[:, 2] / L, q[:, 0] / w
    g = lambda k: D[k][tooth]
    q[:, 2] -= g("longer") * _ss(1.0, .12, t)  # the crown grows toward the gum, the biting edge stays
    q[:, :2] *= (1 - .10 * _ss(.35, 0, t))[:, None]
    # wear: the edge is ground flat, a little slanted
    cut = L * (.975 - .20 * np.clip(g("wear") - .15, 0, 1.2)) + .05 * w * s
    over = np.maximum(q[:, 2] - cut, 0)
    q[:, 2] -= over * np.clip(.45 + g("wear") * 1.5, 0, .96)
    # points
    p = g("sharp")
    taper = 1 - p * .86 * _ss(.28, 1.02, t)
    q[:, 0] *= taper
    q[:, 1] = q[:, 1] * (1 - p * .55 * _ss(.35, 1.02, t))
    q[:, 2] += p * 1.5e-3 * _ss(.45, 1, t) * np.clip(1 - np.abs(s) * 1.1, 0, 1)
    # broken corner, or a tooth snapped off half way
    c = g("chip")
    if c.any():
        side = s * g("chip_side")
        lim = L * (1 - c * .40 * np.clip((side - (.62 - .62 * c)) / (.45 + .55 * c), 0, 1) ** .8 - .006 * np.sin(s * 9 + tooth) * c)
        q[:, 2] = np.where(c > 0, np.minimum(q[:, 2], lim), q[:, 2])
    c = g("broken")
    if c.any():
        lim = L * (1 - .80 * c + .10 * s * g("chip_side") + .030 * np.sin(s * 5 + 2 * tooth) + .012 * np.sin(s * 11 + tooth) + .10 * q[:, 1] / d)
        q[:, 2] = np.where(c > 0, np.minimum(q[:, 2], lim), q[:, 2])
    # crooked
    a, b = g("twist"), g("tilt")
    x, y = q[:, 0] * np.cos(a) - q[:, 1] * np.sin(a), q[:, 0] * np.sin(a) + q[:, 1] * np.cos(a)
    h = q[:, 2] - .3 * L
    q = np.stack([x * np.cos(b) - h * np.sin(b), y + g("push") * _ss(-.3, .6, t), x * np.sin(b) + h * np.cos(b) + .3 * L + g("drop")], 1)
    return to_world(q, T, tooth)


ARCHES = ((*range(15, 7, -1), *range(8)), (*range(31, 23, -1), *range(16, 24)))  # each from the right end to the left end


def close_gaps(X, tooth, T, amount, front_gap=0.0):
    """Widen teeth toward their neighbours until they touch (amount 1), as real teeth do. front_gap > 0 keeps the middle open."""
    q = to_local(X, T, tooth)
    grow = np.zeros((32, 2))  # metres toward and away from the midline
    for arch in ARCHES:
        ends = []
        for i, k in enumerate(arch):
            p = q[tooth == k]
            if not len(p):
                ends.append(None)
                continue
            h = p[:, 2] / T["length"][k]
            e = []
            for sg in (-1, 1):
                j = np.argmax(sg * p[:, 0] - 5e-3 * np.abs(h - .68))
                e.append((to_world(np.array([[p[j, 0], np.clip(p[j, 1], -.4 * T["depth"][k], .4 * T["depth"][k]), p[j, 2]]]), T, np.array([k]))[0], sg))
            away = T["t"][k] if i >= 8 else -T["t"][k]  # direction along the arch, right to left
            ends.append((e if i >= 8 else e[::-1], away))
        for i in range(15):
            if ends[i] is None or ends[i + 1] is None:
                continue
            (l, d0), (r, d1) = ends[i], ends[i + 1]
            gap = float((r[0][0] - l[1][0]) @ geom.normalize(d0 + d1))
            gap = np.clip(gap, -.2e-3, 2.2e-3) * amount * (1 - np.clip(4 * front_gap, 0, 1) if i == 7 else 1)
            for k, side in ((arch[i], l[1][1]), (arch[i + 1], r[0][1])):
                grow[k, 0 if side < 0 else 1] = gap / 2
    s = q[:, 0] / T["width"][tooth]
    f = _ss(-.05, .55, q[:, 2] / T["length"][tooth])
    q[:, 0] += f * (np.clip(s, 0, 1) * grow[tooth, 1] - np.clip(-s, 0, 1) * grow[tooth, 0])
    return to_world(q, T, tooth)


def move_gum(X, T, D, recede, puff):
    """The gum line follows the crowns: up where they are longer, away from the teeth when gums recede."""
    out, sw = np.zeros_like(X), np.zeros(len(X))
    for k in range(32):
        q = X - T["c"][k]
        h = q @ T["a"][k]
        side = np.hypot(q @ T["t"][k] / T["width"][k], np.maximum(np.abs(q @ T["f"][k]) - T["depth"][k], 0) / 2.5e-3)
        w = np.exp(-(side / .85) ** 2) * np.exp(-(np.maximum(-h - 1.0e-3, 0) / 3.0e-3) ** 2)
        mv = D["longer"][k] * .92 + recede * 2.4e-3 * (1.0 if not D["gone"][k] else .3)
        out += w[:, None] * (-T["a"][k] * mv + T["f"][k] * puff * .7e-3 * np.sign(q @ T["f"][k])[:, None] * np.exp(-((h + .3e-3) / 1.8e-3) ** 2)[:, None])
        sw += w
    return X + out / np.maximum(sw, 1)[:, None]


def hug(X, G, T, D, teeth_X, teeth_F, inside=.09e-3, reach=1.3e-3):
    """Press the gum line against the teeth, so that there is never a dark slit around a crown."""
    from scipy.spatial import cKDTree

    n = int(G["F"][:G["open"]].max()) + 1
    f = G["F"][G["open"]:]
    k = np.full(len(X), -1, np.int64)
    k[f.ravel()] = np.repeat(G["fill"][G["open"]:], 4)
    i = np.nonzero((np.arange(len(X)) < n) & (k >= 0))[0]
    i = i[~D["gone"][k[i]]]
    if not len(i):
        return X
    q = to_local(X[i], T, k[i])
    axis = q * [0, 0, 1]
    axis[:, 1] += .15 * q[:, 1]
    o = to_world(axis, T, k[i])
    d = geom.normalize(X[i] - o)
    dist, tri = geom.Surface(teeth_X, teeth_F).raycast(o, d, 1e-6, 9e-3)
    r = np.linalg.norm(X[i] - o, axis=1)
    mv = np.where((np.asarray(tri) >= 0) & np.isfinite(dist), np.clip(dist - inside - r, -1.6e-3, 1.6e-3), 0)[:, None] * d
    dd, j = cKDTree(X[i]).query(X, k=4)
    w = np.exp(-(dd / .6e-3) ** 2) + 1e-9
    mean = (mv[j] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
    f = np.exp(-(dd[:, 0] / reach) ** 2)[:, None]
    out = X + mean * f
    out[i] = X[i] + mv
    return out


def ridge(X, G, T, D):
    """Closed sockets: soft bump where a tooth is missing, sunk well below the gum line."""
    i = np.unique(G["F"][G["fill"] >= 0])
    i = i[i > G["F"][:G["open"]].max()]
    if not len(i):
        return X
    k = np.zeros(len(X), np.int64)
    k[G["F"][G["fill"] >= 0].ravel()] = np.repeat(G["fill"][G["fill"] >= 0], 4)
    X = X.copy()
    X[i] -= T["a"][k[i]] * .5e-3
    return X


def pick(mesh, keep, bind):
    """Keep some faces of a mesh and tie the remaining points with `bind`."""
    v, uvs = np.unique(mesh.F[keep]), np.unique(mesh.uvF[keep])
    nv, nu = np.zeros(len(mesh.V), np.int32), np.zeros(len(mesh.uv), np.int32)
    nv[v], nu[uvs] = np.arange(len(v)), np.arange(len(uvs))
    mesh.V, mesh.uv, mesh.F, mesh.uvF = mesh.V[v], mesh.uv[uvs], nv[mesh.F[keep]], nu[mesh.uvF[keep]]
    if mesh.fmat is not None:
        mesh.fmat = mesh.fmat[keep]
    return v, follow(mesh, bind[v])


# ---------------------------------------------------------------- things worn on the teeth
def _box(size, bevel):
    """A box with chamfered edges, centred: (V, F quads and triangles)."""
    s, e = np.asarray(size, float) / 2, bevel
    V, idx = [], {}
    for ax in range(3):
        for sg in (-1, 1):
            for u in (-1, 1):
                for w in (-1, 1):
                    p = np.zeros(3)
                    o = [i for i in range(3) if i != ax]
                    p[ax], p[o[0]], p[o[1]] = sg * s[ax], u * (s[o[0]] - e), w * (s[o[1]] - e)
                    idx[(ax, sg, u, w)] = len(V)
                    V.append(p)
    V = np.array(V)
    from scipy.spatial import ConvexHull

    H = ConvexHull(V)
    Fc = H.simplices.copy()
    n = np.cross(V[Fc[:, 1]] - V[Fc[:, 0]], V[Fc[:, 2]] - V[Fc[:, 0]])
    f = np.einsum("ij,ij->i", n, V[Fc].mean(1)) < 0
    Fc[f] = Fc[f][:, ::-1]
    return V, geom.as_quads(Fc)


def _torus(rx, ry, r, n=20, m=7, z=0.0):
    a, b = np.meshgrid(np.arange(n) / n * 2 * np.pi, np.arange(m) / m * 2 * np.pi, indexing="ij")
    V = np.stack([(rx + r * np.cos(b)) * np.cos(a), (ry + r * np.cos(b)) * np.sin(a), z + r * np.sin(b)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
    q = lambda i, j: ((i % n) * m + j % m).ravel()
    return V, np.stack([q(i, j), q(i + 1, j), q(i + 1, j + 1), q(i, j + 1)], 1)


def _tube(P, r, sides):
    T = geom.normalize(np.gradient(P, axis=0))
    up = np.array([0, 1.0, 0])
    B = geom.normalize(np.cross(T, up))
    N = np.cross(B, T)
    a = np.arange(sides) / sides * 2 * np.pi
    V = (P[:, None] + r * (np.cos(a)[None, :, None] * B[:, None] + np.sin(a)[None, :, None] * N[:, None])).reshape(-1, 3)
    n = len(P)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(sides), indexing="ij")
    q = lambda i, j: (i * sides + j % sides).ravel()
    return V, np.stack([q(i, j), q(i, j + 1), q(i + 1, j + 1), q(i + 1, j)], 1)


def _front_points(ch, X, F_, tooth, T, teeth_ids, high):
    """Point and normal on the outer face of each tooth, where a bracket is glued."""
    out = {}
    for k in teeth_ids:
        f = F_[tooth[F_[:, 0]] == k]
        if not len(f):
            continue
        Tr, _ = geom.triangulate(f)
        o = T["c"][k] + T["a"][k] * T["length"][k] * high[k]
        P = X[Tr]
        c, n = P.mean(1), np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        q = c - o
        d = np.hypot(q @ T["t"][k], q @ T["a"][k]) + 10 * ((q @ T["f"][k]) < 0)
        i = np.argsort(d)[:6]
        w = np.exp(-(d[i] / 1e-3) ** 2)
        p = (c[i] * w[:, None]).sum(0) / w.sum()
        out[k] = (p, T["f"][k])
    return out


def _merge(parts):
    """[(V, F, material index, tooth)] -> arrays"""
    V, Fq, m, k, n = [], [], [], [], 0
    for v, f, mat, tooth in parts:
        V.append(v)
        Fq.append(np.asarray(f) + n)
        m.append(np.full(len(f), mat, np.int32))
        k.append(np.full(len(v), tooth, np.int64))
        n += len(v)
    return np.concatenate(V), np.concatenate(Fq).astype(np.int32), np.concatenate(m), np.concatenate(k)


def _bone_ties(X, tooth, base_bind, base_tooth, base_X):
    """Every point follows the nearest points of its own tooth."""
    from scipy.spatial import cKDTree

    rows, cols, data = [], [], []
    for k in np.unique(tooth):
        i = np.nonzero(tooth == k)[0]
        j = np.nonzero(base_tooth == k)[0]
        d, n = cKDTree(base_X[j]).query(X[i].mean(0)[None], k=min(4, len(j)))
        rows += np.repeat(i, n.shape[1]).tolist()
        cols += np.tile(j[n[0]], len(i)).tolist()
        data += np.tile(np.full(n.shape[1], 1 / n.shape[1]), len(i)).tolist()
    return sp.csr_matrix((data, (rows, cols)), shape=(len(X), len(base_X))).tocsr() @ base_bind


def braces(ch, teeth_mesh, tooth, T, D, tier, arches, ties):
    """Brackets, elastic ties and the wire. Materials: 0 metal, 1 ties."""
    X, parts, wires = teeth_mesh.V.astype(np.float64), [], []
    for arch in arches:
        ids = [k for k in ((*range(13, 7, -1), *range(6)) if arch == "upper" else (*range(29, 23, -1), *range(16, 22))) if not D["gone"][k]]
        # brackets sit on one smooth line, whatever the single teeth do
        full = np.array([k for k in ((*range(13, 7, -1), *range(6)) if arch == "upper" else (*range(29, 23, -1), *range(16, 22)))])
        mid = T["c"][full] + T["a"][full] * (T["length"][full] * .46)[:, None]
        at = np.arange(len(full)) - 5.5
        y = dict(zip(full.tolist(), np.polyval(np.polyfit(at, mid[:, 1], 2), at)))
        high = {k: float(np.clip((y[k] - T["c"][k][1]) / T["a"][k][1] / T["length"][k], .22, .70)) for k in full.tolist()}
        P = _front_points(ch, X, teeth_mesh.F, tooth, T, ids, high)
        line = []
        for k in ids:
            if k not in P:
                continue
            p, f = P[k]
            a, t = T["a"][k], T["t"][k]
            f = geom.normalize(f - a * (f @ a) * .5)
            M = np.stack([t, geom.normalize(np.cross(f, t)), f])
            sc = (.82 if arch == "lower" and k % 8 < 2 else 1.0) * 1e-3
            put = lambda V, off: (V + off) * sc @ M + p
            if tier <= 2:
                bv = .16
                parts.append((*_apply(_box((3.1, 3.5, .8), bv), put, (0, 0, .15)), 0, k))
                for sx in (-.88, .88):
                    for sy in (-.95, .95):
                        parts.append((*_apply(_box((.95, 1.15, 1.35), bv), put, (sx, sy, 1.0)), 0, k))
                if ties:
                    parts.append((*_apply(_torus(1.62, 1.72, .30, 22 if tier == 1 else 12, 8 if tier == 1 else 5, 0), put, (0, 0, 1.22)), 1, k))
            else:
                parts.append((*_apply(_box((3.0, 3.4, 1.7), .3), put, (0, 0, .6)), 0, k))
            line.append((p + f * 1.35 * sc, k))
        if len(line) > 1:
            Q = np.array([q for q, _ in line])
            u = np.arange(len(Q))
            from scipy.interpolate import CubicSpline

            n = {1: 14, 2: 6}.get(tier, 2)
            s = np.linspace(0, len(Q) - 1, (len(Q) - 1) * n + 1)
            V, Fq = _tube(CubicSpline(u, Q)(s), .23e-3, {1: 10, 2: 6}.get(tier, 3))
            near = np.array([k for _, k in line])[np.clip(np.round(s), 0, len(Q) - 1).astype(int)]
            wires.append((V, Fq, np.repeat(near, len(V) // len(s))))
    if not parts:
        return None
    V, Fq, m, k = _merge(parts)
    for v, f, own in wires:
        Fq, m = np.concatenate([Fq, f + len(V)]), np.concatenate([m, np.zeros(len(f), np.int32)])
        V, k = np.concatenate([V, v]), np.concatenate([k, own])
    me = Mesh("braces", "accessory", V.astype(F), Fq.astype(np.int32), np.zeros((len(V), 2), F), Fq.astype(np.int32), ["braces_metal", "braces_ties"], fmat=m)
    me.uv = (V[:, :2] * 200 % 1).astype(F)
    return follow(me, _bone_ties(V, k, teeth_mesh.bind, tooth, X))


def _apply(shape, put, off):
    V, Fq = shape
    W = put(V, np.asarray(off, float))
    n = np.cross(W[Fq[0, 1]] - W[Fq[0, 0]], W[Fq[0, 2]] - W[Fq[0, 0]])
    if n @ (W[Fq[0]].mean(0) - W.mean(0)) < 0 and len(V) == 24:
        Fq = Fq[:, ::-1]
    return W, geom.as_quads(Fq)


def grill(teeth_mesh, tooth, T, ids, tier, name="grill", material="grill"):
    """Metal caps over the front teeth: the same faces, pushed outward."""
    X = teeth_mesh.V.astype(np.float64)
    q = to_local(X, T, tooth)
    t = q[:, 2] / T["length"][tooth]
    ok = np.isin(tooth, ids) & (t > .10) & ((q[:, 1] > -.35 * T["depth"][tooth]) | (t > .72))
    keep = ok[teeth_mesh.F].all(1)
    if not keep.any():
        return None
    N = geom.vertex_normals(X, teeth_mesh.F)
    rim = np.ones(len(X))
    rim[np.unique(geom.boundary_edges(teeth_mesh.F[keep]))] = .15
    V = X + N * (.48e-3 * rim)[:, None]
    uv = np.stack([q[:, 0], q[:, 2] + .3 * q[:, 1]], 1) / 6.0e-3 + .5
    me = Mesh(name, "accessory", V.astype(F), teeth_mesh.F.copy(), uv.astype(F), teeth_mesh.F.copy(), material)
    pick(me, keep, teeth_mesh.bind)
    return me
