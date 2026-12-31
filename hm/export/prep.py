"""Turns the meshes of a Scene into plain engine geometry: rest pose A or T, cloth thickness, bones per vertex, blend shapes, tangents.

`geometry(scene, rig, ...)` gives a list of Geo (one vertex per point, loose uvs: what Blender and FBX want).
`Geo.primitives()` cuts it into one draw call per material with one vertex per corner (what glTF wants).
"""
from __future__ import annotations

import dataclasses

import numpy as np
import scipy.sparse as sp

from .. import bake, geom, model, tiers
from ..scene import Mesh, skin_points
from . import bones as bones_


@dataclasses.dataclass
class Geo:
    name: str
    role: str
    V: np.ndarray
    F: np.ndarray  # (m, 4), a triangle repeats its last index
    uv: np.ndarray
    uvF: np.ndarray
    N: np.ndarray  # (n, 3)
    joints: np.ndarray  # (n, k)
    weights: np.ndarray  # (n, k)
    materials: list
    fmat: np.ndarray
    morphs: dict  # name -> (index, move, normal change or None)
    flat: bool = False
    two_sided: bool = False
    tier: int = 2
    meta: dict = dataclasses.field(default_factory=dict)
    layer: np.ndarray | None = None  # per face: see-through layers of one surface, drawn from low to high

    def triangles(self):
        return int(len(self.F) + (self.F[:, 2] != self.F[:, 3]).sum())

    def primitives(self, uv_scale=None):
        """[dict(material, P, N, T, uv, J, W, I, src)], src = vertex of this Geo behind each written vertex."""
        T, face = triangulate(self.V, self.F)
        area = np.linalg.norm(np.cross(self.V[T[:, 1]] - self.V[T[:, 0]], self.V[T[:, 2]] - self.V[T[:, 0]]), axis=1)
        keep = area > 1e-14 * max(1.0, float(np.abs(self.V).max(initial=0)) / 2) ** 2  # triangles without any area only cause warnings
        T, face = T[keep], face[keep]
        TU = _same_split(self.F, self.uvF, T, face)
        FN = None
        if self.flat:
            FN = geom.normalize(np.cross(self.V[T[:, 1]] - self.V[T[:, 0]], self.V[T[:, 2]] - self.V[T[:, 0]]))
        out = []
        fm = self.fmat[face]
        for i, name in enumerate(self.materials):
            f = np.nonzero(fm == i)[0]
            if not len(f):
                continue
            t, tu = T[f], TU[f]
            uv = self.uv.astype(np.float64)
            k = (uv_scale or {}).get(name)
            if k is not None:
                uv = uv * np.asarray(k, float)
            n = self.N[t] if FN is None else np.repeat(FN[f][:, None], 3, 1)
            key = t.astype(np.int64) * (len(self.uv) + 1) + tu
            if FN is not None:
                key = np.arange(key.size).reshape(key.shape)
            tan = bake.tangents(self.V[t], n, uv[tu], np.unique(key, return_inverse=True)[1].reshape(-1, 3))
            key = key * 2 + (tan[..., 3] > 0)
            _, first, inv = np.unique(key.ravel(), return_index=True, return_inverse=True)
            I = inv.reshape(-1, 3)
            I, order = _cache_order(I, len(first), None if self.layer is None else np.asarray(self.layer)[face][f])
            first = first[order]
            src = t.ravel()[first]
            out.append(dict(material=name, P=self.V[src].astype(np.float32), N=_unit(n.reshape(-1, 3)[first]), T=_unit4(tan.reshape(-1, 4)[first]), uv=uv[tu.ravel()[first]].astype(np.float32),
                            J=self.joints[src], W=self.weights[src], I=I, src=src))
        return out


def _unit(n):
    n = np.asarray(n, np.float64)
    l = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(l > 1e-9, n / np.maximum(l, 1e-9), [[0, 1.0, 0]]).astype(np.float32)


def _unit4(t):
    return np.concatenate([_unit(t[:, :3]), np.where(t[:, 3:] > 0, 1, -1).astype(np.float32)], 1)


def _same_split(F, uvF, T, face):
    """uv triangles that match the triangles T of the faces F corner by corner."""
    f, u = np.asarray(F)[face], np.asarray(uvF)[face]
    out = np.empty_like(T)
    r = np.arange(len(T))
    for c in range(3):
        hit = np.argmax(f == T[:, c:c + 1], 1)
        out[:, c] = u[r, hit]
    return out


def triangulate(V, F):
    """Cuts quads along the shorter diagonal. Returns triangles and the face each came from, in face order."""
    F = geom.as_quads(F)
    q = F[:, 2] != F[:, 3]
    if not q.any():
        return F[:, :3].copy(), np.arange(len(F))
    d = lambda a, b: np.linalg.norm(V[F[:, a]] - V[F[:, b]], axis=1)
    alt = q & (d(1, 3) < d(0, 2) * .98)
    a = np.where(alt[:, None], F[:, [0, 1, 3]], F[:, [0, 1, 2]])
    b = np.where(alt[:, None], F[:, [1, 2, 3]], F[:, [0, 2, 3]])
    T = np.stack([a, b], 1).reshape(-1, 3)
    keep = np.stack([np.ones(len(F), bool), q], 1).ravel()
    return T[keep].astype(np.int32), np.repeat(np.arange(len(F)), 2)[keep]


def _cache_order(I, n, layer=None):
    """Triangles in an order that reuses freshly transformed vertices, then vertices in order of first use. Returns indices, vertex order."""
    I = np.concatenate([_tipsify(np.ascontiguousarray(I[layer == y] if y is not None else I, np.int32), n) for y in ([None] if layer is None else np.unique(layer))])
    first = np.full(n, len(I) * 3)
    np.minimum.at(first, I.ravel(), np.arange(I.size))
    order = np.argsort(first, kind="stable")
    new = np.empty(n, np.int64)
    new[order] = np.arange(n)
    return new[I].astype(np.uint32), order


import numba as nb  # noqa: E402


@nb.njit(cache=True)
def _tipsify(I, n):
    """Sander, Nehab and Barczak 2007: fast triangle reordering for vertex caches."""
    m, K = len(I), 24
    live, start = np.zeros(n, np.int32), np.zeros(n + 1, np.int32)
    for t in range(m):
        for c in range(3):
            live[I[t, c]] += 1
    for v in range(n):
        start[v + 1] = start[v] + live[v]
    fill, adj = start[:-1].copy(), np.zeros(3 * m, np.int32)
    for t in range(m):
        for c in range(3):
            adj[fill[I[t, c]]] = t
            fill[I[t, c]] += 1
    stamp, done, out = np.zeros(n, np.int64), np.zeros(m, np.bool_), np.empty_like(I)
    stack, sp_, k, time, cursor = np.zeros(3 * m, np.int32), 0, 0, K + 1, 0
    f = 0
    while f >= 0:
        base = sp_
        for q in range(start[f], start[f + 1]):
            t = adj[q]
            if done[t]:
                continue
            for c in range(3):
                v = I[t, c]
                out[k, c] = v
                stack[sp_] = v
                sp_ += 1
                live[v] -= 1
                if time - stamp[v] > K:
                    stamp[v] = time
                    time += 1
            k += 1
            done[t] = True
        best, f = -1, -1
        for q in range(base, sp_):
            v = stack[q]
            if live[v] > 0:
                p = 0
                if time - stamp[v] + 2 * live[v] <= K:
                    p = time - stamp[v]
                if p > best:
                    best, f = p, v
        if f < 0:
            while sp_ > 0:
                sp_ -= 1
                if live[stack[sp_]] > 0:
                    f = stack[sp_]
                    break
            while f < 0 and cursor < n:
                if live[cursor] > 0:
                    f = cursor
                cursor += 1
    return out


def face_out(g):
    """Engines turn the normal round on the back of a two-sided card. Cards whose corners run against their normals would be lit from behind: grey fur, dull locks."""
    F = g.F
    n = np.cross(g.V[F[:, 2]] - g.V[F[:, 0]], g.V[F[:, 3]] - g.V[F[:, 1]])
    bad, tri = (n * g.N[F].mean(1)).sum(1) < 0, F[:, 2] == F[:, 3]
    if g.two_sided and not g.flat and bad.any():
        g.F, g.uvF = F.copy(), g.uvF.copy()
        for A in (g.F, g.uvF):
            A[bad & ~tri] = A[bad & ~tri][:, [0, 3, 2, 1]]
            A[bad & tri] = A[bad & tri][:, [0, 2, 1, 1]]


def weld(V):
    """A number for every place: points that lie on top of each other share it."""
    return np.unique(np.round(np.asarray(V, np.float64) * 1e6).astype(np.int64), axis=0, return_inverse=True)[1].ravel()


# ---------------------------------------------------------------- cloth thickness
def thicken(m: Mesh, mode):
    """The scene keeps cloth as one sheet plus meta["thickness"]. mode: full (closed shell), hem (outer sheet, rim and a strip of lining
    behind every open edge), rim (outer sheet and rim), none (outer sheet)."""
    t = float(m.meta.get("thickness") or 0)
    if t <= 0:
        return m, False
    F, uvF = np.asarray(m.F), np.asarray(m.uvF)
    N = m.N if m.N is not None else bake.smooth_normals(m.V, F)
    off = float(m.meta.get("thickness_offset", 1.0))
    n = len(m.V)
    same, D = weld(m.V), N
    count = np.bincount(same)
    twice = count[same] > 1
    twin = np.unique(np.sort(same[F], 1), axis=0, return_inverse=True, return_counts=True)[1:]
    if twice.any() and (twin[1][twin[0].ravel()] > 1).mean() < .3:  # points are doubled along sharp folds: both must move the same way, or the cloth tears open there
        A = np.stack([np.bincount(same, N[:, c]) for c in range(3)], 1) / count[:, None]
        l = np.linalg.norm(A, axis=1, keepdims=True)
        D = np.where(twice[:, None], np.where(l > .15, A / np.maximum(l, 1e-9), 0)[same], N)
    else:  # two whole sheets on top of each other are two sheets
        same = np.arange(n)
    outer, inner = m.V + D * t * (off + 1) / 2, m.V + D * t * (off - 1) / 2
    fm = np.zeros(len(F), np.int32) if m.fmat is None else np.asarray(m.fmat)
    FF, UU, MM, cover = [F], [uvF], [fm], False
    if mode != "none":
        tri = F[:, 2] == F[:, 3]
        nxt = [1, 2, 3, 0]
        E = np.concatenate([np.c_[F[:, c], F[:, nxt[c]], uvF[:, c], uvF[:, nxt[c]], np.arange(len(F))] for c in range(4)])
        last = np.repeat([0, 0, 1, 2], len(F))  # triangles: side 2 is empty, side 3 runs from the repeated corner back to 0
        E = E[~(np.tile(tri, 4) & (last == 1))]
        E = E[E[:, 0] != E[:, 1]]
        k = np.sort(same[E[:, :2]], 1)
        k = k[:, 0].astype(np.int64) * n + k[:, 1]
        _, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
        B = E[cnt[inv] == 1]  # open edges
        if len(B):
            FF.append(np.c_[B[:, 1], B[:, 0], B[:, 0] + n, B[:, 1] + n])
            UU.append(np.c_[B[:, 3], B[:, 2], B[:, 2], B[:, 3]])
            MM.append(fm[B[:, 4]])
        lin = np.ones(len(F), bool)
        if mode == "hem" and len(B):
            near = np.zeros(n, bool)
            near[B[:, :2].ravel()] = True
            from scipy.spatial import cKDTree

            near |= cKDTree(m.V[near]).query(m.V, distance_upper_bound=.022)[0] < .022
            lin = near[F].any(1)
        elif mode in ("rim", "hem"):
            lin[:] = False
        if lin.any():
            f, u = F[lin], uvF[lin]
            tr = f[:, 2] == f[:, 3]
            FF.append(np.where(tr[:, None], f[:, [0, 2, 1, 1]], f[:, [0, 3, 2, 1]]) + n)
            UU.append(np.where(tr[:, None], u[:, [0, 2, 1, 1]], u[:, [0, 3, 2, 1]]))
            MM.append(fm[lin])
        cover = mode == "full"
    F2 = np.concatenate(FF)
    V = np.concatenate([outer, inner]).astype(np.float32)
    two = lambda A: None if A is None else sp.vstack([A, A]).tocsr()
    mor = {k: (np.concatenate([i, i + n]), np.concatenate([d, d])) for k, (i, d) in m.morphs.items()}
    out = dataclasses.replace(m, V=V, F=F2.astype(np.int32), uvF=np.concatenate(UU).astype(np.int32), W=two(m.W), bind=None, morphs=mor, N=None if m.N is None else np.concatenate([m.N, -m.N]), fmat=np.concatenate(MM))
    out.meta = {k: v for k, v in m.meta.items() if k != "thickness"}
    return out, cover


THICKNESS = {1: "full", 2: "hem", 3: "rim", 4: "none", 5: "none"}


# ---------------------------------------------------------------- blend shapes
def morph_names(meshes):
    """ARKit order first, then our extra shapes, then whatever a module added."""
    have = {k for m in meshes for k in m.morphs if not k.startswith("_")}
    known = [n for n in model.base().expr_names if n in have]
    return known + sorted(have - set(known))


def _drop_unused(m: Mesh):
    k = np.unique(m.F)
    if len(k) == len(m.V):
        return m
    new = np.full(len(m.V), -1, np.int64)
    new[k] = np.arange(len(k))
    mor = {}
    for n, (i, d) in m.morphs.items():
        j = new[np.asarray(i, np.int64)]
        mor[n] = (j[j >= 0], np.asarray(d)[j >= 0])
    return dataclasses.replace(m, V=np.asarray(m.V)[k], F=new[m.F].astype(np.int32), W=None if m.W is None else m.W.tocsr()[k], N=None if m.N is None else np.asarray(m.N)[k], morphs=mor, bind=None if m.bind is None else m.bind.tocsr()[k])


def _drop_blank(m: Mesh, scene):
    """Faces of see-through hair that use no area of the picture (the neck below a short beard): nothing is to be seen there, and a light that asks for the
    direction of the hair divides by zero on them, which is a rash of black dots in an engine."""
    see = [i for i, n in enumerate(m.materials) if n in scene.materials and scene.materials[n].params.get("alpha_mode") == "BLEND"] if m.role == "hair_cards" and not isinstance(m.material, str) else \
        ([0] if m.role == "hair_cards" and m.material in scene.materials and scene.materials[m.material].params.get("alpha_mode") == "BLEND" else [])
    if not see or m.uvF is None or not len(m.F):
        return m
    t = np.asarray(m.uv, np.float64)[np.asarray(m.uvF)]
    n = np.roll(t, -1, 1)
    keep = np.abs((t[..., 0] * n[..., 1] - t[..., 1] * n[..., 0]).sum(1)) > 1e-10
    if m.fmat is not None and not isinstance(m.material, str):
        keep |= ~np.isin(m.fmat, see)
    if keep.all() or not keep.any():
        return m
    return dataclasses.replace(m, F=np.asarray(m.F)[keep], uvF=np.asarray(m.uvF)[keep], fmat=None if m.fmat is None else np.asarray(m.fmat)[keep])


def _split_head(m: Mesh):
    """The body skin never moves with the face, so it does not have to carry fifty blend shapes: head and body become two meshes."""
    if m.role != "body" or m.fmat is None or not m.morphs or len(m.materials) < 2:
        return [m]
    face = [i for i, n in enumerate(m.materials) if n != "skin_body"]
    is_body = ~np.isin(m.fmat, face)
    if is_body.all() or not is_body.any():
        return [m]
    ids = np.zeros(len(m.V), bool)
    ids[np.unique(np.asarray(m.F)[is_body])] = True
    if any(np.abs(d[ids[i]]).max(initial=0) > 1.5e-4 for i, d in m.morphs.values()):
        return [m]
    N = m.N if m.N is not None else bake.smooth_normals(m.V, m.F)  # shared normals keep the neck seamless
    seam = ids.copy()
    s2 = np.zeros(len(m.V), bool)
    s2[np.unique(np.asarray(m.F)[~is_body])] = True
    seam &= s2
    mor = {k: (np.asarray(i)[~seam[i]], np.asarray(d)[~seam[i]]) for k, (i, d) in m.morphs.items()}
    head = dataclasses.replace(m, name="head_skin" if m.name == "body" else m.name + "_head", F=m.F[~is_body], uvF=m.uvF[~is_body], fmat=m.fmat[~is_body], N=N, morphs=mor)
    body = dataclasses.replace(m, F=m.F[is_body], uvF=m.uvF[is_body], fmat=m.fmat[is_body], N=N, morphs={})
    return [body, head]


def geometry(scene, rig, tier=None, influences=None, thickness=None, morphs=True, morph_normals=True, split_head=True, scale=1.0, warn=None, eps=None):
    """All meshes of a scene as Geo, in the rest pose of the rig."""
    tier = tier or scene.tier
    k = influences or tiers.INFLUENCES.get(tier, 4)
    warn = warn if warn is not None else []
    eps = eps if eps is not None else {1: 1e-5, 2: 2e-5, 3: 4e-5}.get(tier, 8e-5)
    names = morph_names(scene.meshes) if morphs is True else [n for n in morph_names(scene.meshes) if n in (morphs or ())]
    out = []
    todo, taken = [], {n.lower() for n in rig.names}
    for m in scene.meshes:
        m = _drop_blank(m, scene)
        todo += _split_head(m) if split_head else [m]
    for m in todo:
        if not len(m.F):
            continue
        name = m.name
        while name.lower() in taken:  # Unity refuses a skeleton when a mesh is called like one of its bones
            name += "_mesh"
        taken.add(name.lower())
        if not np.isfinite(np.asarray(m.V)).all():
            warn.append(f"{m.name}: has points that are not numbers, left out")
            continue
        if m.role == "body" and m.N is None:  # faces under clothes were removed: keep the shading of the whole skin at the edges
            m = dataclasses.replace(m, N=bake.smooth_normals(m.V, m.F))
        N0 = m.N
        m, closed = thicken(_drop_unused(m), thickness or THICKNESS.get(tier, "none"))
        W = m.W
        if W is None:
            warn.append(f"{m.name}: has no bone weights, fixed to the hips")
            W = sp.csr_matrix((np.ones(len(m.V)), (np.arange(len(m.V)), np.zeros(len(m.V), int))), shape=(len(m.V), rig.to.shape[0]))
        V = np.asarray(m.V, np.float64)
        smooth = lambda X: bake.smooth_normals(X, m.F)
        given = m.N is not None
        N = np.asarray(m.N, np.float64) if given else smooth(V)
        mor = {n: m.morphs[n] for n in names if n in m.morphs and len(m.morphs[n][0])}
        A = None
        if rig.repose is not None:
            A = (W @ rig.repose.reshape(len(rig.repose), 16)).reshape(-1, 4, 4)
            V2 = np.einsum("nij,nj->ni", A[:, :3, :3], V) + A[:, :3, 3]
        shapes = {}
        base_n = smooth(V) if (mor and morph_normals) else None
        for n, (i, d) in mor.items():
            i, d = np.asarray(i), np.asarray(d, np.float64)
            big = np.abs(d).max(1) > eps
            if not big.any():
                continue
            dn = None
            if morph_normals:
                X = V.copy()
                X[i] += d
                dn = smooth(X) - base_n
                touched = np.abs(dn).max(1) > 4e-3
                full = np.zeros((len(V), 3))
                full[i[big]] = d[big]
                j = np.nonzero(touched | (np.abs(full).max(1) > 0))[0]
                i, d, dn = j, full[j], dn[j]
            else:
                i, d = i[big], d[big]
            if A is not None:
                d = np.einsum("nij,nj->ni", A[i, :3, :3], d)
                dn = None if dn is None else np.einsum("nij,nj->ni", A[i, :3, :3], dn)
            shapes[n] = (i.astype(np.int32), (d * scale).astype(np.float32), None if dn is None else dn.astype(np.float32))
        if A is not None:
            V = V2
            N = geom.normalize(np.einsum("nij,nj->ni", np.linalg.inv(A[:, :3, :3]).transpose(0, 2, 1), N))
            if not given and m.role != "body":
                N = bake.smooth_normals(V, m.F)
        We = (W @ rig.to).tocsr()
        We = bones_.chain_weights(V, We, rig, m.name)
        J, Wt = tiers.top_weights(We, k)
        lost = 1 - Wt.sum(1)
        if (lost > .5).any():
            warn.append(f"{m.name}: {int((lost > .5).sum())} points without weights, fixed to the hips")
            Wt[lost > .5, 0], J[lost > .5, 0] = 1, rig.index("hips")
        used = max(1, int((Wt > 0).any(0).nonzero()[0].max()) + 1)
        fm = np.zeros(len(m.F), np.int32) if m.fmat is None or isinstance(m.material, str) else np.asarray(m.fmat, np.int32)
        two = bool(m.meta.get("two_sided") or m.role == "hair_cards" or (m.role in ("garment", "lashes") and not closed))
        out.append(Geo(name, m.role, V * scale, np.asarray(m.F, np.int32), np.asarray(m.uv, np.float32), np.asarray(m.uvF, np.int32), N, J[:, :max(used, 1)], Wt[:, :max(used, 1)], m.materials, fm, shapes,
                       bool(m.meta.get("flat")), two, tier, {k_: v for k_, v in m.meta.items() if isinstance(v, (str, int, float, bool))}))
    return out
