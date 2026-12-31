"""Light versions (tiers 3 and 4) of garments that keep their shape: python tools/outfit_light.py [ids ...] [--part i/n] [--check] [--all]

Every garment's light versions are measured against the full one: how far the surfaces lie apart, and how far the picture slides over the shape.
Where that is bad, two new ones are made and the best of the three stays:
  seams   quadric simplification with every texture seam in place; exact, but seams alone can eat all the triangles
  free    what nobody can see and small loose bits go first, the shape is simplified without its picture, then every corner looks up its place in the picture
  outer   the same after thick things lost their inside (`sheet`): hats, soles, straps and lined cloth are one sheet then, not two that cut through each other
  beads   chains, bangles and other jewellery: a row of small solid shapes along them (`beads`)
The judge is `Eye`: pictures from 16 sides of the full and of the light version, compared in outline, shading and depth, as a player sees them.
"""
import json
import os
import pathlib
import sys
import time

import numpy as np
import scipy.sparse as sp

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from hm import geom, lod  # noqa: E402
from hm.outfit import fit, library  # noqa: E402

TRIS = {"cloth": {3: 4500, 4: 1300}, "shoes": {3: 3200, 4: 1000}, "rigid": {3: 2600, 4: 900}, "tiny": {3: 1200, 4: 350}, "armor": {3: 8000, 4: 3600}, "belt": {3: 2200, 4: 750}}
MORE = {"dress_tiered_halter": {3: 6000, 4: 2600}, "wings_fairy": {3: 8000, 4: 3400}, "jacket_paramedic": {3: 9000, 4: 4500}, "sandals_gladiator": {3: 4300, 4: 2600}, "necklace_infinity": {3: 1300, 4: 900}}  # tiers of ruffles, thin veins and straps break with less
TINY = ("ring", "earrings", "piercing", "bracelet", "watch", "necklace", "eyewear")


def kind_of(it):
    s = it.slot
    if s in TINY:
        return "tiny"
    if s == "belt":
        return "belt"
    if s in ("armor",) or it.id in ("hero_suit_armored", "racing_suit"):
        return "armor"
    return "shoes" if s == "shoes" else "cloth" if it.moves == "cloth" else "rigid"


def tri(V, F, U=None):
    """Triangles without the ones that have no area; also their texture corners and the faces they come from"""
    T, src = geom.triangulate(F)
    e = V[T]
    ok = np.linalg.norm(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), axis=1) > 1e-10
    return T[ok].astype(np.int64), None if U is None else geom.triangulate(U)[0][ok].astype(np.int64), src[ok]


def spots(V, T, n, rng):
    A = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
    t = rng.choice(len(T), n, p=A / A.sum())
    a, b = np.sqrt(rng.random(n)), rng.random(n)
    w = np.stack([1 - a, a * (1 - b), a * b], 1)
    return t, w, np.einsum("nk,nkd->nd", w, V[T[t]])


def seen(V, T, body, rays=22):
    """bool per triangle: somebody can see it from somewhere. Linings, inner layers of a strap and what lies under another plate cannot be seen."""
    c, n = V[T].mean(1), geom.normalize(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]))
    S = geom.Surface(np.concatenate([V, body]), np.concatenate([geom.as_quads(T.astype(np.int32)), fit.skin()[0] + len(V)]))
    i = np.arange(rays) + .5
    z, a = np.sqrt(1 - i / rays), i * 2.399963
    D = np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1)
    x = geom.normalize(np.cross(n, np.where(np.abs(n[:, :1]) < .7, [[1.0, 0, 0]], [[0, 1.0, 0]])))
    y = np.cross(n, x)
    out = np.zeros(len(T), bool)
    for side in (1, -1):
        for d in D:
            i = np.nonzero(~out)[0]
            if not len(i):
                return out
            w = d[0] * x[i] + d[1] * y[i] + d[2] * n[i] * side
            _, t = S.raycast(c[i] + n[i] * side * 4e-4, w, 1e-6, .5)
            out[i[t < 0]] = True
    return out if out.any() else np.ones(len(T), bool)


def calm(V, T, vis, rings=2, hole=8e-4, crumb=1.5e-4):
    """The same without frayed borders: two rows wider, small hidden spots filled, crumbs of larger pieces gone (a button or the link of a chain is no crumb). Every border costs triangles."""
    q, _ = weld(V, T, drop=False)
    whole = lab_of(q)
    at = np.zeros(len(V), bool)
    on = vis.copy()
    for _ in range(rings):
        at[:] = False
        at[q[on]] = True
        on = at[q].any(1)
    A = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1) / 2
    size = np.bincount(whole, A)[whole]
    for state, least in ((False, hole), (True, crumb)):
        i = np.nonzero(on == state)[0]
        if len(i):
            lab = lab_of(q[i])
            a = np.bincount(lab, A[i])[lab]
            on[i[(a < least) & (not state or a < .5 * size[i])]] = not state
    return on


def weld(X, T, h=5e-5, drop=True):
    ids = np.unique(T)
    c = np.floor(X[ids] / h + .37).astype(np.int64)
    _, first, lab = np.unique(c, axis=0, return_index=True, return_inverse=True)
    to = np.arange(len(X))
    to[ids] = ids[first][lab.ravel()]
    q = to[T]
    if not drop:
        return q, None
    ok = np.nonzero((q[:, 0] != q[:, 1]) & (q[:, 1] != q[:, 2]) & (q[:, 0] != q[:, 2]))[0]
    _, k = np.unique(np.sort(q[ok], 1), axis=0, return_index=True)
    k = ok[np.sort(k)]
    return q[k], k


def fans(T):
    """Gives every fan of triangles round a point its own copy of the point, where sheets only touch. Such places would stay locked. Returns triangles and the old number of every new point."""
    n = len(T)
    a, b = np.concatenate([T[:, 0], T[:, 1], T[:, 2]]), np.concatenate([T[:, 1], T[:, 2], T[:, 0]])
    ca, cb = np.arange(3 * n), np.roll(np.arange(3 * n), -n)  # corner number = triangle + n * place
    sw = a > b
    ca, cb = np.where(sw, cb, ca), np.where(sw, ca, cb)
    key = np.minimum(a, b) * (T.max() + 1) + np.maximum(a, b)
    o = np.argsort(key, kind="stable")
    k = key[o]
    first = np.r_[True, k[1:] != k[:-1]]
    cnt = np.diff(np.r_[np.nonzero(first)[0], len(k)])
    f = np.nonzero(first)[0][cnt == 2]
    i, j = o[f], o[f + 1]
    r, c = np.concatenate([ca[i], cb[i]]), np.concatenate([ca[j], cb[j]])
    _, lab = sp.csgraph.connected_components(sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(3 * n, 3 * n)), directed=False)
    old = np.zeros(lab.max() + 1, np.int64)
    old[lab] = np.concatenate([T[:, 0], T[:, 1], T[:, 2]])
    return np.stack([lab[:n], lab[n:2 * n], lab[2 * n:]], 1), old


def pieces(X, T):
    """Size (metres) of the connected piece of every triangle, and its area"""
    ids, q = np.unique(T, return_inverse=True)
    q = q.reshape(-1, 3)
    n, lab = geom.connected_components(len(ids), geom.as_quads(q.astype(np.int32)))
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    np.minimum.at(lo, lab, X[ids]), np.maximum.at(hi, lab, X[ids])
    return np.linalg.norm(hi - lo, axis=1)[lab[q[:, 0]]]


def lab_of(T):
    """Number of the connected piece of every triangle"""
    ids, q = np.unique(T, return_inverse=True)
    return geom.connected_components(len(ids), geom.as_quads(q.reshape(-1, 3).astype(np.int32)))[1][q.reshape(-1, 3)[:, 0]]


def free(X, F, uv, uvF, region, target, body, vis, worst=.006):
    """worst: metres. A collapse that costs more destroys the shape; before that happens smaller loose bits go. 1e9: the number of triangles comes first."""
    T, U, src = tri(X, F, uvF)
    r = region[src]
    use = np.nonzero(vis)[0] if vis is not None else np.arange(len(T))
    q, k = weld(X, T[use])
    k = use[k]
    e = X[q]
    A = np.linalg.norm(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), axis=1)
    size, best, lab = pieces(X, q), None, lab_of(q)
    for small in (0, .012, .02, .03, .045, .065, .09):
        on = size >= small
        if small and A[~on].sum() > .12 * A.sum():
            if best is not None:
                break
            on = size >= 0
        if small < .09 and best is None and len(np.unique(lab[on])) * 8 > 1.5 * target and (size >= .012).any() and A[size < .012].sum() < .12 * A.sum():
            continue  # so many loose pieces cannot get there: do not try
        g, old = fans(q[on])
        L = lod.simplify(X[old], g, target=target, border_weight=1.5, normal_limit=.05, even=1e-4, total=True, max_error=worst)  # one material per garment at these tiers: borders between fabrics do not matter
        Q = old[L.vertices[L.F][:, :3]].astype(np.int64)
        Q = Q[(Q[:, 0] != Q[:, 1]) & (Q[:, 1] != Q[:, 2]) & (Q[:, 0] != Q[:, 2])]
        if best is None or len(Q) < .97 * len(best):
            best = Q
        if len(Q) <= target * 1.05 and (worst < 1 or len(np.unique(lab_of(g))) * 8 < target):
            break
    Q = best
    # every new triangle takes the piece of the picture that lies under its middle
    from scipy.spatial import cKDTree

    T, U, r = T[use], U[use], r[use]  # never the picture of the lining
    S = geom.Surface(X, T)
    c = X[Q].mean(1)
    n = geom.normalize(np.cross(X[Q[:, 1]] - X[Q[:, 0]], X[Q[:, 2]] - X[Q[:, 0]]))
    t = S.closest(c, n, .2)[0]
    t = np.where(t < 0, S.closest(c)[0], t)
    _, isle = sp.csgraph.connected_components(sp.coo_matrix((np.ones(2 * len(U)), (U[:, [0, 1]].ravel(), U[:, [1, 2]].ravel())), shape=(len(uv), len(uv))), directed=False)
    m = np.linalg.norm(uv[U[:, 1]] - uv[U[:, 0]], axis=1).sum() / max(np.linalg.norm(X[T[:, 1]] - X[T[:, 0]], axis=1).sum(), 1e-9)  # picture per metre
    pair = np.unique(T.ravel() * len(uv) + U.ravel())
    pv, pu = pair // len(uv), pair % len(uv)
    tree = cKDTree(np.c_[X[pv], isle[pu] * 100.0])
    k = min(8, len(pair))
    d, i = tree.query(np.c_[X[Q.ravel()], np.repeat(isle[U[t, 0]], 3) * 100.0], k=k)
    d, i = d.reshape(-1, k), i.reshape(-1, k)
    mid = np.repeat(uv[U[t]].mean(1), 3, 0)
    far = np.linalg.norm(uv[pu[i]] - mid[:, None], axis=2) / m - np.repeat(np.linalg.norm(X[Q] - c[:, None], axis=2).ravel()[:, None], k, 1)
    w = pu[i[np.arange(len(i)), np.argmin(np.where(d < 50, d + .5 * np.maximum(far, 0), 1e9), 1)]].reshape(-1, 3)
    return geom.as_quads(Q.astype(np.int32)), geom.as_quads(w.astype(np.int32)), r[t].astype(np.uint8)


def sheet(V, T, body, thick=.007):
    """bool per triangle: True for one side of every thin thing, the one that is seen better. Light versions are drawn from both sides, so one is enough."""
    X = V[T]
    c, n = X.mean(1), geom.normalize(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]))
    S = geom.Surface(np.concatenate([V, body]), np.concatenate([geom.as_quads(T.astype(np.int32)), fit.skin()[0] + len(V)]))
    i = np.arange(14) + .5
    z, a = np.sqrt(1 - i / 14), i * 2.399963
    x = geom.normalize(np.cross(n, np.where(np.abs(n[:, :1]) < .7, [[1.0, 0, 0]], [[0, 1.0, 0]])))
    y = np.cross(n, x)
    sky = np.zeros((2, len(T)))
    for k, side in enumerate((1, -1)):
        for d in np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1):
            sky[k] += S.raycast(c + n * side * 4e-4, d[0] * x + d[1] * y + d[2] * n * side, 1e-6, .5)[1] < 0
    q, _ = weld(V, T, drop=False)
    A = np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1) + 1e-12
    M = sp.csr_matrix((np.ones(3 * len(T)), (np.repeat(np.arange(len(T)), 3), q.ravel())), shape=(len(T), len(V)))
    w = np.maximum(M.T @ A, 1e-12)
    even = lambda u: (M @ ((M.T @ (A * u)) / w)) / 3
    u = sky.max(0) / 14
    for _ in range(3):
        u = even(u)
    own = geom.Surface(V, geom.as_quads(T.astype(np.int32)))
    back = np.zeros(len(T))
    for side in (1, -1):
        d, t = own.raycast(c + n * side * 2e-4, n * side, 1e-6, thick)
        k = np.maximum(t, 0)
        back[(t >= 0) & (np.abs(np.einsum("nd,nd->n", n, n[k])) > .6) & (u[k] > u + .01)] = 1
    for _ in range(3):
        back = even(back)
    on = back < .5
    return calm(V, T, on, rings=1) if on.any() else np.ones(len(T), bool)


def beads(V, F, uv, uvF, region, target):
    """A row of small solid shapes, eight triangles each, along a chain or a ring. Their corners are points of the full version."""
    from scipy.cluster.vq import kmeans2

    T, U, src = tri(V, F, uvF)
    rng = np.random.default_rng(3)
    ids = np.unique(T)
    t, _, p = spots(V, T, 6000, rng)
    n = max(3, min(target // 8, len(ids) // 6))
    c, lab = kmeans2(p, p[rng.choice(len(p), n, replace=False)], 25, minit="matrix", seed=3)
    from scipy.spatial import cKDTree

    own = cKDTree(c[np.unique(lab)]).query(V[ids])[1]
    corner = np.zeros(len(V), np.int64)
    corner[T.ravel()] = U.ravel()
    face = np.zeros(len(V), np.int64)
    face[T.ravel()] = np.repeat(src, 3)
    G = []
    for k in range(own.max() + 1):
        i = ids[own == k]
        if len(i) < 5:
            continue
        x = V[i] - V[i].mean(0)
        ax = np.linalg.svd(x, full_matrices=False)[2]
        if np.linalg.det(ax) < 0:
            ax[2] *= -1
        y = x @ ax.T
        e = [i[f(y[:, a])] for a in range(3) for f in (np.argmax, np.argmin)]
        g = np.array([[e[0], e[2], e[4]], [e[2], e[1], e[4]], [e[1], e[3], e[4]], [e[3], e[0], e[4]], [e[2], e[0], e[5]], [e[1], e[2], e[5]], [e[3], e[1], e[5]], [e[0], e[3], e[5]]])
        G.append(g[(g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2])])
    Q = np.concatenate(G)
    one = np.repeat(corner[Q[:, :1]], 3, 1)  # one colour per side: neighbours on the chain can lie far apart in the picture
    return geom.as_quads(Q.astype(np.int32)), geom.as_quads(one.astype(np.int32)), region[face[Q[:, 0]]].astype(np.uint8)


DIRS = geom.normalize(np.array([(x, y, z) for x in (-1, 0, 1) for y in (-.35, .45) for z in (-1, 0, 1) if x or z], float))


class Eye:
    """What a player sees of a light version, against the full one: rays from 16 sides. Returns (score, (outline that is missing or too much, surface that is shaded or coloured another way, depth error in mm))."""

    def __init__(self, it, body=None, loose=False, n=72):
        V, F = it.V, it.F
        self.uv, self.pics = it.uv.astype(float), [p for p in (it.picture("color"), it.picture("ao")) if p is not None]
        if len(it.regions) > 1:  # a border or a collar of another cloth
            from hm.outfit import paint

            self.pics.append((paint.sheet(it, 512).region * 255.0)[..., None])
        self.V, self.body, self.n, self.loose = np.asarray(V, float), body, n, loose
        U = self.V[np.unique(F)]
        lo, hi = U.min(0), U.max(0)
        c, r = (lo + hi) / 2, np.linalg.norm(hi - lo) / 2 * 1.02
        O, W = [], []
        g = (np.arange(n) + .5) / n * 2 - 1
        for d in DIRS:
            a = geom.normalize(np.cross(d, [0, 1.0, 0])[None])[0]
            b = np.cross(a, d)
            x, y = np.meshgrid(g * np.abs((U - c) @ a).max() * 1.02, g * np.abs((U - c) @ b).max() * 1.02)
            O.append(c - d * r * 1.5 + x.reshape(-1, 1) * a + y.reshape(-1, 1) * b), W.append(np.tile(d, (n * n, 1)))
        self.O, self.W, self.r = np.concatenate(O), np.concatenate(W), r
        self.t, self.N, self.C = self.see(F, it.uvF)

    def see(self, F, uvF):
        F = geom.as_quads(np.asarray(F).astype(np.int32))
        V, T, U = self.V, F, geom.as_quads(np.asarray(uvF).astype(np.int32))
        if self.body is not None:
            V, T, U = np.concatenate([V, self.body]), np.concatenate([F, fit.skin()[0] + len(V)]), np.concatenate([U, fit.skin()[0]])
        U = geom.triangulate(np.where(T[:, 3:] == T[:, 2:3], U[:, [0, 1, 2, 2]], U))[0]
        S = geom.Surface(V, T)
        t, k = S.raycast(self.O, self.W, 1e-6, self.r * 4)
        hit = (k >= 0) & (S.T[np.maximum(k, 0)].max(1) < len(self.V))
        q, W = S.T[k[hit]], self.W[hit]
        a, b, c = V[q[:, 0]], V[q[:, 1]], V[q[:, 2]]
        dot = lambda x, y: np.einsum("nd,nd->n", x, y)
        e, f, p = b - a, c - a, self.O[hit] + t[hit, None] * W - a
        ee, ef, ff, pe, pf = dot(e, e), dot(e, f), dot(f, f), dot(p, e), dot(p, f)
        den = np.maximum(ee * ff - ef * ef, 1e-20)
        v, w = (ff * pe - ef * pf) / den, (ee * pf - ef * pe) / den
        N = geom.vertex_normals(self.V, F)
        m = N[q[:, 0]] * (1 - v - w)[:, None] + N[q[:, 1]] * v[:, None] + N[q[:, 2]] * w[:, None]
        m = np.where(dot(np.cross(e, f), W)[:, None] > 0, -m, m)  # engines turn the normals of back sides round
        out = np.zeros((len(t), 3))
        out[hit] = geom.normalize(m)
        x, C = self.uv[U[k[hit]]], np.zeros((len(t), len(self.pics)))
        x = (x[:, 0] * (1 - v - w)[:, None] + x[:, 1] * v[:, None] + x[:, 2] * w[:, None]) % 1
        for i, p in enumerate(self.pics):
            y = p[np.minimum(((1 - x[:, 1]) * p.shape[0]).astype(int), p.shape[0] - 1), np.minimum((x[:, 0] * p.shape[1]).astype(int), p.shape[1] - 1)]
            C[hit, i] = y.reshape(len(y), -1)[:, :3].mean(1) / 255
        return np.where(hit, t, np.inf), out, C

    def __call__(self, F, uvF):
        t, N, C = self.see(F, uvF)
        a, b = np.isfinite(self.t), np.isfinite(t)
        both, m = a & b, max(a.sum(), 1)
        near = lambda x: x
        if self.loose:  # thin chains: next to the place is as good as on it
            from scipy.ndimage import maximum_filter

            near = lambda x: maximum_filter(x.reshape(-1, self.n, self.n), (1, 3, 3)).ravel()
        off = float(((a & ~near(b)) | (b & ~near(a))).sum() / m)
        turn = float((np.einsum("nd,nd->n", N[both], self.N[both]) < .5).sum() / m) * (.3 if self.loose else 1)
        if self.pics and not self.loose:  # the lining, or the wrong part of the picture
            turn += float((np.abs(C[both] - self.C[both]).max(1) > .2).sum() / m) * .5
        deep = float(np.minimum(np.abs(t[both] - self.t[both]), .05).mean() * 1000) if both.any() else 50.0
        return off + turn + deep / 40, (round(off, 3), round(turn, 3), round(deep, 1))


class Judge:
    """Distance between a light version and the visible full one: shape both ways and the slide of the picture (metres, 90 % of the surface is better)."""

    def __init__(self, it, vis):
        self.V, self.uv = it.V.astype(np.float64), it.uv.astype(np.float64)
        T, _, _ = tri(self.V, it.F)
        self.S = geom.Surface(self.V, it.F)
        rng = np.random.default_rng(1)
        T = T[vis] if vis is not None and vis.any() else T
        t, _, self.q = spots(self.V, T, 2500, rng)
        self.qn = self.normal(T)[t]
        self.n = 1024
        R = geom.UVRaster(self.uv, it.uvF, self.n)
        self.at, self.on, self.w = R.interpolate(self.V, it.F), R.mask, .35
        if self(it.F, it.uvF)[1][2] > 6:  # two shoes share one picture: a place in it says nothing about where one is
            self.w = 0

    def normal(self, T):
        return geom.normalize(np.cross(self.V[T[:, 1]] - self.V[T[:, 0]], self.V[T[:, 2]] - self.V[T[:, 0]]))

    def __call__(self, F, uvF):
        T, U, _ = tri(self.V, F, uvF)
        if len(T) < 4:
            return 1.0, (1, 1, 1)
        t, w, p = spots(self.V, T, 2500, np.random.default_rng(2))
        k, _, a, _ = geom.Surface(self.V, T).closest(self.q)
        a = np.percentile(a, 93)
        turn = np.mean(1 - np.abs(np.einsum("nd,nd->n", self.normal(T)[k], self.qn)))  # shards lie close by, but point anywhere
        b = np.percentile(self.S.closest(p)[2], 93)
        x = np.einsum("nk,nkd->nd", w, self.uv[U[t]])
        i, j = np.clip(((1 - x[:, 1]) * self.n).astype(int), 0, self.n - 1), np.clip((x[:, 0] * self.n).astype(int), 0, self.n - 1)
        d = np.where(self.on[i, j], np.linalg.norm(self.at[i, j] - p, axis=1), .05)
        s = np.percentile(d, 85)
        return float(a + b + self.w * s + .03 * max(turn - .05, 0)), tuple(round(float(v) * 1000, 1) for v in (a, b, s, turn))


FINE = {3: .05, 4: .10}  # score of `Eye`: nothing to repair below this


def look(it, only_check=False, force=False):
    V, F, uv, uvF, r = it.V.astype(np.float64), it.F, it.uv.astype(np.float64), it.uvF, it.region
    kind = kind_of(it)
    T, _, _ = tri(V, F)
    body = library.bodies()[it.info.get("ref", "template")].astype(np.float64)
    J, new, note = Judge(it, None), {}, []
    eye = Eye(it, None if it.moves == "cloth" else body, kind == "tiny")
    count = lambda F: len(geom.triangulate(F)[0])

    def judge(x):
        s, d = eye(x[0], x[1])
        slide = J(x[0], x[1])[1][2] if J.w else 0
        return s + min(slide, 60) / 500, (*d, slide)

    above, sight, one = count(it.lod(2)[0]), None, None  # the next finer version
    for t, want in MORE.get(it.id, TRIS[kind]).items():
        o = it.lod(t)
        n = count(o[0])
        top = max(int(above * (.62 if t == 3 else .82 if kind == "armor" or it.id in MORE else .5)), 300)  # a lighter version is really lighter; armour of many plates cannot get much smaller
        whole, above = above, min(n, above)
        s0, d0 = judge(o)
        note.append(f"{it.id:26s} tier {t} old {n:5d} {s0:.3f} {d0}")
        if (s0 < FINE[t] and n <= top or len(T) < 300) and not force:
            continue
        if only_check:
            continue
        if sight is None:
            sight = calm(V, T, seen(V, T, body))
            one = sheet(V, T, body) & sight
        best = (s0 if n <= top * 1.05 else 9.0, None, "")
        goals = sorted({min(want, top)} if .8 < n / want < 1.25 else {min(int(np.clip(n, .3 * want, 1.25 * want)), top), min(want, top)})  # as many triangles as before; more only where the shape needs them
        for goal in goals:
            if best[1] is not None and best[0] < FINE[t]:
                break
            c = []
            for name, m in (("seen", sight), ("outer", one)):
                if m.sum() < 4 or name == "seen" and m.all() and one.all():
                    continue
                _, U, src = tri(V, F, uvF)
                a = lod.simplify(V, geom.as_quads(T[m].astype(np.int32)), uv, geom.as_quads(U[m].astype(np.int32)), target=goal, border_weight=1.0, total=True)
                c += [("free, " + name, free(V, F, uv, uvF, r, goal, body, m)), ("seams, " + name, (a.vertices[a.F], a.uvs[a.uvF], r[src[m][a.face_source]].astype(np.uint8)))]
            if len(np.unique(r)) > 1 and kind in ("cloth", "belt"):  # lines between two fabrics stay where they are
                for name, m in (("cloths", one), ("cloths, all", np.ones(len(T), bool))):
                    _, U, src = tri(V, F, uvF)
                    a = lod.simplify(V, geom.as_quads(T[m].astype(np.int32)), uv, geom.as_quads(U[m].astype(np.int32)), target=goal, border_weight=1.0, total=True, fmat=r[src[m]].astype(np.int32))
                    c.append((name, (a.vertices[a.F], a.uvs[a.uvF], r[src[m][a.face_source]].astype(np.uint8))))
            if kind == "tiny":
                c.append(("beads", beads(V, F, uv, uvF, r, goal)))
                size = pieces(V, weld(V, T, drop=False)[0])
                m = (size > .012) & (size < .5 * size.max() if size.max() > .1 else True)  # the pendant keeps its shape, only the chain becomes beads
                f = geom.as_quads(T.astype(np.int32))
                if 0 < m.sum() < len(T):
                    _, U, src = tri(V, F, uvF)
                    a, b = free(V, F, uv, uvF, r, goal // 2, body, m, .0015), beads(V, f[~m], uv, geom.as_quads(U[~m].astype(np.int32)), r[src[~m]], goal // 2)
                    c.append(("pendant, beads", tuple(np.concatenate(x) for x in zip(a, b))))
            elif t == 4 and best[0] > .3:  # wire and thin straps are gone long before a collapse costs 6 mm
                c.append(("wire", free(V, F, uv, uvF, r, int(1.6 * goal), body, sight, .0012)))
            if t == 4 and kind != "tiny" and min(judge(x)[0] for _, x in c if len(x[0])) > 2 * FINE[t]:  # many separate plates: stop before the shape breaks, even if that costs triangles
                c += [("kept", free(V, F, uv, uvF, r, goal, body, one, .012)), ("few", free(V, F, uv, uvF, r, goal, body, one, 1e9))]
            for name, x in c:
                m = count(x[0])
                if not m:
                    continue
                s, d = judge(x)
                note.append(f"    {name:12s} {m:5d} {s:.3f} {d}")
                fits = m <= max(goal * 1.8, 300) and m <= max(top * 1.15, 300) or best[0] > .3 and s < .5 * best[0] and m < min(.75 * whole, 2.2 * want)
                if fits and s + .06 * max(m / goal - 1.05, 0) < best[0] * .9:
                    best = (s, x, name)
        if best[1] is not None:
            new |= {f"F{t}": best[1][0], f"uvF{t}": best[1][1], f"region{t}": best[1][2]}
            above = count(best[1][0])
            note.append(f"    -> {best[2]}, {above}")
    return new, note


def save(it, new):
    f = it.folder / "mesh.npz"
    with np.load(f) as z:
        m = {k: z[k] for k in z.files}
    m |= new
    t = f.with_name(f"mesh.{os.getpid()}.tmp.npz")
    np.savez_compressed(t, **m)
    for _ in range(40):
        try:
            return os.replace(t, f)
        except PermissionError:  # somebody is reading it
            time.sleep(.25)
    os.remove(t)
    raise PermissionError(f)


def main(a):
    ids, part, i = [], (0, 1), 0
    while i < len(a):
        if a[i] == "--part":
            part = tuple(int(x) for x in a[i + 1].split("/"))
            i += 1
        elif not a[i].startswith("--"):
            ids.append(a[i])
        i += 1
    for k in ids or sorted(library.catalogue())[part[0]::part[1]]:
        it = library.Item(json.loads((library.ITEMS / k / "item.json").read_text(encoding="utf8")))
        t0 = time.time()
        try:
            new, note = look(it, "--check" in a, bool(ids))
        except Exception as e:  # one broken garment must not stop the others
            print(k, "FAILED", type(e).__name__, e, flush=True)
            continue
        if new and "--dry" not in a:
            save(it, new)
        if note:
            print("\n".join(note), f"\n    {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
