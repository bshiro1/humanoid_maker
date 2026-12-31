"""Mesh workshop shared by the wardrobe importer and the tools that model shoes, jewellery and armour.

Everything works on plain arrays: X (n, 3) metres on the template body, F (m, 4) quads or triangles with a repeated last index,
uv (k, 2) and uvF (m, 4)."""
from __future__ import annotations

import functools
import pathlib
import sys

import numpy as np
import scipy.sparse as sp

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "tools")) if p not in sys.path]
import cv2  # noqa: E402
from PIL import Image  # noqa: E402

from hm import geom, lod, model  # noqa: E402
from hm.character import Character  # noqa: E402
from hm.outfit import atlas, fit, library  # noqa: E402

Image.MAX_IMAGE_PIXELS = 3e8
b = model.base()
REF = library.bodies()["template"].astype(np.float64)
LOD = {"cloth": {2: 20000, 3: 4500, 4: 1300}, "shoes": {2: 14000, 3: 3200, 4: 1000}, "rigid": {2: 12000, 3: 2600, 4: 800}, "tiny": {2: 5000, 3: 1200, 4: 350}}
TINY = ("ring", "earrings", "piercing", "bracelet", "watch", "necklace", "eyewear")


def tris(F):
    return int((1 + (F[:, 2] != F[:, 3])).sum())


def flip(F):
    """The same faces seen from the other side."""
    q = F[:, 2] != F[:, 3]
    return np.where(q[:, None], F[:, [3, 2, 1, 0]], F[:, [2, 1, 0, 0]])


@functools.lru_cache(maxsize=16)
def tip(heel):
    """Template body on its toes for a heel of this height: points, skin surface, skin normals."""
    sh = model.Shape(REF.astype(np.float32), np.asarray(b.joints), None)
    V = (Character._tiptoe(sh, heel).V if heel >= .004 else sh.V).astype(np.float64)
    SF, _ = fit.skin()
    return V, geom.Surface(V, SF), geom.vertex_normals(V, SF)


def unheel(X, F, heel, moves="cloth"):
    """Points of a shoe modelled on the raised foot -> points as they are stored on the flat template foot, so that the fitting code lifts them back."""
    if heel < .004:
        return X
    D = tip(heel)[0] - REF
    it = library.Item({"id": "_", "slot": "shoes", "moves": moves, "ref": "template"}, "_")
    Y = X - (fit._ref("template")[0].closest(X)[1][:, :1] * 0)
    for _ in range(14):
        it.__dict__.pop("pieces", None)
        it.__dict__["mesh"] = {"V": Y.astype(np.float32), "F": F, "uv": None, "uvF": None}
        E = X - (Y + fit.make_bind(it) @ D)
        Y = Y + .9 * E
    return Y


def quadify(X, F, uvF, flat=.75):
    """Join pairs of triangles into quads, so that subdivision gives even surfaces."""
    t = np.nonzero(F[:, 2] == F[:, 3])[0]
    if len(t) < .3 * len(F):
        return F, uvF
    T, U = F[t, :3], uvF[t, :3]
    n = geom.normalize(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]))
    e = np.concatenate([np.stack([T[:, k], T[:, (k + 1) % 3], U[:, k], U[:, (k + 1) % 3], np.arange(len(T)), np.full(len(T), k)], 1) for k in range(3)])
    lo, hi = np.minimum(e[:, 0], e[:, 1]), np.maximum(e[:, 0], e[:, 1])
    o = np.lexsort((e[:, 4], hi, lo))
    e, lo, hi = e[o], lo[o], hi[o]
    i = np.nonzero((lo[1:] == lo[:-1]) & (hi[1:] == hi[:-1]))[0]
    a, c = e[i], e[i + 1]
    ok = (a[:, 0] == c[:, 1]) & (a[:, 2] == c[:, 3]) & (a[:, 3] == c[:, 2])
    a, c = a[ok], c[ok]
    ka, kc = (a[:, 5] + 2) % 3, (c[:, 5] + 2) % 3
    # quad: a0, corner of the other triangle, a1, own corner
    q = np.stack([a[:, 0], T[c[:, 4], kc], a[:, 1], T[a[:, 4], ka]], 1)
    u = np.stack([a[:, 2], U[c[:, 4], kc], a[:, 3], U[a[:, 4], ka]], 1)
    P = X[q]
    d1, d2 = geom.normalize(np.roll(P, -1, 1) - P), geom.normalize(np.roll(P, 1, 1) - P)
    bad = np.abs(np.einsum("nkd,nkd->nk", d1, d2)).max(1)
    dot = np.einsum("nd,nd->n", n[a[:, 4]], n[c[:, 4]])
    good = (bad < .86) & (dot > flat)
    score = bad + 1 - dot
    used = np.zeros(len(T), bool)
    keepq = []
    for j in np.argsort(score):
        if good[j] and not used[a[j, 4]] and not used[c[j, 4]]:
            used[a[j, 4]] = used[c[j, 4]] = True
            keepq.append(j)
    rest = np.ones(len(F), bool)
    rest[t[used]] = False
    return np.concatenate([F[rest], q[keepq].astype(F.dtype)]), np.concatenate([uvF[rest], u[keepq].astype(uvF.dtype)])


def weld(X, F, tol=2e-5):
    """Sew open edges that lie on each other."""
    from scipy.spatial import cKDTree

    e = geom.boundary_edges(F)
    if not len(e):
        return F
    v = np.unique(e)
    pr = cKDTree(X[v]).query_pairs(tol, output_type="ndarray")
    if not len(pr):
        return F
    _, lab = sp.csgraph.connected_components(sp.coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(v), len(v))), directed=False)
    first = np.full(lab.max() + 1, -1)
    first[lab[::-1]] = v[::-1]
    m = np.arange(len(X))
    m[v] = first[lab]
    return m[F].astype(F.dtype)


def clean(F, uvF, *more):
    """Drop faces that lost an edge; quads with two equal neighbours become triangles."""
    F, uvF = F.copy(), uvF.copy()
    t = F[:, 2] == F[:, 3]
    uvF[t, 3] = uvF[t, 2]  # a triangle is a triangle in the picture too
    for a, c in ((0, 1), (1, 2), (0, 3)):  # collapsed quad side -> triangle
        k = np.nonzero((F[:, 2] != F[:, 3]) & (F[:, a] == F[:, c]))[0]
        if len(k):
            i = {(0, 1): [0, 2, 3, 3], (1, 2): [0, 1, 3, 3], (0, 3): [0, 1, 2, 2]}[(a, c)]
            F[k], uvF[k] = F[k][:, i], uvF[k][:, i]
    ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2]) & ((F[:, 3] == F[:, 2]) | (F[:, 1] != F[:, 3]))
    return (F[ok], uvF[ok]) + tuple(m[ok] for m in more)


def proper(F, uv, uvF):
    """A quad must be a quad in the picture too: corners that share a uv point get their own copies."""
    uvF = uvF.copy()
    t = F[:, 2] == F[:, 3]
    uvF[t, 3] = uvF[t, 2]
    q = uvF
    bad = (q[:, 0] == q[:, 1]) | (q[:, 1] == q[:, 2]) | (q[:, 0] == q[:, 2]) | ~t & ((q[:, 3] == q[:, 0]) | (q[:, 3] == q[:, 1]) | (q[:, 3] == q[:, 2]))
    k = np.nonzero(bad)[0]
    if len(k):
        old = uvF[k]
        uvF[k] = len(uv) + np.arange(4 * len(k)).reshape(-1, 4)
        uvF[k[t[k]], 3] = uvF[k[t[k]], 2]
        uv = np.concatenate([uv, uv[old.ravel()]])
    return uv, uvF


def separate(F, uv, uvF):
    """Give mirrored and shared parts of a picture their own uv points: one point per pair of vertex and uv, and per side of a mirror line."""
    T, fi = geom.triangulate(uvF)
    U = uv[T].astype(np.float64)
    d = (U[:, 1, 0] - U[:, 0, 0]) * (U[:, 2, 1] - U[:, 0, 1]) - (U[:, 1, 1] - U[:, 0, 1]) * (U[:, 2, 0] - U[:, 0, 0])
    s = (np.bincount(fi, d, len(F)) < -1e-13).astype(np.int64)
    key = (F.astype(np.int64) * len(uv) + uvF) * 2 + s[:, None]
    k, inv = np.unique(key, return_inverse=True)
    return uv[(k // 2) % len(uv)], inv.reshape(uvF.shape).astype(np.int32)


def thicken(X, F, uv, uvF, t, extra=()):
    """Give a thin shell a real thickness: an inner side and a rim. extra: per-face arrays to extend."""
    N = geom.vertex_normals(X, F)
    n, k = len(X), len(uv)
    e = geom.boundary_edges(F)
    e = np.asarray(e)[:, :2] if len(e) else np.zeros((0, 2), int)
    has = set(map(tuple, e.tolist())) | set(map(tuple, e[:, ::-1].tolist()))
    rim, rimu, src, nu = [], [], [], []
    for a in range(4):
        c = (a + 1) % 4
        for f in np.nonzero(F[:, a] != F[:, c])[0]:
            i, j = int(F[f, a]), int(F[f, c])
            if (i, j) in has:
                p, q = uv[uvF[f, a]], uv[uvF[f, c]]
                L3, L2 = np.linalg.norm(X[i] - X[j]), np.linalg.norm(p - q)
                m = uv[uvF[f]].mean(0) - (p + q) / 2
                m = m / max(np.linalg.norm(m), 1e-9) * L2 / max(L3, 1e-9) * t
                z = 2 * k + len(nu)
                nu += [p - m, q - m]
                rim.append([j, i, i + n, j + n]), rimu.append([uvF[f, c], uvF[f, a], z, z + 1]), src.append(f)
    X2 = np.concatenate([X, X - N * t])
    uv2 = np.concatenate([uv, uv] + ([np.array(nu)] if nu else []))
    F2 = np.concatenate([F, flip(F) + n] + ([np.array(rim)] if rim else [])).astype(np.int32)
    U2 = np.concatenate([uvF, flip(uvF) + k] + ([np.array(rimu)] if rim else [])).astype(np.int32)
    return (X2, F2, uv2, U2) + tuple(np.concatenate([a, a, np.asarray(a)[np.array(src, int)]]) for a in extra)


def seen(X, F, body=None, rings=3, rays=48):
    """Faces somebody could see from outside, plus a few rings around them."""
    P = X[F].mean(1)
    n = geom.normalize(np.cross(X[F[:, 2]] - X[F[:, 0]], X[F[:, 3]] - X[F[:, 1]]))
    t = F[:, 2] == F[:, 3]
    n[t] = geom.normalize(np.cross(X[F[t, 1]] - X[F[t, 0]], X[F[t, 2]] - X[F[t, 0]]))
    SF, _ = fit.skin()
    S = geom.Surface(np.concatenate([X, REF if body is None else body]), np.concatenate([F, SF + len(X)]))
    ok = (S.ambient_occlusion(P + n * 3e-4, n, rays, .6, 2e-4) > 0) | (S.ambient_occlusion(P - n * 3e-4, -n, rays, .6, 2e-4) > 0)
    for _ in range(rings):
        v = np.zeros(len(X), bool)
        v[F[ok]] = True
        ok = v[F].any(1)
    return ok


def shade_map(X, F, nuv, nF, folder, body=None, size=512, reach=.12):
    """ao.png: how much light reaches every spot."""
    ids = np.unique(F)
    ao = np.ones(len(X), np.float32)
    SF, _ = fit.skin()
    both = geom.Surface(np.concatenate([X, REF if body is None else body]), np.concatenate([F, SF + len(X)]))
    N = geom.vertex_normals(X, F)
    ao[ids] = both.ambient_occlusion(X[ids] + N[ids] * 5e-4, N[ids], 48, reach, .001)
    R = geom.UVRaster(nuv, nF, size)
    img = geom.dilate((R.interpolate(ao, F)[..., None] * 255).clip(0, 255), R.mask, 4)[..., 0].astype(np.uint8)
    img[cv2.dilate(R.mask.astype(np.uint8), np.ones((9, 9))) == 0] = 225  # specks smaller than a picture point must not turn black
    Image.fromarray(img).save(folder / "ao.png", optimize=True)
    return ao


def rough(X, F, uv, uvF, region, target):
    """Faces for things that cannot get lighter while every seam and every loose bit stays exact: the shape is simplified
    without its picture (in the end by melting neighbouring points together), then every new corner looks up its place in the picture."""
    from scipy.spatial import cKDTree

    T, fi = geom.triangulate(F)
    U = geom.triangulate(uvF)[0]
    T, U, r = T.astype(np.int64), U.astype(np.int64), np.asarray(region)[fi]
    e = X[T]
    big = np.linalg.norm(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), axis=1) > 1e-12
    T, U, r = T[big], U[big], r[big]

    def melt(T, h):
        """One point per cell of h metres: the one nearest to the middle of its cell."""
        ids = np.unique(T)
        c = np.floor(X[ids] / h + .37).astype(np.int64)
        _, lab = np.unique(c, axis=0, return_inverse=True)
        lab = lab.ravel()
        n = np.bincount(lab)
        m = np.stack([np.bincount(lab, X[ids, k]) for k in range(3)], 1) / n[:, None]
        o = np.lexsort((np.linalg.norm(X[ids] - m[lab], axis=1), lab))
        first = ids[o[np.r_[True, np.diff(lab[o]) > 0]]]
        to = np.arange(len(X))
        to[ids] = first[lab]
        q = to[T]
        ok = np.nonzero((q[:, 0] != q[:, 1]) & (q[:, 1] != q[:, 2]) & (q[:, 0] != q[:, 2]))[0]
        _, k = np.unique(np.sort(q[ok], 1), axis=0, return_index=True)
        k = ok[np.sort(k)]
        return q[k], k

    q, src = melt(T, 5e-5)
    rs = r[src]
    L = lod.simplify(X, q, target=target, fmat=rs if rs.max() else None, border_weight=2.0)
    q, src = L.vertices[L.F][:, :3].astype(np.int64), src[L.face_source]
    h = .0015
    while len(q) > target * 1.12 and h < .08:
        h *= 1.18
        a, k = melt(q, h)
        q2, s2 = a, src[k]
        if len(q2) < 12:
            break
        q, src = q2, s2
    # every new face takes the piece of the picture that lies under its middle
    S = geom.Surface(X, T)
    c = X[q].mean(1)
    n = geom.normalize(np.cross(X[q[:, 1]] - X[q[:, 0]], X[q[:, 2]] - X[q[:, 0]]))
    t = S.closest(c, n, .2)[0]
    t = np.where(t < 0, S.closest(c)[0], t)
    _, isle = sp.csgraph.connected_components(sp.coo_matrix((np.ones(2 * len(U)), (U[:, [0, 1]].ravel(), U[:, [1, 2]].ravel())), shape=(len(uv), len(uv))), directed=False)
    m = np.linalg.norm(uv[U[:, 1]] - uv[U[:, 0]], axis=1).sum() / max(np.linalg.norm(X[T[:, 1]] - X[T[:, 0]], axis=1).sum(), 1e-9)  # picture per metre
    pair = np.unique(T.ravel() * len(uv) + U.ravel())
    pv, pu = pair // len(uv), pair % len(uv)
    tree = cKDTree(np.c_[X[pv], isle[pu] * 100.0])
    k = min(8, len(pair))
    d, i = tree.query(np.c_[X[q.ravel()], np.repeat(isle[U[t, 0]], 3) * 100.0], k=k)
    d, i = d.reshape(-1, k), i.reshape(-1, k)
    mid = np.repeat(uv[U[t]].mean(1), 3, 0)
    far = np.linalg.norm(uv[pu[i]] - mid[:, None], axis=2) / m - np.repeat(np.linalg.norm(X[q] - c[:, None], axis=2).ravel()[:, None], k, 1)
    w = pu[i[np.arange(len(i)), np.argmin(np.where(d < 50, d + .5 * np.maximum(far, 0), 1e9), 1)]].reshape(-1, 3)
    return geom.as_quads(q.astype(np.int32)), geom.as_quads(w.astype(np.int32)), r[t].astype(np.uint8)


def lost(X, F, q, far=None):
    """Share of the surface F that lies further than far (default: 1.7 % of the size) from its lighter version q. More than a few per cent: holes, or pieces that fell in."""
    from scipy.spatial import cKDTree

    def points(f, step):
        t = geom.triangulate(f)[0]
        a, b, c = X[t[:, 0]], X[t[:, 1]], X[t[:, 2]]
        n = np.maximum((np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2 / step ** 2).astype(int), 1)
        i, g = np.repeat(np.arange(len(t)), n), np.random.default_rng(1)
        r, s = np.sqrt(g.random(len(i)))[:, None], g.random(len(i))[:, None]
        return a[i] * (1 - r) + b[i] * (r * (1 - s)) + c[i] * (r * s)

    size = np.linalg.norm(np.ptp(X[np.unique(F)], axis=0))
    far = far or max(.0012, .017 * size)
    return float((cKDTree(points(q, far * .3)).query(points(F, far * .4))[0] > far).mean())


def lighter(X, F, uv, uvF, region, want):
    """(faces, picture faces, region) with about `want` triangles, but never a torn shape: every seam and every small piece needs its points, and a simplifier
    that is asked for less breaks the large surfaces instead. Such things get more triangles than planned, at most 2.3 times as many."""
    best = None
    for k in (1.0, 1.3, 1.65, 2.0, 2.3):
        L = lod.simplify(X, F, uv, uvF, target=int(want * k), fmat=region if region.max() else None, total=k > 1)
        a = L.vertices[L.F], L.uvs[L.uvF], region[L.face_source]
        w = lost(X, F, a[0])
        if best is None or w < best[0] - .002:
            best = w, a
        if w < .015:
            break
    w, a = best
    if w > .08 or tris(a[0]) > want * 2.5:  # chains, fringes, hundreds of seams
        b = rough(X, F, uv, uvF, region, want)
        if tris(a[0]) > want * 2.5 or lost(X, F, b[0]) < w:
            a = b if tris(b[0]) < tris(a[0]) or w > .08 else a
    return a


def levels(X, F, uv, uvF, region, kind):
    """Faces for the lower tiers."""
    out, n = {}, tris(F)
    for t, k in LOD[kind].items():
        if n > k * 1.15:
            L = lod.simplify(X, F, uv, uvF, target=k, fmat=region if region.max() else None)
            a = L.vertices[L.F], L.uvs[L.uvF], region[L.face_source].astype(np.uint8)
            if tris(a[0]) > k * 1.6:  # chains, fringes, hundreds of seams
                b = rough(X, F, uv, uvF, region, k)
                a = b if tris(b[0]) < tris(a[0]) else a
            out |= {f"F{t}": a[0], f"uvF{t}": a[1], f"region{t}": a[2]}
    return out


def kind_of(info):
    s = info["slot"]
    return "tiny" if s in TINY else "shoes" if s == "shoes" else "cloth" if info.get("moves", "cloth") == "cloth" else "rigid"


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= .0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-8), 1 / 2.4) - .055)


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)


def hexa(c):
    return "#%02x%02x%02x" % tuple(int(np.clip(x, 0, 255)) for x in c)


def normal_picture(slope, mask, path, quality=92):
    """slope (h, w, 2): rise per metre to the right and up. Saves an OpenGL normal map."""
    n = np.concatenate([-slope, np.ones(slope.shape[:2] + (1,), np.float32)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(mask[..., None], n, [0, 0, 1]).astype(np.float32)
    Image.fromarray(((geom.dilate(n, mask, 6) * .5 + .5) * 255 + .5).clip(0, 255).astype(np.uint8)).save(path, quality=quality, subsampling=0)


def slopes(H, texel, mask):
    """Slopes (right, up) of a height picture in metres."""
    H = geom.dilate(H.astype(np.float32)[..., None], mask, 8)[..., 0]
    gx = np.zeros_like(H)
    gy = np.zeros_like(H)
    gx[:, 1:-1] = (H[:, 2:] - H[:, :-2]) / (2 * texel)
    gy[1:-1] = (H[:-2] - H[2:]) / (2 * texel)
    return np.stack([gx, gy], -1)


OWN = {"licence": "Apache-2.0", "author": "Humanoid Maker", "url": "", "changes": "made for this project"}
