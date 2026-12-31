"""Real toes for tiers 1 and 2.

The scanned body has feet like socks. Its front is cut off behind the toes and a new front with five toes is sewn on, inside the same
mesh, so skin, bones, hiding under shoes and every exporter treat it like any other skin. The new part has its own place in an empty
corner of the body's uv square; its pictures are drawn from the skin that was there before.
"""
from __future__ import annotations

import functools

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .. import geom, model
from . import plate

CORNER = {1: (.006, .612, .240), -1: (.254, .612, .240)}  # left, bottom, size of the toes' place in the uv square


@functools.lru_cache(maxsize=1)
def data():
    z = np.load(plate.DATA / "feet.npz")
    return {k: z[k] for k in z.files}


def _moving(P, Q, k=26):
    """(points x control points) weights that reproduce any affine motion of the control points Q exactly (moving least squares)."""
    d, j = cKDTree(Q).query(P, k=k)
    w = np.clip(1 - (d / (d[:, -1:] * 1.0001)) ** 2, 0, 1) ** 2 + 1e-9
    A = np.concatenate([np.ones(d.shape + (1,)), (Q[j] - P[:, None]) * 100], 2)  # centred on the point: its own row is (1, 0, 0, 0)
    M = np.einsum("nki,nk,nkj->nij", A, w, A) + np.diag([0, 1e-3, 1e-3, 1e-3])
    c = np.linalg.solve(M, np.tile([[1.0], [0], [0], [0]], (len(P), 1, 1)))[..., 0]
    c = np.einsum("nki,nk,ni->nk", A, w, c)
    return j, c


@functools.lru_cache(maxsize=6)
def _tie(sex):
    """Points of the new front on the template (left foot) and how they hang on the skin: ids and weights."""
    from . import template

    z, b = data(), model.base()
    V = template(sex)
    X = (z["V"][0] * (1 - sex) + z["V"][1] * sex).astype(np.float64)
    ids = np.unique(b.F[b.faces_of("body")])
    ids = ids[(b.V[ids, 0] > 0) & (b.V[ids, 1] < .10) & (b.V[ids, 2] > .02)]
    j, c = _moving(X, V[ids].astype(np.float64))
    # bones follow softly, without the negative weights
    d, i = cKDTree(V[ids]).query(X, k=10)
    w = np.exp(-.5 * (d / .009) ** 2) + 1e-9
    return X, ids[j], c, ids[i], w / w.sum(1, keepdims=True)


def points(V, sex, side):
    """The new front on a body with skin points V."""
    _, j, c, _, _ = _tie(sex)
    if side < 0:
        j = model.base().mirror[j]
    return np.einsum("nk,nkd->nd", c, V[j].astype(np.float64)).astype(np.float32)


def bind(sex, side):
    b = model.base()
    _, _, _, i, w = _tie(sex)
    if side < 0:
        i = b.mirror[i]
    n, k = i.shape
    return sp.csr_matrix((w.ravel().astype(np.float32), i.ravel(), np.arange(0, n * k + 1, k)), shape=(n, b.nv))


def uvs(side, n):
    """uv list in the body's square, faces (corner indices into it), faces (points). n: 2 the fine grid, 1 the coarse one."""
    z = data()
    u = z[f"uv{n}"].copy()
    x, y, s = CORNER[side]
    if side < 0:
        u[:, 0] = 1 - u[:, 0]
    return u * s + [x, y], z[f"uq{n}"], z[f"q{n}"]


def sew(ch, scene, V, tier):
    """Swap the front of both feet in the body mesh. Returns {side: points of the new front}."""
    from .. import tiers

    b, z = model.base(), data()
    m = next((m for m in scene.meshes if m.role == "body" and not m.meta.get("lod")), None)
    if m is None or m.bind is None or m.fmat is None or "skin_body" not in m.materials:
        return {}
    lv = int(m.meta.get("level", 0))
    if lv > 1:
        return {}
    L = b.level(lv)
    sel = np.isin(L["part"], [b.part_names.index(p) for p in tiers.SKIN_PARTS])
    if sel.sum() != len(m.F):
        return {}
    row = np.cumsum(sel) - 1
    keep = np.unique(L["faces"][sel])
    at = np.full(L["S"].shape[0] if L["S"] is not None else b.nv, -1)
    at[keep] = np.arange(len(keep))
    sex = round(float(ch.sex), 2)
    gone, P, U, F, UF, B, out = [], [m.V], [m.uv], [], [], [m.bind], {}
    nv, nu = len(m.V), len(m.uv)
    for side, s in ((1, "l"), (-1, "r")):
        X = points(V, sex, side)
        out[side] = X
        uv, uq, q = uvs(side, 2 if lv == 1 else 1)
        g = z["gone_" + s]
        gone.append(row[g] if lv == 0 else row[(g[:, None] * 4 + np.arange(4)).ravel()])
        used = np.unique(q)
        new = np.full(len(X), -1)
        new[used] = nv + np.arange(len(used))
        if side < 0:
            q, uq = q[:, ::-1], uq[:, ::-1]
        T, TU = z[f"sew{lv}_{s}"], z[f"sewuv{lv}_{s}"]
        t = np.where(T < 0, at[np.maximum(-T - 1, 0)], new[np.maximum(T, 0)])
        P.append(X[used]), B.append(bind(sex, side)[used]), U.append(uv), U.append(TU.reshape(-1, 2))
        F += [new[q], np.c_[t, t[:, 2]]]
        k = nu + len(uv) + np.arange(len(T) * 3).reshape(-1, 3)
        UF += [uq + nu, np.c_[k, k[:, 2]]]
        nv, nu = nv + len(used), nu + len(uv) + len(T) * 3
    stay = np.ones(len(m.F), bool)
    stay[np.concatenate(gone)] = False
    F, UF = np.concatenate(F).astype(np.int32), np.concatenate(UF).astype(np.int32)
    m.F, m.uvF = np.concatenate([m.F[stay], F]), np.concatenate([m.uvF[stay], UF])
    m.fmat = np.concatenate([m.fmat[stay], np.full(len(F), m.materials.index("skin_body"), m.fmat.dtype)])
    m.V, m.uv = np.concatenate(P).astype(np.float32), np.concatenate(U).astype(np.float32)
    m.bind = sp.vstack(B).tocsr()
    m.W = sp.vstack([m.W, sp.vstack(B[1:]).tocsr() @ b.weights]).tocsr()
    if m.N is not None:
        m.N = None
    return out


# ---------------------------------------------------------------- pictures
@functools.lru_cache(maxsize=6)
def _old_uv(sex, side):
    """For every point of the new front: where its colour was on the upper side and on the sole of the old foot, and how much it is sole."""
    from . import template

    b, z = model.base(), data()
    X = _tie(sex)[0]
    V = template(sex).astype(np.float64)
    gone = z["gone_l"]
    kept = b.faces_of("body")
    C = b.V[b.F[kept]].mean(1)
    kept = kept[(C[:, 0] > 0) & (C[:, 1] < .10) & (C[:, 2] > .045)]
    f = np.union1d(gone, kept)
    n = np.cross(V[b.F[f, 2]] - V[b.F[f, 0]], V[b.F[f, 3]] - V[b.F[f, 1]])
    n = geom.normalize(n)[:, 1]
    right = {tuple(sorted(q)): i for i, q in zip(b.faces_of("body"), b.F[b.faces_of("body")].tolist())} if side < 0 else None
    out = []
    for part in (f[n > .12], f[n < -.12]):
        S = geom.Surface(V, b.F[part])
        tri, bary, _, _ = S.closest(X)
        T = S.T[tri]
        # which face each triangle came from: match its corners
        corner = {}
        for i in part:
            i = int(i)
            q = b.F[i].tolist()
            k = i if side > 0 else right[tuple(sorted(b.mirror[q].tolist()))]
            qk = b.F[k].tolist()
            for v in q:
                corner[(i, v)] = b.uv[b.uv_faces[k][qk.index(v if side > 0 else int(b.mirror[v]))]]
        own = {}
        for i in part:
            q = b.F[int(i)].tolist()
            for a in range(4):
                own[frozenset(q[:a] + q[a + 1:])] = int(i)
        uv = np.empty((len(T), 3, 2))
        for r, t in enumerate(T.tolist()):
            i = own[frozenset(t)]
            for c, v in enumerate(t):
                uv[r, c] = corner[(i, v)]
        out.append(np.einsum("nk,nkd->nd", bary, uv).astype(np.float32))
    # faces whose corners came from two different pieces of the old picture: their colour has to come from the neighbours
    q = z["q2"]
    long = lambda u: np.max([np.linalg.norm(u[q[:, i]] - u[q[:, (i + 1) % 4]], axis=1) for i in range(4)], 0)
    size = np.max([np.linalg.norm(X[q[:, i]] - X[q[:, (i + 1) % 4]], axis=1) for i in range(4)], 0)
    torn = [long(u) > np.maximum(4 * np.median(long(u) / size) * size, .0015) for u in out]
    return out[0], out[1], z["sole"].astype(np.float32), torn[0], torn[1]


class _Fill:
    """Fills pixels from the nearest good ones; torn places are smoothed a little afterwards. One pattern serves every picture."""

    def __init__(self, good, inside, reach):
        lab = cv2.distanceTransformWithLabels((~good).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        d, lab = lab
        ys, xs = np.nonzero(good)
        lut = np.zeros(lab.max() + 1, np.int64)
        lut[lab[ys, xs]] = ys * good.shape[1] + xs
        self.to = np.nonzero(((d > 0) & (d <= reach)).ravel())[0]
        self.of = lut[lab.ravel()[self.to]]
        self.soft = np.nonzero(cv2.dilate((inside & ~good).astype(np.uint8), np.ones((3, 3), np.uint8)).ravel() > 0)[0]
        self.sigma = max(good.shape[0] / 700, .8)

    def __call__(self, v):
        """v: float picture, changed in place."""
        f = v.reshape(v.shape[0] * v.shape[1], -1)
        f[self.to] = f[self.of]
        if len(self.soft):
            y, x = np.unravel_index(self.soft, v.shape[:2])
            r = slice(max(y.min() - 8, 0), y.max() + 9), slice(max(x.min() - 8, 0), x.max() + 9)
            g = np.zeros_like(v)
            g[r] = cv2.GaussianBlur(v[r], (0, 0), self.sigma)
            f[self.soft] = g.reshape(f.shape)[self.soft]
        return v


def pictures(ch, scene, X):
    """Draw the toes' part of every picture of the body skin from the old foot, and shade the gaps between the toes."""
    mat = scene.materials.get("skin_body")
    if mat is None or not mat.maps:
        return
    sex, z = round(float(ch.sex), 2), data()
    q, uq, uv0 = z["q2"], z["uq2"], z["uv2"]
    for side in (1, -1):
        up, low, sole, torn_up, torn_low = _old_uv(sex, side)
        # shade: how little of the surroundings a point sees
        P = X[side].astype(np.float64)
        N = geom.vertex_normals(P, q) * side
        ao = geom.Surface(P, q).ambient_occlusion(P, N, 24, .02, .0004)
        A = np.c_[up, low, sole, ao].astype(np.float32)
        x, y, s = CORNER[side]
        ready = {}
        for slot, name in list(mat.maps.items()):
            t = scene.textures[name]
            img = t.data
            if not img.flags.writeable:
                t.data = img = img.copy()
            size = img.shape[0]
            n = int(round(s * size))
            x0, y0 = int(round(x * size)), int(round(y * size))
            if n not in ready:
                R = _raster(n, side)
                G = R.interpolate(A, q)
                w = plate.smooth(.30, .75, G[..., 4])
                face = R.face_of_tri[np.maximum(R.tri, 0)]
                good = R.mask & ~((torn_up[face] & (w < 1)) | (torn_low[face] & (w > 0)))
                at = [((G[..., c] * size - .5).astype(np.float32), ((1 - G[..., c + 1]) * size - .5).astype(np.float32)) for c in (0, 2)]
                o = np.clip(G[..., 5], 0, 1)
                ready[n] = R.mask, w, at, o, _Fill(good, R.mask, 6 + size // 1024)
            m, w, at, o, fill = ready[n]
            a, d = (cv2.remap(img, *k, cv2.INTER_LINEAR).astype(np.float32) for k in at)
            w = w[..., None] if img.ndim == 3 else w
            v = a + (d - a) * w
            if slot == "base_color":
                v *= (1 - (1 - o)[..., None] * np.array([.30, .46, .46], np.float32)) ** (1 / 2.2)
            place = img[size - y0 - n:size - y0, x0:x0 + n]
            v = np.where(m[..., None] if img.ndim == 3 else m, v, place).astype(np.float32)
            fill(v)
            if img.dtype != np.float32:
                v = np.clip(v + .5, 0, 65535 if img.dtype == np.uint16 else 255)
            place[...] = v.astype(img.dtype)


def shade_gaps(ch, scene, tier=2):
    """Coarse bodies keep the closed foot with toe ridges: darken the gaps between the toes."""
    mat = scene.materials.get("skin_body")
    if mat is None or "base_color" not in mat.maps:
        return
    z = data()
    img = scene.textures[mat.maps["base_color"]].data
    size = img.shape[0]
    x, y, e = z["gap_window"]
    g = z["gap"][0] * (1 - ch.sex) + z["gap"][1] * ch.sex  # row 0 is the highest v
    n = max(int(round(e * size)), 2)
    g = cv2.resize(g.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA if n < 256 else cv2.INTER_LINEAR) / 255
    # the coarser the foot, the more of the gap is only paint: without it the toes of tiers 3 and 4 are one mitten
    k = 1 - plate.smooth(.30 if tier < 3 else .24, 1.0 if tier < 3 else .82, g)[..., None] * np.array([.42, .58, .58] if tier < 3 else [.70, .84, .84], np.float32)
    y0 = int(round(y * size))  # the right foot lies beside the left one, mirrored about u = 0.75
    for x0, a in ((int(round(x * size)), k), (int(round((1.5 - x - e) * size)), k[:, ::-1])):
        r = slice(size - y0 - n, size - y0), slice(x0, x0 + n)
        img[r] = np.clip(255 * ((img[r] / 255.0) ** 2.2 * a) ** (1 / 2.2) + .5, 0, 255).astype(np.uint8)


@functools.lru_cache(maxsize=4)
def _raster(n, side):
    z = data()
    u = z["uv2"].copy()
    if side < 0:
        u[:, 0] = 1 - u[:, 0]
    return geom.UVRaster(u, z["uq2"], n)
