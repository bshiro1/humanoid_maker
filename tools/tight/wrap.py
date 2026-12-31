"""A second skin that spans hollows: toes become one toe box, ears and nose are bridged, fingers can be joined to a mitten.

The body is grown by r and shrunk by r again (a morphological closing) on a distance grid, then turned into an even net of quads."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .surface import Sheet, fit, geom


def _grid(box, cell):
    lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
    n = np.ceil((hi - lo) / cell).astype(int) + 1
    ax = [lo[k] + cell * np.arange(n[k]) for k in range(3)]
    return lo, n, np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)


def nets(phi, lo, cell):
    """Quads of the surface phi = 0 (inside negative)."""
    s = phi < 0
    n = np.array(phi.shape)
    m = n - 1
    acc, cnt = np.zeros((m.prod(), 3)), np.zeros(m.prod())
    cid = lambda i, j, k: (i * m[1] + j) * m[2] + k
    quads = []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        x0, x1 = np.moveaxis(phi, a, 0)[:-1], np.moveaxis(phi, a, 0)[1:]
        t0 = np.moveaxis(s, a, 0)
        hit = np.argwhere(t0[:-1] != t0[1:])  # (along a, then the other two in rising order)
        others = [k for k in range(3) if k != a]
        idx = np.zeros((len(hit), 3), int)
        idx[:, a], idx[:, others[0]], idx[:, others[1]] = hit[:, 0], hit[:, 1], hit[:, 2]
        v0, v1 = x0[tuple(hit.T)], x1[tuple(hit.T)]
        p = idx.astype(float)
        p[:, a] += v0 / (v0 - v1)
        ring = []
        for db, dc in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            q = idx.copy()
            q[:, b] += db
            q[:, c] += dc
            ok = ((q >= 0) & (q < m)).all(1)
            i = np.where(ok, cid(q[:, 0], q[:, 1], q[:, 2]), -1)
            np.add.at(acc, i[ok], p[ok])
            np.add.at(cnt, i[ok], 1)
            ring.append(i)
        ring = np.stack(ring, 1)
        ok = (ring >= 0).all(1)
        out = v0 < 0  # inside first: the surface looks along +a
        quads.append(np.where(out[ok, None], ring[ok], ring[ok][:, ::-1]))
    F = np.concatenate(quads)
    k = np.unique(F)
    new = np.full(len(cnt), -1)
    new[k] = np.arange(len(k))
    return lo + acc[k] / cnt[k, None] * cell, new[F]


def _sample(field, lo, cell, X):
    return ndimage.map_coordinates(field, ((X - lo) / cell).T, order=1, mode="nearest")


def closing(bd, box, r, cell, only=None, offset=0.0, smooth=2, where=None, extra=None, caves=False):
    """Points and quads of the closed skin inside a box of the reference body. only: bool per base face, skin that counts. where: function(points) -> 0..1, how much hollows are spanned there."""
    S = geom.Surface(bd.P, bd.F if only is None else bd.F[only])
    big = (np.asarray(box[0], float) - r - 3 * cell, np.asarray(box[1], float) + r + 3 * cell)
    lo, n, G = _grid(big, cell)
    phi = S.signed_distance(G)[0].reshape(n)
    V1, F1 = nets(phi - r, lo, cell)
    S1 = geom.Surface(V1, F1)
    d = S1.signed_distance(G)[0].reshape(n) + r - offset
    d = np.minimum(d, phi - offset)  # never inside the body
    if where is not None:
        w = np.asarray(where(G)).reshape(n)
        d = w * d + (1 - w) * (phi - offset)
    if caves:  # the mouth and other hollows behind a narrow slit are filled
        lab, _ = ndimage.label(d > 1.6 * cell)
        rim = np.zeros(lab.max() + 1, bool)
        for a in range(3):
            for e in (0, -1):
                rim[np.unique(np.take(lab, e, a))] = True
        rim[0] = False
        far = ndimage.distance_transform_edt(~rim[lab]) * cell
        d = np.where((d > 0) & (far > 2.6 * cell), -.4 * cell, d)
    if extra is not None:  # knots and tails: function(points) -> distance to them
        e = np.asarray(extra(G)).reshape(n)
        k = np.clip(.5 + .5 * (d - e) / .006, 0, 1)
        d = d * (1 - k) + e * k - .006 * k * (1 - k)
    d = ndimage.gaussian_filter(d, .6)
    V, F = nets(d, lo, cell)
    A = fit.smoother(len(V), F)
    g = np.gradient(d, cell)
    rim = np.zeros(len(V), bool)
    rim[np.unique(geom.boundary_edges(F))] = True
    for _ in range(smooth * 6):
        X = .5 * V + .5 * (A @ V)
        V = np.where(rim[:, None], V, X)
        f = _sample(d, lo, cell, V)
        N = np.stack([_sample(x, lo, cell, V) for x in g], 1)
        V = V - N * (f / np.maximum((N ** 2).sum(1), .25))[:, None]
    c = V[F].mean(1)
    keep = ((c > np.asarray(box[0])) & (c < np.asarray(box[1]))).all(1)
    return V, F[keep]


def sheet(bd, box, r, cell=.004, only=None, offset=0.0, both=True, biggest=True, where=None, extra=None, caves=False):
    """A Sheet over the closed skin. both: the left side is made and mirrored."""
    V, F = closing(bd, box, r, cell, only, offset, where=where, extra=extra, caves=caves)
    k = np.unique(F)
    m = np.full(len(V), -1)
    m[k] = np.arange(len(k))
    V, F = V[k], m[F]
    if biggest:
        lab = geom.connected_components(len(V), F)[1]
        w = np.bincount(lab[F[:, 0]])
        F = F[lab[F[:, 0]] == w.argmax()]
    if both:
        n = len(V)
        V = np.concatenate([V, V * [-1, 1, 1]])
        F = np.concatenate([F, F[:, ::-1] + n])
    N = geom.vertex_normals(V, F).astype(float)
    A = fit.smoother(len(V), F)
    for _ in range(6):  # rounding must not cut into toes
        d = np.maximum(.0003 - bd.surf.signed_distance(V)[0], 0)
        d = np.where(d > .012, 0, d)
        if d.max() < 5e-5:
            break
        u = d
        for _ in range(6):
            u = np.maximum(d, A @ u * .97)
        V = V + N * u[:, None]
    N = geom.vertex_normals(V, F).astype(float)
    tri, bary, _, _ = bd.surf.closest(V, normals=N, normal_limit=-.2)
    T = bd.surf.T[np.maximum(tri, 0)]
    mix = lambda a: np.einsum("nk,nkd->nd", bary, a[T])
    A = {"V": V.astype(float), "N": N, "Q": mix(bd.Q), "w": mix(bd.weights), "on": np.zeros(len(V), np.uint64)}
    st = Sheet(bd, A, F.astype(np.int32), np.full(len(F), -1), np.full(len(F), -1))
    st.compact()
    # smooth template coordinates over the bridged places
    Am = fit.smoother(len(st.V), st.F)
    for _ in range(4):
        st.A["Q"] = .5 * st.A["Q"] + .5 * (Am @ st.A["Q"])
    return st
