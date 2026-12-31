"""Metric uv layouts: every cloth panel gets its true size, runs down the garment, and all panels are packed into one square."""
from __future__ import annotations

import numpy as np

from .. import geom, model


def down(points, ref):
    """Direction in which cloth hangs or runs at every point: down the body, along the arm on sleeves."""
    from scipy.spatial import cKDTree

    b = model.base()
    J = {n: p for n, p in zip(b.joint_names, b.joints)}
    out = np.tile(np.array([0, -1.0, 0]), (len(points), 1))
    from .fit import skin

    ids = skin()[1]
    _, j = cKDTree(ref[ids]).query(points)
    W = b.weights[ids[j]]
    for side in ("left", "right"):
        a = np.zeros(len(points))
        for i, n in enumerate(b.deform_names):
            if n.startswith(side) and any(k in n for k in ("elbow", "hand")) or n.startswith(side + "_arm"):
                a += np.asarray(W[:, i].todense()).ravel()
        d = geom.normalize(J[side + "_hand"].astype(float) - J[side + "_arm"].astype(float))
        a = np.clip(a * 1.6 - .3, 0, 1)[:, None]
        out = out * (1 - a) + d * a
    return geom.normalize(out)


def islands(uv, uvF):
    """Label of the uv island every face belongs to."""
    import scipy.sparse as sp

    a, c = np.concatenate([uvF[:, 0], uvF[:, 1], uvF[:, 2]]), np.concatenate([uvF[:, 1], uvF[:, 2], uvF[:, 3]])
    _, lab = sp.csgraph.connected_components(sp.coo_matrix((np.ones(len(a)), (a, c)), shape=(len(uv), len(uv))), directed=False)
    f = lab[uvF[:, 0]]
    _, f = np.unique(f, return_inverse=True)
    return f.reshape(-1)


def metric(V, F, uv, uvF, flow=None, turn=True):
    """New uvs in metres, one similarity per island: true size, not mirrored, thread direction upright.

    flow (n, 3): direction that should point down in the picture.
    Returns new uv (split per island), new uvF, island of each face, the old uv of every new uv point, and what was done to each island."""
    F, uvF = np.asarray(F), np.asarray(uvF)
    isl = islands(uv, uvF)
    # islands must not share uv points
    key = isl[:, None].astype(np.int64) * (len(uv) + 1) + uvF
    k, inv = np.unique(key, return_inverse=True)
    new = uv[k % (len(uv) + 1)].astype(np.float64)
    nF = inv.reshape(uvF.shape).astype(np.int32)
    T, fi = geom.triangulate(F)
    TU, _ = geom.triangulate(nF)
    P, U = V[T].astype(np.float64), new[TU]
    e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    a1, a2 = U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]
    det = a1[:, 0] * a2[:, 1] - a1[:, 1] * a2[:, 0]
    A3 = .5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    n = isl.max() + 1
    ti = isl[fi]
    s3, su, sg = np.bincount(ti, A3, n), np.bincount(ti, .5 * np.abs(det), n), np.bincount(ti, det, n)
    k = np.sqrt(s3 / np.maximum(su, 1e-14))
    k[su < 1e-12] = 0
    flip = sg < 0
    ang = np.zeros(n)
    if turn and flow is not None:
        ok = np.abs(det) > 1e-14
        d = flow[T].mean(1)
        # d = a * dP/du + b * dP/dv  ->  uv direction (a, b)
        inv_ = np.zeros((len(T), 2, 2))
        inv_[ok] = np.stack([np.stack([a2[ok, 1], -a1[ok, 1]], 1), np.stack([-a2[ok, 0], a1[ok, 0]], 1)], 1) / det[ok, None, None]
        Pu = e1 * inv_[:, 0, 0:1] + e2 * inv_[:, 0, 1:2]
        Pv = e1 * inv_[:, 1, 0:1] + e2 * inv_[:, 1, 1:2]
        g11, g12, g22 = (Pu * Pu).sum(1), (Pu * Pv).sum(1), (Pv * Pv).sum(1)
        r1, r2 = (Pu * d).sum(1), (Pv * d).sum(1)
        D = np.maximum(g11 * g22 - g12 * g12, 1e-20)
        a, b = (g22 * r1 - g12 * r2) / D, (g11 * r2 - g12 * r1) / D
        ln = np.maximum(np.hypot(a, b), 1e-12)
        w = A3 * ok
        ca, cb = np.bincount(ti, w * a / ln, n), np.bincount(ti, w * b / ln, n)
        ca = np.where(flip, -ca, ca)
        ang = np.where(np.hypot(ca, cb) > .25 * np.maximum(s3, 1e-12), np.arctan2(-1, 0) - np.arctan2(cb, ca), 0)
    ui = np.zeros(len(new), np.int64)
    ui[nF] = isl[:, None]
    X = new.copy()
    X[flip[ui], 0] *= -1
    c, s = np.cos(ang)[ui], np.sin(ang)[ui]
    X = np.stack([X[:, 0] * c - X[:, 1] * s, X[:, 0] * s + X[:, 1] * c], 1) * k[ui, None]
    return X, nF, isl, new.astype(np.float32), dict(angle=ang, flip=flip, scale=k)


def pack(X, uvF, isl, cells=420, pad=2):
    """Shift the islands so that they fill a square. Returns uv in 0..1 and the size of the square in the unit of X."""
    n = isl.max() + 1
    ui = np.zeros(len(X), np.int64)
    ui[uvF] = isl[:, None]
    lo = np.full((n, 2), np.inf)
    np.minimum.at(lo, ui, X)
    Y = X - lo[ui]
    hi = np.zeros((n, 2))
    np.maximum.at(hi, ui, Y)
    T, fi = geom.triangulate(uvF)
    U = Y[T]
    area = .5 * np.abs((U[:, 1, 0] - U[:, 0, 0]) * (U[:, 2, 1] - U[:, 0, 1]) - (U[:, 1, 1] - U[:, 0, 1]) * (U[:, 2, 0] - U[:, 0, 0]))
    guess = max(np.sqrt(area.sum() / .62), hi.max() * 1.01)
    h = guess / cells
    # outline of each island on the grid
    order_t = np.argsort(isl[fi], kind="stable")
    cut = np.searchsorted(isl[fi][order_t], np.arange(n + 1))
    prof = []
    for i in range(n):
        t = U[order_t[cut[i]:cut[i + 1]]] / h
        w = int(np.ceil(hi[i, 0] / h)) + 1
        bot, top = np.full(w, np.inf), np.full(w, -np.inf)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            p, q = t[:, a], t[:, b]
            m = int(np.ceil(np.abs(p - q).max())) + 1
            for s in np.linspace(0, 1, min(m, 64) + 1):
                r = p + (q - p) * s
                c = np.clip(r[:, 0].astype(int), 0, w - 1)
                np.minimum.at(bot, c, r[:, 1])
                np.maximum.at(top, c, r[:, 1])
        bad = ~np.isfinite(bot)
        bot[bad], top[bad] = hi[i, 1] / h, 0
        if bad.any():
            bot, top = np.where(bad, 0, bot), np.where(bad, hi[i, 1] / h, top)
        # room around it
        b2, t2 = np.pad(bot, pad, mode="edge"), np.pad(top, pad, mode="edge")
        for d in range(1, pad + 1):
            b2[:-d], b2[d:] = np.minimum(b2[:-d], b2[d:]), np.minimum(b2[:-d], b2[d:])
            t2[:-d], t2[d:] = np.maximum(t2[:-d], t2[d:]), np.maximum(t2[:-d], t2[d:])
        prof.append((b2 - pad, t2 + pad))
    order = np.argsort(-hi[:, 1], kind="stable")
    best = None
    for W in np.linspace(max(cells * .92, max(len(p[0]) for p in prof) + 1), cells * 1.45, 12).astype(int):
        sky, at = np.zeros(W), np.zeros((n, 2))
        for i in order:
            bot, top = prof[i]
            w = len(bot)
            y = (np.lib.stride_tricks.sliding_window_view(sky, w) - bot).max(1)
            x = int(np.argmin(np.maximum(y, 0) + 1e-3 * np.arange(len(y)) / W))
            yy = max(float(y[x]), float(-bot.min()))
            at[i] = x + pad, yy
            sky[x:x + w] = yy + top
        side = max(W, sky.max())
        if best is None or side < best[0]:
            best = side, at
    side, at = best
    return ((Y + at[ui] * h) / (side * h)).astype(np.float32), side * h


def resample(picture, uv, uvF, old_uv, size, pad=8):
    """Redraw a picture for a new uv layout. picture (H, W, C) uint8; old_uv matches uv point by point."""
    import cv2

    R = geom.UVRaster(uv, uvF, size)
    st = R.interpolate(old_uv.astype(np.float32), uvF)
    h, w = picture.shape[:2]
    st = np.where(R.mask[..., None], st, 0)
    x, y = (st[..., 0] % 1.0) * w - .5, (1 - (st[..., 1] % 1.0)) * h - .5
    k = max(1, round(max(h, w) / size))
    src = cv2.resize(picture, (w // k, h // k), interpolation=cv2.INTER_AREA) if k > 1 else picture
    out = cv2.remap(src, (x / k).astype(np.float32), (y / k).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    if out.ndim == 2:
        out = out[..., None]
    out = geom.dilate(out.astype(np.float32), R.mask, pad)
    return np.clip(out + .5, 0, 255).astype(np.uint8), R
