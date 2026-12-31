"""A closed surface around a hairstyle: the shape that stylised solid hair is made from, and the opaque core inside voluminous game hair."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, label

from .. import geom, lod

_CUBE = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def surface_nets(f):
    """Smooth quads around the region f > 0 of a grid (naive surface nets). Returns vertices in grid units and (m, 4) faces, outside to the front."""
    s = f > 0
    n = np.array(f.shape)
    c = np.stack([s[i:n[0] - 1 + i, j:n[1] - 1 + j, k:n[2] - 1 + k] for i, j, k in _CUBE])
    cells = np.argwhere(c.any(0) & ~c.all(0))
    if not len(cells):
        return np.zeros((0, 3)), np.zeros((0, 4), np.int32)
    val = np.stack([f[tuple((cells + o).T)] for o in _CUBE], 1)
    acc, cnt = np.zeros((len(cells), 3)), np.zeros(len(cells))
    for a in range(8):
        for ax in range(3):
            if _CUBE[a, ax]:
                continue
            b = int(np.nonzero((_CUBE == _CUBE[a] + np.eye(3, dtype=int)[ax]).all(1))[0][0])
            va, vb = val[:, a], val[:, b]
            m = (va > 0) != (vb > 0)
            t = np.where(m, va / np.where(np.abs(va - vb) < 1e-12, 1, va - vb), 0)
            acc += m[:, None] * (_CUBE[a] + t[:, None] * np.eye(3)[ax])
            cnt += m
    V = cells + acc / cnt[:, None]
    idx = np.full(n - 1, -1, np.int64)
    idx[tuple(cells.T)] = np.arange(len(cells))
    F = []
    for ax in range(3):
        u, v = (ax + 1) % 3, (ax + 2) % 3
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[ax], hi[ax] = slice(0, -1), slice(1, None)
        a, b = s[tuple(lo)], s[tuple(hi)]
        e = np.argwhere(a != b)
        e = e[(e[:, u] > 0) & (e[:, v] > 0) & (e[:, u] < n[u] - 1) & (e[:, v] < n[v] - 1)]
        du, dv = np.eye(3, dtype=int)[u], np.eye(3, dtype=int)[v]
        q = np.stack([idx[tuple((e - du - dv).T)], idx[tuple((e - dv).T)], idx[tuple(e.T)], idx[tuple((e - du).T)]], 1)
        flip = ~a[tuple(e.T)]
        q[flip] = q[flip][:, ::-1]
        F.append(q)
    return V, np.concatenate(F).astype(np.int32)


def solid(P, R, F, step=.008, grow=.35, head=True, blur=1.1, near=.004):
    """Closed surface around strand points P (S, K, 3). grow: lower = fuller. F: the Field of this body (its skull closes the inside)."""
    X = P.reshape(-1, 3)
    lo, hi = np.percentile(X, .1, axis=0) - 4 * step, np.percentile(X, 99.9, axis=0) + 4 * step
    if head:
        c = F.back(np.array([[0, 6.0, 3.0], [0, 21.0, 3.0]]))
        lo, hi = np.minimum(lo, c.min(0) - [.09, .02, .10]), np.maximum(hi, c.max(0) + [.09, .02, .10])
    n = np.ceil((hi - lo) / step).astype(int) + 1
    ds = np.linalg.norm(np.diff(P, axis=1), axis=2)
    w = np.concatenate([ds, ds[:, -1:]], 1) * R  # share of the hair volume
    g = (X - lo) / step
    i = np.floor(g).astype(int)
    f = g - i
    ok = ((i >= 0) & (i < n - 1)).all(1)
    i, f, w = i[ok], f[ok], w.ravel()[ok]
    D = np.zeros(int(n.prod()))
    for o in _CUBE:
        ww = np.prod(np.where(o, f, 1 - f), 1) * w
        D += np.bincount(np.ravel_multi_index((i + o).T, n), ww, len(D))
    D = gaussian_filter(D.reshape(n), blur)
    ref = np.percentile(D[D > D.max() * .01], 45) if D.max() > 0 else 1.0
    a = np.clip(D / (ref * grow + 1e-30) - 1, -1, 1.5)
    if head:
        ax = [lo[k] + step * np.arange(n[k]) for k in range(3)]
        G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        d = F.sdf(G)[0].reshape(n)
        hy = F.h(G)[:, 1].reshape(n)
        a = np.maximum(a, np.minimum(np.clip((-near - d) / step, -1, 1.5), np.clip((hy - 5.0) * .8, -1, 1.5)))
    a = gaussian_filter(a, .7)
    a[[0, -1]] = a[:, [0, -1]] = a[:, :, [0, -1]] = -1
    lab, m = label(a > 0)
    if m > 1:  # keep the main body and big separate parts (pony tails)
        size = np.bincount(lab.ravel())
        size[0] = 0
        small = np.nonzero(size < max(size.max() * .02, 6))[0]
        a = np.where(np.isin(lab, small) & (lab > 0), -1, a)
    V, Q = surface_nets(a)
    return lo + V * step, Q


def thin(V, Q, target):
    """Fewer triangles. The simplifier wants a uv map whose triangles keep their sign, so it gets directions seen from the middle."""
    d = geom.normalize(V - V.mean(0) + [.0013, .0007, 0])
    uv = np.stack([np.arctan2(d[:, 0], d[:, 2]) + 4, np.arcsin(np.clip(d[:, 1], -1, 1)) + 2], 1)
    L = lod.simplify(V, Q, uv, Q, target=target, even=2e-3, normal_limit=.1)
    return V[L.vertices], L.F[:, :3].astype(np.int32)


def envelope(ch, faces=600, tier=2):
    """Closed coarse surface around the style: vertices (n, 3) in metres and triangles (m, 3). Empty when the head is bald or shaved."""
    from . import build

    H = build.scalp_strands(ch, tier)
    none = np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)
    if H is None or np.percentile(H.L, 80) < .008:
        return none
    F = build.body(ch)
    ok = H.kind == 0
    V, Q = solid(H.P[ok][:, ::2], H.R[ok][:, ::2], F, step=.009 if np.ptp(H.P[..., 1]) < .45 else .011)
    if not len(Q):
        return none
    V = geom.laplacian_smooth(V, Q, 4, .5)
    V, T = thin(V, Q, faces)
    return V.astype(np.float32), T
