"""A small cloth solver for garments that are cut close to the body (position based, relaxes to rest).

The skin is a wall, the cloth is a net of springs that hates being longer than its cut and dislikes being shorter, plus bending. Where a
garment is cut narrower than the body it pulls straight across hollows; where it is cut longer than the way along a limb it buckles into folds.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from .surface import geom


@nb.njit(cache=True, fastmath=True)
def _run(X, Xp, E, L, ke, kc, ptr, idx, kb, T, at, HP, HN, gap, mu, g, damp, wave, sweeps, NN):
    n, m = X.shape[0], E.shape[0]
    for it in range(sweeps):
        for i in range(n):
            for k in range(3):
                v = (X[i, k] - Xp[i, k]) * damp
                Xp[i, k] = X[i, k]
                X[i, k] += v + g[k] * wave[i]
        for q in range(m):
            e = q if it & 1 else m - 1 - q
            a, b = E[e, 0], E[e, 1]
            dx, dy, dz = X[b, 0] - X[a, 0], X[b, 1] - X[a, 1], X[b, 2] - X[a, 2]
            d = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
            c = d - L[e]
            k = ke[e] if c > 0 else kc[e]
            s = .5 * k * c / d
            X[a, 0] += s * dx
            X[a, 1] += s * dy
            X[a, 2] += s * dz
            X[b, 0] -= s * dx
            X[b, 1] -= s * dy
            X[b, 2] -= s * dz
        for i in range(n):
            p, z = ptr[i], ptr[i + 1]
            c = z - p
            if c < 3 or kb[i] <= 0:
                continue
            mx = my = mz = 0.0
            for r in range(p, z):
                j = idx[r]
                mx += X[j, 0]
                my += X[j, 1]
                mz += X[j, 2]
            nx, ny, nz = NN[i, 0], NN[i, 1], NN[i, 2]
            h = (mx / c - X[i, 0]) * nx + (my / c - X[i, 1]) * ny + (mz / c - X[i, 2]) * nz
            lam = kb[i] * h / (1 + 1.0 / c)
            X[i, 0] += lam * nx
            X[i, 1] += lam * ny
            X[i, 2] += lam * nz
            for r in range(p, z):
                j = idx[r]
                X[j, 0] -= lam / c * nx
                X[j, 1] -= lam / c * ny
                X[j, 2] -= lam / c * nz
        for i in range(n):
            nx, ny, nz = HN[i, 0], HN[i, 1], HN[i, 2]
            if at[i] > 0:
                dx, dy, dz = T[i, 0] - X[i, 0], T[i, 1] - X[i, 1], T[i, 2] - X[i, 2]
                h = dx * nx + dy * ny + dz * nz
                X[i, 0] += at[i] * (dx - h * nx)
                X[i, 1] += at[i] * (dy - h * ny)
                X[i, 2] += at[i] * (dz - h * nz)
            h = (X[i, 0] - HP[i, 0]) * nx + (X[i, 1] - HP[i, 1]) * ny + (X[i, 2] - HP[i, 2]) * nz
            if h < gap[i]:
                q = gap[i] - h
                X[i, 0] += q * nx
                X[i, 1] += q * ny
                X[i, 2] += q * nz
                dx, dy, dz = X[i, 0] - Xp[i, 0], X[i, 1] - Xp[i, 1], X[i, 2] - Xp[i, 2]
                h = dx * nx + dy * ny + dz * nz
                X[i, 0] -= mu[i] * (dx - h * nx)
                X[i, 1] -= mu[i] * (dy - h * ny)
                X[i, 2] -= mu[i] * (dz - h * nz)


@nb.njit(cache=True)
def _pairs(X, cell, ptr, idx, out):
    """Points of the cloth that come close to each other without being neighbours."""
    n = X.shape[0]
    size = 1
    while size < 2 * n:
        size *= 2
    head, nxt = np.full(size, -1, np.int64), np.full(n, -1, np.int64)
    C = np.floor(X / cell).astype(np.int64)
    k = 0
    for i in range(n):
        for a in range(-1, 2):
            for b in range(-1, 2):
                for c in range(-1, 2):
                    h = ((C[i, 0] + a) * 73856093 ^ (C[i, 1] + b) * 19349663 ^ (C[i, 2] + c) * 83492791) & (size - 1)
                    j = head[h]
                    while j >= 0:
                        if C[j, 0] == C[i, 0] + a and C[j, 1] == C[i, 1] + b and C[j, 2] == C[i, 2] + c:
                            d = (X[i, 0] - X[j, 0]) ** 2 + (X[i, 1] - X[j, 1]) ** 2 + (X[i, 2] - X[j, 2]) ** 2
                            if d < cell * cell:
                                near = False
                                for r in range(ptr[i], ptr[i + 1]):
                                    if idx[r] == j:
                                        near = True
                                    else:
                                        for q in range(ptr[idx[r]], ptr[idx[r] + 1]):
                                            if idx[q] == j:
                                                near = True
                                                break
                                    if near:
                                        break
                                if not near and k < out.shape[0]:
                                    out[k, 0], out[k, 1] = i, j
                                    k += 1
                        j = nxt[j]
        h = (C[i, 0] * 73856093 ^ C[i, 1] * 19349663 ^ C[i, 2] * 83492791) & (size - 1)
        nxt[i] = head[h]
        head[h] = i
    return k


@nb.njit(cache=True)
def _apart(X, P, k, r):
    for q in range(k):
        i, j = P[q, 0], P[q, 1]
        dx, dy, dz = X[i, 0] - X[j, 0], X[i, 1] - X[j, 1], X[i, 2] - X[j, 2]
        d = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9
        if d < r:
            s = .5 * (r - d) / d
            X[i, 0] += s * dx
            X[i, 1] += s * dy
            X[i, 2] += s * dz
            X[j, 0] -= s * dx
            X[j, 1] -= s * dy
            X[j, 2] -= s * dz


def springs(F):
    """All edges and the diagonals of the quads; diag marks the latter."""
    F = np.asarray(F)
    E, _ = geom.unique_edges(F)
    q = F[~geom.is_tri(F)]
    D = np.sort(np.concatenate([q[:, [0, 2]], q[:, [1, 3]]]), 1)
    return np.concatenate([E, D]).astype(np.int64), np.r_[np.zeros(len(E), bool), np.ones(len(D), bool)]


def relax(X, F, wall, wall_normals, gap, along=None, m_along=1.0, m_across=1.0, rest=None, grow=None, stretch=1.0, squash=.35, shear=.25, bend=.5, hold=.02, target=None, mu=.35, gravity=0.0, weight=1.0,
          steps=40, sweeps=10, damp=.9, thick=0.0, reach=.05, seed=1, start=None, floor=None, facing=-.2, after=None):
    """Settle cloth on the skin and return its points.

    X rest shape (also the start), wall: geom.Surface of the skin, along (n, 3) direction of the limb, m_along / m_across: how much longer the cloth is cut than
    the skin in that direction (per point), grow: extra factor per point pair function, hold: pull of every point towards `target` along the skin."""
    X0 = np.asarray(X, np.float64)
    n = len(X0)
    full = lambda v: np.ascontiguousarray(np.broadcast_to(np.asarray(v, np.float64), (n,)).copy())
    E, diag = springs(F)
    d = X0[E[:, 1]] - X0[E[:, 0]]
    L = np.linalg.norm(d, axis=1) if rest is None else rest(E)
    if along is not None:
        c2 = np.clip(np.einsum("nd,nd->n", d, geom.normalize(along[E].sum(1))) / np.maximum(np.linalg.norm(d, axis=1), 1e-9), -1, 1) ** 2
        a, c = full(m_along)[E].mean(1), full(m_across)[E].mean(1)
        L = L * np.sqrt(c2 * a * a + (1 - c2) * c * c)
    if grow is not None:
        L = L * grow(E)
    o = np.random.default_rng(seed).permutation(len(E))
    k1 = np.where(diag, shear, 1.0)
    ke, kc = (full(stretch)[E].mean(1) * k1)[o], (full(squash)[E].mean(1) * k1)[o]
    E, L = E[o], L[o]
    A = geom.adjacency(n, F)
    ptr, idx = A.indptr.astype(np.int64), A.indices.astype(np.int64)
    kb = full(bend)
    edge = np.unique(geom.boundary_edges(F))
    kb[edge] = 0
    Y = X0.copy() if start is None else np.array(start, np.float64)
    Yp = Y.copy()
    T = X0 if target is None else np.asarray(target, np.float64)
    gap, at, mu, wt = full(gap), full(hold), full(mu), full(weight)
    G = np.array([0, -gravity, 0], np.float64)
    pairs = np.empty((n * 12, 2), np.int64)
    for s in range(steps):
        NN = geom.vertex_normals(Y, F).astype(np.float64)
        tri, bary, dist, HP = wall.closest(Y, normals=NN, normal_limit=facing, max_dist=reach)  # only skin that looks the same way
        ok = tri >= 0
        HN = geom.normalize(np.einsum("nk,nkd->nd", bary, wall_normals[wall.T[np.maximum(tri, 0)]]))
        HP[~ok], HN[~ok] = Y[~ok] - 1.0 * NN[~ok], NN[~ok]
        _run(Y, Yp, E, L, ke, kc, ptr, idx, kb, T, at, HP, HN, gap, mu, G, damp, wt, sweeps, NN)
        if thick:
            k = _pairs(Y, thick, ptr, idx, pairs)
            for _ in range(3):
                _apart(Y, pairs, k, thick)
        if floor is not None:
            Y[:, 1] = np.maximum(Y[:, 1], floor)
        if after is not None:
            Y = after(Y, s)
    return Y


def smooth(X, F, n=3, lam=.5, mu=-.52, keep=None):
    """Taubin smoothing: takes away jitter without shrinking."""
    from .surface import fit

    A = fit.smoother(len(X), F)
    k = np.ones((len(X), 1)) if keep is None else (~keep)[:, None].astype(float)
    X = np.array(X, float)
    for _ in range(n):
        X += lam * k * (A @ X - X)
        X += mu * k * (A @ X - X)
    return X
