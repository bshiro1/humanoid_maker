"""Cuts a sheet into panels and lays every panel flat with as little stretching as possible (as-rigid-as-possible)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .surface import geom


def _edge_key(e, n):
    e = np.sort(np.asarray(e, np.int64), -1)
    return e[..., 0] * n + e[..., 1]


def corners(F, seams, nv):
    """uv faces of a mesh whose panels are separated along `seams` (edges). Returns uvF, vertex of every uv point."""
    F = np.asarray(F, np.int64)
    m = len(F)
    nxt = np.roll(F, -1, 1)
    side = np.arange(4 * m).reshape(m, 4)
    a, b = F.ravel(), nxt.ravel()
    ca, cb = side.ravel(), np.roll(side, -1, 1).ravel()
    ok = a != b
    a, b, ca, cb = a[ok], b[ok], ca[ok], cb[ok]
    key = _edge_key(np.stack([a, b], 1), nv)
    if len(seams):
        k = ~np.isin(key, _edge_key(seams, nv))
        a, b, ca, cb, key = a[k], b[k], ca[k], cb[k], key[k]
    o = np.argsort(key, kind="stable")
    a, b, ca, cb, key = a[o], b[o], ca[o], cb[o], key[o]
    p = np.nonzero(key[1:] == key[:-1])[0]
    q = p + 1
    flip = a[p] != a[q]  # normal case: the neighbour runs the other way
    r = np.r_[ca[p], cb[p]]
    c = np.r_[np.where(flip, cb[q], ca[q]), np.where(flip, ca[q], cb[q])]
    t = F[:, 3] == F[:, 2]
    r, c = np.r_[r, side[t, 2]], np.r_[c, side[t, 3]]
    _, lab = sp.csgraph.connected_components(sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(4 * m, 4 * m)), directed=False)
    uvF = lab.reshape(m, 4)
    of = np.zeros(lab.max() + 1, np.int64)
    of[lab] = F.ravel()
    return uvF, of


def panels(uvF, n):
    f = uvF
    r, c = np.concatenate([f[:, 0], f[:, 1], f[:, 2]]), np.concatenate([f[:, 1], f[:, 2], f[:, 3]])
    _, lab = sp.csgraph.connected_components(sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)
    _, k = np.unique(lab[f[:, 0]], return_inverse=True)
    return k.reshape(-1)


def open_up(V, F, seams, cost):
    """Add cuts until every panel is a simple patch. cost (nv,): where a cut is unwelcome (1 = normal)."""
    from .surface import boundary_loops

    seams = np.asarray(seams, np.int64).reshape(-1, 2)
    for _ in range(40):
        uvF, of = corners(F, seams, len(V))
        lab = panels(uvF, len(of))
        extra = []
        for p in range(lab.max() + 1):
            f = uvF[lab == p]
            loops = boundary_loops(f)
            E, _ = geom.unique_edges(geom.as_quads(f))
            chi = len(np.unique(f)) - len(E) + len(f)
            if chi == 1:
                continue
            W = V[of]
            w = np.linalg.norm(W[E[:, 0]] - W[E[:, 1]], axis=1) * cost[of][E].mean(1)
            G = sp.coo_matrix((w, (E[:, 0], E[:, 1])), shape=(len(of), len(of))).tocsr()
            G = G + G.T
            if len(loops) >= 2:
                loops.sort(key=len)
                src = loops[0]
                rest = np.concatenate(loops[1:])
            elif len(loops) == 0:
                u = np.unique(f)
                src = u[[np.argmin(cost[of[u]] + 1e-3 * W[u, 1])]]
                rest = u[[np.argmax(((W[u] - W[src[0]]) ** 2).sum(1))]]
            else:
                continue
            d, pre, _ = sp.csgraph.dijkstra(G, directed=False, indices=src, return_predecessors=True, min_only=True)
            j = rest[np.argmin(d[rest])]
            while pre[j] >= 0:
                extra.append((of[j], of[pre[j]]))
                j = pre[j]
        if not extra:
            break
        seams = np.concatenate([seams, np.array(extra, np.int64)])
    return seams


def flatten(V, F, up, rounds=60, grain=False, fold=None, over=True):
    """uv (metres) of one simple patch. up (n, 3): direction that should point upwards in the picture.

    grain: knitted ribs. They run exactly along `up` and may stand closer or wider, as they do on a sock, instead of keeping their spacing.
    fold (m, 3): for faces folded to the inside the direction of the edge they were folded over, 0 elsewhere.
    over: False for wedges that meet at the top of the head."""
    T, of = geom.triangulate(F)
    P = V[T].astype(np.float64)
    e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    n = np.cross(e1, e2)
    A2 = np.linalg.norm(n, axis=1)
    ok = A2 > 1e-12
    n /= np.maximum(A2, 1e-15)[:, None]
    d = up[T].mean(1)
    # where the cloth lies flat (shoulder, crotch, foot) "up" has no meaning: keep going the way the panel came, over the top or under the bottom
    front = np.sign(np.sum(n[:, 2] * A2) + 1e-12)
    w = float(over) * (n[:, 1] ** 2)[:, None] * np.clip(np.abs(d[:, 1:2]), 0, 1) * .6
    d = d + w * -np.sign(n[:, 1:2]) * front * np.array([0, 0, 1.0])
    v = d - n * np.einsum("nd,nd->n", d, n)[:, None]
    bad = np.linalg.norm(v, axis=1) < 1e-3
    v[bad] = np.cross(n[bad], e1[bad])
    v = geom.normalize(v)
    if fold is not None:
        a = fold[of]
        v = np.where((np.abs(a).sum(1) > 0)[:, None], 2 * np.einsum("nd,nd->n", v, a)[:, None] * a - v, v)
        v = geom.normalize(v - n * np.einsum("nd,nd->n", v, n)[:, None])
    u = np.cross(v, n)
    # gradients of the three corner functions in the frame (u, v)
    g = np.stack([np.cross(n, P[:, 2] - P[:, 1]), np.cross(n, P[:, 0] - P[:, 2]), np.cross(n, P[:, 1] - P[:, 0])], 1) / np.maximum(A2, 1e-15)[:, None, None]
    G = np.stack([np.einsum("nkd,nd->nk", g, u), np.einsum("nkd,nd->nk", g, v)], 2)  # (t, 3, 2)
    area = .5 * A2 * ok
    nv = len(V)
    w = np.einsum("nid,njd,n->nij", G, G, area)
    r, c = np.repeat(T, 3, 1), np.tile(T, (1, 3))
    L = sp.csc_matrix((w.ravel(), (r.ravel(), c.ravel())), shape=(nv, nv)) + sp.identity(nv, format="csc") * 1e-9
    lu = splu(L.tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True))
    R = np.tile(np.eye(2), (len(T), 1, 1))
    X = None
    for _ in range(rounds):
        # right side: sum over triangles of area * G * R
        b = np.einsum("nid,nkd,n->nik", G, R, area)  # (t, 3, 2)
        B = np.zeros((nv, 2))
        np.add.at(B, T, b)
        Y = lu.solve(B)
        if X is not None and np.abs(Y - X).max() < 2e-5:
            X = Y
            break
        X = Y
        J = np.einsum("nik,nid->nkd", X[T], G)  # d(uv)/d(frame)
        if grain:
            R = np.zeros((len(T), 2, 2))
            R[:, 0, 0], R[:, 1, 1] = np.clip(J[:, 0, 0], .70, 1.4), np.clip(J[:, 1, 1], .88, 1.14)
            continue
        a, s = J[:, 0, 0] + J[:, 1, 1], J[:, 1, 0] - J[:, 0, 1]
        h = np.maximum(np.hypot(a, s), 1e-12)
        R = np.stack([np.stack([a / h, -s / h], 1), np.stack([s / h, a / h], 1)], 1)
    J = np.einsum("nik,nid->nkd", X[T], G)
    sv = np.linalg.svd(J[ok], compute_uv=False)
    det = np.linalg.det(J[ok])
    return X, dict(stretch=float(np.sqrt(np.average(((sv - 1) ** 2).sum(1) / 2, weights=area[ok]))), worst=float(np.percentile(np.abs(sv - 1).max(1), 99)), flipped=int((det < 0).sum()))
