"""Loose ends of sashes, ropes and ribbons that belong to a garment.

They hang in front of its cloth. Tied to the skin on their own, like the cloth itself, they would go another way than the cloth behind them and sink into its folds, so they
follow the cloth: every bit of their length the bit of cloth that lies behind it, knots and tassels along with them."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .. import geom

LONG, BROAD, OFF = .14, .076, .004  # metres: a loose end is longer than this, narrower than this and at least so far from the cloth
STEP, NEAR = .04, .08  # length of a bit; cloth further away than this has nothing to do with it


def ends(item):
    """The points of every loose end of a garment: [point numbers]"""
    if "_ends" not in item.__dict__:
        item.__dict__["_ends"] = _find(item) if item.moves == "cloth" and item.slot in ("one_piece", "top", "mid", "outer", "bottom") else []
    return item.__dict__["_ends"]


def _find(item):
    V, F = item.V.astype(np.float64), item.F
    used = np.unique(F)
    at = item.pieces[used]
    size = np.bincount(at, minlength=item.pieces.max() + 1)
    big = size >= max(.1 * size.sum(), 60)
    lo, hi = np.full((len(size), 3), np.inf), np.full((len(size), 3), -np.inf)
    np.minimum.at(lo, at, V[used]), np.maximum.at(hi, at, V[used])
    e = np.where(size[:, None] > 0, hi - lo, 0)
    long = np.nonzero(~big & (e[:, 1] > LONG) & (e[:, [0, 2]].max(1) < BROAD))[0]
    if not big.any() or not len(long):
        return []
    S = geom.Surface(V, F[big[item.pieces[F[:, 0]]]])
    P = [used[at == p] for p in long]
    away = [S.closest(V[p], max_dist=.1)[2] for p in P]
    P = [p for p, d in zip(P, away) if np.median(d) > OFF and np.mean(d < NEAR) > .7]  # the bow of an apron hangs on the skirt, not on the apron: it is carried like any cloth
    out = []
    for p in P:  # the strands of a rope are one
        for q in out:
            if np.mean(cKDTree(V[q]).query(V[p])[0] < .008) > .5:
                q.extend(p)
                break
        else:
            out.append(list(p))
    if out:
        trees, knots = [cKDTree(V[q]) for q in out], [[] for _ in out]
        for k in np.nonzero(~big & (size > 0) & (e.max(1) < BROAD) & ~np.isin(np.arange(len(size)), long))[0]:  # a knot or a tassel
            p = used[at == k]
            d = [t.query(V[p])[0].min() for t in trees]
            if min(d) < .008:
                knots[int(np.argmin(d))].extend(p)
        out = [q + k if len(k) < len(q) else q for q, k in zip(out, knots)]  # more than that is the lacing of a bodice
    return [np.unique(q) for q in out]


def _bits(V, ids):
    """(places along a loose end, share of every place per point)"""
    s = V[ids][:, int(np.argmax(np.ptp(V[ids], axis=0)))]
    at = np.linspace(s.min(), s.max(), max(int(np.ptp(s) / STEP), 1) + 1)
    return at, np.maximum(1 - np.abs(s[:, None] - at[None]) / (at[1] - at[0]), 0)


def _cloth(item):
    """(points of the cloth itself, their tree)"""
    if "_cloth" not in item.__dict__:
        size = np.bincount(item.pieces[np.unique(item.F)], minlength=item.pieces.max() + 1)
        good = np.intersect1d(np.unique(item.F), np.nonzero((size >= max(.1 * size.sum(), 60))[item.pieces])[0])
        item.__dict__["_cloth"] = good, cKDTree(item.V[good].astype(np.float64))
    return item.__dict__["_cloth"]


def tie(item, T):
    """T (garment points x base vertices) with every loose end following the skin that the cloth behind it follows"""
    if not ends(item):
        return T
    V, (good, tree) = item.V.astype(np.float64), _cloth(item)
    keep, put = np.ones(len(V)), sp.csr_matrix((len(V), len(V)))
    for ids in ends(item):
        at, w = _bits(V, ids)
        rows, last = [], None
        for k in range(len(at)):
            d, j = tree.query(np.average(V[ids], axis=0, weights=w[:, k] + 1e-9), 32)
            last = good[j[d < NEAR]] if (d < NEAR).any() or last is None else last
            rows.append(last if len(last) else good[j])
        G = sp.csr_matrix((np.concatenate([np.full(len(r), 1 / len(r)) for r in rows]), (np.repeat(np.arange(len(rows)), [len(r) for r in rows]), np.concatenate(rows))), shape=(len(at), len(V)))
        keep[ids] = 0
        put = put + sp.csr_matrix((np.ones(len(ids)), (ids, np.arange(len(ids)))), shape=(len(V), len(ids))) @ sp.csr_matrix(w) @ G
    return (sp.diags(keep) @ T + put @ T).tocsr()


def carry(V, X, at, ids):
    """Buttons, buckles and zips go along with the cloth around them, without being bent. ids: points of one piece, at: cloth points near it"""
    a, b = V[at].mean(0), X[at].mean(0)
    U, _, Vt = np.linalg.svd((V[at] - a).T @ (X[at] - b))
    R = (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt).T
    return (V[ids] - a) @ R.T + b


def along(V, X, good, tree, ids):
    """A loose end after the cloth went from V to X: every bit of its length goes along with the cloth behind it. Carried in one piece like a button it would stand off like a stick."""
    at, w = _bits(V, ids)
    out = np.zeros((len(ids), 3))
    for k in range(len(at)):
        i = np.nonzero(w[:, k] > 0)[0]
        if len(i):
            out[i] += w[i, k, None] * carry(V, X, good[np.unique(tree.query(np.average(V[ids[i]], axis=0, weights=w[i, k]), 32)[1])], ids[i])
    return out


def follow(item, X, out):
    """X (points of a garment on a body, its cloth in place) with the loose ends in front of the cloth. out: outward normals"""
    if not ends(item):
        return X
    V, (good, tree) = item.V.astype(np.float64), _cloth(item)
    X = np.array(X, np.float64)
    for ids in ends(item):
        X[ids] = along(V, X, good, tree, ids)
    return over(item, X, item.F, out)


def over(item, X, F, out, room=.002, most=.05):
    """Loose ends come out of the cloth where its triangles F cover them: with few triangles a fold stands further out than it was made."""
    if not ends(item):
        return X
    good = _cloth(item)[0]
    cloth = np.zeros(len(X), bool)
    cloth[good] = True
    F = F[cloth[F].all(1)]
    if not len(F):
        return X
    X, at = np.array(X, np.float64), np.unique(F)
    S, now = geom.Surface(X, F), cKDTree(X[at])
    for ids in ends(item):
        places, w = _bits(item.V.astype(np.float64), ids)
        c = np.stack([np.average(X[ids], axis=0, weights=w[:, k] + 1e-9) for k in range(len(places))])
        n = geom.normalize(out[at[now.query(c, min(24, len(at)))[1]]].mean(1) * [1, .2, 1])
        for _ in range(4):
            t, hit = S.raycast(X[ids], geom.normalize(w @ n), 1e-6, most)
            need = np.where(hit >= 0, t + room, 0)
            if need.max() <= 0:
                break
            up = np.array([need[w[:, k] > .2].max(initial=0) for k in range(len(places))])
            up = np.maximum(up, .6 * np.maximum(np.r_[up[1:], 0], np.r_[0, up[:-1]]))
            X[ids] += w @ (up[:, None] * n)
    return X
