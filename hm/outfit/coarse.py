"""Garments of tiers 3 and 4 on top of each other.

`fit.dress` settles the full garments. Their light versions cut corners: between its few points a shirt stands in front of the strap that lies on it.
So the light versions are laid on each other once more, from the skin outwards: `lift` raises cloth over the light version of what lies below it, then
`tuck` takes away what is covered all over and lets the rest give way inwards."""
from __future__ import annotations

import numpy as np

from .. import geom

MARGIN = {3: .0025, 4: .0045}  # metres between two layers
LINING = {3: .003, 4: .006}  # metres that the inside of a lined thing lies deeper: with few triangles the two sheets would cut through each other
FOLDS = {2: .002, 3: .006, 4: .010}  # metres that cloth keeps to what is folded over it or tied round it within the same garment
GRID = np.array([(i, j, 4 - i - j) for i in range(5) for j in range(5 - i)]) / 4.0
_NEAR = np.minimum(1.3 * GRID + .1, 1) * (GRID > 0)  # how much each corner answers for a sample
COVERS = {"legwear", "socks", "shoes", "bottom", "belt", "top", "one_piece", "mid", "gloves", "outer", "armor", "underwear_top", "underwear_bottom"}


def _spread(T, n, need, D):
    """Moves for the corners of triangles T, so that every sample (GRID on every triangle, in order) moves by need along D."""
    a = (need.reshape(len(T), -1, 1) * _NEAR[None]).reshape(-1)
    i, d = np.repeat(T, len(GRID), 0).reshape(-1), np.repeat(D, 3, 0)
    k = np.nonzero(a > 0)[0]
    k = k[np.argsort(a[k], kind="stable")]
    out = np.zeros((n, 3))
    out[i[k]] = d[k] * a[k, None]  # the largest one is written last
    return out


def _samples(X, T):
    return np.einsum("gk,tkd->tgd", GRID, X[T]).reshape(-1, 3)


def _border(F, n):
    m = np.zeros(n, bool)
    e = np.asarray(geom.boundary_edges(F))
    if len(e):
        m[e[:, :2].astype(int)] = True
    return m


def _most(X0, X, most):
    u = X - X0
    return X0 + u * np.minimum(1, most / np.maximum(np.linalg.norm(u, axis=1), 1e-9))[:, None]


def _together(X0, X, used, near=.022):
    """Both sheets of a thick rim move together: a point goes along with the one close to it that has to go farthest."""
    from scipy.spatial import cKDTree

    u = X - X0
    a = np.linalg.norm(u, axis=1)
    if a[used].max(initial=0) < 1e-3:
        return X
    d, j = cKDTree(X0[used]).query(X0[used], k=min(10, len(used)), distance_upper_bound=near)
    on = np.isfinite(d)
    j = used[np.where(on, j, 0)]
    pull = np.where(on, a[j] * (1 - (np.where(on, d, near) / near) ** 2), 0)
    k = pull.argmax(1)
    r = np.arange(len(used))
    best, to = pull[r, k], j[r, k]
    X = X.copy()
    go = best > a[used] + 1e-5
    X[used[go]] = X0[used[go]] + u[to[go]] * (best[go] / np.maximum(a[to[go]], 1e-9))[:, None]
    return X


def _drape(X0, X, F, most, rounds=3):
    """Cloth lies over an edge like a tent: the neighbours of a raised point come along. Alone it would be a spike."""
    from . import fit

    u = X - X0
    if np.abs(u).max(initial=0) < 2e-3:
        return X
    A = fit.smoother(len(X), F)
    for _ in range(rounds):
        w = A @ u
        u = np.where((np.linalg.norm(w, axis=1) > np.linalg.norm(u, axis=1))[:, None], w, u)
    return _most(X0, X0 + u, most)


def folds(item):
    """What lies under other cloth of the same garment: a kimono under its sash, a coat under its lapels. Per point 0 .. 1 how deep inside such a region, and metres to that cloth.
    Found once, on the body the garment was made on."""
    if "_folds" not in item.__dict__:
        from . import fit

        V, n = item.V.astype(np.float64), len(item.V)
        p = fit.Placed(item, V, fit.bind(item), item.layer, {})
        o = fit.outward(p, fit._ref(item.info.get("ref", "template"))[2])
        used = np.zeros(n, bool)
        used[item.F.ravel()] = True
        q = np.nonzero(used & (np.einsum("nd,nd->n", p.normals, o) > .3))[0]
        c, d = np.zeros(n, bool), np.ones(n)
        if len(q):
            S = geom.Surface(V, item.F)
            S.reach = np.full(n, .035)
            c[q], d[q] = fit.covered(V[q] + o[q] * .0008, o[q], S, back=0)
        edge = float(np.median(np.linalg.norm(V[item.F[:, 0]] - V[item.F[:, 1]], axis=1)))
        k = fit.inside(c, fit.links(item), int(np.clip(round(.015 / max(edge, 1e-4)), 2, 8)))
        arm = np.asarray(p.T @ fit.arm_share()).ravel()
        k = np.where((arm > .08) & (arm < .97), 0, k)  # in an armpit cloth lies on cloth only as long as the arm hangs like this: taken away it leaves a hole (haori)
        item.__dict__["_order"] = None
        to, back = np.arange(n), np.ones(n, bool)
        back[q] = False
        if item.mesh.get("lead") is not None:  # the other sheet goes along; not the sash with the cloth it is sewn to
            to[back] = np.asarray(item.mesh["lead"])[back]
        elif len(q):
            from scipy.spatial import cKDTree

            e, j = cKDTree(V[q]).query(V[back], distance_upper_bound=.006)
            to[back] = np.where(np.isfinite(e), q[np.minimum(j, len(q) - 1)], to[back])
        if c.any():  # what lies straight above every such point
            i = np.nonzero(c)[0]
            far, t = S.raycast(V[i] + o[i] * .0008, o[i], 1e-6, .035)
            i, far, t = i[t >= 0], far[t >= 0], S.T[t[t >= 0]]
            a, b, e = V[t[:, 0]], V[t[:, 1]] - V[t[:, 0]], V[t[:, 2]] - V[t[:, 0]]
            r = V[i] + o[i] * (.0008 + far)[:, None] - a
            bb, be, ee, rb, re = (np.einsum("nd,nd->n", x, y) for x, y in ((b, b), (b, e), (e, e), (r, b), (r, e)))
            v, w = np.clip(np.array([ee * rb - be * re, bb * re - be * rb]) / np.maximum(bb * ee - be * be, 1e-18), 0, 1)
            item.__dict__["_order"] = i, t, np.c_[np.maximum(1 - v - w, 0), v, w], d[i]
        if len(q) and back.any():  # best the point of the outside straight above it: the inside of a sash belongs to the sash
            i = np.nonzero(back & used)[0]
            t = S.raycast(V[i] + o[i] * 1e-4, o[i], 1e-6, .012)[1]
            i, t = i[t >= 0], S.T[t[t >= 0]]
            j = t[np.arange(len(t)), np.linalg.norm(V[t] - V[i][:, None], axis=2).argmin(1)]
            to[i[~back[j]]] = j[~back[j]]
        item.__dict__["_folds"] = k[to], d[to]
    return item.__dict__["_folds"]


def fold_in(item, X, o, tier):
    """Points X with what is folded over or tied round lying free of what is below it. o: outward normals. Of armour only the hidden part of a plate that lies under the next one."""
    if item.slot == "armor" and not item.info.get("plates"):
        return X
    k, d = folds(item)
    k, m = np.minimum(k * 3, 1), FOLDS[tier]
    return X - o * (k * np.maximum(.5 * m, np.minimum(m - d, m)))[:, None]


def sides(item):
    """1 or -1 per point of a garment that was not sewn: on the outside or on the sheet that faces the body. In the pleats of a cape the cloth stands across the body: there only the way along the cloth tells."""
    if "_side" not in item.__dict__:
        from . import fit

        A, V = fit.links(item), item.V.astype(np.float64)
        q = fit.Placed(item, V, fit.bind(item), item.layer, {})
        c = np.einsum("nd,nd->n", q.normals, geom.normalize(q.T @ fit._ref(item.info.get("ref", "template"))[2]))
        sure = np.abs(c) > .6
        s = np.where(sure, np.sign(c), 0.0)
        for _ in range(80):
            s = np.where(sure, s, A @ s)
        s = np.where(np.abs(s) > 1e-3, np.sign(s), np.where(c < 0, -1.0, 1.0))
        for r in np.unique(item.region) if len(item.regions) > 1 else ():  # a lining of its own cloth is lining everywhere
            k = np.unique(item.F[item.region == r])
            if len(k) > .15 * len(s) and abs(s[k].mean()) > .6:
                s[k] = np.sign(s[k].mean())
        item.__dict__["_side"] = s
    return item.__dict__["_side"]


def sheets(p, o):
    """(bool per point: on the sheet that faces the body, outward normals of the cloth itself). o: from fit.outward."""
    item = p.item
    if item.mesh.get("lead") is not None:
        return np.einsum("nd,nd->n", p.normals, o) < -.5, o
    from . import fit

    s = sides(item)
    edge = np.abs(fit.links(item) @ s) < .6  # the round of a hem belongs to both
    return s < 0, np.where(edge[:, None], o, p.normals * s[:, None])


def in_order(item, X, o):
    """After something has pressed on a garment: what is folded over or tied round it (a lapel, a sash, the upper front of a robe) has not gone through what lies below, that has given way too."""
    folds(item)
    if item.__dict__["_order"] is None or item.slot == "armor" and not item.info.get("plates"):
        return X
    from . import fit

    i, t, b, d = item.__dict__["_order"]
    need = np.zeros(len(X))
    need[i] = np.clip(np.minimum(d, .0015) - np.einsum("nd,nd->n", np.einsum("nk,nkd->nd", b, X[t]) - X[i], o[i]), 0, .03)
    if need.max() < 5e-4:
        return X
    A, solid, u = fit.links(item), fit.solid_mean(item), -o * need[:, None]
    for _ in range(8):
        u = .97 * (A @ u)
        u -= o * np.maximum(need + np.einsum("nd,nd->n", u, o), 0)[:, None] * (need > 0)[:, None]
    under = np.zeros(len(X), bool)
    under[i] = True
    u[~under & (np.einsum("nd,nd->n", u, u) > 0) & (folds(item)[0] < .02)] = 0  # not what is on top
    return X + (u if solid is None else solid(u))


def over_lining(X0, X, F, o, inside, margin, k):
    """The outside stays outside where something has raised the lining. inside: points of the sheet that faces the body. X0: the points before anything was raised. What had a lining
    in front of it then and lies under other cloth of the same garment (k: from `folds`), a kimono under its sash, one pleat under the next, stays there."""
    Fi, Fo = F[inside[F].all(1)], F[~inside[F].any(1)]
    if not len(Fi) or not len(Fo):
        return X
    T = geom.triangulate(Fo)[0]
    q, S = _samples(X0, T), geom.Surface(X0, Fi)
    tri, bary, _, at = S.closest(q, max_dist=.02)
    front = (tri >= 0) & (np.einsum("nd,nd->n", q - at, geom.normalize(np.einsum("nk,nkd->nd", bary, o[S.T[np.maximum(tri, 0)]]))) < 0) & (np.einsum("gk,tk->tg", GRID, k[T]).ravel() > .3)
    return lift(X, Fo, o, geom.Surface(X, Fi), o, None, margin, reach=.02, skip=front.reshape(-1, len(GRID)), ridges=not front.any())


def _ridges(S, N):
    """Points on the edges of the triangles of surface S, with outward normals: where a lower layer stands out between the samples of the cloth above it."""
    if "_dots" not in S.__dict__:
        e = np.unique(np.sort(S.T[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1), axis=0)
        long = np.linalg.norm(S.V[e[:, 0]] - S.V[e[:, 1]], axis=1)
        w = [np.zeros(0)]
        P, n = [S.V[np.unique(S.T)]], [N[np.unique(S.T)]]
        for at in (.5, .25, .75):
            k = e[long > (.012 if at == .5 else .030)]
            P.append(S.V[k[:, 0]] * (1 - at) + S.V[k[:, 1]] * at), n.append(N[k[:, 0]] * (1 - at) + N[k[:, 1]] * at)
        S.__dict__["_dots"] = np.concatenate(P).astype(np.float64), geom.normalize(np.concatenate(n).astype(np.float64))
    return S.__dict__["_dots"]


def _pierced(X, T, own, S, N, margin, reach):
    """Moves for the points X where an edge or a corner of the lower surface S stands through the triangles T."""
    q, n = _ridges(S, N)
    lo, hi = X[T].min((0, 1)) - margin, X[T].max((0, 1)) + margin
    i = np.nonzero(np.all((q > lo) & (q < hi), 1))[0]
    if not len(i):
        return None
    q, n = q[i], n[i]
    tri, bary, dist, at = geom.Surface(X, T).closest(q, max_dist=reach)
    c, bary = T[np.maximum(tri, 0)], np.asarray(bary)
    h = np.einsum("nd,nd->n", at - q, n)  # how far the cloth lies above this point
    need = np.where((tri >= 0) & (np.abs(h) > .8 * dist) & (bary.min(1) > .002) & (np.einsum("nd,nd->n", n, np.einsum("nk,nkd->nd", bary, own[c])) > .3), margin - h, 0).clip(0, .02)
    k = np.nonzero(need > 1e-4)[0]
    if not len(k):
        return None
    a = (need[k, None] * np.minimum(1.25 * bary[k] + .1, 1) * (bary[k] > .02)).ravel()
    d = np.repeat(n[k], 3, 0)
    o = np.argsort(a, kind="stable")
    out = np.zeros((len(X), 3))
    out[c[k].ravel()[o]] = d[o] * a[o, None]
    return out


def lift(X, F, own, S, N, rim, margin, rounds=4, reach=.03, most=.03, seen=None, skip=None, ridges=False):
    """Raise the triangles F until surface S (outward normals N of its points, rim: points on its open edges or None) no longer cuts through them.
    own: outward normals of the points X; what faces the other way (the far side of a shaft, the leg next to it) says nothing. seen: only triangles with such a point. skip: samples (triangles x GRID) that are left alone.
    ridges: also look from below, for edges of S that stand out between the samples."""
    T, _ = geom.triangulate(F)
    if seen is not None:
        T = T[seen[T].any(1)]
    X0 = X = np.array(X, np.float64)
    lo, hi = S.V[S.T.ravel()].min(0) - reach, S.V[S.T.ravel()].max(0) + reach
    for _ in range(rounds):
        k = np.nonzero(np.all((X[T].max(1) > lo) & (X[T].min(1) < hi), 1))[0]
        if not len(k):
            break
        q = _samples(X, T[k])
        tri, bary, dist, at = S.closest(q, max_dist=reach)
        c = S.T[np.maximum(tri, 0)]
        n = geom.normalize(np.einsum("nk,nkd->nd", bary, N[c]))
        h = np.einsum("nd,nd->n", q - at, n)
        beside = np.einsum("nd,nd->n", n, _samples(own, T[k])) < .3
        if rim is not None:
            beside |= (np.einsum("nk,nk->n", bary, rim[c].astype(float)) > .6) & (np.abs(h) < .8 * dist)
        else:  # the nearest spot is an edge, the leg of the briefs in front of which a skirt hangs: pushed away from it, a pleated skirt was all crumpled in its middle
            beside |= (np.abs(h) < .7 * dist) & (dist > .0025)
        if skip is not None:
            beside |= skip[k].ravel()
        need = np.where((tri >= 0) & ~beside, margin - h, 0).clip(0, .03)
        more = _pierced(X, T[k], own, S, N, .6 * margin, reach) if ridges else None
        if need.max() < 1e-4 and more is None:
            break
        u = _spread(T[k], len(X), need, n)
        if more is not None:
            u = np.where((np.einsum("nd,nd->n", more, more) > np.einsum("nd,nd->n", u, u))[:, None], more, u)
        X = _most(X0, X + u, most)
    return _together(X0, _drape(X0, X, F, most), np.unique(F))


def riders(item):
    """What lies on other pieces of the same garment: [(connected pieces, the pieces they lie on)], a band, a belt, a pocket or the jacket over its shirt first, the bow on the belt after it."""
    if "_riders" not in item.__dict__:
        folds(item)
        lab, out = item.pieces, []
        if item.__dict__["_order"] is not None:
            i, t = item.__dict__["_order"][:2]
            a, b, n = lab[t[:, 0]], lab[i], int(lab.max()) + 1
            pairs, count = np.unique((a.astype(np.int64) * n + b)[a != b], return_counts=True)
            has = dict(zip(pairs.tolist(), count.tolist()))
            below, high = {}, {}
            for p, c in has.items():
                x, y = divmod(p, n)
                if c >= 5 and c > 3 * has.get(y * n + x, 0):
                    below.setdefault(x, set()).add(y)
            for _ in range(4):
                for x, ys in below.items():
                    high[x] = min(max(high.get(y, 0) for y in ys) + 1, 4)
            group = {}
            for x, ys in below.items():
                group.setdefault((high[x], tuple(sorted(ys))), []).append(x)
            out = [(np.array(xs), np.array(k[1])) for k, xs in sorted(group.items())]
        item.__dict__["_riders"] = out
    return item.__dict__["_riders"]


ROOM = {3: (.0012, .012), 4: (.0025, .022)}  # metres between a piece and the cloth of the same garment it lies on, and how far it may be moved for it


def on_top(item, X, F, o, tier):
    """Bands, belts, pockets and bows of a garment come out of the cloth they lie on: a large triangle that goes straight across a waist would cover the belt in it."""
    if not len(F) or item.slot in ("armor", "necklace", "bracelet", "watch", "ring", "earrings", "shoes"):
        return X
    at, free = item.pieces[F[:, 0]], folds(item)[0] < .3
    for up, low in riders(item):
        k, j = np.isin(at, up), np.isin(at, low)
        if k.any() and j.any():
            Y = lift(X, F[k], o, geom.Surface(X, F[j]), o, None, ROOM[tier][0], reach=.03, most=ROOM[tier][1], seen=free, ridges=True)
            X = _stiff(item, X, Y, np.unique(F[k]))
    return X


def _stiff(item, X0, X, used):
    """Buttons and buckles among the points `used` move as one."""
    from . import fit

    lab = item.pieces[used]
    n = int(lab.max()) + 1
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    np.minimum.at(lo, lab, X0[used]), np.maximum.at(hi, lab, X0[used])
    small = np.linalg.norm(np.where(np.isfinite(lo), hi - lo, 0), axis=1) < fit.SMALL
    k = small[lab]
    if k.any():
        d = X[used] - X0[used]
        far = np.einsum("nd,nd->n", d, d)
        o = np.argsort(far)
        best = np.zeros(n, int)
        best[lab[o]] = o  # the point that goes farthest is written last
        X = np.array(X)
        X[used[k]] = X0[used[k]] + d[best[lab[k]]]
    return X


def over_hanging(ch, p, X, F, o, below, margin):
    """The same for a cape over somebody whose arms hang (fit.hung). o: outward normals of its points."""
    from . import fit

    return fit.hung(ch, p, X, below, lambda Y, S, n, turn: lift(Y, F, geom.normalize(np.einsum("nij,nj->ni", turn, o)), S, n, None, margin, rounds=5, reach=.045, ridges=True))


def covered(q, n, S):
    """fit.under without the rays for what is far from S: (covered, metres to the cover)"""
    from . import fit

    c, d = np.zeros(len(q), bool), np.ones(len(q))
    used = S.V[S.T.ravel()]
    i = np.nonzero(np.all((q > used.min(0) - .05) & (q < used.max(0) + .05), 1))[0]
    if len(i):
        c[i], d[i] = fit.under(q[i], n[i], S)
        k = i[~c[i]]  # beside the edge of a strap it is not covered from every side, but it may still stand in front of it
        if len(k):
            t, on = S.raycast(q[k], -n[k], 1e-6, .015)
            on = (on >= 0) & (S.raycast(q[k], n[k], 1e-6, .05)[1] < 0)
            d[k[on]] = -t[on]
    return c, d


def under(item, F, uvF, k, many=.6):
    """bool per face: does it lie under cloth with all of its area? k: 0 .. 1 per point, how far that point is covered. The corners alone do not say it: one of them under the flap of a
    pocket, one under the button placket, and between the two one would look through the coat. Asked in the flat pattern (uv), where the cloth above is somewhere else."""
    out = (k > many)[F].all(1)
    i = np.nonzero(out)[0]
    if not len(i):
        return out
    if "_pattern" not in item.__dict__:
        from scipy.spatial import cKDTree

        v = np.zeros(len(item.uv), np.int64)
        v[item.uvF.ravel()] = item.F.ravel()
        used = np.unique(item.uvF)
        item.__dict__["_pattern"] = cKDTree(item.uv[used].astype(np.float64)), v[used]
    tree, v = item.__dict__["_pattern"]
    T, face = np.concatenate([uvF[i][:, [0, 1, 2]], uvF[i][:, [0, 2, 3]]]), np.tile(i, 2)
    d, j = tree.query(np.einsum("sk,nkd->nsd", INNER, item.uv.astype(np.float64)[T]), k=3)
    w = 1 / np.maximum(d, 1e-7)
    out[face[((np.asarray(k, np.float64)[v[j]] * w).sum(2) / w.sum(2) < .5).any(1)]] = False
    return out


INNER = np.array([(1 / 3, 1 / 3, 1 / 3), (.6, .2, .2), (.2, .6, .2), (.2, .2, .6), (.46, .46, .08), (.46, .08, .46), (.08, .46, .46)])


def tuck(X, F, N, S, margin, rounds=4, most=.015, never=None):
    """What lies under surface S (from `merged`): (points, bool per face that stays). N: outward normals of the points; never: faces that nobody sees in the full version."""
    T, src = geom.triangulate(F)
    X0 = X = np.array(X, np.float64)
    for r in range(rounds + 1):
        q, n = _samples(X, T), geom.normalize(_samples(N, T))
        c, d = covered(q, n, S)
        need = np.where(c | (d < 0), margin - d, 0).clip(0, most)
        if r == rounds or need.max() < 2e-4:
            break
        X = _most(X0, X + _spread(T, len(X), need, -n), most)
    whole = c.reshape(len(T), -1).all(1)
    at = np.zeros(len(X), bool)
    at[T[~whole]] = True
    out = whole & (~at[T].any(1) | (d.reshape(len(T), -1).min(1) < .4 * margin))  # one row below the edge of the cover stays, unless it still comes through
    out |= ((d < 0) & ~c).reshape(len(T), -1).any(1) & (c | (d < 0)).reshape(len(T), -1).all(1)  # still right in front of the cover all over
    if never is not None:
        out |= never[src]
    stay = np.zeros(len(F), bool)
    stay[src[~out]] = True
    return X, stay


def merged(parts):
    """[(garment, points, faces)] as one surface with the `reach` that fit.covered asks for."""
    from . import fit

    V, T, r, k = [], [], [], 0
    for p, X, F in parts:
        V.append(X), T.append(F + k), r.append(np.full(len(X), fit.reach(p.item)))
        k += len(X)
    S = geom.Surface(np.concatenate(V), np.concatenate(T))
    S.reach = np.concatenate(r)
    return S


def _faces(X, F):
    return np.cross(X[F[:, 2]] - X[F[:, 0]], X[F[:, -1]] - X[F[:, 1]])


def solid(p):
    i = p.item.info
    return (p.item.slot in COVERS or p.item.slot == "back") and p.item.moves != "rigid" and not i.get("see_through") and "alpha" not in i.get("maps", {})


def whole(item, X0, X, F):
    """Pearls, links and stones keep their shape: every small loose piece of a necklace moves as one, as far as its drawn points do in the mean. Lifted point by point they become long white shards."""
    from . import fit

    if item.slot not in ("necklace", "bracelet", "watch", "ring", "earrings") or item.moves == "rigid" or not len(F):
        return X
    used, lab = np.unique(F), item.pieces
    n = int(lab.max()) + 1
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    np.minimum.at(lo, lab[used], X0[used]), np.maximum.at(hi, lab[used], X0[used])
    k = used[np.linalg.norm(np.where(np.isfinite(lo), hi - lo, 0), axis=1)[lab[used]] < fit.SMALL]
    many = np.maximum(np.bincount(lab[k], minlength=n), 1)
    g = np.stack([np.bincount(lab[k], (X[k] - X0[k])[:, j], minlength=n) / many for j in range(3)], 1)
    X = np.array(X, np.float64)
    X[k] = X0[k] + g[lab[k]]
    return X


def turned(X, F, least=.7):
    """(triangles, bool per triangle: it looks against the smooth normals of its own corners, or nearly: a step of the legs closes the fold a little more)"""
    T, _ = geom.triangulate(F)
    n = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    a = np.linalg.norm(n, axis=1)
    s = np.einsum("nd,nd->n", n, geom.vertex_normals(X, F)[T].sum(1).astype(np.float64)) / np.maximum(a, 1e-12)
    return T, (s < least) & (a > 4e-6)


def unfold(X, F, rounds=30, most=.05, least=.7):
    """A fold that is narrower than the triangles of a light version leaves single faces in it that look against the smooth normals of their corners: every engine draws them as a black slit. Their
    corners move to the middle of their neighbours until the cloth lies flat there. Edges of the cloth stay where they are."""
    T, bad = turned(X, F, least)
    if not bad.any():
        return X
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    e, n = np.unique(e[e[:, 0] != e[:, 1]], axis=0, return_counts=True)
    edge = np.zeros(len(X), bool)
    edge[e[n < 2]] = True
    i, j = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
    many = np.maximum(np.bincount(i, minlength=len(X)), 1)
    X0, X = X, np.array(X, np.float64)
    for _ in range(rounds):
        v = np.unique(T[bad])
        v = v[~edge[v]]
        if not len(v):
            break
        mean = np.stack([np.bincount(i, X[j, k], minlength=len(X)) for k in range(3)], 1)[v] / many[v][:, None]
        X[v] = .45 * X[v] + .55 * mean
        X = _most(X0, X, most)
        bad = turned(X, F, least)[1]
        if not bad.any():
            break
    return X


def stack(ch, tier, placed, gap, sink):
    """{garment: (points, F, uvF, region)} of everything worn. gap: metres above the skin, sink: least depth of covered cloth."""
    from . import fit, strings

    _, skin, N = fit.felt(ch)
    out, below, margin = {}, [], MARGIN[tier]
    for p in placed:  # sorted from the skin outwards
        F, uvF, region = p.item.lod(tier)
        if p.hidden is not None:
            k = ~under(p.item, F, uvF, p.hidden.astype(np.float32))
            if p.item.slot == "armor":
                k &= ~(p.hidden[F].any(1) & (p.sink[:, 0] > 0)[F].all(1))
            F, uvF, region = F[k], uvF[k], region[k]
        X, soft = np.asarray(p.V, np.float64), p.item.moves == "cloth"
        o = fit.outward(p, N)
        stiff = p.item.slot == "armor"  # plates do not bend under a cape: only what is covered all over goes
        if soft and p.sink is not None and not stiff:
            X = X - o * fit.depth(p.sink, sink)[:, None]
        if soft and len(F):
            inside, own = sheets(p, o)
            lined = .1 < inside[np.unique(F)].mean() < .6
            apart = LINING[tier] if fit._lined(p.item) is None and not stiff else {3: .0012, 4: .003}[tier]  # the pleats of a cape have little room
            if lined and not stiff:
                X = X - own * (inside * apart)[:, None]
            X, k = fold_in(p.item, X, o, tier), folds(p.item)[0]
            X0 = X
            X = lift(X, F, o, skin, N, None, gap * .4, reach=.06, seen=k < .05 if p.sink is None else (p.sink[:, 0] < .05) & (k < .05))
            keep = ~under(p.item, F, uvF, k)  # the kimono under the middle of its sash
            F, uvF, region = F[keep], uvF[keep], region[keep]
            for q, S, n, rim in below:
                if q.layer < p.layer and not (q.item.slot == "gloves" and fit.sleeveless(p.item)):
                    X = lift(X, F, o, S, n, rim, margin, ridges=True)
            if p.item.slot == "back" and len(F):
                X = fit.line(p.item, over_hanging(ch, p, X, F, o, [b[:3] for b in below], margin), F, own, apart)
            if lined:
                X = over_lining(X0, X, F, own, inside, apart, k)
            X = whole(p.item, np.asarray(p.V, np.float64), X, F)
            if p.item.info.get("shell") and p.item.slot in fit.SOFT:  # one sheet of cloth: in a lined garment the round of the hem would be taken for a fold
                X = unfold(X, F, least={3: .9, 4: 1.4}[tier])
            X = strings.over(p.item, on_top(p.item, X, F, o, tier), F, o)
            below.append((p, geom.Surface(X, F), o, _border(F, len(X))))
        out[id(p)] = [X, F, uvF, region, o]
    for p in placed:
        X, F, uvF, region, o = out[id(p)]
        over = [(q, out[id(q)][0], out[id(q)][1]) for q in placed if q.layer > p.layer and solid(q) and len(out[id(q)][1]) and not (q.item.slot == "gloves" and fit.sleeveless(p.item))]
        if over and len(F) and p.item.moves == "cloth":
            Y, k = tuck(X, F, o, merged(over), margin, never=None if p.sink is None else under(p.item, F, uvF, p.sink[:, 0], .5))
            Y = whole(p.item, X, Y, F)
            if p.sink is not None:  # what was turned over at the edge of the covered cloth would look out of the seams of what is worn over it
                k = k & ~((p.sink[:, 0] > 0)[F].any(1) & (np.einsum("nd,nd->n", _faces(np.asarray(p.V, np.float64), F), _faces(Y, F)) < 0))
            out[id(p)] = [X if p.item.slot == "armor" else Y, F[k], uvF[k], region[k], o]
    return {k: tuple(v[:4]) for k, v in out.items()}
