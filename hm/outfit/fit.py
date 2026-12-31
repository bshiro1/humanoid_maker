"""Puts garments on a body.

Every garment point is tied to the skin below it on the reference body. On another body it moves the way that skin moved, then
whatever would touch the skin or a lower layer is pushed out softly. Small solid pieces (buttons, buckles) keep their shape.
"""
from __future__ import annotations

import dataclasses
import functools

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .. import geom, model
from . import library, sleeves, strings

SMALL = .045  # metres: loose pieces below this size are solid things


@functools.lru_cache(maxsize=1)
def skin():
    """Faces and vertex ids of the visible body (head and body parts of the base model)."""
    b = model.base()
    F = b.F[b.faces_of("head", "body")]
    return F, np.unique(F)


@functools.lru_cache(maxsize=1)
def _coarse():
    """About one skin vertex per 15 mm, for loose things that should not copy every bump."""
    b, ids = model.base(), skin()[1]
    c = np.floor(b.V[ids] / .015).astype(np.int64)
    _, first = np.unique(c @ np.array([1, 4096, 4096 * 4096]), return_index=True)
    return ids[np.sort(first)]


@functools.lru_cache(maxsize=1)
def _no_arms():
    """Faces of the skin without arms and hands."""
    b, (F, _) = model.base(), skin()
    j = [i for i, n in enumerate(b.deform_names) if any(k in n for k in ("arm", "hand", "index", "middle", "ring", "pinky", "thumb"))]
    return F[(np.asarray(b.weights[:, j].sum(1)).ravel()[F] < .3).all(1)]


@functools.lru_cache(maxsize=8)
def _legs(name, feet=True):
    """For cloth that hangs across both legs: about one skin vertex per 35 mm of hips and legs, their tree on a reference body, and the height of the crotch."""
    b, ids, R = model.base(), skin()[1], library.bodies()[name].astype(np.float64)
    low = np.array([i for i, n in enumerate(b.deform_names) if any(k in n for k in ("hips", "leg", "spine") + (("foot", "toe") if feet else ()))])
    ids = ids[(np.asarray(b.weights[ids][:, low].sum(1)).ravel() > .9) & (R[ids, 1] < 1.15)]
    c = np.floor(b.V[ids] / .035).astype(np.int64)
    ids = ids[np.sort(np.unique(c @ np.array([1, 4096, 4096 * 4096]), return_index=True)[1])]
    P = R[skin()[1]]
    return ids, cKDTree(R[ids]), P[(np.abs(P[:, 0]) < .004) & (P[:, 1] > .5), 1].min()


def _round(P, c):
    """Do these points go all the way round an axis (x, z)?"""
    a = np.sort(np.arctan2(P[:, 2] - c[1], P[:, 0] - c[0]))
    return len(a) > 3 and max(np.diff(a).max(), a[0] + 2 * np.pi - a[-1]) < 2


@functools.lru_cache(maxsize=4)
def _arms(name):
    """About one skin vertex per 15 mm of arms and palms, and their tree on a reference body."""
    b, R = model.base(), library.bodies()[name].astype(np.float64)
    j = [i for i, n in enumerate(b.deform_names) if n.split("_", 1)[-1].startswith(("arm", "elbow", "hand"))]
    ids = _coarse()[np.asarray(b.weights[_coarse()][:, j].sum(1)).ravel() > .9]
    return ids, cKDTree(R[ids])


def on_arm(item):
    """(0 .. 1 per point, 1 = cloth of a wide sleeve; share by which it must follow the arm alone). Along the cloth its way leads to an arm sooner than to the middle of the body.
    Held out to the sides, the corner of such a sleeve touches the hip, far from the arm it hangs on."""
    if "_on_arm" not in item.__dict__:
        out = only = np.zeros(len(item.V))
        if item.id in sleeves.WIDE:
            b, V = model.base(), item.V.astype(np.float64)
            tri, bary, dist, _ = _ref(item.info.get("ref", "template"))[0].closest(V)
            j = [i for i, n in enumerate(b.deform_names) if any(k in n for k in ("arm", "elbow", "hand", "index", "middle", "ring", "pinky", "thumb"))]
            share = np.einsum("nk,nk->n", np.asarray(b.weights[:, j].sum(1)).ravel()[_ref(item.info.get("ref", "template"))[0].T[tri]], bary)
            e, _ = geom.unique_edges(item.F)
            e = np.concatenate([e, cKDTree(V).query_pairs(.004, output_type="ndarray")])  # hems and linings that are pieces of their own
            G = sp.csr_matrix((np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1) + 1e-6, (e[:, 0], e[:, 1])), shape=(len(V),) * 2)
            way = lambda k: sp.csgraph.dijkstra(G, directed=False, indices=np.nonzero(k)[0], min_only=True)
            q = np.clip(np.nan_to_num(np.minimum(way(np.abs(V[:, 0]) < .09), 99) - np.minimum(way((share > .9) & (dist < .05)), 99)) / .10, 0, 1)  # 99: a knot that touches nothing
            out = q * q * (3 - 2 * q)
            only = out * np.maximum(np.clip((dist - .03) / .04, 0, 1), 1 - share)
        item.__dict__["_on_arm"] = out, only
    return item.__dict__["_on_arm"]


def across(item):
    """0 .. 1 per point: cloth that hangs across both legs there (skirts, dresses, tails of coats) and not round one of them."""
    if "_across" not in item.__dict__:
        V, F, (legs, _, crotch) = item.V.astype(np.float64), item.F, _legs(item.info.get("ref", "template"))
        y, R = V[F][:, :, 1], item.ref[legs].astype(np.float64)

        def axis(side, h):
            q = R[(R[:, 0] * side > 0) & (np.abs(R[:, 1] - h) < .05)]
            return .5 * (q.min(0) + q.max(0))[[0, 2]] if len(q) else np.zeros(2)

        lo, hi, on, tube = y.min(1), y.max(1), np.zeros(200, bool), np.zeros(200, bool)
        for i in range(max(int(lo.min() / .01), 0), min(int((crotch + .05) / .01) + 1, 200), 2):
            q = F[(lo <= (i + 1) * .01) & (hi >= (i + 1) * .01)]
            if len(q):  # a ring round both legs, or a piece of one
                ids, q = np.unique(q, return_inverse=True)
                n, lab = geom.connected_components(len(ids), q.reshape(-1, F.shape[1]))
                a, b = np.zeros(n), np.zeros(n)
                np.minimum.at(a, lab, V[ids, 0]), np.maximum.at(b, lab, V[ids, 0])
                on[i:i + 2] = ((a < -.05) & (b > .05)).any()
                tube[i:i + 2] = any(_round(V[ids[lab == k]], axis(np.sign(a[k] + b[k]), (i + 1) * .01)) for k in np.nonzero(((a > -.05) | (b < .05)) & (b - a > .07))[0])
        low = int(np.argmax(on)) if on.any() else 0
        whole = bool(on.any()) and (low * .01 < crotch - .15 or not tube[:low].any())  # no legs below it
        if whole:
            on[:low] = True  # fringes and loose panels of the hem
        f = np.clip((crotch + .05 - V[:, 1]) / .14, 0, 1)
        m = f * f * (3 - 2 * f) * on[np.clip((V[:, 1] / .01).astype(int), 0, 199)] * (1 - on_arm(item)[0])
        item.__dict__["_across"] = m, whole and (m > .5).mean() > .01
    return item.__dict__["_across"][0]


def skirt(item):
    """True for what hangs across both legs without legs of its own."""
    across(item)
    return bool(item.__dict__["_across"][1])


@functools.lru_cache(maxsize=4)
def _ref(name):
    R = library.bodies()[name].astype(np.float64)
    F, _ = skin()
    return geom.Surface(R, F), cKDTree(R[_coarse()]), geom.vertex_normals(R, F)


def smoother(nv, F):
    """Row-normalised neighbour average."""
    A = geom.adjacency(nv, F)
    return (sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A).tocsr()


def links(item):
    """`smoother` of a garment's own faces, made once."""
    if "_links" not in item.__dict__:
        item.__dict__["_links"] = smoother(len(item.V), item.F)
    return item.__dict__["_links"]


@functools.lru_cache(maxsize=48)
def _bind(id, stamp):
    return make_bind(library.item(id))


def bind(item):
    """Sparse (garment points x base vertices), rows sum to 1: the skin each point follows."""
    f = item.folder / "mesh.npz"
    return _bind(item.id, f.stat().st_mtime) if item.folder.parent == library.ITEMS else make_bind(item)


def make_bind(item, limbs=True):
    b = model.base()
    surf, tree, _ = _ref(item.info.get("ref", "template"))
    V = item.V.astype(np.float64)
    tri, bary, dist, _ = surf.closest(V)
    near = geom.transfer_matrix(tri, bary, surf.T, b.nv).tocsr()
    far = np.clip((dist - .006) / .02, 0, 1)
    far = far * far * (3 - 2 * far)
    if item.moves in ("rigid", "parts"):
        far = np.ones(len(V))
    d, j = tree.query(V, k=32)
    s = np.clip(d[:, :1] * .5, .014, .08)
    w = np.exp(-.5 * ((d - d[:, :1]) / s) ** 2)
    w /= w.sum(1, keepdims=True)
    wide = sp.csr_matrix((w.ravel(), _coarse()[j].ravel(), np.arange(0, w.size + 1, 32)), shape=(len(V), b.nv))
    T = sp.diags(1 - far) @ near + sp.diags(far) @ wide
    if item.moves == "cloth":  # a skirt that followed the nearest leg would be drawn in between them
        m = across(item)
        low = np.clip((.26 - V[:, 1]) / .12, 0, 1)
        low = low * low * (3 - 2 * low)
        T = sp.diags(1 - m) @ T
        for feet, share in ((True, m * low), (False, m * (1 - low))):  # above the ankles the feet have no say: the turn of their bones would move a long skirt sideways at the shin
            i = np.nonzero(share > 0)[0]
            if len(i):
                ids, legs, _ = _legs(item.info.get("ref", "template"), feet)
                d, j = legs.query(V[i], k=48)
                w = np.exp(-.5 * ((d - d[:, :1]) / np.clip(.055 + .35 * d[:, :1], 0, .13)) ** 2)
                w *= (share[i] / w.sum(1))[:, None]
                T = T + sp.csr_matrix((w.ravel(), (np.repeat(i, 48), ids[j].ravel())), shape=(len(V), b.nv))
        a = on_arm(item)[1]
        i = np.nonzero(a > 0)[0]
        if len(i):
            ids, arms = _arms(item.info.get("ref", "template"))
            d, j = arms.query(V[i], k=32)
            w = np.exp(-.5 * ((d - d[:, :1]) / np.clip(d[:, :1] * .5, .014, .08)) ** 2)
            w *= (a[i] / w.sum(1))[:, None]
            T = sp.diags(1 - a) @ T + sp.csr_matrix((w.ravel(), (np.repeat(i, 32), ids[j].ravel())), shape=(len(V), b.nv))
    # solid pieces move as one
    lab, stiff = item.solids
    n = lab.max() + 1
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    np.minimum.at(lo, lab, V), np.maximum.at(hi, lab, V)
    solid = (np.linalg.norm(hi - lo, axis=1) < SMALL) | stiff if item.moves != "parts" else np.ones(n, bool)
    for i in strings.ends(item):
        solid[lab[i]] = False
    T = strings.tie(item, T)
    if solid.any() and n > 1 or item.moves == "parts":
        use = np.ones(len(V))
        for i in np.nonzero(stiff)[0]:  # a scabbard hangs on the belt, not on the knee
            q = np.nonzero(lab == i)[0]
            use[q] = dist[q] <= np.quantile(dist[q], .1) + 1e-6
        cnt = np.bincount(lab, use, minlength=n)
        G = sp.csr_matrix((use / cnt[lab], (lab, np.arange(len(V)))), shape=(n, len(V)))
        mean = (G @ T).tocsr()
        mean.data[mean.data < 1e-4] = 0
        mean.eliminate_zeros()
        m = np.nonzero(solid[lab])[0]  # only these rows: a whole dress following the mean of all its points would take gigabytes
        T = sp.diags((~solid[lab]).astype(float)) @ T + sp.csr_matrix((np.ones(len(m)), (m, lab[m])), shape=(len(V), n)) @ mean
    T = T.tocsr()
    T.data[T.data < 1e-4] = 0
    T.eliminate_zeros()
    return (sp.diags(1 / np.asarray(T.sum(1)).ravel()) @ T).tocsr().astype(np.float32)


def stiffen(m, item, keep):
    """Plates do not bend: all points of one get the same share of the bones. mesh "plate": number of the plate per point (0 = bends), item.json "ride": bones chosen by hand for plate 1, 2, ..."""
    g = np.asarray(item.mesh["plate"])[keep].astype(int)
    n, names = int(g.max(initial=0)), model.base().deform_names
    if not n:
        return
    x, rides = item.V[keep][:, 0], item.info.get("ride", ())
    for i in range(n):  # a left and a right plate with one number: the mean of both arms would hold them in the air
        k = g == i + 1
        if k.any() and not (i < len(rides) and rides[i]) and np.abs(x[k]).min() > .015 and x[k].min() < 0 < x[k].max():
            n += 1
            g[k & (x < 0)] = n
    q = np.nonzero(g)[0]
    pick = sp.csr_matrix((1 / np.bincount(g, minlength=n + 1)[g[q]], (g[q] - 1, q)), shape=(n, len(g)))
    mean = (pick @ m.W).tolil()
    for i, ride in enumerate(rides[:n]):
        if ride:
            old = np.asarray(mean[i].todense()).ravel()
            mean[i] = 0
            for k, w in ride.items():
                on = [j for j, name in enumerate(names) if name.startswith(k[:-1])] if k.endswith("*") else [names.index(k)]  # "left_knee*": the shin with its twist bones, as below the plate
                part = old[on] + 1e-6
                for j, share in zip(on, part / part.sum()):
                    mean[i, j] = share * w / sum(ride.values())
    put = sp.csr_matrix((np.ones(len(q)), (q, g[q] - 1)), shape=(len(g), n))
    W = (sp.diags((g == 0).astype(float)) @ m.W + put @ mean.tocsr()).tocsr().astype(np.float32)
    W.data[W.data < 1e-3] = 0
    W.eliminate_zeros()
    m.W = (sp.diags(1 / np.maximum(np.asarray(W.sum(1)).ravel(), 1e-9)) @ W).tocsr().astype(np.float32)


def carry(item, V, T=None):
    """The item's points on a body with skin points V (nv, 3), before any pushing."""
    if item.info.get("hand"):
        from . import hold

        return hold.put(item, V)
    T = bind(item) if T is None else T
    X = item.V + T @ (V - item.ref)
    if item.moves == "rigid":  # keep the shape: one stretch per axis and a shift
        P = item.V.astype(np.float64)
        out = np.empty_like(P)
        for a in range(3):
            p, x = P[:, a], X[:, a].astype(np.float64)
            k = np.clip(((p - p.mean()) @ (x - x.mean())) / max(((p - p.mean()) ** 2).sum(), 1e-12), .8, 1.3)
            out[:, a] = (p - p.mean()) * k + x.mean()
        X = out
    return np.asarray(X, np.float64)


def settle(X, F, walls, rounds=4, spread=24, solid=None, A=None, only=None):
    """Move points out of the walls. walls: list of (Surface, point normals of that surface, gap in metres or per point, reach[, rims of that surface]).

    The push fades into the neighbourhood, so no dents appear. solid: labels of pieces that must move as one. only: look at these points alone."""
    X = np.array(X, np.float64)
    A = smoother(len(X), F) if A is None else A
    for r in range(rounds):
        need, dirs = np.zeros(len(X)), np.zeros((len(X), 3))
        for S, N, gap, reach, *rim in walls:
            Y = X if only is None else X[only]
            tri, bary, dist, pts = S.closest(Y, max_dist=reach)
            ok = tri >= 0
            if not ok.any():
                continue
            n = geom.normalize(np.einsum("nk,nkd->nd", bary, N[S.T[np.maximum(tri, 0)]]))
            h = np.einsum("nd,nd->n", Y - pts, n)
            if rim:  # beside the edge of a garment there is no wall
                ok &= (np.einsum("nk,nk->n", bary, rim[0][S.T[np.maximum(tri, 0)]]) < .6) | (np.abs(h) > .8 * dist)
            q = np.where(ok, (gap if only is None or np.ndim(gap) == 0 else gap[only]) - h, 0)
            if only is None:
                better = q > need
                need[better], dirs[better] = q[better], n[better]
            else:
                better = q > need[only]
                need[only[better]], dirs[only[better]] = q[better], n[better]
        if need.max() < 2e-5:
            break
        need = np.minimum(need, .03)
        u = dirs * need[:, None]
        hard = need > 0
        for _ in range(spread):
            u = .985 * (A @ u)
            c = np.einsum("nd,nd->n", u, dirs)
            u += dirs * (np.maximum(need - c, 0) * hard)[:, None]
        if solid is not None:
            u = solid(u)
        X += u
    return X


def _follow(item):
    """Sewn garments say which point every point follows (`lead`) and which inner folds take the outside along (`pull`)."""
    lead, pull = np.asarray(item.mesh["lead"]), np.nonzero(np.asarray(item.mesh["pull"]).astype(bool))[0]

    def move(u):
        u = u.copy()
        if len(pull):
            to, n = lead[pull], np.linalg.norm(u[pull], axis=1)
            o = np.argsort(n)
            o = o[n[o] > np.linalg.norm(u[to[o]], axis=1)]
            u[to[o]] = u[pull[o]]
        return u[lead]

    return move


def _sewn(item):
    return item.mesh.get("lead") is not None and item.moves == "cloth"


def _lined(item):
    """(points of the lining, the point of the outside each of them lies behind) of a garment that was modelled as two sheets of different cloth, like a cape. None for all others."""
    if "_pair" not in item.__dict__:
        item.__dict__["_pair"] = None
        if item.moves == "cloth" and not _sewn(item) and item.slot not in ("armor", "shoes", "belt") and len(item.regions) > 1:
            from . import coarse

            V, r, used = item.V.astype(np.float64), np.zeros(len(item.V), int), np.zeros(len(item.V), bool)
            r[item.F] = item.region[:, None]
            used[item.F.ravel()] = True
            inside = coarse.sides(item) < 0
            i, o = np.nonzero(used & inside)[0], np.nonzero(used & ~inside)[0]
            if len(i) > .2 * used.sum() and len(o):
                d, j = cKDTree(V[o]).query(V[i], distance_upper_bound=max(2.5 * item.info.get("thickness", .001), .006))
                k = np.isfinite(d)
                i, j = i[k], o[j[k]]
                if len(i) and (r[i] != r[j]).mean() > .5:
                    step = np.bincount(np.abs(i - j)).argmax()
                    if (i - j == step).mean() > .6:  # a copy of the outside, point for point: in a narrow pleat the nearest point is one of the next fold
                        a = np.nonzero(used & (r == np.bincount(r[i]).argmax()))[0]
                        a = a[(a >= step) & used[np.maximum(a - step, 0)]]
                        a = a[(r[a - step] != r[a]) & (np.linalg.norm(V[a] - V[a - step], axis=1) < .02)]
                        i, j = a, a - step
                    item.__dict__["_pair"] = i, j
    return item.__dict__["_pair"]


def solid_mean(item):
    """Function that makes a movement the same for every point of a small solid piece; hems and buttons of sewn garments follow their cloth, a lining and its outside go together."""
    f, pair = _solid_mean(item), _lined(item)
    if pair is None:
        return f
    i, j = pair

    def g(u):
        u = u.copy() if f is None else f(u)
        a = np.linalg.norm(u[i], axis=1)
        o = np.argsort(a)
        o = o[a[o] > np.linalg.norm(u[j[o]], axis=1)]
        u[j[o]] = u[i[o]]  # the one that has to go farthest is written last
        u[i] = u[j]
        return u

    return g


def _solid_mean(item):
    if _sewn(item):
        return _follow(item)
    lab, stiff = item.solids
    n = lab.max() + 1
    V = item.V
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    np.minimum.at(lo, lab, V), np.maximum.at(hi, lab, V)
    small = (np.linalg.norm(hi - lo, axis=1) < SMALL) | stiff
    if item.moves == "parts":
        small[:] = True
    if item.moves == "rigid" or (n == 1 and small[0]):
        return lambda u: np.broadcast_to(u[np.argsort(-np.linalg.norm(u, axis=1))[:max(1, len(u) // 50)]].mean(0) * .5, u.shape).copy()
    if not small.any():
        return None
    m = small[lab]

    def f(u):
        w = np.where(stiff[lab], np.linalg.norm(u, axis=1), 1.0) + 1e-9  # a long thing goes where the few points that touch something have to go
        g = np.stack([np.bincount(lab, w * u[:, k], minlength=n) for k in range(3)], 1) / np.maximum(np.bincount(lab, w, minlength=n), 1e-30)[:, None]
        out = u.copy()
        out[m] = g[lab][m]
        return out

    return f


@dataclasses.dataclass
class Placed:
    """A garment on a body."""

    item: library.Item
    V: np.ndarray
    T: sp.csr_matrix
    layer: float
    options: dict
    hidden: np.ndarray | None = None  # bool per point: covered by other garments
    sink: np.ndarray | None = None  # per point: 0 .. 1 how deep inside such a region it lies, metres to the cloth above it

    @functools.cached_property
    def normals(self):
        return geom.vertex_normals(self.V, self.item.F)

    @functools.cached_property
    def surface(self):
        return geom.Surface(self.V, self.item.F)

    @functools.cached_property
    def soft(self):
        """The surface without stiff things that hang on it and without its small pieces: a belt presses on the shirt below it, the sword does not, nor the chain of a cape. None: nothing but such things."""
        lab, stiff = self.item.solids
        n, V = lab.max() + 1, self.item.V
        lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
        np.minimum.at(lo, lab, V), np.maximum.at(hi, lab, V)
        size = np.linalg.norm(hi - lo, axis=1)
        light = stiff | (size < min(.10, .5 * size.max()))
        if not light.any():
            return self.surface
        k = ~light[lab[self.item.F[:, 0]]]
        return geom.Surface(self.V, self.item.F[k]) if k.any() else None


def folded(item):
    """True for the points of a sewn garment that are turned over (lapels, a collar that lies down): there the outside of the cloth faces the body and one sees its other side."""
    if "_folded" not in item.__dict__:
        ref, b, T = item.info.get("ref", "template"), model.base(), bind(item)
        arm = [i for i, n in enumerate(b.deform_names) if any(k in n for k in ("arm", "hand"))]
        n = geom.vertex_normals(item.V.astype(np.float64), item.F)[np.asarray(item.mesh["lead"])]
        c = np.einsum("nd,nd->n", n, geom.normalize(T @ _ref(ref)[2]))
        item.__dict__["_folded"] = (c < -.3) & (item.V[:, 1] > _legs(ref)[2] + .08) & (np.asarray(T @ np.asarray(b.weights[:, arm].sum(1))).ravel() < .1)  # not in the armpits
    return item.__dict__["_folded"]


def outward(P, body_normals):
    """Normals of a garment, all pointing away from the body (linings and folded hems point inwards by themselves). On its rims: the way the body faces."""
    if _sewn(P.item):  # the outside is known; between the legs, where skin points down, a guess would fail
        n = P.normals[np.asarray(P.item.mesh["lead"])]
        return np.where(folded(P.item)[:, None], -n, n)
    n = P.normals
    o = geom.normalize(P.T @ body_normals)
    c = np.einsum("nd,nd->n", n, o)[:, None]
    return np.where((np.abs(c) < .5) | P.item.border[:, None], o, np.where(c < 0, -n, n))


def rims(P, body_normals):
    """1.0 at the points of a garment that lie on open edges or on the round of a folded hem: only what is beside the garment is closest to them."""
    if _sewn(P.item):
        return ((np.abs(np.einsum("nd,nd->n", P.normals, P.normals[np.asarray(P.item.mesh["lead"])])) < .5) | P.item.border).astype(np.float64)
    m = np.abs(np.einsum("nd,nd->n", P.normals, geom.normalize(P.T @ body_normals))) < .5
    m |= P.item.border
    return m.astype(np.float64)


def under(P, N, S):
    """`covered`, also for points that have come through the cloth by up to 12 mm."""
    c, d = covered(P, N, S)
    i = np.nonzero(~c)[0]
    if len(i):
        c[i], d[i] = covered(np.asarray(P)[i], np.asarray(N)[i], S, back=.012)
    return c, d


def covered(P, N, S, tilt=50, back=.004):
    """True where cloth of surface S (from `merged`) hides a point from every direction, close to it. Second result: how far away it is straight outwards (metres, down to -back where the point has already come through)."""
    N = geom.normalize(np.asarray(N, np.float64))
    a = np.where(np.abs(N[:, 1:2]) < .8, np.array([[0, 1.0, 0]]), np.array([[1.0, 0, 0]]))
    t = geom.normalize(np.cross(a, N))
    s = np.cross(N, t)
    c, k = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    out, far = np.ones(len(P), bool), np.full(len(P), 1.0)
    for d, r in ((N, 1), (c * N + k * t, 1 / c), (c * N - k * t, 1 / c), (c * N + k * s, 1 / c), (c * N - k * s, 1 / c)):
        i = np.nonzero(out)[0]
        if not len(i):
            break
        dist, tri = S.raycast(np.asarray(P, np.float64)[i] - N[i] * back, d[i], 1e-6, S.reach.max() * r + back)
        out[i[(tri < 0) | (dist > S.reach[S.T[np.maximum(tri, 0), 0]] * r + back)]] = False
        if d is N:
            far = np.where(tri < 0, 1.0, dist - back)
    return out, far


def eyes(over, V, N):
    """0 .. 1 per base vertex: from how much of the space around somebody this spot of the skin can be seen past the garments `over`. Nobody looks up a hem from the floor."""
    F, ids = skin()
    c, P = _coarse(), np.concatenate([p.V for p in over])
    S = geom.Surface(np.concatenate([P, V]), np.concatenate([over_faces(over), F + len(P)]))
    k = np.arange(80) + .5
    a, y = k * np.pi * (3 - 5 ** .5), 1 - k / 80 * 1.5
    r = np.sqrt(1 - y * y)
    D = np.stack([r * np.cos(a), y, r * np.sin(a)], 1)
    i, j = np.nonzero(N[c] @ D.T > .08)
    free = S.raycast(V[c[i]] + N[c[i]] * .003, D[j], 1e-6, 1.5)[1] < 0
    see = np.zeros(model.base().nv)
    see[ids] = (np.bincount(i, free, len(c)) / np.maximum(np.bincount(i, minlength=len(c)), 1))[cKDTree(V[c]).query(V[ids], k=3)[1]].max(1)
    return see


def unseen(P, over, N, out, A, S, see):
    """True for the points of garment P whose place on the body no eye can see past the garments worn over it, wherever it stands: the shirt in the armpit of a coat. The
    place on the skin is asked and not the cloth itself, because the folds in an armpit point anywhere and are the first to come through a sleeve. One garment that is open in front hides nothing there. S: `merged` of over, see: `eyes` of over."""
    see = np.asarray(P.T @ see).ravel()
    closed = see < .015
    i = np.nonzero((see < .16) & ~closed)[0]  # there an eye gets in at the neck or between the fronts: only what has come through the cloth goes
    t, d = S.raycast(P.V[i], -out[i], 1e-6, .03)[::-1]
    k = (t >= 0) & (S.raycast(P.V[i], out[i], 1e-6, .1)[1] < 0)
    rim = np.concatenate([rims(p, N) for p in over])
    k &= rim[S.T[np.maximum(t, 0)]].max(1) < .5
    came = np.zeros(len(see))
    came[i[k]] = 1
    for _ in range(3):  # and its neighbours, the arms are not always held like this
        came = np.maximum(came, (A @ came > .05) * (see < .16))
    return closed | (came > 0)


def over_faces(placed):
    """Faces of several garments, counted through as `merged` counts their points."""
    k = np.cumsum([0] + [len(p.V) for p in placed])
    return np.concatenate([geom.as_quads(p.item.F) + k[i] for i, p in enumerate(placed)])


def reach(item):
    """How far in front of the skin cloth still counts as hiding it: shoes and trouser legs are closed all round, skirts and coats are open below."""
    if item.slot == "shoes":
        return .12
    return .035 if skirt(item) else .3 if item.slot in ("bottom", "one_piece", "legwear", "underwear_bottom") else .045


def shrink(mask, A, rings=1):
    """Take the outermost rings of points away from a mask."""
    m = np.asarray(mask, bool).copy()
    for _ in range(rings):
        m &= (A @ (~m).astype(np.float32)) < 1e-6
    return m


def inside(mask, A, rings=3):
    """0 .. 1: 0 outside a region of points, rising to 1 a few rings from its edge."""
    m = np.asarray(mask, np.float64)
    k = m.copy()
    for _ in range(rings):
        k = m * (A @ k)
    return k


@functools.lru_cache(maxsize=1)
def _thin():
    """0 .. 1 per base vertex: fingers and toes, which are too thin to be made thinner."""
    b = model.base()
    j = [i for i, n in enumerate(b.deform_names) if any(k in n for k in ("index", "middle", "ring", "pinky", "thumb", "toe"))]
    return np.clip(np.asarray(b.weights[:, j].sum(1)).ravel() * 1.5, 0, 1)


@functools.lru_cache(maxsize=1)
def _skin_smoother():
    F, _ = skin()
    return smoother(model.base().nv, F)


@functools.lru_cache(maxsize=1)
def arm_share():
    """0 .. 1 per base vertex: how far it follows the upper arm."""
    b = model.base()
    return np.asarray(b.weights[:, [i for i, n in enumerate(b.deform_names) if n.split("_", 1)[-1].startswith("arm")]].sum(1)).ravel()


def sleeveless(item):
    """No cloth of this garment follows a forearm: the armhole of a dress hangs beside a long glove, it does not lie on it."""
    if "_sleeveless" not in item.__dict__:
        b = model.base()
        w = np.asarray(b.weights[:, [i for i, n in enumerate(b.deform_names) if n.split("_", 1)[-1].startswith(("elbow", "hand"))]].sum(1)).ravel()
        item.__dict__["_sleeveless"] = bool(np.asarray(bind(item) @ w).max(initial=0) < .5)
    return item.__dict__["_sleeveless"]


@functools.lru_cache(maxsize=1)
def _pits():
    """bool per base vertex: around the armpits, where arm and trunk share the skin."""
    b, ids = model.base(), skin()[1]
    w, J, names = arm_share(), np.asarray(b.joints, np.float64), list(b.joint_names)
    out = np.zeros(b.nv, bool)
    out[ids] = (w[ids] > .05) & (w[ids] < .97) & (b.V[ids, 1] < J[names.index("left_arm"), 1])
    return out


def merged(placed):
    """All garments as one surface. `reach` (per point): see there."""
    P, T, k = [], [], 0
    for p in placed:
        P.append(p.V), T.append(p.item.F + k)
        k += len(p.V)
    S = geom.Surface(np.concatenate(P), np.concatenate(T))
    S.reach = np.repeat([reach(p.item) for p in placed], [len(p.V) for p in placed])
    return S


SOFT = {"underwear_bottom", "underwear_top", "legwear", "socks", "bottom", "top", "one_piece", "neckwear", "mid", "gloves", "outer"}  # slots that give way under what is worn over them


def at_foot(ch, X):
    """0 .. 1 per point: the foot of a boot keeps its shape, only the shaft gives way inside a trouser leg."""
    J, names = np.asarray(ch.shape.J, np.float64), list(model.base().joint_names)
    return 1 - np.clip((X[:, 1] - J[[names.index("left_foot"), names.index("right_foot")], 1].max() - .02) / .05, 0, 1)


def at_neck(ch, X):
    """0 .. 1 per point: the collar of a shirt keeps its shape, the jacket lies around it and not the other way round."""
    b = model.base()
    J = np.asarray(ch.shape.J, np.float64)
    n = [i for i, k in enumerate(b.joint_names) if k.startswith("neck")]
    if not n:
        return np.zeros(len(X))
    c = J[n[0]]
    f = np.clip((X[:, 1] - c[1] + .015) / .03, 0, 1)
    r = np.clip((.115 - np.hypot(X[:, 0] - c[0], X[:, 2] - c[2])) / .025, 0, 1)
    return f * r


def squeeze(q, over, S, N, walls, keep=None):
    """Press a soft garment (Placed q) flat where the one worn over it lies closer to the body, as real cloth does. walls: what q must stay outside of."""
    top = over.soft
    if top is None:
        return
    A, solid, n_over, rim = links(q.item), solid_mean(q.item), outward(over, N), rims(over, N)
    free = 1.0 if keep is None else 1 - keep
    clear = .0008 + .5 * q.item.info.get("thickness", .001) + .5 * over.item.info.get("thickness", .001)
    X, moved = q.V.copy(), False
    for r in range(6):
        near = np.nonzero(np.all((X > over.V.min(0) - .09) & (X < over.V.max(0) + .09), axis=1))[0] if r == 0 else near[touched]
        if not len(near):
            break
        tri, bary, dist, pts = top.closest(X[near], max_dist=.075 if over.item.slot == "shoes" else .09)  # a T-shirt hangs up to 7 cm in front of the hem band of a hoodie
        n = geom.normalize(np.einsum("nk,nkd->nd", bary, n_over[top.T[np.maximum(tri, 0)]]))
        h = np.einsum("nd,nd->n", X[near] - pts, n)
        ok = (tri >= 0) & ((np.einsum("nk,nk->n", bary, rim[top.T[np.maximum(tri, 0)]]) < .6) | (np.abs(h) > .8 * dist))
        want = np.where(ok, np.clip(h + clear, 0, .09), 0) * (1.0 if keep is None else free[near])
        i = np.nonzero(want > 0)[0]
        for W, WN, gap, *_ in walls if len(i) else ():  # no further than there is room: what is pressed into the body only comes out again beside it
            t, b, _, at = W.closest(X[near[i]], max_dist=.1)
            m = geom.normalize(np.einsum("nk,nkd->nd", b, WN[W.T[np.maximum(t, 0)]]))
            room = np.maximum(np.einsum("nd,nd->n", X[near[i]] - at, m) - gap, 0) / np.clip(np.einsum("nd,nd->n", m, n[i]), .3, 1)
            want[i] = np.where(t >= 0, np.minimum(want[i], room + 1e-4), want[i])
        if want.max() < 1.5e-4:
            break
        touched = ok & (h > -.02)
        need, dirs = np.zeros(len(X)), np.zeros((len(X), 3))
        need[near], dirs[near] = want, n
        n, u, hard = dirs, -dirs * need[:, None], need > 0
        for _ in range(12):
            u = .97 * (A @ u)
            u -= n * (np.maximum(need + np.einsum("nd,nd->n", u, n), 0) * hard)[:, None]
        u = u if solid is None else solid(u)
        X, moved = settle(X + u, q.item.F, walls, rounds=2, A=A, solid=solid, only=np.nonzero(np.einsum("nd,nd->n", u, u) > 1e-10)[0]), True
    if moved:
        from . import coarse

        q.V = X
        q.__dict__.pop("normals", None)
        q.V = coarse.in_order(q.item, X, outward(q, N))
        for k in ("normals", "surface", "soft"):
            q.__dict__.pop(k, None)


def felt(ch):
    """The skin as clothes feel it: points, surface, normals. Shoes and socks bridge the toes, so the gaps between them are closed here."""
    from .. import nails

    F, _ = skin()
    V = ch.cached("felt_points", lambda: nails.worn_points(ch), id(ch.shape))
    return V, ch.cached("felt_surface", lambda: geom.Surface(V, F), id(ch.shape)), ch.cached("felt_normals", lambda: geom.vertex_normals(V, F), id(ch.shape))


def standing(ch):
    """The same skin in the pose people stand in: matrices of the bones, surface, normals. Clothes are fitted with the legs apart; here the legs are together."""
    from .. import poses

    def make():
        J, V = ch.shape.J, felt(ch)[0]
        rot = poses.pose(dict(ch.values) | {"pose.name": "relaxed", "pose.mirror": False}, J, ch.shape.V)
        M = np.asarray(model.pose_transforms(J, rot, root=rot.root)[1], np.float64)
        P = _turned(V, model.base().weights, M)[0]
        return M, geom.Surface(P, _no_arms()), geom.vertex_normals(P, skin()[0])  # arms hang through the sides of a coat: they must not push it, nor its sleeves off the hips

    return ch.cached("standing", make, id(ch.shape))


def _turned(X, W, M):
    """Points moved by bones, and the turn (n, 3, 3) each of them got."""
    A = (W @ M.reshape(len(M), 16)).reshape(-1, 4, 4)
    return np.einsum("nij,nj->ni", A[:, :3, :3], X) + A[:, :3, 3], A[:, :3, :3]


def room_inside(item):
    """Metres of air a loose skirt keeps to the legs, per point: half of what it had on the body it was made on, at most 15 mm; a wide robe everywhere 14 mm. Light versions with few triangles would cut a calf that the cloth just touches."""
    if "_room" not in item.__dict__:
        d = _ref(item.info.get("ref", "template"))[0].closest(item.V.astype(np.float64))[2]
        A = links(item)
        for _ in range(8):
            d = A @ d
        m = across(item) > .5
        wide = np.clip((np.median(d[m]) - .025) / .03, 0, 1) if m.any() else 0
        item.__dict__["_room"] = np.maximum(np.clip(.5 * d - .002, 0, .015), .014 * wide)
    return item.__dict__["_room"]


def bridge(P, m, keep=.25):
    """Behind the legs cloth spans from one to the other. Skirts sewn on somebody who stands with the legs apart have a groove there: it is filled up to `keep` of its depth, small folds stay. P: points of a standing person."""
    on = m > .02
    lo, hi = P[on, 1].min(), P[on, 1].max()
    c = .5 * (np.quantile(P[on, 2], .02) + np.quantile(P[on, 2], .98))
    ny, nx = int((hi - lo) / .02) + 1, 61
    back = on & (P[:, 2] < c) & (np.abs(P[:, 0]) < .3)
    if back.sum() < 50 or ny < 3:
        return P
    fy, fx = (P[:, 1] - lo) / .02, (P[:, 0] + .305) / .01
    Z = np.full((ny + 1, nx), np.inf)
    np.minimum.at(Z, (np.clip(fy[back] + .5, 0, ny).astype(int), np.clip(fx[back], 0, nx - 1).astype(int)), P[back, 2])
    D = np.zeros_like(Z)
    x = np.arange(nx)
    for r in range(ny + 1):
        k = np.nonzero(np.isfinite(Z[r]))[0]
        if len(k) < 8:
            continue
        h = []
        for i in k:  # the line a tight thread would take
            while len(h) > 1 and (Z[r, h[-1]] - Z[r, h[-2]]) * (i - h[-2]) >= (Z[r, i] - Z[r, h[-2]]) * (h[-1] - h[-2]):
                h.pop()
            h.append(i)
        D[r] = np.where((x >= k[0]) & (x <= k[-1]), np.interp(x, k, Z[r, k]) - np.interp(x, h, Z[r, h]), 0)
    from scipy.ndimage import gaussian_filter, map_coordinates

    D = gaussian_filter(D, (1.5, 2.5), mode="nearest") * np.exp(-((x - 30) / 11.0) ** 4)  # only between the legs
    top = gaussian_filter(np.where(np.isfinite(Z), Z, c), 1, mode="nearest")
    at = np.stack([np.clip(fy, 0, ny), np.clip(fx - .5, 0, nx - 1)])
    d, z = (map_coordinates(q, at, order=1, mode="nearest") for q in (D, top))
    near = np.clip(1 - (P[:, 2] - z - .03) / .05, 0, 1) * (P[:, 2] < c)  # not the front, not what hangs inside
    P = P.copy()
    P[:, 2] -= (1 - keep) * np.maximum(d - .008, 0) * near * m
    return P


def over_skirt(X, S, room=.004, most=.25, turn=72, tall=.02):
    """An apron, a cardigan or a coat lies on the skirt under it. A wide skirt stands much further off the legs than `settle` looks, so everything over it is taken outwards, seen from the middle of the skirt.
    The way depends on the side and the height alone: folds, hems and bows keep their shape. S: surface of the skirt."""
    from scipy.ndimage import gaussian_filter, maximum_filter

    V = S.V[np.unique(S.T)]
    lo, hi = float(V[:, 1].min()), float(V[:, 1].max())
    k = np.nonzero((X[:, 1] > lo - .02) & (X[:, 1] < hi + .02))[0]
    if not len(k) or hi - lo < .1:
        return X
    at = np.linspace(lo, hi, 16)
    mid = np.array([.5 * (p.min(0) + p.max(0)) for p in (V[np.argsort(np.abs(V[:, 1] - y))[:max(len(V) // 12, 24)]][:, [0, 2]] for y in at)])
    c = np.stack([np.interp(X[k, 1], at, mid[:, i]) for i in (0, 1)], 1)
    d = X[k][:, [0, 2]] - c
    r = np.linalg.norm(d, axis=1)
    d = d / np.maximum(r, 1e-6)[:, None]
    far = float(np.linalg.norm(V[:, [0, 2]] - mid.mean(0), axis=1).max()) + .3
    O = np.stack([c[:, 0] + d[:, 0] * far, X[k, 1], c[:, 1] + d[:, 1] * far], 1)
    t, hit = S.raycast(O, np.stack([-d[:, 0], 0 * r, -d[:, 1]], 1), 1e-6, far)
    need = np.where((hit >= 0) & (r > .03), np.clip(far - t + room - r, 0, most), 0)
    if need.max() < 5e-4:
        return X
    a = np.arctan2(d[:, 0], d[:, 1]) / (2 * np.pi) % 1 * turn
    h = (X[k, 1] - lo) / tall + 2
    G = np.zeros((int((hi - lo) / tall) + 6, turn))
    np.maximum.at(G, (np.clip(h, 0, len(G) - 1).astype(int), a.astype(int) % turn), need)
    M = maximum_filter(G, (5, 3), mode=("nearest", "wrap"))
    M = np.maximum(gaussian_filter(M, (1.5, 1.2), mode=("nearest", "wrap")), G)
    i0, j0 = np.clip(h - .5, 0, len(G) - 1.001), a - .5
    i, j = i0.astype(int), np.floor(j0).astype(int)
    u, v = i0 - i, j0 - j
    way = (1 - u) * ((1 - v) * M[i, j % turn] + v * M[i, (j + 1) % turn]) + u * ((1 - v) * M[i + 1, j % turn] + v * M[i + 1, (j + 1) % turn])
    X = np.array(X, np.float64)
    X[k, 0] += d[:, 0] * way
    X[k, 2] += d[:, 1] * way
    return X


@functools.lru_cache(maxsize=1)
def _arm_share():
    b = model.base()
    j = [i for i, n in enumerate(b.deform_names) if any(k in n for k in ("arm", "elbow", "hand", "index", "middle", "ring", "pinky", "thumb"))]
    return np.asarray(b.weights[:, j].sum(1)).ravel()


def _over_skirts(item, X, under, turned=None):
    if item.moves != "cloth" or item.slot not in ("outer", "mid", "top"):
        return X
    for q in under:
        if q.item.slot in ("bottom", "one_piece") and skirt(q.item):
            T = q.surface.T
            if q.item.slot == "one_piece":  # the arms are held out here: their sleeves are not in the way
                T = T[(np.maximum(q.T @ _arm_share(), on_arm(q.item)[0]) < .3)[T].all(1)]
            if len(T):
                X = over_skirt(X, geom.Surface(q.V if turned is None else turned(q), T), .004 + q.item.info.get("thickness", .001) + item.info.get("thickness", .001))
    return X


def swing(ch, item, T, X, gap, under, wall):
    """Skirts and coats must not touch the legs of a standing person either: settle them once more in that pose and take the change back."""
    if not skirt(item):
        return X
    m = across(item)
    w = model.base().weights
    M, S, N = standing(ch)
    P, A = _turned(X, T @ w, M)
    gap = gap + room_inside(item) * m
    walls = [(S, N, gap, .08)] + [wall(Placed(q.item, _turned(q.V, q.T @ w, M)[0], q.T, q.layer, q.options), item, N) for q in under if q.item.slot in ("bottom", "legwear", "shoes", "one_piece")]
    Q = _over_skirts(item, bridge(bridge(bridge(P, m), m), m), under, lambda q: _turned(q.V, q.T @ w, M)[0])
    Q = settle(Q, item.F, walls, rounds=6, spread=40, solid=solid_mean(item), A=links(item), only=np.nonzero(m > .02)[0])
    return X + np.linalg.solve(A, (Q - P)[..., None])[..., 0] * m[:, None]


def bones(p):
    """How much every point of a worn garment follows every bone, plates as wholes."""
    if "bones" not in p.__dict__:
        p.bones = (p.T @ model.base().weights).tocsr()
        if p.item.mesh.get("plate") is not None:
            class M:
                W = p.bones
            stiffen(M, p.item, np.arange(len(p.V)))
            p.bones = M.W
    return p.bones


def coarse_sheets(p, N):
    from . import coarse

    return coarse.sheets(p, outward(p, N))[1]


UNDER_CAPE = ("armor", "outer", "mid", "top", "one_piece", "belt", "gloves")


def hung(ch, p, X, below, push):
    """A cape is laid on somebody who holds the arms out. When they hang, elbows and plates come through its sides and its back: it is laid over them once more in the pose people stand in, and the
    change is taken back. below: [(garment, surface, outward normals)]; push(points, surface, normals, turn of every point) moves the points."""
    M = standing(ch)[0]
    P, A = _turned(X, bones(p), M)
    Q = P
    for q, S, N in below:
        if q.layer < p.layer and q.item.slot in UNDER_CAPE and len(S.T):
            Y, B = _turned(np.asarray(S.V, np.float64), bones(q), M)
            Q = push(Q, geom.Surface(Y, S.T), geom.normalize(np.einsum("nij,nj->ni", B, N)), A)
    return X if Q is P else X + np.linalg.solve(A, (Q - P)[..., None])[..., 0]


def line(item, X, F, o, far):
    """The lining of a cape is laid behind its outside anew, `far` metres deep: point by point pushed about, it came out in the folds at the sides. F: faces of this tier, o: outward normals of the points."""
    pair = _lined(item) if item.slot == "back" else None
    if pair is None or not len(F):
        return X
    i, j = pair
    side = np.zeros(len(X), bool)
    side[i] = True
    out = F[~side[F].any(1)]
    if not len(out):
        return X
    N = geom.vertex_normals(X, out)
    N = N * np.where(np.einsum("nd,nd->n", N, o) < 0, -1.0, 1.0)[:, None] if np.einsum("nd,nd->n", N, o).sum() < 0 else N
    on = np.zeros(len(X), bool)
    on[out] = True
    k = on[j]
    X = np.array(X, np.float64)
    X[i[k]] = X[j[k]] - N[j[k]] * far
    return X


def one_way(item, T):
    """The lining of a cape is tied to the same places as the outside before it, or one comes through the other as soon as an arm moves."""
    pair = _lined(item)
    if pair is None:
        return T
    if "_one_way" not in item.__dict__:
        to = np.arange(len(item.V))
        to[pair[0]] = pair[1]
        item.__dict__["_one_way"] = T[to]
    return item.__dict__["_one_way"]


LIES_ON = ("necklace", "earrings", "ring", "piercing", "bracelet", "watch")  # jewellery lies on cloth, it does not press it: a chain once lifted the shoulder cloth of a sari to the chin


def showing(q, out, N):
    """The surface of a garment as a wall for what is worn over it: without what is tucked into the skirt or the trousers (the tail of a blouse hangs in folds inside a wide skirt, an apron over the skirt knows
    nothing of it) and without folds that lie turned over: they face the body and would push the wrong way. N: outward normals of the skin."""
    if q.item.moves != "cloth" or q.item.slot not in ("top", "mid", "underwear_top", "outer") or skirt(q.item):
        return q.surface
    over = [r for r in out if r.item.slot == "bottom" and r.layer > q.layer and r.item.moves == "cloth"] if q.item.slot != "outer" else []
    if not over and not _sewn(q.item):
        return q.surface
    key = tuple(id(r) for r in over) + (id(q.V),)
    if q.__dict__.get("_shows", (None,))[0] != key:
        V, seen = np.asarray(q.V, np.float64), np.ones(len(q.V), bool)
        for r in over:
            R = np.asarray(r.V, np.float64)[np.unique(r.item.F)]
            R = R[R[:, 1] > R[:, 1].max() - .22]
            c = .5 * (R[:, [0, 2]].min(0) + R[:, [0, 2]].max(0))
            turn = lambda P: (np.arctan2(P[:, 0] - c[0], P[:, 2] - c[1]) / (2 * np.pi) % 1) * 48
            edge = np.full(48, -np.inf)
            np.maximum.at(edge, turn(R).astype(int) % 48, R[:, 1])
            k = np.nonzero(np.isfinite(edge))[0]
            if len(k) < 24:
                continue
            edge = np.interp(np.arange(48), k, edge[k], period=48)
            seen &= V[:, 1] > edge[turn(V).astype(int) % 48] - .012
        T = q.surface.T[seen[q.surface.T].any(1)]
        if _sewn(q.item):
            T = T[(np.einsum("nd,nd->n", outward(q, N), geom.normalize(q.T @ N)) > -.2)[T].all(1)]
        q.__dict__["_shows"] = key, q.surface if len(T) == len(q.surface.T) or not len(T) else geom.Surface(V, T)
    return q.__dict__["_shows"][1]


def dress(ch, worn):
    """Put things on a character, from the skin outwards. worn: list of (item, options).

    options: fit -1 tight .. 1 loose, layer (overrides the item's own), gap. Returns a list of Placed."""
    b = model.base()
    V, S, N = felt(ch)
    out = []
    for item, o in sorted(worn, key=lambda w: (w[1].get("layer", w[0].layer), w[0].id)):
        T, layer = one_way(item, bind(item)), o.get("layer", item.layer)
        X = carry(item, V, T)
        if item.info.get("hand"):  # lies in the fist and nowhere else
            out.append(Placed(item, X, T, layer, dict(o)))
            continue
        if item.info.get("over_hat"):
            for q in out:
                if q.item.slot == "head" and q.item.moves == "rigid":
                    X = over_hat(X, q)
        gap = float(o.get("gap", item.info.get("gap", .0015)))
        loose = float(o.get("fit", 0)) if item.moves == "cloth" else 0
        if loose:
            X = ease(item, X, T, N, S, loose, gap)
        walls = [(S, N, gap, .05)] if item.moves != "rigid" or item.info.get("push", True) else []
        lo, hi = X.min(0) - .02, X.max(0) + .02
        under = [q for q in out if q.layer < layer and np.all(q.V.max(0) > lo) and np.all(q.V.min(0) < hi) and q.item.moves == "cloth"]
        if any(q.item.slot == "gloves" for q in under) and sleeveless(item):
            under = [q for q in under if q.item.slot != "gloves"]
        if item.slot == "gloves":  # nor does the glove press the armhole: it stood out in two points
            under = [q for q in under if not sleeveless(q.item)]
        if item.moves == "rigid" and item.info.get("bone", "head") == "head":  # a cap may rest on a hood that is up, its flaps on a collar do not push it off the head
            under = [q for q in under if on_head(q, lo, hi)]
        wall = lambda q, p, n=N: (showing(q, out, N), outward(q, n), .0012 + .5 * q.item.info.get("thickness", .001) + .5 * p.info.get("thickness", .001), .03, rims(q, n))
        soft = SOFT | {"shoes"} if item.slot == "armor" or item.slot == "bottom" and not skirt(item) else SOFT  # the shaft of a boot fits into a greave and into a trouser leg
        if item.moves == "cloth" and item.slot not in LIES_ON and any(q.item.slot in soft for q in under):  # what lies underneath gives way first
            X = settle(X, item.F, walls + [wall(q, item) for q in under if q.item.slot not in soft], rounds=3, solid=solid_mean(item), A=links(item))  # a belt over armour cannot press the shirt
            p = Placed(item, X, T, layer, dict(o))
            for i, q in enumerate(under):
                if q.item.slot in soft:
                    squeeze(q, p, S, N, [(S, N, float(q.options.get("gap", q.item.info.get("gap", .0015))), .05)] + [wall(r, q.item) for r in under[:i] if r.layer < q.layer], at_foot(ch, q.V) if item.slot == "bottom" and q.item.slot == "shoes" else at_neck(ch, q.V) if item.slot in ("outer", "mid", "one_piece", "belt") and q.item.slot in ("top", "mid", "one_piece") else None)
        walls += [wall(q, item) for q in under]
        X = _over_skirts(item, X, under)
        if walls:
            X = settle(X, item.F, walls, rounds=5 if len(walls) > 1 else 3, solid=solid_mean(item), A=links(item))
            if len(walls) > 1 and walls[0][0] is S:  # the skin has the last word
                X = settle(X, item.F, walls[:1], rounds=1, spread=8, solid=solid_mean(item), A=links(item))
        if item.moves == "cloth":
            X = swing(ch, item, T, X, gap, under, wall)
            if strings.ends(item):
                X = strings.follow(item, X, outward(Placed(item, X, T, layer, dict(o)), N))
        p = Placed(item, X, T, layer, dict(o))
        if item.info.get("plates"):  # pushed out one by one the plates may have changed places with their neighbours
            from . import coarse

            p = Placed(item, coarse.in_order(item, X, outward(p, N)), T, layer, dict(o))
        if item.slot == "back" and item.moves == "cloth" and under:
            far, A = .0012 + .5 * item.info.get("thickness", .001), links(item)
            X = hung(ch, p, X, [(q, q.surface, outward(q, N)) for q in under], lambda Y, S, n, turn: settle(Y, item.F, [(S, n, far, .05)], rounds=3, solid=solid_mean(item), A=A))
            p = Placed(item, X, T, layer, dict(o))
            p = Placed(item, line(item, X, item.F, coarse_sheets(p, N), .0016), T, layer, dict(o))
        if item.slot == "bottom":
            for q in under:
                if q.item.slot in ("underwear_bottom", "legwear"):
                    low_rise(q, p, S, N)
        out.append(p)
    return out


def over_hat(X, hat, far=.045, gap=.0015):
    """Goggles that are pushed up lie on the hat when there is one: every part moves straight away from the head until it rests on the crown. A brim further out than `far` does not count."""
    P = np.array(X, np.float64)
    c = .5 * (P[:, [0, 2]].min(0) + P[:, [0, 2]].max(0))
    d = P[:, [0, 2]] - c
    r = np.linalg.norm(d, axis=1)
    u = d / np.maximum(r, 1e-6)[:, None]
    O = np.stack([c[0] + u[:, 0] * (r + far), P[:, 1], c[1] + u[:, 1] * (r + far)], 1)
    h, t = hat.surface.raycast(O, np.stack([-u[:, 0], 0 * r, -u[:, 1]], 1), 1e-6, 2 * far)
    need = np.where(t >= 0, np.clip(far + gap - h, 0, far), 0)
    k = 48
    at = np.arctan2(u[:, 0], u[:, 1]) / (2 * np.pi) % 1 * k
    top = np.zeros(k)
    np.maximum.at(top, at.astype(int) % k, need)
    for _ in range(3):
        top = np.maximum(top, .5 * (np.roll(top, 1) + np.roll(top, -1)))
    P[:, [0, 2]] += u * np.interp(at - .5, np.arange(-1, k + 1), np.r_[top[-1], top, top[0]])[:, None]
    return P


def low_rise(q, p, S, N, d=.022, below=.006):
    """The waistband of underwear or tights (Placed q) ends under that of the skirt or trousers p: over a bare midriff its rim would look out like something forgotten."""
    y, c = q.V[:, 1], .5 * (q.V[:, [0, 2]].min(0) + q.V[:, [0, 2]].max(0))
    band = p.V[p.V[:, 1] > p.V[:, 1].max() - .12]
    turn = lambda P: (np.arctan2(P[:, 0] - c[0], P[:, 2] - c[1]) / (2 * np.pi) % 1) * 72
    top = np.full(72, -np.inf)
    np.maximum.at(top, turn(band).astype(int) % 72, band[:, 1])
    k = np.nonzero(np.isfinite(top))[0]
    if len(k) < 24 or y.max() < top[k].min() - below:
        return
    top = np.interp(np.arange(72), np.r_[k - 72, k, k + 72], np.tile(top[k], 3))
    top = np.minimum(np.minimum(np.roll(top, 1), top), np.roll(top, -1))
    e = np.interp(turn(q.V) - .5, np.arange(-1, 73), np.r_[top[-1], top, top[0]]) - below
    i = np.nonzero((y > e - d) & (e > p.V[:, 1].min() + .05))[0]
    if not len(i) or not (y[i] > e[i]).any():
        return
    X = q.V.astype(np.float64)
    foot = lambda P: (lambda t, b, _, at: (at, geom.normalize(np.einsum("nk,nkd->nd", b, N[S.T[t]]))))(*S.closest(P))
    a, n = foot(X[i])
    h = np.maximum(np.einsum("nd,nd->n", X[i] - a, n), .0008)
    to = X[i].copy()
    to[:, 1] = e[i] - d + d * (1 - np.exp(-(y[i] - e[i] + d) / d))
    a, n = foot(to)
    X[i] = a + n * h[:, None]
    q.V = X.astype(q.V.dtype)
    for k in ("normals", "surface", "soft"):
        q.__dict__.pop(k, None)


def on_head(p, lo, hi):
    """Does the part of a garment inside this box go along with the head?"""
    b = model.base()
    k = np.all((p.V > lo) & (p.V < hi), 1)
    w = p.T[np.nonzero(k)[0]] @ np.asarray(b.weights[:, b.deform_names.index("head")].todense()).ravel() if k.any() else np.zeros(1)
    return (w > .6).mean() > .4


def ease(item, X, T, N, S, loose, gap):
    """Make cloth wider or tighter. Edges that sit on the body (necklines, waistbands) stay where they are."""
    n = geom.normalize(T @ N)
    tri, bary, dist, pts = S.closest(X)
    A = links(item)
    for _ in range(12):
        n = geom.normalize(.4 * n + .6 * (A @ n))
    if loose < 0:
        d = np.maximum(np.einsum("nd,nd->n", X - pts, geom.normalize(np.einsum("nk,nkd->nd", bary, N[S.T[tri]]))) - gap, 0)
        u = -np.minimum(d, .03) * min(-loose, 1) * .85
    else:
        u = loose * (.004 + .55 * np.clip(dist, 0, .03))
    m = np.asarray(u, np.float64)[:, None] * n
    for _ in range(10):
        m = A @ m
    return X + m


WEARS = {"underwear_bottom", "underwear_top", "legwear", "socks", "shoes", "bottom", "belt", "top", "one_piece", "mid", "gloves", "outer", "armor"}  # what an arm leans on and a knee rests on


def thickness(ch, placed):
    """(nv,) metres of cloth on top of every skin vertex: hands rest on a sweater and not inside it, knees on the trousers and shins on the boots."""
    F, ids = skin()
    V, _, N = felt(ch)
    n, out = N[ids], np.zeros(len(ids))
    O = V[ids] - n * .002
    for p in placed:
        if p.item.slot not in WEARS:
            continue
        S, o = p.surface, outward(p, N)
        i = np.nonzero(np.all((O > p.V.min(0) - .09) & (O < p.V.max(0) + .09), 1))[0]
        at = np.zeros(len(i))
        for _ in range(4):  # through all layers of it, down to the bottom of a sole
            d, t = S.raycast(O[i] + n[i] * at[:, None], n[i], 1e-6, .09)
            on = (t >= 0) & (at + d < .09)
            i, at, t = i[on], (at + d)[on] + 1e-4, t[on]
            if not len(i):
                break
            same = np.einsum("nd,nd->n", o[S.T[t, 0]], n[i]) > .3  # not the sleeve of the arm next to it, not the other leg
            out[i[same]] = np.maximum(out[i[same]], at[same])
    t = np.zeros(model.base().nv)
    t[ids] = np.minimum(out, .06)
    A = _skin_smoother()
    for _ in range(4):
        t = .5 * t + .5 * (A @ t)
    legs = np.abs(V[:, 1] - .4 * V[ids, 1].max()) < .16 * V[ids, 1].max()
    inner = legs & (N[:, 0] * np.sign(V[:, 0]) < -.2)  # wide trousers do not push the legs apart
    return np.where(inner, np.minimum(t, .008), t).astype(np.float32)


def hide(placed, V, N):
    """bool per base vertex: skin that nobody can see. See `cover`."""
    return cover(placed, V, N)[0]


def cover(placed, V, N, opens=False):
    """What nobody can see: bool per base vertex for the skin, and `hidden` on every garment that lies under another one.
    With it how such points may give way inwards, so that one layer does not cut through the next: `sink` of the garments, second result for the skin. See `depth`.
    opens: skirts and the tails of coats will move away from the legs (hm/drape.py), so they cover nothing below the hips."""
    b = model.base()
    if opens and any(skirt(p.item) for p in placed):
        firm = [p for p in placed if not skirt(p.item)]
        foot = float(V[b.group("feet_bases"), 1].min())
        low = foot + .60 * (float(V[:, 1].max()) - foot)
        out, deep = cover(placed, V, N)
        kept = [(p, p.hidden, p.sink) for p in firm]
        for p in firm:
            p.hidden = p.sink = None
        o, d = cover(firm, V, N)
        k = V[:, 1] < low
        out, deep = np.where(k, o, out), np.where(k[:, None], d, deep)
        for p, h, s in kept:
            if h is not None:
                k = p.V[:, 1] < low
                p.hidden = np.where(k, False if p.hidden is None else p.hidden, h)
                p.sink = np.where(k[:, None], 0 if p.sink is None else p.sink, s)
        return out, deep
    F, ids = skin()
    solid = [p for p in placed if not p.item.info.get("see_through") and p.item.moves == "cloth" and "alpha" not in p.item.info.get("maps", {})]
    out, deep = np.zeros(b.nv, bool), np.zeros((b.nv, 2))
    made = {}

    def once(f, over, *more):  # several garments lie under the same ones
        k = (f, *map(id, over))
        if k not in made:
            made[k] = f(over, *more)
        return made[k]

    def above(p):
        return [q for q in solid if q.layer > p.layer and np.all(q.V.max(0) > p.V.min(0)) and np.all(q.V.min(0) < p.V.max(0))]

    gone = set()  # base underwear under trousers: its rim would look out above the waistband
    for p in placed:
        over = above(p) if p.item.slot == "underwear_bottom" else []
        if over:
            c, low = under(p.V, outward(p, N), once(merged, over))[0], p.V[:, 1] < p.V[:, 1].min() + .05
            legs = any(q.item.slot in ("bottom", "one_piece") and not skirt(q.item) and q.V[:, 1].min() < p.V[:, 1].min() - .04 for q in over)
            if c.mean() > (.3 if legs else .9) and (legs or c[low].mean() > .97):  # not where it shows under short shorts or a skirt
                gone.add(id(p))
    firm = [p for p in solid if id(p) not in gone]
    if firm:
        c, d = np.zeros(b.nv, bool), np.ones(b.nv)
        c[ids], d[ids] = covered(V[ids], N[ids], once(merged, firm))
        if any(p.item.info.get("hides") == "fingers" for p in firm):  # nothing of a hand looks out of a mitten
            c |= np.asarray(b.weights[:, [i for i, q in enumerate(b.deform_names) if any(w in q for w in ("thumb", "index", "middle", "ring", "pinky"))]].sum(1)).ravel() > .5
        long = [p for p in solid if skirt(p.item) and p.V[:, 1].min() < .30 * V[ids, 1].max()]
        if long:  # legs under a robe: gone, so that no calf comes through its back
            c[ids] |= once(eyes, solid, V, N)[ids] < .015
        k, A = c.astype(np.float32), _skin_smoother()  # an armpit with covered skin all around it: between sleeve and side seam it looked out through the smallest gap
        for _ in range(8):
            k = A @ k
        c |= _pits() & (k > .70)
        out, deep = shrink(c, _skin_smoother(), 1), np.stack([inside(c, _skin_smoother()) * (1 - _thin()), d], 1)
    for p in placed:
        over = above(p)
        if over and p.item.slot in ("watch", "bracelet"):  # more than half inside a sleeve: it only comes through the cloth in bright specks
            if under(p.V, outward(p, N), once(merged, over))[0][np.unique(p.item.F)].mean() > .5:
                p.hidden = np.ones(len(p.V), bool)
                continue
        if over and p.item.moves == "cloth":
            o = outward(p, N)
            S, A = once(merged, over), links(p.item)
            c, d = under(p.V, o, S)
            hard = [q for q in over if q.item.slot in ("back", "armor")]
            came = through(p, once(merged, hard), o, c, d, plate=p.item.slot == "armor") if hard else np.zeros(len(c), bool)
            t, spot = S.raycast(p.V, -o, 1e-6, .015)  # a crease of the shirt that stands through the back of the jacket, with covered cloth all around it
            spot = (spot >= 0) & ~c & (A @ (A @ (A @ c.astype(np.float32))) > .6)
            c, d, came = c | spot, np.where(spot, -t, d), came | spot
            closed = unseen(p, over, N, o, A, S, once(eyes, over, V, N)) if p.item.slot in SOFT else np.zeros(len(p.V), bool)
            for _ in range(4 if p.item.slot == "armor" else 1):  # a plate also a hand's breadth around: the lighter versions of a cape cut deeper
                came = came | ((A @ came.astype(np.float32) > 0) & c)
            p.hidden, p.sink = shrink(c, A, 2) | closed | came, np.stack([inside(c, A) * (1 - .8 * np.clip(p.T @ _thin(), 0, 1)), d], 1)
            p.sink[:, 0] = _even(p, p.sink[:, 0])
            _buttons(p, S, o)
            if p.item.slot in ("underwear_bottom", "underwear_top", "socks", "legwear"):  # a thread may show in a gap, nobody will miss it
                if c.mean() > .97 or id(p) in gone:
                    p.hidden[:] = True
    return out, deep


def in_skirts(ch, placed, margin=.05):
    """Legs, stockings and boots inside a skirt that ends below the middle of the shin and is closed all round, `margin` metres above its hem and higher: (bool per base vertex, one bool
    array or None per garment). Nobody sees them, but in a step they come through the cloth: bones move skirt and leg, they do not push one out of the other. Asked from the middle of
    each leg, so what stands out of the cloth already goes as well."""
    b, V, J = model.base(), felt(ch)[0], np.asarray(ch.shape.J, np.float64)
    ids = skin()[1]
    top, foot = float(V[ids, 1].max()), float(V[ids, 1].min())
    legs = np.asarray(b.weights[:, [i for i, n in enumerate(b.deform_names) if any(k in n for k in ("leg", "knee", "foot", "toe"))]].sum(1)).ravel() > .5
    out, parts = np.zeros(b.nv, bool), [None] * len(placed)
    a = np.arange(16) * np.pi / 8 + .1
    D = np.stack([np.cos(a), 0 * a, np.sin(a)], 1)
    h = foot + np.arange(.01, .55 * (top - foot), .01)
    at = lambda s: [J[b.joint_names.index(f"{s}_{k}")] for k in ("foot", "knee", "leg")]
    for s in placed:
        i = s.item.info
        if not skirt(s.item) or s.item.slot in ("back", "armor") or i.get("see_through") or "alpha" in i.get("maps", {}) or s.V[:, 1].min() > foot + .22 * (top - foot):
            continue
        S, shut = geom.Surface(s.V, s.item.F), {}
        for side in ("left", "right"):
            q = np.array(sorted(at(side), key=lambda p: p[1]))
            P = np.stack([np.interp(h - margin, q[:, 1], q[:, 0]), h - margin, np.interp(h - margin, q[:, 1], q[:, 2])], 1)
            hit = S.raycast(np.repeat(P, len(D), 0), np.tile(D, (len(P), 1)), 1e-6, .8)[1].reshape(len(P), -1) >= 0
            shut[side] = hit.all(1)
        inside = lambda X: np.where(X[:, 0] > 0, *(np.interp(X[:, 1], h, shut[k].astype(float), left=0, right=0) > .99 for k in ("left", "right")))
        out |= legs & inside(V)
        for j, p in enumerate(placed):
            if p.layer < s.layer and p.item.slot in ("legwear", "socks", "shoes", "bottom", "underwear_bottom"):
                parts[j] = inside(p.V) | (False if parts[j] is None else parts[j])
    return out, parts


def through(p, S, out, c, d, far=.03, plate=False):
    """The rim of a pauldron that stands through the cape, a boot through the greave: such points count as covered (S: `merged` of the capes and plates over it; c, d: from `under`, changed in place). Returns them.
    plate: its corner may stand out twice as far, seen from the nearest place of the cape that is not its edge."""
    t, hit = S.raycast(p.V, -out, 1e-6, far)
    i = np.nonzero((hit >= 0) & ~c)[0]
    i = i[S.raycast(p.V[i], out[i], 1e-6, .03)[1] < 0]
    came = np.zeros(len(c), bool)
    came[i] = True
    if plate:
        i = np.nonzero(~c & ~came)[0]
        tri, b, _, at = S.closest(p.V[i], max_dist=2.2 * far)
        e = np.sort(S.T[:, [[1, 2], [2, 0], [0, 1]]].reshape(-1, 2), 1).astype(np.int64)
        _, back, n = np.unique(e[:, 0] * len(S.V) + e[:, 1], return_inverse=True, return_counts=True)
        rim = ((n[back.ravel()] == 1).reshape(-1, 3)[tri] & (np.asarray(b) < .02)).any(1)
        r = p.V[i] - at
        s = np.linalg.norm(r, axis=1)
        k = (tri >= 0) & ~rim & (np.einsum("nd,nd->n", r, out[i]) > .5 * s)
        came[i[k]], t[i[k]] = True, s[k]
    c[came], d[came] = True, -t[came]
    return came


def _even(p, k):
    """Both sheets of a lined garment, and a band and the cloth it is sewn to, give way alike, or one would come through the other."""
    if _sewn(p.item):
        return k[np.asarray(p.item.mesh["lead"])]
    if "_beside" not in p.item.__dict__:
        V = p.item.V.astype(np.float64)
        d, j = cKDTree(V).query(V, k=6, distance_upper_bound=.005)
        p.item.__dict__["_beside"] = np.where(np.isfinite(d), j, np.arange(len(V))[:, None])
    return k[p.item.__dict__["_beside"]].max(1)


def _buttons(p, S, out):
    """Buttons and buckles go with the cloth they are sewn on, and go wherever there is cloth of the garments worn over them (S) straight in front: standing a little proud they would look out of the sweater alone."""
    lab, _ = p.item.solids
    n = lab.max() + 1
    V = p.item.V
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    np.minimum.at(lo, lab, V), np.maximum.at(hi, lab, V)
    small = np.linalg.norm(hi - lo, axis=1) < SMALL
    big = np.nonzero(~small[lab])[0]
    if not small.any() or not len(big):
        return
    c = np.stack([np.bincount(lab, p.V[:, k], n) for k in range(3)], 1)[small] / np.bincount(lab, minlength=n)[small, None]
    near = big[cKDTree(p.V[big]).query(c)[1]]
    on = np.zeros(n, bool)
    on[np.nonzero(small)[0]] = p.hidden[near] | (S.raycast(c - out[near] * .012, out[near], 1e-6, .045)[1] >= 0)
    p.hidden = np.where(small[lab], on[lab], p.hidden)


def depth(sink, least):
    """How far covered points go inwards (metres): at least `least`, and as much more as brings them that far under the cloth above."""
    k, d = sink[:, 0], sink[:, 1]
    return k * np.maximum(least, np.clip(least - d, 0, .02))
