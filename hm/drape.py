"""Skirts, dresses and long coats fall by their weight when somebody sits, squats, kneels or lies down.

Clothes are fitted on a standing person. Turned by the bones alone, the tail of a coat sticks out like sheet metal as soon as a thigh is raised.
`apply(ch, sc)` moves the body from the rest pose into the pose of the scene within a second and lets the cloth of such garments hang, slide and rest on the
legs, the seat and the floor. The result is kept as `Mesh.shift`: metres to add to every point after the bones have moved it (Scene.posed does), valid for
exactly this pose. `film(ch, sc, matrices, pose)` does the same for every frame of a clip in which somebody sits, kneels, crouches or lies, or walks in a long skirt (hm/motion/show.py). Only pictures and films use it; a game moves such cloth
with the spring bones of hm/export/physics.py.
"""
from __future__ import annotations

import contextlib
import threading
import zlib

import numba as nb
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from . import flesh, geom, model
from .outfit import strings

STEPS, FRAMES, DT = 480, 48, 1 / 300  # small steps, positions of the body in between, seconds a step
WRAPS = ("kimono", "yukata", "robe", "wrap", "kilt", "abaya", "judge", "sari", "hanbok", "cassock", "toga")  # open in front and laid over: they would slip off the knees
SLIP = .10  # share of its way that cloth under somebody who sits still goes
ROUND = .025  # radius of the edges of the seat (poses.add_seat draws them so): cloth hangs over an edge without being cut by it


_now = threading.local()


@contextlib.contextmanager
def moving():
    """with drape.moving(): sc = ch.scene(3, posed=False)      a person for films: legs under a long skirt stay whole, because the skirt swings and shows them"""
    _now.moving = True
    try:
        yield
    finally:
        _now.moving = False


def key(pose):
    """Names a pose: a shift belongs to one pose only"""
    return zlib.crc32(np.round(np.asarray(pose, np.float64), 4).tobytes())


@nb.njit(cache=True, fastmath=True)
def _springs(X, w, E, r, a):
    for k in range(len(E)):
        i, j = E[k, 0], E[k, 1]
        s = w[i] + w[j]
        if s <= 0:
            continue
        x, y, z = X[i, 0] - X[j, 0], X[i, 1] - X[j, 1], X[i, 2] - X[j, 2]
        d = np.sqrt(x * x + y * y + z * z)
        if d < 1e-9:
            continue
        m = (d - r[k]) / (d * (s + a[k]))
        X[i, 0] -= w[i] * m * x
        X[i, 1] -= w[i] * m * y
        X[i, 2] -= w[i] * m * z
        X[j, 0] += w[j] * m * x
        X[j, 1] += w[j] * m * y
        X[j, 2] += w[j] * m * z


@nb.njit(cache=True, fastmath=True)
def _rest(X, P, w, Q, N, on, gap, B, mu, floor, seat, seated):
    """Cloth stays outside of the skin (planes Q, N that move by B in this step), above the floor and out of the seat; skin and seat hold it back by friction."""
    for i in range(len(X)):
        if w[i] <= 0:
            continue
        if on[i] and seated and N[i, 1] < -.5 and Q[i, 1] < seat[4] + .012 and seat[0] < X[i, 0] < seat[3] and seat[2] < X[i, 2] < seat[5]:
            X[i, 0] = P[i, 0] + B[i, 0] + SLIP * (X[i, 0] - P[i, 0] - B[i, 0])  # what somebody sits on is held between the two and not squeezed out to both sides,
            X[i, 2] = P[i, 2] + B[i, 2] + SLIP * (X[i, 2] - P[i, 2] - B[i, 2])  # but a thread that was drawn long before it got caught slips until it is as long as it was sewn
        elif on[i]:
            d = (X[i, 0] - Q[i, 0]) * N[i, 0] + (X[i, 1] - Q[i, 1]) * N[i, 1] + (X[i, 2] - Q[i, 2]) * N[i, 2]
            if d < gap[i]:
                h = gap[i] - d
                sx, sy, sz = X[i, 0] - P[i, 0] - B[i, 0], X[i, 1] - P[i, 1] - B[i, 1], X[i, 2] - P[i, 2] - B[i, 2]
                s = sx * N[i, 0] + sy * N[i, 1] + sz * N[i, 2]
                sx, sy, sz = sx - s * N[i, 0], sy - s * N[i, 1], sz - s * N[i, 2]
                l = np.sqrt(sx * sx + sy * sy + sz * sz)
                f = min(1.0, mu * h / l) if l > 1e-9 else 0.0
                X[i, 0] += h * N[i, 0] - f * sx
                X[i, 1] += h * N[i, 1] - f * sy
                X[i, 2] += h * N[i, 2] - f * sz
        if seated and seat[0] < X[i, 0] < seat[3] and X[i, 1] < seat[4] and seat[2] < X[i, 2] < seat[5]:
            r = seat[1]  # a box with round edges: distance to the smaller box inside of it
            dx = X[i, 0] - min(max(X[i, 0], seat[0] + r), seat[3] - r)
            dy = X[i, 1] - min(X[i, 1], seat[4] - r)
            dz = X[i, 2] - min(max(X[i, 2], seat[2] + r), seat[5] - r)
            d = np.sqrt(dx * dx + dy * dy + dz * dz)
            if d < 1e-7:
                up, side = seat[4] - X[i, 1], min(X[i, 0] - seat[0], seat[3] - X[i, 0])
                fore, back = seat[5] - X[i, 2], X[i, 2] - seat[2]
                m = min(up, side, fore, back)
                if m == up:
                    X[i, 1] += up
                    X[i, 0] -= .6 * (X[i, 0] - P[i, 0])
                    X[i, 2] -= .6 * (X[i, 2] - P[i, 2])
                elif m == side:
                    X[i, 0] += -m if X[i, 0] - seat[0] == m else m
                elif m == fore:
                    X[i, 2] += m
                else:
                    X[i, 2] -= m
            elif d < r:
                m = r / d - 1
                f = .6 * dy / d
                X[i, 0] += m * dx - f * (X[i, 0] - P[i, 0])
                X[i, 1] += m * dy
                X[i, 2] += m * dz - f * (X[i, 2] - P[i, 2])
        if X[i, 1] < floor:
            X[i, 1] = floor
            X[i, 0] -= .7 * (X[i, 0] - P[i, 0])
            X[i, 2] -= .7 * (X[i, 2] - P[i, 2])


def _loose(m):
    """Does this mesh hang across both legs, or below the seat like the hem of a long jacket?"""
    if m.role != "garment" or m.W is None or m.meta.get("slot") in ("legwear", "socks", "shoes", "gloves", "underwear_bottom", "underwear_top"):
        return False
    from .outfit import fit, library

    try:
        it = library.item(m.meta["item"])
        if it.mesh.get("plate") is not None and (it.mesh["plate"] > 0).mean() > .5:  # armour made of plates does not fall
            return False
        return bool(fit.skirt(it)) or m.meta.get("slot") in ("outer", "mid", "top") and float(it.V[:, 1].min()) < fit._legs(it.info.get("ref", "template"))[2] - .03
    except (KeyError, OSError, ValueError):
        return False


def _raised(names, J, D):
    """Degrees between the higher thigh and the vertical; 90 or more for somebody who lies"""
    if "left_knee_twist_1" not in names:
        return 0.0
    at = names.index
    down = lambda a, b: geom.normalize((D[at(a), :3, :3] @ (J[at(b)] - J[at(a)]))[None])[0]
    a = max(float(np.degrees(np.arccos(np.clip(-down(s + "leg", s + "knee")[1], -1, 1)))) for s in ("left_", "right_"))
    return max(a, 90.0) if D[at("hips"), 1, 1] <= .8 else a


def _lowered(names, J, D):
    return _raised(names, J, D) >= 25 or _apart(names, J, D) > .25


def _apart(names, J, D):
    """Metres from one foot to the other along the way somebody looks: 0.1 or less for one who stands, 0.6 for a step"""
    if "left_foot" not in names:
        return 0.0
    a, b = (D[names.index(n)] @ np.r_[J[names.index(n)], 1.0] for n in ("left_foot", "right_foot"))
    return abs(float((a - b)[:3] @ geom.normalize(D[names.index("hips"), :3, 2][None] * [1, 0, 1])[0]))


def lowered(ch):
    """Will the chosen pose let long coats and skirts swing, fall open or slide? Then nothing below them may be left out (hm/outfit/fit.py cover)."""
    if getattr(_now, "moving", False):
        return True
    b = model.base()
    return _lowered(list(b.deform_names), ch.shape.J[b.deform_control], ch.skinning())


def wanted(ch, sc):
    """Meshes that need it: loose cloth on somebody whose thigh is raised or spread by more than 25 degrees, who lies, or who takes a step in a skirt or a coat that ends below the knee."""
    if sc.pose is None:
        return []
    at = list(sc.skeleton.names), sc.skeleton.rest[:, :3, 3], np.asarray(sc.pose, np.float64)
    ms = [m for m in sc.meshes if _loose(m)] if _lowered(*at) else []
    return ms if ms and (_raised(*at) >= 25 or _long(ms, *at[:2])) else []


class _Body:
    """Skin that cloth rests on, on its way into the pose"""

    def __init__(self, ch, sc, thick, rot):
        from .outfit import fit

        b = model.base()
        F = geom.triangulate(fit._no_arms())[0]
        ids = np.unique(F)
        new = np.full(b.nv, -1)
        new[ids] = np.arange(len(ids))
        self.F, self.W = new[F], b.weights.tocsr()[ids]
        lift = sc.meta.get("lift", 0.0)
        V = ch.shape.V.astype(np.float64)
        self.V = (V + geom.vertex_normals(V, b.F) * np.clip(thick, 0, .035)[:, None])[ids] + [0, lift, 0]
        self.rot, self.J, self.lift, self.sk, self.tris = rot, ch.shape.J, lift, sc.skeleton, geom.triangulate(self.F)[0]

    def pose(self, s):
        """Matrices of all bones when `s` (0 .. 1) of the way is done"""
        from . import poses

        rot = {k: model.axis_angle(poses._log(poses._mat(R)) * s) for k, R in self.rot.items()}
        D = model.pose_transforms(self.J, rot, root=np.asarray(self.rot.root) * s)[1]
        up, back = np.eye(4), np.eye(4)
        up[1, 3], back[1, 3] = self.lift, -self.lift
        return up @ D @ back

    def state(self, bend):
        """(points, surface, normals, triangles) of the skin in a pose"""
        P = flesh.place(self.V, self.W, bend, None)
        return P, geom.Surface(P, self.F), geom.vertex_normals(P, self.F), self.tris


def _riders(V, T, a, part, main):
    """Which pieces lie on another one all over, like the lining of a cape, a border or a long zip: these go along with it point by point. Two layers 3 mm apart that fall
    each on its own come out through each other. a: area share per triangle -> one bool per piece"""
    at = part[T[:, 0]]
    size = np.bincount(at, a, part.max() + 1)
    ride, lead = np.zeros(len(size), bool), []
    for p in np.argsort(-size):
        if not size[p]:
            break
        ids = np.unique(T[at == p])
        if lead and (main[ids[0]] or np.ptp(V[ids], axis=0).max() > .08):
            tri, _, d, _ = geom.Surface(V, T[np.isin(at, lead)]).closest(V[ids], max_dist=.03)
            ride[p] = ((tri >= 0) & (d < .015)).mean() >= .9
        if main[ids[0]] and not ride[p]:
            lead.append(p)
    return ride


def _tied(c, V, body):
    """0 for a belt or an obi and for the cloth it holds, 1 elsewhere: it stays where it was tied, however far a robe under it keeps it from the skin"""
    free, T, part = np.ones(len(V)), c["T"], c["part"]
    at, waist = part[T[:, 0]], body.J[model.base().joint_names.index("hips"), 1] + body.lift
    for p in np.unique(at):
        i = np.unique(T[at == p])
        low, high = V[i, 1].min(), V[i, 1].max()
        if len(i) < 24 or high - low > .25 or low < waist - .03:
            continue
        B = body.V[np.abs(body.V[:, 1] - (low + high) / 2) < .04]
        if not len(B):
            continue
        d = V[i] - (B.min(0) + B.max(0)) / 2
        if not np.histogram(np.arctan2(d[:, 0], d[:, 2]), 8, (-np.pi, np.pi))[0].all():
            continue  # a pocket or a cuff does not go round
        k = np.nonzero((V[:, 1] > low) & (V[:, 1] < high))[0]
        tri, _, far, _ = geom.Surface(V, T[at == p]).closest(V[k], max_dist=.04)
        free[i] = free[k[(tri >= 0) & (far < .03)]] = 0
    return free


def _overlaps(V, T, E, part):
    """Pairs of points where one edge of a garment lies over the other, like the front of a kimono, or where two layers hang together from one seam: people keep that closed when they
    sit down. Pleats may open: there the way through the cloth from one point to the other is short."""
    ids = np.unique(T)
    out = geom.normalize((V[ids] - V[ids].mean(0)) * [1, 0, 1])
    hit = geom.Surface(V, T).raycast(V[ids] + out * 8e-4, out, 1e-5, .025)[1]
    i, tri = ids[hit >= 0], T[hit[hit >= 0]]
    j = tri[np.arange(len(tri)), np.linalg.norm(V[tri] - V[i][:, None], axis=2).argmin(1)]
    ok = (np.linalg.norm(V[i] - V[j], axis=1) < .05) & (part[i] == part[j])
    i, j = i[ok], j[ok]
    G = sp.coo_matrix((np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1), (E[:, 0], E[:, 1])), shape=(len(V), len(V))).tocsr()
    far = [np.isinf(dijkstra(G, directed=False, indices=i[k:k + 400], limit=.15)[np.arange(len(i[k:k + 400])), j[k:k + 400]]) for k in range(0, len(i), 400)]
    return np.stack([i, j], 1)[np.concatenate(far)] if far else np.zeros((0, 2), int)


def _sewn(V, T, part):
    """Pairs of points that hold a second sheet, like the long band of a haori, to the biggest one wherever the two touch"""
    at = part[T[:, 0]]
    if not len(T) or (at == at[0]).all():
        return np.zeros((0, 2), int)
    L = T[at == np.bincount(at).argmax()]
    ids = np.setdiff1d(np.unique(T), L)
    tri, _, d, _ = geom.Surface(V, L).closest(V[ids], max_dist=.03)
    k = (tri >= 0) & (d < .008)
    return np.stack([np.repeat(ids[k], 3), L[tri[k]].ravel()], 1)


def _frames(X, T):
    """Axes of triangles (n, 3, 3): along the first side, across it, out of the face"""
    e, f = X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]
    n, e = geom.normalize(np.cross(e, f)), geom.normalize(e)
    return np.stack([e, np.cross(n, e), n], 2)


def _cloth(m):
    """Springs of a garment: (points of the pieces that hang, edges, their length, softness, weight of a point, lengths over a fold), other points"""
    V, F = np.asarray(m.V, np.float64), geom.triangulate(geom.as_quads(np.asarray(m.F)))[0]
    n = len(V)
    q = np.unique(np.round(V / 2e-4).astype(np.int64), axis=0, return_inverse=True)[1].ravel()  # panels that touch along a seam hold together
    first = np.full(q.max() + 1, -1)
    first[q[::-1]] = np.arange(n)[::-1]
    glue = first[q]
    T = glue[F]
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    far = np.concatenate([T[:, 2], T[:, 0], T[:, 1]])
    o = np.lexsort((e[:, 1], e[:, 0]))
    e, far = e[o], far[o]
    same = np.nonzero((e[1:] == e[:-1]).all(1))[0]
    fold = np.stack([far[same], far[same + 1]], 1)
    fold = fold[fold[:, 0] != fold[:, 1]]
    E = np.unique(e, axis=0)
    k, part = connected_components(sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)), directed=False)
    size = np.bincount(part[np.unique(T)], minlength=k)
    main = size[part] >= max(.04 * size.sum(), 60)
    a = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1) / 6
    area = np.bincount(T.ravel(), np.repeat(a, 3), n)
    ride = _riders(V, T, a, part, main)[part]
    return dict(glue=glue, T=T, E=E, fold=fold, main=(main & ~ride)[glue], area=area, part=part[glue], ride=ride[glue])


def _held(m, body, V):
    """0 .. 1 per point: how free it hangs. Sleeves and what lies close on chest and hips follow the bones."""
    names = model.base().deform_names
    W = m.W.tocsr()
    arm = np.asarray(W[:, [i for i, n in enumerate(names) if any(k in n for k in ("arm", "elbow", "hand", "shoulder"))]].sum(1)).ravel()
    high = np.asarray(W[:, [names.index(n) for n in ("spine_3", "neck", "head")]].sum(1)).ravel()
    d = geom.Surface(body.V, body.F).closest(V, max_dist=.2)[2]
    below = body.J[model.base().joint_names.index("hips"), 1] + body.lift
    low = np.clip((below - V[:, 1]) / .10, 0, 1)
    return np.clip((d - .012) / .02 + low, 0, 1) * np.clip(1 - 2.5 * arm, 0, 1) * np.clip(1.25 - high, 0, 1)


def _give_way(sc, shifts, layers, bend, state, deep=False):
    """The threads of a fallen skirt are straight between two of its points and a knee is round: skin, trousers or a shirt below give way where they would come out.
    shifts: {name of a fallen garment: metres}, layers: {name: layer}. Adds what gives way to `shifts`. deep: somebody walks; the shin that swings back is thin and quick and
    sometimes slips through between two threads: nobody may see it there, so it gives way by most of its thickness."""
    skin, wall, normals, tris = state
    shins = [i for i, n in enumerate(sc.skeleton.names) if any(k in n for k in ("knee", "foot", "toe"))]
    arms = [i for i, n in enumerate(sc.skeleton.names) if any(k in n for k in ("arm", "elbow", "hand"))]
    over = [(layers[m.name], flesh.place(m.V, m.W, bend, None) + shifts[m.name], np.asarray(m.F)) for m in sc.meshes if m.name in layers and m.name in shifts]
    over = [(n, P.min(0) - .02, P.max(0) + .02, geom.Surface(P, F)) for n, P, F in over]
    for m in sc.meshes:
        if m.W is None or m.role not in ("body", "garment"):
            continue
        walls = [(lo, hi, S) for n, lo, hi, S in over if m.role == "body" or n > m.meta.get("layer", 0)]
        if not walls:
            continue
        old = shifts.get(m.name, 0)
        P = flesh.place(m.V, m.W, bend, None) + old
        i = np.nonzero((np.asarray(m.W.tocsr()[:, arms].sum(1)).ravel() < .3) & np.any([((P > lo) & (P < hi)).all(1) for lo, hi, _ in walls], 0))[0]
        if not len(i):
            continue
        tri, bary, _, _ = wall.closest(P[i], max_dist=.12)
        i, bary, tri = i[tri >= 0], bary[tri >= 0], tri[tri >= 0]
        n, give, far = geom.normalize(np.einsum("nk,nkd->nd", bary, normals[tris[tri]])), np.zeros(len(P)), np.full(len(i), .034)
        if deep:
            t, hit = wall.raycast(P[i] - n * .004, -n, 1e-6, .16)
            far = np.where((hit >= 0) & (np.asarray(m.W.tocsr()[i][:, shins].sum(1)).ravel() > .5), np.clip(.75 * t, .034, .085), far)
        for _, _, S in walls:
            t, hit = S.raycast(P[i] - n * far[:, None], n, 1e-6, float(far.max()) + .004)
            give[i] = np.maximum(give[i], np.where((hit >= 0) & (t < far + .004), far + .004 - t, 0))
        if give.max() < 2e-4:
            continue
        A = _around(m)
        for _ in range(3):  # no step at the hem
            give = np.maximum(give, .8 * (A @ give))
        D = np.zeros_like(P)
        D[i] = -n * give[i, None]
        shifts[m.name] = (D + old).astype(np.float32)


def _around(m):
    """Mean of the neighbours of every point"""
    E = geom.unique_edges(geom.as_quads(np.asarray(m.F)))[0]
    n = len(m.V)
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    return sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A


def _passed(wall, X, side, back):
    """Metres that points of the rear half of a skirt (side 1) have to go back, and those of the front half (side -1) forward, until no leg is behind (before) them any more. A shin is
    thin and quick: between two looks it can slip through the threads."""
    out = np.zeros(len(X))
    for s in (1.0, -1.0):
        i = np.nonzero(side == s)[0]
        if len(i):
            t, hit = wall.raycast(X[i] + back * s * 1.5, np.tile(-back * s, (len(i), 1)), 1e-6, 1.5)
            out[i] = np.where(hit >= 0, 1.5 - t, 0) * s
    return np.where(np.abs(out) < .22, out, 0)


class _Sheet:
    """One garment while it falls"""

    def __init__(self, sc, ms, m, order, body, stride=False):
        V, c = np.asarray(m.V, np.float64), _cloth(m)
        free = _held(m, body, V)
        tied = _tied(c, V, body) if m.meta.get("slot") == "one_piece" else np.ones(len(V))
        free *= tied
        self.tied = np.nonzero(tied == 0)[0]
        for o in sc.meshes:  # what a sweater or a belt lies over stays under it
            if o.role == "garment" and o not in ms and o.meta.get("layer", 0) > m.meta.get("layer", 0):
                O = np.asarray(o.V, np.float64)
                k = np.nonzero((V > O.min(0) - .02).all(1) & (V < O.max(0) + .02).all(1))[0]
                if len(k):
                    free[k] *= np.clip(geom.Surface(O, np.asarray(o.F)).closest(V[k], max_dist=.2)[2] / .02 - 1, 0, 1)
        for _ in range(3):
            free = free[c["glue"]]
        near = np.unique(c["T"])
        w = np.zeros(len(V))
        on = np.zeros(len(V), bool)
        on[near] = True
        on &= c["main"]
        weight = .28 * np.maximum(c["area"], .3 * np.median(c["area"][on]) if on.any() else 1e-7)  # no speck of dust between heavy points
        w[on] = 1 / weight[on]
        use = lambda E: E[on[E].all(1)]
        E, B, self.glide = c["E"], use(c["fold"]), False
        if m.meta.get("slot") in ("one_piece", "bottom"):  # a coat may fall open, a kimono or a wrapped skirt not
            shut = _overlaps(V, c["T"][c["main"][c["T"]].all(1)], E, c["part"])
            self.glide = not stride and not any(w in str(m.meta.get("item")) for w in WRAPS)
            if stride:  # below the knee the wrap opens at every step, or the calf would have to go through it
                shut = shut[V[shut[:, 0], 1] > body.J[model.base().joint_names.index("left_knee"), 1] + body.lift + .08]
            E = np.concatenate([E, shut])
        E = use(np.concatenate([E, _sewn(V, c["T"][c["main"][c["T"]].all(1)], c["part"])]))
        ln = lambda E: np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
        r, rb = ln(E), ln(B)
        firm, most = (4e-4, 6) if m.meta.get("slot") in ("outer", "armor") else (5e-5, 2)  # Nm, N/m: a wool coat, a skirt
        a, ab = np.full(len(E), 1 / (4000 if self.glide else 900) / DT ** 2), 1 / np.clip(16 * firm / np.maximum(rb, 1e-3) ** 2, .02, most) / DT ** 2  # long threads bend easily, a pressed pleat stays a pleat
        o = np.random.default_rng(3).permutation(len(E))  # no pull toward the side where the list begins
        self.E, self.r, self.a, self.B, self.rb, self.ab = E[o].astype(np.int64), r[o], a, B.astype(np.int64), rb, ab
        long = np.zeros(len(V))
        np.maximum.at(long, E.ravel(), np.repeat(r, 2))
        self.gap = .0035 + .004 * order + np.minimum(long * long / .44, .008)  # a long thread cuts the corner on a round thigh
        self.cut = min(float(np.percentile(r, 95)) ** 2 / (8 * ROUND), .010) if len(r) else 0.0  # and the edge of the seat
        self.m, self.V, self.c, self.w, self.free, self.ids = m, V, c, w, free, np.nonzero(on)[0]
        self.hold = (1 - free[self.ids]) ** 2 * .5
        self.lost = np.zeros(len(self.ids), bool)
        j = lambda n: body.J[model.base().joint_names.index("left_" + n)] + [0, body.lift, 0]
        k = j("knee")[1]
        d = np.interp(V[self.ids, 1], *zip(*((j(n)[1], j(n)[2]) for n in ("foot", "knee", "leg")))) - V[self.ids, 2]
        self.side = np.where(d > .02, 1, np.where((d < -.02) & (m.meta.get("slot") in ("one_piece", "bottom")), -1, 0)) * (V[self.ids, 1] < j("leg")[1] - .12)  # the open front of a coat goes where it likes
        self.low = np.clip((k + .10 - V[:, 1]) / .12, 0, 1)  # 1 where shins swing
        self.X, self.vel, self.aim = V.copy(), np.zeros_like(V), V.copy()
        self.contact, self.solid, self.good = np.zeros(len(V), bool), np.nonzero(~c["main"] & ~c["ride"])[0], np.nonzero(c["main"])[0]
        loose, all_ = (np.bincount(c["part"][near], w_, len(V))[c["part"][near]] for w_ in (free[near] > .05, None))
        self.still = near[loose < .1 * all_]  # an obi with its cord, a band, a collar: the bones hold them
        self.rider, r, lead = None, np.unique(c["glue"][c["ride"]]), c["T"][c["main"][c["T"]].all(1)]
        if len(r) and len(lead):
            tri, bary, _, Q = geom.Surface(V, lead).closest(V[r], max_dist=.5)
            L = lead[tri]
            off = np.einsum("nji,nj->ni", _frames(V, L), V[r] - Q)
            side = np.zeros(len(V))
            for p in np.unique(c["part"][r]):
                k = c["part"][r] == p
                side[r[k]] = 1 if (off[k, 2] > 3e-4).mean() >= .4 else -1  # a border that is folded round the edge lies on both sides and shows outside
            self.rider = r, lead, L, bary, off, side, c["T"][c["ride"][c["T"]].all(1)]
        self.tree = cKDTree(V[self.good]) if len(self.solid) and len(self.good) else None

    def frame(self, old, new, bend, seat, still, air=None, back=None):
        """A thirtieth of a second: the skin goes from state `old` to `new`, the bones end at `bend`. still: nothing moves any more, the cloth settles.
        air: how fast the air goes along with somebody who walks (x, y, z in m/s); then legs are quick and the cloth looks for them more often. back: the way their back looks, for those who are upright."""
        X, vel, ids, per = self.X, self.vel, self.ids, STEPS // FRAMES
        often, reach = 10 if still else 5 if air is None else 3, .05 if air is None else .07
        walks, air = air is not None, np.zeros(3) if air is None else air
        gap = self.gap + WIDE * self.low if walks else self.gap
        (skin, wall, normals, tris), after = old, new[0]
        Q, N, move = np.zeros_like(X), np.zeros_like(X), np.zeros_like(X)
        aim1 = flesh.place(self.V, self.m.W, bend, None)
        hold, a0, a1 = self.hold, self.aim[ids], aim1[ids]
        if back is None:
            self.lost[:] = False
        else:
            far = _passed(old[1], X[ids], self.side, back)
            self.lost = np.abs(far) > .008
            hold = np.where(self.lost, .3, hold)
            a1 = np.where(self.lost[:, None], X[ids] + back * (far + .01 * np.sign(far))[:, None] + a1 - a0, a1)
            a0 = np.where(self.lost[:, None], X[ids] + back * (far + .01 * np.sign(far))[:, None], a0)
        box = seat + np.array([-self.cut, self.cut, -self.cut, self.cut, .5 * self.cut, self.cut]) if seat[4] else seat
        tight = []
        if self.glide:  # a thread that grew longer than it was sewn is caught between body, seat and floor: its ends slip until it is whole again, except where somebody sits on them
            long = np.linalg.norm(X[self.E[:, 0]] - X[self.E[:, 1]], axis=1) - self.r
            tight = np.unique(self.E[(long > .10 * self.r) & (long > .0015)])
        for k in range(per):
            if k % often == 0:
                tri, bary, _, pts = wall.closest(X[ids], max_dist=reach)
                hit = (tri >= 0) & (self.free[ids] > .03) & ~self.lost  # what is held lies right already
                i, t = ids[hit], tris[tri[hit]]
                self.contact[:] = False
                self.contact[i] = True
                n = geom.normalize(np.einsum("nk,nkd->nd", bary[hit], normals[t]))
                step = np.einsum("nk,nkd->nd", bary[hit], after[t] - skin[t]) / per
                Q[i], N[i], move[i] = pts[hit] + step * k, n, step
            P = X.copy()
            vel[ids, 1] -= 9.81 * DT
            X[ids] += vel[ids] * DT
            X[ids] += (a0 + (a1 - a0) * ((k + 1) / per) - X[ids]) * hold[:, None]
            Q += move
            _springs(X, self.w, self.B, self.rb, self.ab)
            for _ in range(7 if walks else 12 if self.glide else 4):
                _springs(X, self.w, self.E, self.r, self.a)
            G = P
            if len(tight):
                i = tight[~(self.contact[tight] & (N[tight, 1] < -.5))]
                G = P.copy()
                G[i] = X[i] - move[i]
            _rest(X, G, self.w, Q, N, self.contact, gap, move, .15 if walks else .5, -9.0 if walks else .003, box, box[4] > .05)
            if walks:  # a train slides over the floor
                d = ids[X[ids, 1] < .003]
                X[d, 1] = .003
                X[d] -= .3 * (X[d] - P[d]) * [1, 0, 1]
            vel = ((X - P) / DT - air) * (.955 if still else .985)
            vel *= np.minimum(1, 4 / np.maximum(np.linalg.norm(vel, axis=1), 1e-9))[:, None]
            vel += air
        self.X, self.vel, self.aim = X, vel, aim1

    def _ride(self, X):
        """Puts linings, borders and zips where their garment went, each on its own side of it"""
        r, lead, L, bary, off, side, T = self.rider
        X, turn = X.copy(), _frames(X, L)
        X[r] = np.einsum("nk,nkd->nd", bary, X[L]) + np.einsum("nij,nj->ni", turn, off)
        S, up, n = geom.Surface(X, lead), _frames(X, lead)[:, :, 2], np.zeros_like(X)
        near = cKDTree(X[lead].mean(1)).query(X[r], min(32, len(lead)))[1].reshape(len(r), -1)
        inner = side[r, None] < 0
        n[r] = np.where(inner, geom.normalize(up[near].mean(1)), turn[:, :, 2]) * side[r, None]  # a lining goes away from the garment as a whole: the way off one side of a narrow fold leads out through its other side
        most, gone = np.where(side < 0, .08, .04), np.zeros(len(X))  # it has room; a border in the crease of a lap comes out of it
        for _ in range(4):  # the straight threads of both layers cut a fold at different places
            push, d = np.zeros(len(X)), geom.normalize(n[T].sum(1))
            for b in ((1 / 3, 1 / 3, 1 / 3), (.5, .5, 0), (0, .5, .5), (.5, 0, .5)):
                t, hit = S.raycast(np.einsum("k,nkd->nd", np.array(b), X[T]), d, 1e-6, .08)
                bad = (hit >= 0) & (t < most[T[:, 0]]) & ((up[hit] * d).sum(1) * side[T[:, 0]] > 0)
                np.maximum.at(push, T[bad].ravel(), np.repeat(t[bad] + .002, 3))
            push = np.minimum(push, most - gone)
            if push.max() <= 0:
                break
            gone += push
            X[r] += n[r] * push[r, None]
        return X

    def shift(self, bend):
        """Metres from where the bones put the points to where they lie; None when it went wrong"""
        X, bones = self.X, flesh.place(self.V, self.m.W, bend, None)
        if self.rider is not None and np.isfinite(X).all():
            X = self._ride(X)
        X = X.copy()
        for i in (self.tied, self.still):  # cloth under an obi stays there
            X[i] = bones[i]
        X = X[self.c["glue"]]
        if self.tree is not None:
            for p in np.setdiff1d(self.c["part"][self.solid], self.c["part"][self.still]):
                i = self.solid[self.c["part"][self.solid] == p]
                X[i] = strings.along(self.V, X, self.good, self.tree, i) if np.ptp(self.V[i], axis=0).max() > .15 else strings.carry(self.V, X, self.good[np.unique(self.tree.query(self.V[i].mean(0), 12)[1])], i)
        return (X - bones).astype(np.float32) if np.isfinite(X).all() else None


WIDE = .012  # metres that cloth keeps away from a shin in motion: threads are straight, a shin is thin
DRAG = .22  # share of the speed of somebody who walks that their skirt feels as wind; all of it would blow it straight out behind
TURN = 26  # frames until the pose is reached; after that the cloth settles


def _fall(ch, sc, ms, rot, st, more=(), keep=0, walks=False):
    """Goes from the rest pose into the pose `rot`, lets the cloth settle and then follows the matrices `more` (one entry per thirtieth of a second).
    st: what the person sits on (poses.Pose.seat) or None. -> skin, {garment: layer}, [{garment: metres to add}] for the settled pose or for the entries of `more` from number
    `keep` on, and at last the bones and the state of the skin at the end. walks: on the way somewhere, the air stays behind and a wrap opens below the knee."""
    from . import outfit
    from .outfit import fit

    first = min(m.meta.get("layer", 0) for m in ms)
    below = [p for p in outfit.clothed(ch)[0] if p.layer < first and not fit.skirt(p.item)]  # trousers under a coat, not the coat itself
    thick = np.asarray(fit.thickness(ch, below), np.float64) if below else np.zeros(model.base().nv)
    most = np.full(len(thick), .012)
    if walks:  # a heel is lifted into the hem at every step: the shoe on it counts as well
        most[np.asarray(model.base().weights[:, [i for i, n in enumerate(model.base().deform_names) if "foot" in n or "toe" in n]].sum(1)).ravel() > .5] = .035
    thick = np.minimum(thick, most)
    body = _Body(ch, sc, thick, rot)
    ease = np.linspace(0, 1, TURN + 1)
    ease = ease * ease * (3 - 2 * ease)
    seat = np.zeros(6)
    if st:
        (cx, cz), (w, d) = st["centre"], st["size"]
        e = .009  # the straight threads between two points must clear the edge too
        seat = np.array([cx - w / 2 - e, ROUND + e, cz - d / 2 - e, cx + w / 2 + e, st["top"] + body.lift + .5 * e, cz + d / 2 + e], np.float64)
    order = sorted(ms, key=lambda m: m.meta.get("layer", 0))
    stride = walks or not st and not len(more) and _raised(list(sc.skeleton.names), np.asarray(sc.skeleton.rest)[:, :3, 3], body.pose(1)) < 60
    sheets = [_Sheet(sc, ms, m, i, body, stride) for i, m in enumerate(order)]
    bend = flesh.Bend(body.pose(0), sc.skeleton)
    old, out = body.state(bend), []
    for f in range(TURN + 14 if len(more) else FRAMES):
        if f < TURN:
            bend = flesh.Bend(body.pose(ease[f + 1]), sc.skeleton)
        new = body.state(bend) if f < TURN else old
        now = seat.copy()
        now[4] *= np.interp(f, [.4 * TURN, TURN - 1], [0, 1])  # the block comes up from below and lifts the tail of a coat, instead of appearing inside it
        for s in sheets:
            s.frame(old, new, bend, now, f >= TURN)
        old = new
    fallen = lambda: {k: v for k, v in ((s.m.name, s.shift(bend)) for s in sheets) if v is not None}
    h = list(sc.skeleton.names).index("hips") if walks else 0
    at = np.array([D[h] @ np.r_[sc.skeleton.rest[h, :3, 3], 1.0] for D in more])[:, :3] if walks else None
    for k, D in enumerate(more):
        bend = flesh.Bend(D, sc.skeleton)
        new = body.state(bend)
        a, b = max(k - 5, 0), min(k + 6, len(more) - 1)
        air = (at[b] - at[a]) * [1, 0, 1] / (b - a) * 30 * (1 - DRAG) if walks and b > a else np.zeros(3) if walks else None
        for s in sheets:
            s.frame(old, new, bend, seat, False, air, -geom.normalize(D[h, :3, 2][None] * [1, 0, 1])[0] if walks and D[h, 1, 1] > .75 else None)
        old = new
        if k >= keep:
            out.append(fallen())
    if not len(more):
        out.append(fallen())
    return body, {m.name: m.meta.get("layer", 0) for m in order}, out, bend, old


def _put(sc, shifts):
    now = key(sc.pose)
    for m in sc.meshes:
        on = getattr(m, "rides", None)  # fur goes where its coat goes (hm/outfit/pile.py)
        m.shift = shifts.get(m.name) if on is None else (on[1] @ shifts[on[0]]).astype(np.float32) if on[0] in shifts else None
        if m.shift is not None:
            m.meta["shift_of"] = now


def hems(sc):
    """{garment: metres} for somebody who walks: the heel that is lifted behind, or a shin in front, takes the hem along instead of coming through it. Seen from behind (and from the
    front), a map says how far legs and shoes reach out of the cloth; the cloth moves by that much there, less and less up to the hip and to the sides, all layers together."""
    ms = [m for m in sc.meshes if _loose(m)] if sc.pose is not None else []
    names, out = list(sc.skeleton.names), {}
    if not ms or "left_foot" not in names:
        return out
    from scipy.ndimage import map_coordinates, maximum_filter

    bend, D, J = flesh.Bend(sc.pose, sc.skeleton), np.asarray(sc.pose, np.float64), np.asarray(sc.skeleton.rest)[:, :3, 3]
    shin, hard = [i for i, n in enumerate(names) if any(k in n for k in ("knee", "foot", "toe"))], []
    for m in sc.meshes:
        if m.W is not None and m.role in ("body", "garment") and not any(m is q for q in ms):
            W = m.W.tocsr()
            k = np.nonzero(np.asarray(W[:, shin].sum(1)).ravel() > .5)[0]
            if len(k):
                hard.append(flesh.place(np.asarray(m.V)[k], W[k], bend, None))
    if not hard:
        return out
    h = names.index("hips")
    hips = D[h, :3, :3] @ J[h] + D[h, :3, 3]
    back = geom.normalize((-D[h, :3, 2] * [1, 0, 1])[None])[0]
    side = np.cross([0.0, 1.0, 0.0], back)
    n, cell, top = (121, 121), .01, hips[1] - .10
    fine = lambda P: np.stack([np.clip((P - hips) @ side / cell + n[0] // 2, 0, n[0] - 1), np.clip(P[:, 1] / cell, 0, n[1] - 1)])
    see = lambda P: tuple(fine(P).round().astype(int))
    legs, cloth = np.concatenate(hard), {m.name: flesh.place(np.asarray(m.V), m.W, bend, None) for m in ms}
    axis = lambda y: np.interp(y, [J[names.index("left_foot"), 1], J[names.index("left_knee"), 1], J[h, 1]], [J[names.index("left_foot"), 2], J[names.index("left_knee"), 2], J[h, 2]])
    for way in (1.0, -1.0):
        reach = np.full(n, -9.0)
        np.maximum.at(reach, see(legs), way * (legs @ back))
        reach = maximum_filter(reach, 5)  # skin and shoes have points every few centimetres only
        need, on = np.zeros(n), {}
        for m in ms:
            P = cloth[m.name]
            d = np.clip(-way * (np.asarray(m.V)[:, 2] - axis(np.asarray(m.V)[:, 1])) / .05, 0, 1)  # the half of the skirt that looks this way
            on[m.name] = d * (P[:, 1] < top)
            at = see(P)
            np.maximum.at(need, at, np.where(on[m.name] > .5, reach[at] + .012 - way * (P @ back), 0))
        a, y = np.nonzero(need > .001)
        if not len(a):
            continue
        push, Y = np.zeros(n), np.arange(n[1])
        for i in range(n[0]):
            wide = need[a, y] * np.exp(-((a - i) * cell / .12) ** 2)
            push[i] = (wide[:, None] * np.clip((top / cell - Y[None]) / np.maximum(top / cell - y[:, None], 1), 0, 1)).max(0)
        for m in ms:
            out[m.name] = out.get(m.name, 0) + (way * on[m.name] * map_coordinates(push, fine(cloth[m.name]), order=1))[:, None] * back
    return {k: v.astype(np.float32) for k, v in out.items() if np.abs(v).max() > .002}


def lay(sc):
    """Hems over lifted heels, for the pose the scene has now"""
    got = hems(sc)
    if got or any(m.shift is not None for m in sc.meshes):
        _put(sc, got)


def apply(ch, sc):
    """Lets the loose garments of a posed scene fall when somebody sits, squats or lies in a skirt or a long coat, and lays the hem over the heel of somebody who walks."""
    ms = wanted(ch, sc)
    if not ms:
        lay(sc)
    if ms:
        rot = ch.posing(sc.thick)
        _, layers, out, bend, state = _fall(ch, sc, ms, rot, rot.seat if ch.values.get("pose.seat", True) else None)
        _give_way(sc, out[0], layers, bend, state)
        _put(sc, out[0])


class Film:
    """Loose cloth of a clip: `frames` has {garment: metres to add after the bones} for every frame"""

    def __init__(self, body, layers, frames, walks=False):
        self.body, self.layers, self.frames, self.walks = body, layers, frames, walks

    def dress(self, sc, k):
        """Puts frame `k` on the meshes of a scene that already has the pose of this frame; None takes everything off."""
        got = {}
        if k is not None:
            bend, got = flesh.Bend(sc.pose, sc.skeleton), dict(self.frames[k])
            _give_way(sc, got, self.layers, bend, self.body.state(bend), self.walks)
        _put(sc, got)


def _long(ms, names, J):
    """Does one of the garments end below the knee?"""
    return "left_knee" in names and min(float(np.asarray(m.V)[:, 1].min()) for m in ms) < J[names.index("left_knee"), 1] - .05


def _strides(names, J, D):
    """Metres that a foot goes forward and back, or to the side, below the hips in a clip: 0.1 for somebody who stands and talks, 0.7 for a walk"""
    if "left_foot" not in names:
        return 0.0
    at = lambda n: np.array([(d[names.index(n)] @ np.r_[J[names.index(n)], 1.0])[[0, 2]] for d in D])
    h = at("hips")
    return max(float(np.ptp(at(s + "_foot") - h, axis=0).max()) for s in ("left", "right"))


def film(ch, sc, D, rot, loop=False, seat=None, way=None):
    """How loose cloth falls in a clip in which somebody sits, kneels, crouches or lies, or takes steps in a skirt or a coat that ends below the knee -> Film. None when nothing
    hangs loose, for somebody who stands or walks in a short skirt (there the skirt bones swing it well enough) and for one who turns upside down (there they keep it in place).
    D: matrices of all bones for every frame, 30 a second; rot(k): pose (poses.Pose) of frame k; seat: what they sit on, as in poses.Pose; way: metres (x, y, z) that a loop
    covers and that were taken out of D: the cloth trails behind somebody who walks on the spot too."""
    ms = [m for m in sc.meshes if _loose(m)]
    names, J, D = list(sc.skeleton.names), sc.skeleton.rest[:, :3, 3], [np.asarray(d, np.float64) for d in D]
    hips = names.index("hips") if "hips" in names else 0
    if not ms or min(d[hips, 1, 1] for d in D) < -.3:
        return None
    walks = not seat and np.mean([_raised(names, J, d) for d in D[::3]]) < 45
    if walks and (not _long(ms, names, J) or _strides(names, J, D) < .2):
        return None
    turn = rot
    if walks and way is not None:
        go = np.asarray(way, float) * [1, 0, 1]
        D = [d.copy() for d in D]
        for k, d in enumerate(D):
            d[:, :3, 3] += go * k / (len(D) - 1)

        def turn(k):
            r = rot(k)
            r.root = tuple(np.asarray(r.root) + go * k / (len(D) - 1))
            return r
    n = min(24, len(D) - 1) if loop else 0
    start, lead = turn(len(D) - 1 - n if n else 0), []
    if n:  # what came before a loop is its own end, only somewhere else if it travels
        way = D[0][hips, :3, 3] - D[-1][hips, :3, 3]
        lead = [d.copy() for d in D[-1 - n:-1]]
        for d in lead:
            d[:, :3, 3] += way
        start.root = tuple(np.asarray(start.root) + way)
    if walks:  # the way begins where the person stood when the clothes were put on
        o = np.asarray(start.root) * [1, 0, 1]
        start.root = tuple(np.asarray(start.root) - o)
        lead = [d.copy() for d in lead + D]
        for d in lead:
            d[:, :3, 3] -= o
        D = []
    e = min(10, n // 2)
    body, layers, out, _, _ = _fall(ch, sc, ms, start, seat, lead + D, n - e, walks)
    before, out = out[:e], out[e:]
    for j, b in enumerate(before + out[:1] if e else []):  # the last frames pass over into those before the first one: no jerk where it starts again
        k, w = len(out) - 1 - e + j, (j + 1) / (e + 1)
        w = 1.0 if j == e else w * w * (3 - 2 * w)
        out[k] = {i: ((1 - w) * out[k].get(i, 0) + w * b.get(i, 0)).astype(np.float32) for i in {**out[k], **b}}
    return Film(body, layers, out, walks)
