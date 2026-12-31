"""Form that averaging many scans wiped out, put back for each character: the fold of the upper eyelid and crisp features.

Eyelids. On the base model the lid runs smoothly into the brow. `lay` lays the skin between lashes and brow again: a platform that
rests on the eyeball, the crease, and the soft skin above it that hangs a little over the platform. The rows of vertices slide
along the lid, so that one row (`CREASE`) always lies exactly in the crease. The crease therefore has the same place on the
texture for everybody, and hm/skin/wrinkles.py draws its fine line there.

    V, unfold = lay(V, eyes, {"height": 3.8, "depth": 2.4, ...})      millimetres
    V = crisp(V, 1.0)                                                 lips, nose wings, ears, jaw ... with the edges real ones have
    more = closing(V, eyes, unfold)                                   what a blink lacks on this person: lids that meet, a fold that opens
"""
from __future__ import annotations

import functools

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from . import geom, model

LASH, CREASE = 3, 9  # row 0 is the inner edge of the lid, row 3 the lash line, row 9 the crease
SHARE = np.array([0, .14, .28, .43, .60, .80, 1.0])  # where rows 3-9 lie between lashes and crease
SINK = np.array([0, .03, .14, .34, .60, .86, 1.0])  # how deep they sink there
REST = {"height": 3.6, "depth": 2.4, "lip": .25, "over": .5, "hollow": .9, "outer": .0, "inner": .45, "full": 0.0}


@functools.lru_cache(maxsize=1)
def rows():
    """{"l": (17, n) vertex ids of the upper lid from the nose outward, "r": ..., "low_l", "low_r": (9, m) the lower lid, "u": 0..1 along the upper lid (a little more beyond the outer corner)}"""
    b = model.base()
    z = np.load(b.dir / "shapes.npz")
    G, L = z["lid_rows"].astype(np.int64), z["lid_low"].astype(np.int64)
    return {"l": G, "r": b.mirror[G], "low_l": L, "low_r": b.mirror[L], "u": z["lid_u"].astype(np.float64)}


def _s(a, c, x):
    t = np.clip((x - a) / (c - a), 0, 1)
    return t * t * (3 - 2 * t)


def crease_line(p):
    """Height of the crease above the lashes (mm) and its strength (0..1) along the lid."""
    u = rows()["u"]
    rise = p["inner"] + (1 - p["inner"]) * _s(.0, .42, u)
    h = p["height"] * rise * (1 - .22 * _s(.62, 1.02, u))
    a = .10 * np.clip(.35 - p["inner"], 0, .35) / .35  # a tapered fold starts a little away from the corner
    w = _s(.02 + a, .24 + a, u) * (1 - .35 * _s(.72, .92, u)) * (1 - _s(.86, 1.02, u))
    return h, w


def lay(V, eyes, params):
    """Returns the skin with folded lids and the move that takes the fold out again when the eye closes: (V, {"l": (ids, d), "r": ...})."""
    b, R = model.base(), rows()
    out, un = V.copy(), {}
    for s in ("l", "r"):
        p = {**REST, **params, **params.get(s, {})}
        ids = R[s]
        c, r = np.asarray(eyes[s][0], np.float64), eyes[s][1]
        X = V[ids].astype(np.float64)
        n = ids.shape[1]
        h, w = crease_line(p)
        u = R["u"]
        L = np.concatenate([np.zeros((1, n)), np.cumsum(np.linalg.norm(np.diff(X[LASH:], axis=0), axis=2), 0)]) * 1000  # mm above the lashes
        T = L.copy()  # where each row goes
        over = np.maximum(p["over"] + p["outer"] * _s(.45, .95, u) * (h + 1.0), -.6)
        top = .55 * h + .25  # the fold may rest on the lashes, never fall through them
        over = np.where(over > .6 * top, .6 * top + .4 * top * np.tanh((over - .6 * top) / (.4 * top)), over)
        k = CREASE - LASH
        T[:k + 1] = SHARE[:, None] * h
        T[k + 1] = h + .85
        T[k + 2] = h + .45 * .85 + .52 * np.maximum(L[k + 2] - h * .9, 2.0)
        T[k + 3] = .45 * T[k + 3] + .55 * np.maximum(T[k + 2] + 2.3, h + .80 * (L[k + 3] - h * .5))
        T[k + 4] = .85 * T[k + 4] + .15 * (T[k + 3] + 3)
        T = L + (T - L) * _s(0, .5, w)[None] ** .5
        T = np.maximum.accumulate(T, 0)
        Y = np.empty_like(X[LASH:])
        for i in range(n):
            for a in range(3):
                Y[:, i, a] = np.interp(T[:, i], L[:, i], X[LASH:, i, a])
        q = Y - c
        d = np.linalg.norm(q, axis=2)
        e = q / d[..., None]
        fwd = .5 * e + np.array([0, 0, .5])
        fwd /= np.linalg.norm(fwd, axis=2, keepdims=True)
        up = np.gradient(Y, axis=0)
        up /= np.maximum(np.linalg.norm(up, axis=2, keepdims=True), 1e-9)
        gap = (d - r) * 1000  # mm of tissue over the eyeball
        sink = np.zeros_like(T)
        room = np.maximum(gap[:k + 1] - (1.9 + .5 * SHARE[:, None]) - .4 * p["full"], 0)  # never thinner than a real lid
        sink[:k + 1] = np.minimum(SINK[:, None] * p["depth"], np.maximum(room, 0)) - p["full"] * np.sin(np.pi * SHARE)[:, None] * .7
        S = p["hollow"]
        sink[k + 1] = .45 * S - p["lip"]
        sink[k + 2] = .85 * S - .8 * p["lip"]
        sink[k + 3] = S - .35 * p["lip"]
        sink[k + 4] = .72 * S
        sink[k + 5] = .34 * S
        sink[k + 6] = .08 * S
        drop = np.zeros_like(T)
        drop[k + 1:k + 6] = np.array([1.0, .82, .52, .22, .06])[:, None] * over
        push = np.zeros_like(T)  # skin that hangs lower also hangs further out, or it would cut into the lid under it
        push[k + 1:k + 5] = np.array([.30, .34, .20, .07])[:, None] * np.maximum(over, 0)
        Y = Y + (-sink[..., None] * e + push[..., None] * fwd - drop[..., None] * up) * w[None, :, None] * 1e-3
        D = Y - X[LASH:]
        out[ids[LASH:]] = (X[LASH:] + D).astype(V.dtype)
        un[s] = ids[LASH + 1:].ravel(), (-.88 * D[1:]).reshape(-1, 3).astype(np.float32)
    return out, un


# ---------------------------------------------------------------- closing the eye
ROLL = np.array([1, 1, 1, 1, .98, .95, .90, .83, .74, .64, .53, .42, .31, .21, .12, .05, 0])  # how much of the way of the lid's edge each row goes along
HOLD = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, .85, .6, .35, .15, 0, 0, 0])  # rows that keep their distance from the eyeball while the lid slides over it
LAP = .35  # millimetres by which closed lids overlap
RIM, REACH = 4, 15  # rows of a lid's edge that move as one piece; how many vertices further a correction fades out


def _move(name):
    b = model.base()
    return b.expr[:, b.expr_names.index(name)].toarray().reshape(-1, 3).astype(np.float64)


def _polar(X, c):
    """Points around an eye as (angle to the side, angle upward, distance)."""
    q = X - c
    d = np.linalg.norm(q, axis=-1)
    return np.arctan2(q[..., 0], q[..., 2]), np.arcsin(np.clip(q[..., 1] / np.maximum(d, 1e-9), -1, 1)), d


def _place(a, h, d, c):
    return c + np.stack([np.cos(h) * np.sin(a), np.sin(h), np.cos(h) * np.cos(a)], -1) * d[..., None]


def _missing(X, s, eye):
    """Angle that each column of the upper lid still has to turn up (down if negative) until its edge rests on the lower lid."""
    R = rows()
    c, u = np.asarray(eye[0], np.float64), R["u"]
    n = int(np.argmin(np.abs(u - 1))) + 1
    a, h, _ = _polar(X[R[s][1, :n]], c)
    la, lh, _ = _polar(X[R["low_" + s][1]], c)
    o = np.argsort(la)
    u = u[:n]
    return np.interp(a, la[o], lh[o]) - LAP * 1e-3 / eye[1] * _s(0, .15, u) * (1 - _s(.85, 1, u)) - h


def _turn(X, s, eye, angle):
    """Turn the columns of the upper lid about the eyeball (in place). The skin above them goes along less and less."""
    c = np.asarray(eye[0], np.float64)
    ids = rows()[s][::-1, :len(angle)]  # the edge comes last: it wins where columns run together in the corners
    a, h, d = _polar(X[ids], c)
    X[ids] = _place(a, h + ROLL[::-1, None] * angle, d, c)
    return X


@functools.lru_cache(maxsize=1)
def _around():
    """How a move of the edges of the lids carries on into the skin: {"l": (edge ids, ids around them, matrix), ...}. The smoothest field that
    fits the edges and fades to nothing about two centimetres away, so nothing folds where the two lids join."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu

    from . import geom

    b, R, out = model.base(), rows(), {}
    e, _ = geom.unique_edges(b.F[b.faces_of("head")])
    w = 1 / np.maximum(np.linalg.norm(b.V[e[:, 0]] - b.V[e[:, 1]], axis=1), 2e-4)
    A = sp.coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(b.nv, b.nv)).tocsr()
    D = sp.identity(b.nv, format="csr") - sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)) @ A
    for s in ("l", "r"):
        n = int(np.argmin(np.abs(R["u"] - 1))) + 1
        rim = np.unique(np.concatenate([R[s][:RIM, :n].ravel(), R["low_" + s][:RIM].ravel()]))
        far = np.full(b.nv, 99)
        far[rim] = 0
        now = rim
        for k in range(1, REACH + 1):
            nxt = np.unique(A[now].indices)
            now = nxt[far[nxt] == 99]
            far[now] = k
        free = np.nonzero((far > 0) & (far <= REACH))[0]
        K = (D[:, free].T @ D[:, free]).tocsc()
        out[s] = rim, free, -splu(K).solve((D[:, free].T @ D[:, rim]).toarray())
    return out


@functools.lru_cache(maxsize=1)
def _lining():
    """Inside of the eye sockets behind the edge of the lids: {"l": (ids, metres that they stay below the surface of the eyeball), ...}"""
    from . import geom

    b, R, out = model.base(), rows(), {}
    A, sock = geom.adjacency(b.nv, b.F[b.faces_of("head")]).tocsr(), b.group("eye_sockets")
    for s in ("l", "r"):
        now = np.unique(np.concatenate([R[s][0], R["low_" + s][0]]))
        k = np.full(b.nv, -1)
        k[now] = 0
        for i in range(1, 60):
            nxt = np.unique(A[now].indices)
            now = nxt[sock[nxt] & (k[nxt] < 0)]
            if not len(now):
                break
            k[now] = i
        ids = np.nonzero(k > 0)[0]
        out[s] = ids, np.where(k[ids] == 1, -.0006, np.minimum(.0002 + .0004 * (k[ids] - 2), .003))  # the first ring only stays below the lid: the tear film leans on it
    return out


def tuck(X, eyes, gaze=None):
    """Keep the lining of the sockets inside the eyeballs (in place), or it shows through the thin skin at the corners of the eye."""
    for s, (ids, deep) in _lining().items():
        c, r = np.asarray(eyes[s][0], np.float64), eyes[s][1]
        q = X[ids] - c
        d = np.linalg.norm(q, axis=1)
        u = q / np.maximum(d, 1e-9)[:, None]
        ball = np.where(deep < 0, model.eye_radius(u @ (np.array([0, 0, 1.0]) if gaze is None else np.asarray(gaze[s], np.float64)), r), r)  # the first ring follows the bulge of the cornea under a closing lid
        X[ids] = (c + u * np.minimum(d, ball - deep)[:, None]).astype(X.dtype)
    return X


def closing(V, eyes, unfold):
    """{expression: (vertex ids, move)}: what the stored face shapes lack on this person. The stored blink belongs to the average eye and drags the
    outer corner down; with this the lids of any eye meet in a calm curve between the corners, and the fold opens into a smooth lid on the way."""
    b, R, out = model.base(), rows(), {}
    for s, side in (("l", "Left"), ("r", "Right")):
        i, d = unfold[s]
        flat = np.zeros((b.nv, 3))
        flat[i] = d
        blink, look = _move("eyeBlink" + side), _move("eyeLookDown" + side)
        X, open_, c = V + blink + flat, V + flat, np.asarray(eyes[s][0], np.float64)
        Y = X.copy()
        # the lower edge: corners keep their height, the middle is a little flatter than on the open eye, all of it moves smoothly toward the nose
        low = R["low_" + s][:RIM][::-1]
        a, h, far = _polar(X[low], c)
        a0, h0, own = _polar(open_[low], c)
        t = np.clip((a0[-2] - a0[-2, 0]) / (a0[-2, -1] - a0[-2, 0]), 0, 1)
        e = h0[-2]
        Y[low] = _place(a0 + .7 * (a - a0)[-2, -1] * t ** 2, h0 + .22 * np.maximum(e[0] + (e[-1] - e[0]) * t - e, 0), own, c)
        # the upper edge comes down onto it
        turn = _missing(Y, s, eyes[s])
        up = R[s][:RIM, :len(turn)][::-1, 1:-1]
        a, h, _ = _polar(X[up], c)
        a0, h0, own = _polar(open_[up], c)
        k = RIM - 2  # the row that meets the other lid
        Y[up] = _place(a0 + (a - a0)[k], h0 + (h - h0)[k] + turn[1:-1], own, c)  # as one piece: the edge turns with the lid, and the lashes with it
        # and the skin around both follows
        rim, free, M = _around()[s]
        Y[free] = X[free] + M @ (Y - X)[rim]
        ids = R[s][RIM:, :len(turn)][::-1]
        q = Y[ids] - c
        far, own = np.linalg.norm(q, axis=2), np.linalg.norm(open_[ids] - c, axis=2)
        w = HOLD[RIM:][::-1, None] * _s(0, .2, R["u"][:len(turn)]) * (1 - _s(.7, .98, R["u"][:len(turn)]))
        Y[ids] = c + q * ((far + w * (own - far)) / far)[..., None]
        tuck(Y, eyes)
        mid = R[s][LASH, R["u"].size // 2]
        part = float(np.clip(np.linalg.norm(look[mid]) / max(np.linalg.norm(blink[mid]), 1e-9), 0, 1))  # looking down lowers the lid part of the way
        for n, m in (("eyeBlink" + side, Y - V - blink), ("eyeLookDown" + side, part * flat)):
            k = np.nonzero(np.abs(m).max(1) > 1e-7)[0]
            out[n] = k, m[k].astype(np.float32)
    return out


@functools.lru_cache(maxsize=1)
def _cushion():
    """Skin that slides over gums and teeth: (its vertices, how much each belongs to the red of the lips, averaging over neighbours, outer vertices of gums and teeth, faces of both)"""
    b = model.base()
    F = b.F[b.faces_of("gums", "teeth")]
    hard = np.unique(F)
    c = np.array([0, b.V[hard, 1].mean(), b.V[hard, 2].min()])  # middle of the dental arch, at the back teeth
    N = model.vertex_normals(b.V, b)
    q = (b.V[hard] - c) * [1, 0, 1]
    hard = hard[(N[hard] * [1, 0, 1] * q).sum(1) > .3 * np.linalg.norm(q, axis=1)]  # cheek side only, not the side of the tongue
    red = b.group_weight("upper_lip") + b.group_weight("lower_lip")
    near = cKDTree(b.V[hard]).query(b.V)[0]
    i = np.nonzero((near < .030) & b.group("skin_exterior") & ~b.group("mouth_sock") & (b.V[:, 2] > c[2] - .01))[0]
    at = np.full(b.nv, -1)
    at[i] = np.arange(len(i))
    e = at[geom.unique_edges(b.F)[0]]
    e = e[(e >= 0).all(1)]
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(i),) * 2).tocsr()
    return i, np.clip(red[i], 0, 1), sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A, hard, F


CALM_MOUTH = ("eyeB", "eyeL", "eyeW", "eyeS", "brow")  # shapes that leave the mouth alone
TISSUE = .0030  # metres of flesh that always stay between gums and the face


def cushion(Y, V, roll=0.0):
    """Keeps the gums inside the face (in place): a wide smile pulls the skin of the chin back, on some people through the bone. V: the same face at rest. roll: how far the lips are
    rolled in on purpose, between the teeth."""
    i, red, avg, hard, F = _cushion()

    def clear(X):
        N = np.zeros((len(X), 3))
        n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
        for k in range(4):
            for c in range(3):
                N[:, c] += np.bincount(F[:, k], n[:, c], len(X))
        N = geom.normalize(N[hard])
        d, j = cKDTree(X[hard]).query(X[i], k=4)
        w = 1 / (d + 1e-4)
        w /= w.sum(1, keepdims=True)
        n = geom.normalize((w[..., None] * N[j]).sum(1))
        return ((X[i] - (w[..., None] * X[hard][j]).sum(1)) * n).sum(1), n

    s, n = clear(np.asarray(Y, np.float64))
    flesh = TISSUE + (.0006 - TISSUE) * red
    if (s > flesh).all():
        return Y
    s0 = clear(np.asarray(V, np.float64))[0]
    need = np.clip(np.minimum(s0, flesh) - s, 0, .012) * (1 - min(1.0, 1.5 * roll) * red)
    if need.max() < 2e-5:
        return Y
    push = need
    for _ in range(8):  # the skin around gives way too, no dents
        push = np.maximum(need, .35 * push + .65 * (avg @ push))
    for _ in range(3):
        n = geom.normalize(.4 * n + .6 * (avg @ n))
    Y[i] += (push[:, None] * n).astype(Y.dtype)
    return Y


def face_points(ch, expression, gaze=None):
    """The skin with an expression: (plain sum of the stored face shapes, the real one: lids meet, unfold, never cross and rest on the eyeballs)."""
    b, sh, more = model.base(), ch.shape, ch.lid_moves()
    X = sh.V.astype(np.float64)
    Y = X.copy()
    for k, w in expression.items():
        if not w or k not in b.expr_names:
            continue
        d = w * _move(k)
        X, Y = X + d, Y + d
        if k in more:
            i, m = more[k]
            Y[i] += w * m
    for s in ("l", "r"):
        far = np.maximum(_missing(Y, s, sh.eye[s]) - np.maximum(_missing(sh.V.astype(np.float64), s, sh.eye[s]), 0), 0)
        if far.max() > 1e-5:
            _turn(Y, s, sh.eye[s], far)
    if any(w and k[:4] not in CALM_MOUTH for k, w in expression.items()):
        cushion(Y, sh.V, max(expression.get("mouthRollLower", 0), expression.get("mouthRollUpper", 0)))
    Y = Y.astype(np.float32)
    push = model.rest_lids(Y.copy(), sh.eye, gaze, b=b) - Y
    for s in ("l", "r"):  # the lining of the socket lies inside the eyeball and has to stay there: pushed out it would pierce the lid
        ids = model._lid_zone(b)[s][0]
        push[ids] *= np.clip((np.linalg.norm(sh.V[ids] - sh.eye[s][0], axis=1) - sh.eye[s][1] + .0012) / .0008, 0, 1)[:, None]
    return X, tuck(Y + push, sh.eye, gaze)


# ---------------------------------------------------------------- calm eyes
CALM = {"up": (4.15, .45, 4.27, .84), "low": (5.15, .36, 6.50, .75)}  # millimetres from the pupil to the edge of the lid: calm adults, their spread; the scans, theirs


def lid_heights(V, eyes, s):
    """Millimetres from the middle of the pupil up to the edge of the upper lid and down to the edge of the lower lid, as seen from the front."""
    R, c = rows(), np.asarray(eyes[s][0], np.float64)
    out = []
    for ids, sign in ((R[s][:RIM], 1), (R["low_" + s][:RIM], -1)):
        h = []
        for row in ids:
            q = V[row] - c
            o = np.argsort(q[:, 0])
            h.append(sign * np.interp(0, q[o, 0], q[o, 1]) * 1000)
        out.append(min(h))
    return out


def calm_lids(V, eyes, asked=None, old=0.0):
    """The people who were scanned held their eyes wide open for the flash lights, and every face made from them stared. On a calm face the upper lid
    covers the top of the iris and the lower lid touches its lower edge. Turns the lids about the eyeball to where they rest; a person whose eyes
    are more open than others stays so. asked: the part of the shape (metres) that was chosen on purpose and must survive. old: 0 at 25 .. 1 at 85, with the years the upper lid
    comes down a little and the lower one gives way. Returns V, changed in place."""
    R = rows()
    was = {s: lid_heights(V if asked is None else V - asked, eyes, s) for s in ("l", "r")}
    turn = []
    for i, k in enumerate(("up", "low")):
        m, sd, m0, sd0 = CALM[k]
        m += (-1.05 if k == "up" else .25) * float(np.clip(old, 0, 1.1)) ** 1.3
        x = .5 * (was["l"][i] + was["r"][i])
        turn.append(m + sd * float(np.clip((x - m0) / sd0, -2, 2)) - x)
    for s in ("l", "r"):
        c, r = np.asarray(eyes[s][0], np.float64), eyes[s][1]
        X = V.astype(np.float64)
        Y = X.copy()
        for ids, dy, u in ((R[s][:RIM], turn[0], R["u"]), (R["low_" + s][:RIM], -turn[1], None)):
            a, h, d = _polar(X[ids], c)
            t = np.clip(u, 0, 1) if u is not None else np.clip((a - a[:, :1]) / (a[:, -1:] - a[:, :1]), 0, 1)
            w = np.sin(np.pi * t) ** .8  # the corners stay
            Y[ids] = _place(a, h + dy * 1e-3 / r * w, d, c)
        rim, free, M = _around()[s]
        Y[free] = X[free] + M @ (Y - X)[rim]
        ids = R[s][RIM:]
        q = Y[ids] - c
        far, own = np.linalg.norm(q, axis=2), np.linalg.norm(X[ids] - c, axis=2)
        Y[ids] = c + q * ((far + HOLD[RIM:, None] * (own - far)) / far)[..., None]  # the lid slides over the eyeball, it does not sink into it
        V[:] = Y.astype(V.dtype)
    return V


# ---------------------------------------------------------------- closed lips
@functools.lru_cache(maxsize=1)
def _lip_line():
    """Where the closed lips touch: (upper ids, lower ids, order along the mouth, ids that give way, their weight: + upper, - lower lip)."""
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    from . import geom

    b = model.base()
    up, low = np.nonzero(b.group("upper_lip"))[0], np.nonzero(b.group("lower_lip"))[0]
    N = model.vertex_normals(b.V)
    d, i = cKDTree(b.V[low]).query(b.V[up])
    ok = (d < .0016) & (np.einsum("ij,ij->i", N[up], N[low[i]]) < -.3)
    u, w = up[ok], low[i[ok]]
    o = np.argsort(b.V[u, 0], kind="stable")
    u, w = u[o], w[o]
    A = geom.adjacency(b.nv, b.F[b.faces_of("head", "mouth")]).tocoo()
    A.data = np.linalg.norm(b.V[A.row] - b.V[A.col], axis=1).astype(np.float64)
    A = A.tocsr()
    du, dw = (dijkstra(A, indices=np.unique(q), min_only=True, limit=.05) for q in (u, w))
    du, dw = np.minimum(du, .05), np.minimum(dw, .05)
    g = np.clip(1 - np.minimum(du, dw) / .0075, 0, 1)
    g = g * g * (3 - 2 * g) * (dw - du) / (dw + du + 1e-9)
    ids = np.nonzero(np.abs(g) > 1e-3)[0]
    return u, w, ids, g[ids]


def seal_lips(V, touch=-.0007):  # a small even overlap: with none at all the line shows gaps between the columns of the mesh
    """Closed lips meet softly (in place). Averages of scans, sliders and sharpening press them up to 4 mm into each other, which draws a jagged line."""
    u, w, ids, g = _lip_line()
    x0 = model.base().V[:, 0].astype(np.float64)
    near = np.exp(-.5 * ((x0[u][:, None] - x0[u][None]) / .0016) ** 2)
    near /= near.sum(1, keepdims=True)
    for _ in range(2):
        N = model.vertex_normals(V)
        n = near @ (N[w] - N[u]).astype(np.float64)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        gap = np.einsum("ij,ij->i", (V[u] - V[w]).astype(np.float64), n)
        c = near @ np.where(gap < touch, touch - gap, -(gap - touch) * np.clip((.0006 - gap) / .0004, 0, 1))
        push = np.stack([np.interp(x0[ids], x0[u], c * n[:, k]) for k in range(3)], 1)
        V[ids] += (.5 * g[:, None] * push).astype(V.dtype)
    return V


@functools.lru_cache(maxsize=1)
def _soft_mouth():
    """(ids, move) in metres on the average head: a rounder inner edge of the lower lip and a tongue that fills the mouth.

    The scans were taken with closed lips, so nobody saw what lies behind them: the lower lip ends in a square ledge like a cut, with a gap of
    4 mm to the teeth, and the tongue lies so flat that one looks past it into a black throat as soon as the lips part."""
    b = model.base()
    V = b.V.astype(np.float64)
    L = b.landmarks(V)
    c = .5 * (L[60] + L[64])
    d = np.zeros_like(V)
    lining = np.unique(b.F[b.faces_of("mouth")])
    rim = np.intersect1d(np.unique(b.F[b.faces_of("head")]), lining)
    from . import geom

    A = geom.adjacency(b.nv, b.F[b.faces_of("head", "mouth")])
    ring = np.full(b.nv, 99)
    ring[rim] = 0
    cur, inside = rim, np.zeros(b.nv, bool)
    inside[lining] = True
    for k in (1, 2):
        nx = np.unique(A[cur].indices)
        nx = nx[ring[nx] == 99]
        ring[nx] = np.where(inside[nx], k, -k)
        cur = nx
    out = V - c
    middle = np.clip((.0245 - np.abs(out[:, 0])) / .009, 0, 1)  # fades out before the corners
    middle = middle * middle * (3 - 2 * middle)
    seam = np.interp(out[:, 0], *_seam(V, c, rim))  # height of the line between the lips over the width of the mouth
    low = out[:, 1] < seam + np.where(ring < 0, .0010, 0)
    upper = b.group("upper_lip")
    for k, (down, back) in {-1: (.0012, .0002), 0: (.0013, .0020), 1: (.0004, .0020)}.items():
        i = np.nonzero((ring == k) & low & ~(upper if k < 0 else np.zeros(b.nv, bool)))[0]
        d[i, 1] -= down * middle[i]
        d[i, 2] -= back * middle[i]
    # tongue: the back swells towards the palate, tip and root stay
    t = np.unique(b.F[b.faces_of("tongue")])
    z, y = V[t, 2], V[t, 1]
    tip = z.max()
    bins = np.linspace(z.min(), tip + 1e-6, 25)
    j = np.digitize(z, bins) - 1
    lo, hi = (np.array([f(y[j == q]) if (j == q).any() else np.nan for q in range(24)]) for f in (np.min, np.max))
    mid, ok = .5 * (bins[:-1] + bins[1:]), ~np.isnan(lo)
    lo, hi = np.interp(z, mid[ok], lo[ok]), np.interp(z, mid[ok], hi[ok])
    w = np.clip((y - lo) / np.maximum(hi - lo, 1e-4), 0, 1)
    d[t, 1] += w ** 1.3 * np.interp(tip - z, [0, .003, .010, .018, .034, .050, .062, .070], [0, .0008, .0036, .0056, .0056, .0042, .0012, 0])
    i = np.nonzero(np.abs(d).max(1) > 1e-6)[0]
    return i, d[i]


def _seam(V, c, rim):
    P = (V - c)[rim]
    x = np.linspace(-.024, .024, 17)
    up, lo = (np.array([np.mean(P[s & (np.abs(P[:, 0] - q) < .003), 1]) for q in x]) for s in (P[:, 1] > .0014, P[:, 1] < .0004))
    return x, .5 * (up + lo)


def soften_mouth(V, k=1.0):
    """See _soft_mouth (in place). k: size of the person relative to the average."""
    i, d = _soft_mouth()
    V[i] += (k * d).astype(V.dtype)
    return ear_forms(V, k)


# ---------------------------------------------------------------- the inner forms of the ear
@functools.lru_cache(maxsize=1)
def _ear():
    """(vertices, moves in metres, side, vertices that tell how far each ear stands out). The averaged ear is a smooth bowl; this adds what every ear has: the tragus (the flap before the
    ear canal), the canal, the antitragus, the ridge behind the bowl with its fork, and the groove between that ridge and the rim. Places are template millimetres (height, front)."""
    b = model.base()
    X = b.V * 1000
    ids = np.unique(b.F[b.faces_of("head", "body")])
    out, tell = [], []
    for s in (1,):  # the other ear is its mirror image, vertex by vertex
        i = ids[(X[ids, 0] * s > 66) & (X[ids, 1] > 1556) & (X[ids, 1] < 1602) & (X[ids, 2] > 13) & (X[ids, 2] < 56)]
        x, y, z = X[i, 0] * s, X[i, 1], X[i, 2]
        g = lambda y0, z0, ry, rz, p=2: np.exp(-(np.abs((y - y0) / ry) ** p + np.abs((z - z0) / rz) ** p))
        front = x > 79.0  # not the back of the shell
        bowl = (x < 82) & (z > 26)
        flap = g(1574.5, 46.0, 5.6, 3.4) * (x < 78)
        hole = g(1573.5, 41.6, 3.2, 2.3) * bowl * (x < 73.5)
        anti = g(1563.5, 34.5, 3.0, 4.2) * (x > 72) * (x < 83)
        line = lambda pts: np.min([np.hypot((y - q[0]), (z - q[1])) for a, c in zip(pts[:-1], pts[1:]) for q in [np.asarray(a) + (np.asarray(c) - a) * t for t in np.linspace(0, 1, 9)]], 0)
        ridge = np.exp(-(line([(1566, 28), (1575, 26.2), (1583, 27.2), (1587, 27.5)]) / 2.4) ** 2) * front
        up = np.exp(-(line([(1587, 27.5), (1592, 27.2), (1595.5, 28.5)]) / 2.2) ** 2) * front
        fore = np.exp(-(line([(1586, 29.0), (1586.5, 34), (1587.0, 39)]) / 2.4) ** 2) * (x > 73)
        dell = g(1591.8, 33.0, 2.4, 3.4) * (x > 76) * (x < 88)
        groove = np.exp(-(line([(1568, 23.0), (1577, 21.8), (1586, 22.4), (1591, 24.0)]) / 2.4) ** 2) * front * (x < 90)
        m = np.zeros((len(i), 3))
        m[:, 0] = 4.6 * flap - 7.0 * hole + 1.6 * anti + 1.5 * ridge + .5 * up + 1.1 * fore - .7 * dell - 1.1 * groove
        m[:, 1] = 1.2 * anti
        m[:, 2] = -3.0 * flap * (z < 49) + 2.2 * hole
        keep = np.abs(m).max(1) > .05
        i, m = i[keep], m[keep] * .001
        out = [(i, m, np.full(len(i), 1)), (b.mirror[i], m * [-1, 1, 1], np.full(len(i), -1))]
        tell = [int(ids[np.linalg.norm(X[ids] - q, axis=1).argmin()]) for q in ((91.4, 1590, 20.5), (70, 1572, 38))]
        tell = [tell, [int(b.mirror[q]) for q in tell]]
    return *(np.concatenate(q) for q in zip(*out)), tell


def ear_forms(V, k=1.0):
    """See _ear (in place). Heads without ears get none, small and flat ears less."""
    i, d, side, tell = _ear()
    out = [float(np.clip((abs(V[a, 0] - V[c, 0]) * 1000 / k - 7) / 11, 0, 1.1)) for a, c in tell]
    V[i] += (d * np.where(side > 0, *out)[:, None] * k).astype(V.dtype)
    return V


# ---------------------------------------------------------------- crisp features
@functools.lru_cache(maxsize=1)
def _edges_of_head():
    """Smoothing matrix of the head (rows sum to 1) and how much every vertex may be sharpened."""
    import scipy.sparse as sp

    from . import geom

    b = model.base()
    F = b.F[b.faces_of("head", "body", "mouth")]
    e, _ = geom.unique_edges(F)
    ln = np.linalg.norm(b.V[e[:, 0]] - b.V[e[:, 1]], axis=1)
    w = 1 / np.maximum(ln, 2e-4)
    A = sp.coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(b.nv, b.nv)).tocsr()
    d = np.asarray(A.sum(1)).ravel()
    ids = np.unique(b.F[b.faces_of("head", "body")])
    y = b.V[:, 1]
    m = np.zeros(b.nv)
    m[ids] = np.clip((y[ids] - 1.40) / .05, 0, 1)
    m[b.group("mouth_sock") | b.group("eye_sockets")] = 0
    R = rows()
    for s in ("l", "r"):  # the lids have their own sculptor
        m[R[s][:LASH + 1]] = 0
    keep = np.nonzero(m > 0)[0]
    lids = np.zeros(b.nv)
    for s, c in (("l", 1), ("r", -1)):
        c = np.array([.0311 * c, 1.6044, .1250])
        lids = np.maximum(lids, np.clip(1.6 - np.linalg.norm((b.V - c) / [.017, .011, .02], axis=1), 0, 1))
    m *= 1 - lids
    for part, k in (("left_infraorbital_region", .25), ("left_cheek_region", .35), ("left_zygomatic_region", .15), ("left_orbital_region", .25), ("forehead_region", .35), ("left_temple_region", .15)):
        g = b.group_weight(part)
        m *= 1 - (1 - k) * np.maximum(g, b.group_weight(part.replace("left", "right")))  # folds there belong to age, not to clarity
    S = (sp.diags(1 / np.maximum(d, 1e-9)) @ A).tocsr()
    for _ in range(3):
        m = np.minimum(m, .5 * m + .5 * (S @ m))
    near = np.nonzero((y > 1.36) & (d > 0))[0]
    back = -np.ones(b.nv, np.int64)
    back[near] = np.arange(len(near))
    Sn = S[near][:, near]
    return near, Sn.astype(np.float32), m[near].astype(np.float32)


def crisp(V, amount=1.0, fine=7, wide=0):
    """Sharpen forms of about 3 to 9 millimetres along the surface normal: the opposite of what averaging did to them."""
    if abs(amount) < 1e-3:
        return V
    near, S, m = _edges_of_head()
    X = V[near].astype(np.float32)
    Y = X
    for _ in range(fine):
        Y = .4 * Y + .6 * (S @ Y)
    N = model.vertex_normals(V)[near]
    h = np.einsum("ij,ij->i", X - Y, N)
    h = .6 * h + .4 * (S @ h)
    h = np.clip(amount * h, -.0011, .0011) * m
    out = V.copy()
    out[near] += (h[:, None] * N).astype(V.dtype)
    return out


@functools.lru_cache(maxsize=2)
def _hollow(roll=False):
    """The hollow that runs from below the inner corner of the eye down and outward: vertices, smoothing matrix, mask. roll: for ease_roll, up to the outer corner."""
    import scipy.sparse as sp

    from . import geom

    b, R = model.base(), rows()
    F = b.F[b.faces_of("head", "body")]
    e, _ = geom.unique_edges(F)
    w = 1 / np.maximum(np.linalg.norm(b.V[e[:, 0]] - b.V[e[:, 1]], axis=1), 2e-4)
    A = sp.coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(b.nv, b.nv)).tocsr()
    m = np.zeros(b.nv)
    for side in (1, -1):
        x, y, z = ((b.V - [.0311 * side, 1.6044, .1250]) * [1000 * side, 1000, 1000]).T  # millimetres from the middle of the eye, x outward
        mid = -9.5 - 5.5 * np.clip((np.clip(x, -15.5, 9) + 15.5) / 14, 0, 1) ** .8
        k = np.exp(-((y - mid) / np.where(y > mid, 7, 8 if roll else 6)) ** 2) * np.clip((x + 21) / 4, 0, 1) * np.clip((21 - x) / 8 if roll else (14 - x) / 9, 0, 1) * np.clip((z + 26) / 5, 0, 1)
        k *= np.clip((np.hypot(x + 12.3, y + 2.7) - 1.8) / 4, 0, 1) * np.clip((-2.8 - y) / 2.5, 0, 1)
        m = np.maximum(m, k * (b.V[:, 0] * side > 0))
    closed = b.group("mouth_sock") | b.group("eye_sockets")
    on = np.zeros(b.nv, bool)
    on[np.unique(F)] = True
    for s in ("l", "r"):
        for i, k in enumerate((0, 0, 0, 0, .2, .5, .8, 1) if roll else (0, 0, 0, 0, .1, .3, .6, .85)):  # from the edge of the lower lid to the skin below it
            m[R["low_" + s][i]] = np.minimum(m[R["low_" + s][i]], k)
        m[R[s].ravel()] = 0
        closed[R["low_" + s][:4].ravel()] = closed[R[s][:4].ravel()] = True
    m[closed | ~on] = 0
    S = (sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)) @ A).tocsr()
    for _ in range(2):
        m = np.minimum(m, .5 * m + .5 * (S @ m))
    near = np.nonzero(m > 1e-3)[0]
    for _ in range(6):
        near = np.unique(np.r_[near, S[near].indices])
    near = near[~closed[near]]
    B = A[near][:, near]
    return near, (sp.diags(1 / np.maximum(np.asarray(B.sum(1)).ravel(), 1e-9)) @ B).tocsr(), m[near]


def ease_roll(V, amount=1.0):
    """Turning the lids of the scans to rest (calm_lids) pushes the skin under the lower lid together: a shelf with a sharp lower edge ran round every young eye, there the skin
    turned by up to 64 degrees within 3 mm, and light from above drew a white half ring on it. Four small passes leave a soft roll. Changes V in place."""
    if amount < 1e-3:
        return V
    near, S, m = _hollow(True)
    N = model.vertex_normals(V)[near]
    X = V[near].astype(np.float64)
    for _ in range(4):
        Y = X
        for _ in range(8):
            Y = .4 * Y + .6 * (S @ Y)
        h = .95 * np.einsum("ij,ij->i", Y - X, N)
        for _ in range(2):
            h = .5 * h + .5 * (S @ h)
        X = X + N * (amount * h * m)[:, None]
    V[near] = X.astype(V.dtype)
    return V


def ease_hollow(V, amount=1.0):
    """The scans leave a narrow crease below the inner corner of the eye that catches the light as a hard white line. Fill it to a soft hollow (about 1 mm)."""
    if amount < 1e-3:
        return V
    near, S, m = _hollow()
    X = V[near].astype(np.float64)
    Y = X
    for _ in range(30):
        Y = .4 * Y + .6 * (S @ Y)
    N = model.vertex_normals(V)[near]
    h = np.einsum("ij,ij->i", Y - X, N)
    h = np.where(h > 0, .9, .45) * h
    for _ in range(2):
        h = .5 * h + .5 * (S @ h)
    out = V.copy()
    out[near] += (N * (amount * h * m)[:, None]).astype(V.dtype)
    return out


@functools.lru_cache(maxsize=1)
def _cheekbone():
    """Where the cheekbone runs back below the outer corner of the eye, and the rim of that place."""
    near, S, _ = _edges_of_head()
    X = model.base().V[near] * 100
    k = np.zeros(len(near))
    for s in (1, -1):
        k = np.maximum(k, np.clip(1.35 - np.linalg.norm((X - [6.35 * s, 159.05, 8.9]) / [2.3, 1.85, 3.4], axis=1), 0, 1))
    k = k * k * (3 - 2 * k)
    return near, S, k, (k > .05) & (k < .5)


def ease_cheekbone(V, amount=.9):
    """Averaging many scans left a dent below the outer corner of the eye with a knob behind it that lights up as a white spot. Make it one soft ridge."""
    near, S, k, rim = _cheekbone()
    X = V[near].astype(np.float32)
    Y = X
    for _ in range(50):
        Y = .4 * Y + .6 * (S @ Y)
    N = model.vertex_normals(V)[near]
    h = np.einsum("ij,ij->i", Y - X, N)
    for _ in range(3):
        h = .5 * h + .5 * (S @ h)
    out = V.copy()
    for s in (1, -1):  # the roundness of the cheek itself stays
        i = np.nonzero((k > 0) & (X[:, 0] * s > 0))[0]
        r = i[rim[i]]
        out[near[i]] += (N[i] * (amount * (h[i] - h[r].mean()) * k[i])[:, None]).astype(V.dtype)
    return out


@functools.lru_cache(maxsize=1)
def _edges_of_body():
    """The same for the skin below the neck. Hands and feet have their own sculptor (hm/nails), chest and groin stay the plain form of a mannequin."""
    import scipy.sparse as sp

    from . import geom

    b = model.base()
    F = b.F[b.faces_of("body", "head")]
    A = geom.adjacency(b.nv, F).tocsr()
    J = {n: b.joints[i] for i, n in enumerate(b.joint_names)}
    ids = np.unique(b.F[b.faces_of("body")])
    V, m = b.V, np.zeros(b.nv)
    m[ids] = np.clip((1.44 - V[ids, 1]) / .06, 0, 1)
    for s in ("left", "right"):
        a, e = J[s + "_hand"], J[s + "_elbow"]
        t = (V - e) @ (a - e) / ((a - e) @ (a - e))  # 1 at the wrist
        arm = np.abs(V[:, 0]) > np.abs(e[0]) - .04
        m = np.where(arm & (V[:, 0] * a[0] > 0), m * np.clip((.98 - t) / .12, 0, 1), m)
        m *= np.clip((V[:, 1] - J[s + "_foot"][1] - .01) / .05, 0, 1) ** (V[:, 0] * a[0] > 0)
    for x, y, z, r in ((.085, 1.26, .12, .085), (.0, .83, .06, .10), (.0, .82, -.05, .07)):
        d = np.linalg.norm((np.abs(V) * [1, 0, 0] + V * [0, 1, 1]) - [x, y, z], axis=1)
        m *= np.clip((d - r * .7) / (r * .6), 0, 1)
    S = (sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A).tocsr()
    for _ in range(4):
        m = np.minimum(m, .5 * m + .5 * (S @ m))
    near = np.nonzero(np.asarray(A.sum(1)).ravel() > 0)[0]
    return near, S[near][:, near].astype(np.float32), m[near].astype(np.float32)


_calm = {}


def calm_muscle(key, field, rounds=70):
    """The muscle direction of the base model without the hard steps it draws across the hips and below the ribs (cached; field: vertices x 3)."""
    if key not in _calm:
        near, S, _ = _edges_of_body()
        V = model.base().V
        x, y, z = np.abs(V[:, 0]), V[:, 1], V[:, 2]
        top = 1.16 + .10 * np.clip((.02 - z) / .06, 0, 1)  # the back may be calmed up to the shoulder blades, the front up to the lower edge of the chest
        w = np.clip((y - .80) / .08, 0, 1) * np.clip((top - y) / .06, 0, 1) * np.clip((.25 - x) / .04, 0, 1)
        soft = np.asarray(field, np.float32)[near]
        for _ in range(rounds):
            soft = .35 * soft + .65 * (S @ soft)
        out = np.array(field, np.float32)
        w = (w * w * (3 - 2 * w))[near, None].astype(np.float32)
        out[near] = out[near] * (1 - w) + soft * w
        _calm[key] = out
    return _calm[key]


def crisp_body(V, amount, wide=9, most=.0032):
    """Bring out what averaging bodies washed away: collarbones, kneecaps, the edges of muscles. Forms of one to four centimetres."""
    if abs(amount) < 1e-3:
        return V
    near, S, m = _edges_of_body()
    X = V[near].astype(np.float32)
    Y = X
    for _ in range(wide):
        Y = .35 * Y + .65 * (S @ Y)
    N = model.vertex_normals(V)[near]
    h = np.einsum("ij,ij->i", X - Y, N)
    flat = h
    for _ in range(6):  # round limbs shrink as a whole when smoothed: that part is no detail
        flat = .3 * flat + .7 * (S @ flat)
    h = most * np.tanh(amount * (h - flat) / most) * m
    out = V.copy()
    out[near] += (h[:, None] * N).astype(V.dtype)
    return out
