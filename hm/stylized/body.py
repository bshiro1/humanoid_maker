"""The body as rings: torso, arms, legs, neck, with rows wherever a garment ends, then hands and feet built from the joints."""
from __future__ import annotations

import functools

import numpy as np
import scipy.sparse as sp

from .. import geom, model
from . import template as T

ARM_ROWS = (.30, .62, .90, 1.0, 1.12, 1.40, 1.72, 1.97)
LEG_ROWS = (.32, .62, .90, 1.0, 1.12, 1.38, 1.72, 1.94)
SIDES = ("L", "R")


class Skin:
    """The body mesh before proportions: rows of sparse matrices over the base model, faces and what each face belongs to."""

    def __init__(self):
        self.B, self.C, self.n = [], [], 0
        self.F, self.tag, self.ring = [], [], []
        self.where = []  # per vertex: (kind, place, column)

    def add(self, B, C=None, where=None):
        k = B.shape[0]
        self.B.append(B), self.C.append(B if C is None else C)
        self.where += where or [("", 0, 0)] * k
        self.n += k
        return np.arange(self.n - k, self.n)

    def face(self, f, tag):
        self.F.append([int(v) for v in f]), self.tag.append(tag)

    def done(self):
        self.B, self.C = sp.vstack(self.B).tocsr(), sp.vstack(self.C).tocsr()
        X = T.template()
        P = np.asarray(self.B @ X.b.V, np.float64)
        self.F = T.quads(T.oriented(self.F, P))
        self.W = np.asarray((self.B @ X.weights).todense(), np.float32)
        return self


def _bridge(s, a, b, tag):
    """Quads between two rings with the same number of points."""
    n = len(a)
    for j in range(n):
        s.face([a[j], a[(j + 1) % n], b[(j + 1) % n], b[j]], tag + (j,))


@functools.lru_cache(maxsize=64)
def skin(rows, arms, legs):
    """rows: tuple of 7-tuples (heights of every torso column, bottom to top; the last one only counts for the middle columns).
    arms, legs: (left places, right places). Returns the finished Skin."""
    X = T.template()
    s = Skin()
    spot = {}
    for k, i in X.spots.items():
        B = X.spot_B[i]
        spot[k] = s.add(B, where=[("spot", k, 0)])[0]
        if k not in ("n0", "n4", "X"):
            spot["R" + k] = s.add(X.mirrored(B), where=[("spot", k, 1)])[0]
    side = lambda k, q: spot[k] if q == "L" or k in ("n0", "n4", "X") else spot["R" + k]
    # torso: every row is 12 points, front middle first, then round over the left side
    R = []
    for i, y in enumerate(rows):
        y = np.array(y)
        top = i == len(rows) - 1
        cols = np.array([0, 1, 5, 6]) if top else np.arange(7)
        B, C = X.torso.at(y[None, cols], cols[None])
        a = s.add(B, C, [("torso", i, int(c)) for c in cols])
        inner = [k for k, c in enumerate(cols) if c not in (0, 6)]
        m = s.add(X.mirrored(B)[inner], X.mirrored(C)[inner], [("torso", i, -int(cols[k])) for k in inner])
        at = dict(zip(cols.tolist(), a.tolist())) | {-int(cols[k]): int(v) for k, v in zip(inner, m)}
        R.append(at)
    order = [0, 1, 2, 3, 4, 5, 6, -5, -4, -3, -2, -1]
    for i in range(len(rows) - 2):
        for j in range(12):
            a, b = order[j], order[(j + 1) % 12]
            s.face([R[i][a], R[i][b], R[i + 1][b], R[i + 1][a]], ("torso", i, j))
    lo, hi = R[-2], R[-1]
    for q, k in (("L", 1), ("R", -1)):
        g = lambda n: side(n, q)
        n6 = 6
        for f, j in (([lo[0], lo[k], hi[k], hi[0]], 0), ([lo[k], lo[2 * k], g("F"), hi[k]], 1), ([lo[4 * k], lo[5 * k], hi[5 * k], g("B")], 4), ([lo[5 * k], lo[n6], hi[n6], hi[5 * k]], 5)):
            s.face(f, ("chest", q, j))
        for f, j in (([hi[k], g("F"), g("S"), g("n2")], 1), ([hi[k], g("n2"), g("n1")], 1), ([hi[0], hi[k], g("n1"), g("n0")], 0), ([g("S"), g("B"), hi[5 * k], g("n2")], 4), ([g("n2"), hi[5 * k], g("n3")], 4), ([hi[5 * k], hi[n6], g("n4"), g("n3")], 5)):
            s.face(f, ("yoke", q, j))
    s.rings = {"torso": R, "arm": {}, "leg": {}}
    for q, k in (("L", 1), ("R", -1)):
        g = lambda n: side(n, q)
        flip = (lambda B: B) if q == "L" else X.mirrored
        # arm
        t = np.array(arms[0 if q == "L" else 1])
        B, C = X.arm.at(t)
        a = s.add(flip(B), flip(C), [("arm." + q, float(x), c) for x in t for c in range(6)]).reshape(-1, 6)
        hole = [g("S"), g("F"), lo[2 * k], lo[3 * k], lo[4 * k], g("B")]
        _bridge(s, hole, a[0], ("arm", q, -1))
        for i in range(len(t) - 1):
            _bridge(s, a[i], a[i + 1], ("arm", q, i))
        s.rings["arm"][q] = a
        # leg
        t = np.array(legs[0 if q == "L" else 1])
        B, C = X.leg.at(t)
        l = s.add(flip(B), flip(C), [("leg." + q, float(x), c) for x in t for c in range(8)]).reshape(-1, 8)
        r0 = R[0]
        hole = [r0[0], r0[k], r0[2 * k], r0[3 * k], r0[4 * k], r0[5 * k], r0[6], spot["X"]]
        _bridge(s, hole, l[0], ("leg", q, -1))
        for i in range(len(t) - 1):
            _bridge(s, l[i], l[i + 1], ("leg", q, i))
        s.rings["leg"][q] = l
    # neck and head
    H = {}
    for n, i in X.head.items():
        if n[0] == "E":
            continue
        B = X.head_B[i]
        H[n] = int(s.add(B, where=[("head", n, 0)])[0])
        if not n.startswith("c_"):
            H["R." + n] = int(s.add(X.mirrored(B), where=[("head", n, 1)])[0])
    s.head = H
    hv = lambda n, q: H[n] if q == "L" or n.startswith("c_") else H["R." + n]
    for q in SIDES:
        for f, region in T.head_faces():
            s.face([hv(n, q) for n in f], ("head", region, q))
        nb, nt = [side(f"n{i}", q) for i in range(5)], [hv(n, q) for n in T.NECK_TOP]
        for j in range(4):
            s.face([nb[j], nb[j + 1], nt[j + 1], nt[j]], ("neck", q, j))
    s.spot = spot
    return s.done()


def default_rows():
    r = [tuple([y] * 7) for y in T.TORSO_ROWS.values()]
    return tuple(r + [(1.392, 1.390, 1.39, 1.39, 1.39, 1.408, 1.412)])


# ---------------------------------------------------------------- shape of the little body
def shaped(s: Skin, ch, move):
    """Points of the skin mesh on the little body, the outward direction of each and its bone weights."""
    b, V = model.base(), ch.shape.V.astype(np.float64)
    st = move.style
    P, C = np.asarray(s.B @ V, np.float64), np.asarray(s.C @ V, np.float64)
    Pm = np.asarray(s.B @ b.V, np.float64)  # the average person, to make differences a little stronger
    Cm = np.asarray(s.C @ b.V, np.float64)
    kind = np.array([w[0].split(".")[0] for w in s.where])
    body = np.isin(kind, ("torso", "arm", "leg"))
    r, rm = np.linalg.norm(P - C, axis=1), np.linalg.norm(Pm - Cm, axis=1)
    more = np.where(body, np.clip(r / np.maximum(rm, 1e-6), .5, 2) ** np.where(kind == "torso", .62, .45), 1)  # fat, thin and strong must be read from the outline alone
    P = C + (P - C) * more[:, None]
    Q, D = move(P, s.W), move(C, s.W)
    d = Q - D
    # limbs: closer to a straight taper, thicker wrists and ankles
    for part, first, last, thick in (("arm", .30, 1.97, 1.20), ("leg", .32, 1.94, 1.12)):
        for q in SIDES:
            ring = s.rings[part][q]
            t = np.array([s.where[i[0]][1] for i in ring])
            m = np.linalg.norm(d[ring], axis=2).mean(1)
            line = np.interp(t, [t[0], 2.0], [m[0] * .97, max(m[-1] * thick, m[0] * (.66 if part == "arm" else .52))])
            f = (line / m) ** (.35 + st["taper"])
            f[0] = 1
            d[ring] *= f[:, None, None]
    if st["boxy"] > 0:
        for part, turn in (("arm", 0), ("leg", 0)):
            for q in SIDES:
                for i in s.rings[part][q]:
                    d[i] = _box(d[i], st["boxy"], T.ARM_A if part == "arm" else T.LEG_A + 40)
        for i, R in enumerate(s.rings["torso"][:-1]):
            k = list(R.values())
            e = np.abs(d[k]).max(0) + 1e-9
            u = d[k] / e
            m = np.maximum(np.abs(u[:, 0]), np.abs(u[:, 2]))
            d[k] *= (1 + st["boxy"] * (1 / np.maximum(m, .4) - 1) * .8)[:, None]
    Q = np.where(body[:, None], D + d, Q)
    # the inside of the thighs stays on its own side
    for q, k in (("L", 1), ("R", -1)):
        i = s.rings["leg"][q].ravel()
        Q[i, 0] = np.where(k * Q[i, 0] < .004, k * .004, Q[i, 0])
    # round shoulders: the corner point comes in and down
    for q in ("", "R"):
        S_, N_, F_, B_ = (s.spot[q + n] for n in ("S", "n2", "F", "B"))
        drop = .16 + .10 * (1 - st["boxy"]) if st["boxy"] < .5 else 0
        Q[S_] += (Q[N_] - Q[S_]) * drop * .55 + np.array([0, -1.0, 0]) * drop * .07 * move.c
    # a neck that is not as wide as the big head
    H = s.head
    nt = [H[n] for n in T.NECK_TOP] + [H["R." + n] for n in T.NECK_TOP[1:4]]
    nb = [s.spot[k] for k in ("n0", "n1", "n2", "n3", "n4", "Rn1", "Rn2", "Rn3")]
    rb = np.linalg.norm((Q[nb] - Q[nb].mean(0))[:, [0, 2]], axis=1).mean()
    c = Q[nt].mean(0)
    rt = np.linalg.norm((Q[nt] - c)[:, [0, 2]], axis=1).mean()
    f = min(1.0, rb * .92 / rt)
    Q[nt] = c + (Q[nt] - c) * [f, 1, f]
    out = geom.normalize(np.where(body[:, None], Q - D, move.turn(np.asarray(s.B @ _skin_normals(ch), np.float64), s.W)))
    return Q, out, D


def _skin_normals(ch):
    from ..outfit import fit

    V = ch.shape.V.astype(np.float64)
    return ch.cached("skin_normals", lambda: geom.vertex_normals(V, fit.skin()[0]), id(ch.shape))


def _box(d, k, angles):
    """Pushes the points of a round ring onto a box."""
    a = np.radians(angles)
    m = np.maximum(np.abs(np.cos(a)), np.abs(np.sin(a)))
    if len(a) == 6:  # top and bottom lie on the flat sides, the other four are the corners
        m = np.where(np.abs(np.sin(a)) < .1, 1, .80)
    return d * (1 + k * (1 / m - 1))[:, None]


# ---------------------------------------------------------------- hands
def _unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def hand(ch, move, q, wrist, top, fingers="three"):
    """A hand from the joints: palm, thumb and finger groups. wrist: 6 points of the last arm ring, top: its first direction (back of the hand).

    Returns (V, weights as {bone: share} per point, faces that index wrist points 0-5 first, faces of the skin in the palm)."""
    b, st = model.base(), move.style
    n = b.joint_names.index
    J, side = move.J, "left" if q == "L" else "right"
    j = lambda name: J[n(f"{side}_hand_{name}")]
    H = J[n(side + "_hand")]
    along = _unit(j("middle_1") - H)
    across = j("index_1") - j("pinky_1")
    across = _unit(across - along * (across @ along))
    up = np.cross(along, across)
    up *= np.sign(up @ top) or 1
    size = move.hand
    r = .0092 * size * (1 + .22 * ch["hands.finger_thickness"]) * (1 + .10 * ch.sex)
    th = .0148 * size * (1 + .08 * ch.sex)
    groups = {"mitten": [("index", "middle", "ring", "pinky")], "three": [("index",), ("middle", "ring", "pinky")], "four": [("index",), ("middle",), ("ring", "pinky")], "five": [("index",), ("middle",), ("ring",), ("pinky",)]}[fingers]
    V, W, F = [], [], []
    base = 6  # the wrist points come first

    def put(p, w):
        V.append(p), W.append(w)
        return base + len(V) - 1

    # palm: a ring half way, then the knuckles
    I1, P1, M1 = j("index_1"), j("pinky_1"), j("middle_1")
    kn = lambda p, e: p + along * e * size
    ki, kp = kn(I1, .004) + across * r * 1.25, kn(P1, .006) - across * r * 1.25
    c = H + (ki + kp) * .5 * .52 - H * .52
    half = np.linalg.norm(ki - kp) * .5
    hb = {f"{side}_hand": 1.0}
    pc = H + (.5 * (ki + kp) - H) * .50
    mid = [put(pc + up * th * 1.05, hb), put(pc + across * half * .92 + up * th * .55, hb), put(pc + across * half * .92 - up * th * .75, hb), put(pc - up * th * 1.05, hb), put(pc - across * half * .86 - up * th * .75, hb), put(pc - across * half * .86 + up * th * .55, hb)]
    ring0 = list(range(6))  # top, front-up, front-low, bottom, back-low, back-up
    for a in range(6):
        e = (a + 1) % 6
        if a != 1:
            F.append([ring0[a], ring0[e], mid[e], mid[a]])
    # knuckle points between the finger groups
    names = ["index", "middle", "ring", "pinky"]
    cuts = [ki]
    for g, h in zip(groups[:-1], groups[1:]):
        cuts.append(kn(.5 * (j(g[-1] + "_1") + j(h[0] + "_1")), .006))
    cuts.append(kp)
    kw = lambda f: {f"{side}_hand": .55, f"{side}_hand_{f}_1": .45}
    near = [groups[0][0]] + [h[0] for h in groups[1:]] + [groups[-1][-1]]
    dome = lambda i: 1.0 if 0 < i < len(cuts) - 1 or len(cuts) == 2 else .72
    kt = [put(p + up * th * dome(i) * .86, kw(near[i])) for i, p in enumerate(cuts)]
    kb = [put(p - up * th * dome(i) * .82, kw(near[i])) for i, p in enumerate(cuts)]
    # back of the hand and palm: from three points to as many as there are cuts
    for line, ends in (((mid[1], mid[0], mid[5]), kt), ((mid[2], mid[3], mid[4]), kb)):
        _strip(F, line, ends)
    F.append([mid[1], mid[2], kb[0], kt[0]])
    F.append([mid[4], mid[5], kt[-1], kb[-1]])
    # fingers
    for g, grp in enumerate(groups):
        loop = [kt[g], kt[g + 1], kb[g + 1], kb[g]]
        for s in (2, 3, 4):
            p = np.mean([j(f"{f}_{s}") for f in grp], 0)
            span = .5 * np.linalg.norm(j(f"{grp[0]}_{s}") - j(f"{grp[-1]}_{s}")) if len(grp) > 1 else 0
            prev = np.mean([j(f"{f}_{s - 1}") for f in grp], 0)
            d = _unit(p - prev)
            v = _unit(up - d * (up @ d))
            x = _unit(np.cross(v, d))
            x *= np.sign(x @ across) or 1
            k = {2: 1.06, 3: .98, 4: .74}[s]
            if s == 4:
                p = p + d * r * .55
                span *= .86
            half_w = span + r * k
            w = lambda f: {f"{side}_hand_{f}_{s - 1}": .5, f"{side}_hand_{f}_{s}": .5} if s < 4 else {f"{side}_hand_{f}_3": 1.0}
            wa, wb = w(grp[0]), w(grp[-1] if len(grp) < 3 else grp[1])
            new = [put(p + x * half_w + v * r * k, wa), put(p - x * half_w + v * r * k, wb), put(p - x * half_w - v * r * k, wb), put(p + x * half_w - v * r * k, wa)]
            for a in range(4):
                e = (a + 1) % 4
                F.append([loop[a], loop[e], new[e], new[a]])
            loop = new
        F.append(loop)
    # thumb out of the open side of the palm
    loop = [ring0[1], mid[1], mid[2], ring0[2]]
    for s in (2, 3, 4):
        p, prev = j(f"thumb_{s}"), j(f"thumb_{s - 1}")
        d = _unit(p - prev)
        v = _unit(up - d * (up @ d))
        a = _unit(along - d * (along @ d) - v * (along @ v))
        k = {2: 1.32, 3: 1.18, 4: .84}[s]
        if s == 4:
            p = p + d * r * .4
        w = {f"{side}_hand_thumb_{s - 1}": .5, f"{side}_hand_thumb_{s}": .5} if s < 4 else {f"{side}_hand_thumb_3": 1.0}
        if s == 2:
            w = {f"{side}_hand_thumb_1": .7, f"{side}_hand_thumb_2": .3}
        R = r * k
        new = [put(p - a * R + v * R, w), put(p + a * R + v * R, w), put(p + a * R - v * R, w), put(p - a * R - v * R, w)]
        for i in range(4):
            e = (i + 1) % 4
            F.append([loop[i], loop[e], new[e], new[i]])
        loop = new
    F.append(loop)
    D = np.zeros((len(V), len(b.deform_names)), np.float32)
    for i, w in enumerate(W):
        for k, x in w.items():
            D[i, b.deform_names.index(k)] += x
    P = np.array(V)
    allP = np.concatenate([wrist, P])
    F = T.quads(T.oriented(F, allP))
    return P, D, F


def _strip(F, a, b):
    """Triangles and quads between two open lines of points."""
    i = j = 0
    while i < len(a) - 1 or j < len(b) - 1:
        fi, fj = (i + 1) / max(len(a) - 1, 1), (j + 1) / max(len(b) - 1, 1)
        if i < len(a) - 1 and j < len(b) - 1 and abs(fi - fj) < .3:
            F.append([a[i], a[i + 1], b[j + 1], b[j]])
            i, j = i + 1, j + 1
        elif j >= len(b) - 1 or (i < len(a) - 1 and fi < fj):
            F.append([a[i], a[i + 1], b[j]])
            i += 1
        else:
            F.append([a[i], b[j + 1], b[j]])
            j += 1


# ---------------------------------------------------------------- feet and shoes
FOOT = {  # left foot on the base model: sole outline, then the upper side
    "hi": (.152, .012, -.078), "ho": (.197, .012, -.078), "ao": (.212, .012, .000), "bo": (.237, .012, .058), "to": (.207, .012, .128), "ti": (.153, .012, .137), "bi": (.143, .012, .075), "ai": (.156, .012, .000),
    "tto": (.200, .022, .112), "tti": (.163, .024, .118), "tbo": (.211, .040, .040), "tbi": (.170, .050, .048),
}


@functools.lru_cache(maxsize=1)
def foot_points():
    X = T.template()
    B = X.near(np.array(list(FOOT.values())))
    return {"L": B, "R": X.mirrored(B)}
