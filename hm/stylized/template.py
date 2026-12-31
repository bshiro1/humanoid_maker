"""The designed mesh: which points of the human skin the low-poly body uses and how they are joined.

Every point is tied to the skin of the base model (a row of a sparse matrix over its vertices). A character's own shape, the shape a garment
was made on and the bone weights are then all the same product `B @ x`, so sliders, age, weight and muscles arrive here by themselves.

Left is +X. Names: head points are listed in HEAD, `c_` = on the middle line, everything else exists twice ("L." and "R.").
"""
from __future__ import annotations

import functools

import numba as nb
import numpy as np
import scipy.sparse as sp

from .. import geom, model

# ---------------------------------------------------------------- the head: name -> about where it lies on the base model (metres)
HEAD = {
    "c_top": (0, 1.708, .030), "c_fh0": (0, 1.690, .095), "c_fh1": (0, 1.655, .133), "c_gla": (0, 1.6215, .1385), "c_nas": (0, 1.604, .1375), "c_bri": (0, 1.586, .1495), "c_tip": (0, 1.5695, .1605),
    "c_sub": (0, 1.5548, .146), "c_ul0": (0, 1.5408, .1484), "c_ul1": (0, 1.5350, .1475), "c_ll0": (0, 1.5325, .1465), "c_ll1": (0, 1.5240, .1465), "c_men": (0, 1.5145, .140), "c_chin": (0, 1.5010, .140), "c_chb": (0, 1.4910, .128),
    "c_thr": (0, 1.4805, .093), "c_bk0": (0, 1.688, -.030), "c_bk1": (0, 1.648, -.0535), "c_bk2": (0, 1.602, -.055), "c_bk3": (0, 1.547, -.037), "c_bk4": (0, 1.500, -.024),
    # nose, eyes
    "n_side": (.0090, 1.5865, .1405), "n_ala": (.0165, 1.5600, .1375),
    "e0": (.0186, 1.6004, .1247), "e1": (.0235, 1.6050, .127), "e2": (.0315, 1.6073, .1275), "e3": (.0395, 1.6055, .1245), "e4": (.0441, 1.6012, .1193), "e5": (.0395, 1.5985, .1235), "e6": (.0315, 1.5980, .1262), "e7": (.0235, 1.5988, .1265),
    "o0": (.0112, 1.6015, .1315), "o1": (.0125, 1.6165, .1365), "o2": (.0330, 1.6225, .1338), "o3": (.0530, 1.6155, .1185), "o4": (.0590, 1.6000, .1075), "o5": (.0545, 1.5835, .1125), "o6": (.0345, 1.5800, .127), "o7": (.0165, 1.5850, .1345),
    # forehead, temple, cheek, jaw
    "f0": (.036, 1.6905, .078), "f1": (.040, 1.655, .122), "t1": (.0665, 1.652, .083), "t2": (.0735, 1.612, .078), "k1": (.0665, 1.580, .089), "k2": (.0430, 1.560, .119), "k3": (.0360, 1.5405, .121), "k4": (.0550, 1.537, .094),
    "j0": (.0715, 1.5640, .060), "j1": (.0635, 1.5290, .057), "j2": (.0440, 1.5035, .092), "j3": (.0205, 1.4945, .125), "ch1": (.0190, 1.5085, .134),
    # lips
    "l0": (.0085, 1.5414, .1468), "l1": (.0125, 1.5350, .1425), "mc": (.0255, 1.5322, .1325), "l2": (.0125, 1.5322, .1422), "l3": (.0125, 1.5243, .1438),
    # skull and neck
    "s0": (.053, 1.6895, .032), "b0": (.036, 1.688, -.012), "s1": (.0745, 1.653, .030), "b1": (.060, 1.652, -.020), "b2": (.032, 1.650, -.047), "s2": (.0775, 1.612, .030), "b3": (.0655, 1.605, -.018), "b4": (.036, 1.603, -.046),
    "s5": (.0665, 1.560, .010), "b6": (.034, 1.550, -.028), "m1": (.036, 1.484, .072), "m2": (.058, 1.500, .030), "m3": (.046, 1.503, -.008),
    # ear
    "E0": (.0755, 1.598, .049), "E1": (.0725, 1.549, .049), "E2": (.0870, 1.6065, .030), "E3": (.0912, 1.588, .016), "E4": (.0810, 1.555, .030), "E5": (.0790, 1.580, .040), "E6": (.0765, 1.600, .020), "E7": (.0715, 1.556, .020),
}
_H = """
scalp: c_top c_fh0 f0 | c_top f0 s0 | c_top s0 b0 | c_top b0 c_bk0 | f0 s0 s1 t1 | s0 b0 b1 s1 | b0 b2 b1 | b0 c_bk0 c_bk1 b2 | s1 b1 b3 s2 | b1 b2 b4 b3 | b2 c_bk1 c_bk2 b4
brow: c_fh0 f0 f1 c_fh1 | f0 t1 f1
forehead: c_fh1 o1 c_gla | c_fh1 f1 o2 o1 | f1 t1 o3 o2
temple: t1 t2 o4 o3 | t1 s1 s2 t2
nose: c_gla o1 o0 c_nas | c_nas o0 n_side c_bri | o0 o7 n_side | n_side o7 n_ala | c_bri n_side n_ala c_tip | c_tip n_ala c_sub
lid_up: o0 o1 e1 e0 | o1 o2 e2 e1 | o2 o3 e3 e2 | o3 o4 e4 e3
lid_low: o4 o5 e5 e4 | o5 o6 e6 e5 | o6 o7 e7 e6 | o7 o0 e0 e7
cheek: o7 o6 k2 n_ala | o6 o5 k1 k2 | o5 o4 t2 k1
whisker: k2 k1 k4 k3
moustache: c_sub n_ala l0 c_ul0 | n_ala k3 mc l0
fold: n_ala k2 k3
lip_up: c_ul0 l0 l1 c_ul1 | l0 mc l1
lip_low: c_ll0 l2 l3 c_ll1 | l2 mc l3
chin: c_ll1 l3 ch1 c_men | l3 mc k3 ch1 | c_men ch1 j3 c_chin | c_chin j3 c_chb | ch1 j2 j3
jaw: ch1 k3 k4 j2 | k4 j1 j2
burn: k1 j0 j1 k4 | k1 t2 j0
ear_side: t2 s2 s5 j0
under: c_chb j3 m1 c_thr | j3 j2 m1 | j2 j1 m2 m1
nape: j0 s5 m2 j1 | s5 b6 m3 m2 | b6 c_bk3 c_bk4 m3
low_back: s2 b3 s5 | b3 b4 b6 s5 | b4 c_bk2 c_bk3 b6
"""
EAR = "E0 E2 E5 | E2 E3 E5 | E3 E4 E5 | E4 E1 E5 | E1 E0 E5 | E2 E6 E3 | E3 E6 E7 E4 | E4 E7 E1 | E0 E6 E2"
EYE = ("e0", "e1", "e2", "e3", "e4", "e5", "e6", "e7")  # inner corner, upper lid, outer corner, lower lid
NECK_TOP = ("c_thr", "m1", "m2", "m3", "c_bk4")

# ---------------------------------------------------------------- the body
COLUMNS = np.array([0, 35, 62, 90, 118, 145, 180.])  # torso: degrees from the front towards the side
TORSO_Y = np.arange(.79, 1.4251, .01)
TORSO_ROWS = {"hip": .868, "pelvis": .945, "waist": 1.045, "ribs": 1.135, "bust": 1.235, "armpit": 1.300}  # the usual heights
ARM_T = np.arange(.20, 2.021, .02)  # 0 shoulder joint, 1 elbow, 2 wrist
ARM_A = np.array([0, 60, 120, 180, 240, 300.])  # top, front-up, front-low, bottom, back-low, back-up
LEG_T = np.arange(.26, 2.021, .02)  # 0 hip joint, 1 knee, 2 ankle
LEG_A = np.array([-40, 5, 48, 92, 135, 178, 222, 270.])  # front-inner, front, front-outer, outer, back-outer, back, back-inner, inner
SPOTS = {  # single points of the left shoulder, neck and crotch
    "F": (.150, 1.362, .075), "S": (.168, 1.424, -.018), "B": (.150, 1.378, -.088), "n0": (0, 1.428, .069), "n1": (.043, 1.436, .046), "n2": (.066, 1.450, -.002), "n3": (.045, 1.452, -.043), "n4": (0, 1.452, -.051), "X": (0, .7685, .030),
}


def parse(text):
    return [q.split() for q in text.split("|")]


@functools.lru_cache(maxsize=1)
def head_faces():
    """[(names of a left or middle face, region)]"""
    out = []
    for line in _H.strip().splitlines():
        region, faces = line.split(":")
        out += [(f, region) for f in parse(faces)]
    return out


class Tube:
    """A grid of skin points along a limb or the torso: row = place along it, column = direction around it."""

    def __init__(self, t, B, centre):
        self.t, self.B, self.centre = t, B.tocsr(), centre.tocsr()  # both (rows * columns, base vertices)
        self.columns = B.shape[0] // len(t)

    def at(self, t, col=None):
        """Matrix rows for places t (k, columns) or (k,): the skin points and the middle of the limb there."""
        n = self.columns
        t = np.asarray(t, float)
        t = np.repeat(t[:, None], n, 1) if t.ndim == 1 else t
        c = np.tile(np.arange(n), (len(t), 1)) if col is None else col
        x = np.clip((t - self.t[0]) / (self.t[1] - self.t[0]), 0, len(self.t) - 1.0001)
        i = x.astype(int)
        f = (x - i).ravel()
        a, b = (i * n + c).ravel(), ((i + 1) * n + c).ravel()
        mix = lambda M: (sp.diags(1 - f) @ M[a] + sp.diags(f) @ M[b]).tocsr()
        return mix(self.B), mix(self.centre)


class Template:
    def __init__(self):
        b = model.base()
        self.b = b
        F = b.F[b.faces_of("head", "body")]
        self.surface = geom.Surface(b.V, F)
        self.T = self.surface.T
        self.flip = sp.csr_matrix((np.ones(b.nv, np.float32), (np.arange(b.nv), b.mirror)), shape=(b.nv, b.nv))  # B @ flip = the same point on the other side
        self.weights = b.weights.tocsr()
        self.head = {k: i for i, k in enumerate(HEAD)}
        self.head_B = self.near(np.array(list(HEAD.values())))
        self.spots = {k: i for i, k in enumerate(SPOTS)}
        self.spot_B = self.near(np.array(list(SPOTS.values())))
        self.torso, self.arm, self.leg = self._torso(), self._limb("left_arm", "left_elbow", "left_hand", ARM_T, ARM_A, True), self._limb("left_leg", "left_knee", "left_foot", LEG_T, LEG_A, False)

    def _rows(self, tri, bary):
        n = len(tri)
        return sp.csr_matrix((bary.astype(np.float32).ravel(), self.T[tri].ravel(), np.arange(0, 3 * n + 1, 3)), shape=(n, self.b.nv))

    def near(self, P):
        tri, bary, _, _ = self.surface.closest(P)
        return self._rows(tri, bary)

    def cast(self, O, D, reach=.30):
        """Skin points where rays from inside the body come out."""
        d, tri = self.surface.raycast(O, D, 1e-5, reach)
        P = O + D * np.where(tri >= 0, d, .05)[:, None]
        return self.near(P), np.where(tri >= 0, d, np.nan)

    def _torso(self):
        y = TORSO_Y
        o = np.stack([np.zeros(len(y)), y, np.full(len(y), .01)], 1)
        f = self.surface.raycast(o, np.tile([0, 0, 1.0], (len(y), 1)), 1e-5, .4)[0]
        r = self.surface.raycast(o, np.tile([0, 0, -1.0], (len(y), 1)), 1e-5, .4)[0]
        z = .01 + (f - r) / 2
        a = np.radians(COLUMNS)
        O = np.stack([np.zeros((len(y), 7)), np.repeat(y[:, None], 7, 1), np.repeat(z[:, None], 7, 1)], -1).reshape(-1, 3)
        D = np.tile(np.stack([np.sin(a), 0 * a, np.cos(a)], 1), (len(y), 1))
        B, _ = self.cast(O, D)
        # the middle of a row: between its front and back points
        i = np.arange(len(y)).repeat(7) * 7
        return Tube(y, B, (B[i] + B[i + 6]) * .5)

    def _limb(self, a, m, e, T, angles, arm):
        J, n = self.b.joints.astype(float), self.b.joint_names.index
        A, M, E = J[n(a)], J[n(m)], J[n(e)]
        t = T[:, None]
        C = np.where(t < 1, A + t * (M - A), M + (t - 1) * (E - M))
        k = np.clip((t - .8) / .4, 0, 1)
        d = geom.normalize(geom.normalize(M - A) * (1 - k) + geom.normalize(E - M) * k)
        ref = np.array([0, 1.0, 0]) if arm else np.array([0, 0, 1.0])
        u = geom.normalize(ref - d * (d @ ref)[:, None])  # up for the arm, front for the leg
        w = np.cross(d, u)
        side = np.array([0, 0, 1.0]) if arm else np.array([1.0, 0, 0])  # the arm turns from up to front, the leg from front to outside
        w *= np.sign(w @ side)[:, None]
        r = np.radians(angles)
        D = (u[:, None] * np.cos(r)[None, :, None] + w[:, None] * np.sin(r)[None, :, None]).reshape(-1, 3)
        O = np.repeat(C, len(angles), 0)
        B, dist = self.cast(O, D, .16)
        n_ = len(angles)
        G = sp.kron(sp.eye(len(T)), np.full((n_, n_), 1 / n_)).tocsr()
        self.miss = getattr(self, "miss", 0) + int(np.isnan(dist).sum())
        return Tube(T, B, G @ B)

    def mirrored(self, B):
        return (B @ self.flip).tocsr()


@functools.lru_cache(maxsize=1)
def template() -> Template:
    return Template()


def check(F, n):
    """Edges used by one face, and edges used by more than two or in the same direction twice (must be none)."""
    e = {}
    for f in F:
        f = [v for i, v in enumerate(f) if v != f[i - 1]]
        for a, c in zip(f, f[1:] + f[:1]):
            e.setdefault((min(a, c), max(a, c)), []).append(a < c)
    return [k for k, v in e.items() if len(v) == 1], [k for k, v in e.items() if len(v) > 2 or (len(v) == 2 and v[0] == v[1])]


@nb.njit(cache=True)
def _turns(F, n, V):
    m, big = len(F), len(V)
    start = np.zeros(m + 1, np.int64)
    for i in range(m):
        start[i + 1] = start[i] + n[i]
    E = start[m]
    key, own, up = np.empty(E, np.int64), np.empty(E, np.int64), np.empty(E, np.bool_)
    for i in range(m):
        for k in range(n[i]):
            a, b = F[i, k], F[i, (k + 1) % n[i]]
            j = start[i] + k
            key[j], own[j], up[j] = min(a, b) * big + max(a, b), i, a < b
    order = np.argsort(key)
    lo, hi = np.empty(E, np.int64), np.empty(E, np.int64)
    i = 0
    while i < E:
        j = i
        while j < E and key[order[j]] == key[order[i]]:
            j += 1
        for k in range(i, j):
            lo[order[k]], hi[order[k]] = i, j
        i = j
    turn, stack, group = np.full(m, -1, np.int64), np.empty(m + 1, np.int64), np.empty(m + 1, np.int64)
    mark = np.full(big, -1, np.int64)
    for s in range(m):
        if turn[s] >= 0:
            continue
        turn[s] = 0
        stack[0] = group[0] = s
        ns = ng = 1
        while ns:
            ns -= 1
            i = stack[ns]
            for j in range(start[i], start[i + 1]):
                for k in range(lo[j], hi[j]):
                    f = own[order[k]]
                    if f != i and turn[f] < 0:
                        turn[f] = turn[i] ^ (1 if up[j] == up[order[k]] else 0)
                        stack[ns] = f
                        group[ng] = f
                        ns += 1
                        ng += 1
        c, q = np.zeros(3), 0
        for g in range(ng):
            for k in range(n[group[g]]):
                v = F[group[g], k]
                if mark[v] != s:
                    mark[v] = s
                    c += V[v]
                    q += 1
        c /= max(q, 1)
        vol = 0.0
        for g in range(ng):
            f = group[g]
            sg = -1.0 if turn[f] else 1.0
            a = V[F[f, 0]] - c
            for k in range(1, n[f] - 1):
                b, d = V[F[f, k]] - c, V[F[f, k + 1]] - c
                vol += sg * (a[0] * (b[1] * d[2] - b[2] * d[1]) + a[1] * (b[2] * d[0] - b[0] * d[2]) + a[2] * (b[0] * d[1] - b[1] * d[0]))
        if vol < 0:
            for g in range(ng):
                turn[group[g]] ^= 1
    return turn


def oriented(F, V, outside=None):
    """The same faces, all turned the same way round and outwards."""
    F = [[v for i, v in enumerate(f) if v != f[i - 1]] for f in F]
    if not F:
        return F
    n = np.array([len(f) for f in F])
    A = np.zeros((len(F), n.max()), np.int64)
    for i, f in enumerate(F):
        A[i, :len(f)] = f
    return [f[::-1] if t else f for f, t in zip(F, _turns(A, n, np.ascontiguousarray(V, np.float64)))]


def quads(F):
    return np.array([(list(f) + [f[-1]])[:4] for f in F], np.int32).reshape(-1, 4)
