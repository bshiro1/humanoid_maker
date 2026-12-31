"""The person a garment is made on: tape measure, slices, limb axes and a distance field that the cloth can rest on."""
from __future__ import annotations

import functools
import hashlib
import os
import pathlib
import tempfile

import numba as nb
import numpy as np

from hm import geom, model
from hm.outfit import library
from hm.outfit.fit import skin

QUIET = {"identity.distinct": 0, "identity.asymmetry": 0, "identity.age": 26, "identity.european": 1, "identity.african": 1, "identity.asian": 1, "identity.middle_eastern": 1}
WHO = {"female": {"identity.sex": 0, "body.height": 168, "body.bmi": 21.0}, "male": {"identity.sex": 1, "body.height": 180, "body.bmi": 23.5, "body.muscle": .15}}
CACHE = pathlib.Path(os.environ.get("HM_SEW_CACHE", pathlib.Path(tempfile.gettempdir()) / "humanoid_maker_sew"))
STEP = .004  # metres between the points of the distance field


# ---------------------------------------------------------------- small curve tools
def arc(P, closed=False):
    P = np.asarray(P, float)
    Q = np.vstack([P, P[:1]]) if closed else P
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]


def length(P, closed=False):
    return float(arc(P, closed)[-1])


def resample(P, n, closed=False):
    """n + 1 points along an open line or n points around a closed one, evenly spaced."""
    P = np.asarray(P, float)
    l = arc(P, closed)
    Q = np.vstack([P, P[:1]]) if closed else P
    t = np.linspace(0, l[-1], n + 1)
    t = t[:-1] if closed else t
    return np.stack([np.interp(t, l, Q[:, k]) for k in range(Q.shape[1])], 1)


def along(P, t):
    """Points at the fractions t (0..1) of the length of a line."""
    l = arc(P)
    t = np.asarray(t, float) * l[-1]
    return np.stack([np.interp(t, l, np.asarray(P, float)[:, k]) for k in range(np.shape(P)[1])], 1)


def hull(P):
    from scipy.spatial import ConvexHull

    P = np.asarray(P, float)
    return P[ConvexHull(P).vertices]  # counter-clockwise


def grow(H, d, m=256):
    """Convex outline moved outwards by d."""
    a = np.linspace(0, 2 * np.pi, m, endpoint=False)
    u = np.stack([np.cos(a), np.sin(a)], 1)
    return hull(H[(H @ u.T).argmax(0)] + d * u)


def girth_to(H, target, least):
    """Outline grown until its length is `target`, but never closer than `least`."""
    return grow(H, max((target - length(H, True)) / (2 * np.pi), least))


def ease_curve(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- distance field
@nb.njit(cache=True, fastmath=True)
def sample(D, o, h, x, y, z):
    """Distance and its gradient at one point (trilinear)."""
    fx, fy, fz = (x - o[0]) / h, (y - o[1]) / h, (z - o[2]) / h
    i, j, k = int(np.floor(fx)), int(np.floor(fy)), int(np.floor(fz))
    if i < 0 or j < 0 or k < 0 or i >= D.shape[0] - 1 or j >= D.shape[1] - 1 or k >= D.shape[2] - 1:
        return .05, 0.0, 0.0, 0.0
    a, b, c = fx - i, fy - j, fz - k
    d000, d001, d010, d011 = D[i, j, k], D[i, j, k + 1], D[i, j + 1, k], D[i, j + 1, k + 1]
    d100, d101, d110, d111 = D[i + 1, j, k], D[i + 1, j, k + 1], D[i + 1, j + 1, k], D[i + 1, j + 1, k + 1]
    e00, e01, e10, e11 = d000 + (d001 - d000) * c, d010 + (d011 - d010) * c, d100 + (d101 - d100) * c, d110 + (d111 - d110) * c
    f0, f1 = e00 + (e01 - e00) * b, e10 + (e11 - e10) * b
    d = f0 + (f1 - f0) * a
    gx = f1 - f0
    gy = (e01 - e00) * (1 - a) + (e11 - e10) * a
    gz = ((d001 - d000) * (1 - b) + (d011 - d010) * b) * (1 - a) + ((d101 - d100) * (1 - b) + (d111 - d110) * b) * a
    l = np.sqrt(gx * gx + gy * gy + gz * gz) + 1e-12
    return d, gx / l, gy / l, gz / l


@nb.njit(cache=True, parallel=True)
def sample_all(D, o, h, P, d, g):
    for i in nb.prange(len(P)):
        d[i], g[i, 0], g[i, 1], g[i, 2] = sample(D, o, h, P[i, 0], P[i, 1], P[i, 2])


def field(V, F, extra=(), band=.024, h=STEP):
    """Signed distance on a grid, exact near the surface. extra: more (V, F) solids to join."""
    from scipy import ndimage

    lo = V[np.unique(F)].min(0) - .05
    hi = V[np.unique(F)].max(0) + .05
    lo[1] -= .03
    n = np.ceil((hi - lo) / h).astype(int) + 1
    out = None
    for v, f in [(V, F), *extra]:
        T, _ = geom.triangulate(f)
        g = np.array([(i, j, 3 - i - j) for i in range(4) for j in range(4 - i)]) / 3.0
        S = np.einsum("gk,tkd->tgd", g, v[T]).reshape(-1, 3)
        near = np.ones(n, bool)
        c = np.round((S - lo) / h).astype(int)
        c = c[((c >= 0) & (c < n)).all(1)]
        near[c[:, 0], c[:, 1], c[:, 2]] = False
        far, D = None, ndimage.distance_transform_edt(near).astype(np.float32) * h
        i = np.nonzero(D < band)
        P = lo + np.stack(i, 1) * h
        sd = geom.Surface(v, f).signed_distance(P)[0]
        lab, _ = ndimage.label(D >= band)
        outside = lab == lab[0, 0, 0]
        D = np.where(outside, D, -D)
        D[i] = sd
        if out is None:
            out = D
        else:  # added solids (shoes) are rounded: laces and edges do not print through heavy cloth
            out = np.minimum(out, ndimage.gaussian_filter(D.astype(np.float32), 2.5) - .0015)
    return out.astype(np.float32), lo


# ---------------------------------------------------------------- the person
class Body:
    def __init__(self, name):
        from hm.character import Character

        self.name = name
        b = model.base()
        self.V = library.bodies()[name].astype(np.float64)
        f = CACHE / f"joints_{name}_{hashlib.md5(self.V.tobytes()).hexdigest()[:12]}.npy"
        if f.exists():
            J = np.load(f)
        else:
            J = np.asarray(Character({"params": QUIET | WHO.get(name, {})}).shape.J)
            CACHE.mkdir(parents=True, exist_ok=True)
            np.save(f, J)
        self.F, self.ids = skin()
        self.J = {n: J[i].astype(np.float64) for i, n in enumerate(b.joint_names)}
        self.H = float(self.V[:, 1].max())
        self.surface = geom.Surface(self.V, self.F)
        self.N = geom.vertex_normals(self.V, self.F)

        def share(*pre):
            i = [i for i, n in enumerate(b.deform_names) if n.startswith(pre)]
            return np.asarray(b.weights[:, i].sum(1)).ravel()

        arm = share("left_arm", "left_elbow", "left_hand", "right_arm", "right_elbow", "right_hand")
        self.arm_w, self.leg_w = share("left_arm", "left_elbow", "left_hand"), share("left_leg", "left_knee", "left_foot", "left_toe")
        head = share("head")
        c = self.V[self.F].mean(1)
        fa = arm[self.F].mean(1)
        self.F_torso = self.F[(fa < .5) & (head[self.F].mean(1) < .5)]
        self.F_arm = self.F[self.arm_w[self.F].mean(1) > .35]
        self.F_leg = self.F[(self.leg_w[self.F].mean(1) > .1) & (c[:, 0] > 0)]
        self._measure()

    # ---- cuts
    def cut(self, F, origin, normal):
        """Points where a plane cuts some faces."""
        e, _ = geom.unique_edges(F)
        d = (self.V - np.asarray(origin, float)) @ np.asarray(normal, float)
        a, b = e[:, 0], e[:, 1]
        m = d[a] * d[b] < 0
        a, b = a[m], b[m]
        t = (d[a] / (d[a] - d[b]))[:, None]
        return self.V[a] * (1 - t) + self.V[b] * t

    @functools.lru_cache(maxsize=512)
    def _torso(self, y):
        P = self.cut(self.F_torso, (0, y, 0), (0, 1, 0))
        if y > self.crotch + .004:
            P = P[np.abs(P[:, 0]) < self.J["left_arm"][0] + .03]
        return hull(P[:, [0, 2]])

    def torso(self, y):
        """Convex outline (x, z) of the trunk at a height."""
        return self._torso(round(float(y), 4))

    def girth(self, y):
        return length(self.torso(y), True)

    def leg(self, y):
        """Convex outline (x, z) of the left leg at a height below the crotch."""
        P = self.cut(self.F_leg, (0, min(y, self.crotch - .004), 0), (0, 1, 0))
        return hull(P[:, [0, 2]])

    def rest_height(self, x, z, low, gap=.004, shoes=True):
        """Lowest height at (x, z), from `low` upwards, that is free: on top of the foot or shoe, or `low` itself."""
        D, o = self.field(shoes)
        y = np.arange(low, .20, .003)
        P = np.stack([np.repeat(np.asarray(x, float), len(y)), np.tile(y, len(x)), np.repeat(np.asarray(z, float), len(y))], 1)
        d, g = np.empty(len(P)), np.empty((len(P), 3))
        sample_all(D, o, STEP, P, d, g)
        free = d.reshape(len(x), -1) >= gap
        return np.where(free.any(1), y[free.argmax(1)], .12)

    def leg_c(self, y):
        """Middle (x, z) of the left leg at a height."""
        P = self.leg(y)
        return .5 * (P.max(0) + P.min(0))

    def arm_axis(self, t):
        """Point and direction on the left arm, t metres from the shoulder joint, with a soft bend at the elbow."""
        a, e, w = self.J["left_arm"], self.J["left_elbow"], self.J["left_hand"]
        l1 = np.linalg.norm(e - a)
        d1, d2 = geom.normalize(e - a), geom.normalize(w - e)
        r = .05
        k = np.clip((t - l1 + r) / (2 * r), 0, 1)
        d = geom.normalize(d1 * (1 - ease_curve(k)) + d2 * ease_curve(k))
        p = a + d1 * min(t, l1) + d2 * max(t - l1, 0)
        bow = max(0, 1 - abs(t - l1) / r)
        return p + (d2 - d1) * (.25 * r * bow * bow), d

    def arm_frame(self, t):
        """Centre, direction, front and top of the arm."""
        c, d = self.arm_axis(t)
        f = np.array([0, 0, 1.0])
        f = geom.normalize(f - d * (f @ d))
        u = np.cross(f, d)
        return c, d, f, u if u[1] > 0 else -u

    def arm(self, t):
        """Convex outline of the left arm across its axis: coordinates (front, up) around the axis."""
        c, d, f, u = self.arm_frame(t)
        P = self.cut(self.F_arm, c, d) - c
        P = P[np.linalg.norm(P, axis=1) < .13]
        return hull(np.stack([P @ f, P @ u], 1))

    def ridge(self, x):
        """Top of the shoulder at a distance x from the middle: (x, y, z) for every x."""
        x = np.atleast_1d(np.asarray(x, float))
        z = np.linspace(-.09, .07, 65)
        O = np.stack([np.repeat(x, len(z)), np.full(len(x) * len(z), self.J["head"][1] + .02), np.tile(z, len(x))], 1)
        d, t = self.surface.raycast(O, np.tile([0, -1.0, 0], (len(O), 1)), 1e-6, 1.0)
        y = np.where(t >= 0, O[:, 1] - d, -9).reshape(len(x), -1)
        j = y.argmax(1)
        zz = z[j]
        if len(x) > 7:
            p = np.polyfit(x, zz, 3)
            zz = np.polyval(p, x)
            j = np.abs(z[None] - zz[:, None]).argmin(1)
        return np.stack([x, y[np.arange(len(x)), j], zz], 1)

    def skin_z(self, x, y, front=True):
        """How far the body reaches to the front or back at (x, y)."""
        s = 1.0 if front else -1.0
        O = np.stack([x, y, np.full(len(x), s * .6)], 1)
        d, t = self.surface.raycast(O, np.tile([0, 0, -s], (len(O), 1)), 1e-6, 1.2)
        return np.where(t >= 0, s * .6 - s * d, np.nan)

    # ---- tape
    def _measure(self):
        J, V = self.J, self.V
        self.crotch = -1.0
        lo, hi = .35 * self.H, .56 * self.H
        for _ in range(18):  # the crotch is where the cut of the trunk stops being two legs
            m = (lo + hi) / 2
            P = self.cut(self.F_torso, (0, m, 0), (0, 1, 0))
            two = (np.abs(P[:, 0]) < .004).sum() == 0
            lo, hi = (m, hi) if two else (lo, m)
        self.crotch = lo
        ax = np.linspace(.60, .86, 80) * self.H
        gap = []
        for y in ax:  # the armpit is where the arm leaves the trunk
            P = self.cut(self.F, (0, y, 0), (0, 1, 0))
            x = np.sort(P[(P[:, 0] > .06), 0])
            gap.append(np.diff(x).max() if len(x) > 5 and x.max() > .16 else 0)
        gap = np.array(gap)
        self.armpit = float(ax[np.nonzero(gap > .012)[0].max()])
        ys = np.linspace(self.crotch + .02, self.armpit - .004, 60)
        g = np.array([self.girth(y) for y in ys])
        up = ys > self.crotch + .30 * (self.armpit - self.crotch)
        self.chest_y = float(ys[(g * (ys > self.armpit - .10)).argmax()])
        self.waist_y = float(ys[np.where(up & (ys < self.armpit - .08), g, 9).argmin()])
        self.hip_y = float(ys[np.where(~up, g, 0).argmax()])
        self.chest, self.waist, self.hip = self.girth(self.chest_y), self.girth(self.waist_y), self.girth(self.hip_y)
        self.shoulder_x = float(J["left_arm"][0])
        self.neck_y = float(self.ridge(np.linspace(.05, self.shoulder_x, 12))[0, 1])
        self.l_arm = float(np.linalg.norm(J["left_elbow"] - J["left_arm"]) + np.linalg.norm(J["left_hand"] - J["left_elbow"]))
        self.l_upper = float(np.linalg.norm(J["left_elbow"] - J["left_arm"]))
        # half the width of the neck where it meets the shoulders: the ridge is flat from there on
        x = np.linspace(.045, .13, 86)
        r = self.ridge(x)[:, 1]
        steep = np.abs(np.gradient(r, x)) > 1.6
        self.neck_w = float(x[np.nonzero(steep)[0].max() + 1]) if steep.any() else .06
        # girth of the neck just above the shoulders, where a collar sits (cut slants down to the front)
        ax, t = geom.normalize(J["head"] - J["neck"]), np.radians(25)
        a = np.linspace(0, 2 * np.pi, 120, endpoint=False)[:, None]
        D = np.cos(a) * np.array([0, -np.sin(t), np.cos(t)]) + np.sin(a) * np.array([1.0, 0, 0])
        for up in np.arange(0, .10, .004):
            c = J["neck"] + ax * up
            P = c + D * self.surface.raycast(np.tile(c, (len(D), 1)), D, 1e-6, .4)[0][:, None]
            self.neck = length(P, True)
            if np.ptp(P[:, 0]) < 2 * self.neck_w + .022:
                break

    def numbers(self):
        return {k: round(float(getattr(self, k)), 3) for k in ("H", "crotch", "hip_y", "waist_y", "chest_y", "armpit", "neck_y", "shoulder_x", "chest", "waist", "hip", "l_arm", "l_upper")}

    # ---- the field
    def field(self, shoes=False):
        """Distance field (cached on disk). shoes: with a plain shoe on each foot, for the fall of trousers."""
        key = hashlib.md5(self.V.tobytes() + repr((shoes, STEP, 5)).encode()).hexdigest()[:12]
        f = CACHE / f"field_{self.name}_{key}.npz"
        if not f.exists():
            CACHE.mkdir(parents=True, exist_ok=True)
            F = self.F
            D, o = field(self.V, F, [self.shoe()] if shoes else [])
            tmp = f.with_name(f"{os.getpid()}_{f.name}")
            np.savez(tmp, D=D.astype(np.float16), o=o)
            os.replace(tmp, f)
        z = np.load(f)
        return z["D"].astype(np.float32), z["o"].astype(np.float64)

    def shoe(self):
        """A plain closed shoe around both feet: the wardrobe's leather shoe if there is one, else a grown foot."""
        from hm.outfit import fit

        class Q:  # just enough of a character
            pass

        it = library.item("oxford_shoes")
        V = fit.carry(it, self.V)
        V = fit.settle(V, it.F, [(self.surface, self.N, .002, .05)], rounds=3)
        # close it with its own hull per side, slightly shrunk back towards the real shape
        from scipy.spatial import ConvexHull

        Vs, Fs, k = [], [], 0
        for s in (1, -1):
            P = V[(V[:, 0] * s > 0) & (V[:, 1] < .078)]  # the shaft is left out: hems hang over it
            for a, b in ((-9, .02), (-.02, 9)):  # heel half and toe half: a hull each keeps the instep low
                q = P[(P[:, 2] > a) & (P[:, 2] < b)]
                if len(q) < 10:
                    continue
                h = ConvexHull(q)
                T = h.simplices.copy()
                c = q.mean(0)
                n = np.cross(q[T[:, 1]] - q[T[:, 0]], q[T[:, 2]] - q[T[:, 0]])
                bad = np.einsum("ij,ij->i", n, q[T[:, 0]] - c) < 0
                T[bad] = T[bad][:, ::-1]
                Vs.append(q), Fs.append(np.c_[T, T[:, 2]] + k)
                k += len(q)
        return np.concatenate(Vs), np.concatenate(Fs)


@functools.lru_cache(maxsize=4)
def get(name) -> Body:
    return Body(name)
