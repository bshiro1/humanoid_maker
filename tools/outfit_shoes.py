"""Models shoes around the foot. usage: outfit_shoes.py [id ...] [--list]

The foot becomes a smooth solid on a grid (Last), a toe box and a shaft are joined to it, and everything else is measured on that solid:
the upper is a net from the sole edge to the opening, laces and tongue lie on a chart of the instep, soles follow the outline.
Work happens on the left foot, raised for the heel; `outfit_model.build` stores it for the flat foot and mirrors it."""
from __future__ import annotations

import functools
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from outfit_model import *  # noqa: E402, F403
from outfit_model import noise, Part, REF, build, cap, columns, cut, cv2, dataclasses, evenly, fit, flatten, geom, grid, join, ladder, np, oval, shell, smooth_curve, tidy, tip, tube, upright  # noqa: E402
from scipy.interpolate import PchipInterpolator  # noqa: E402
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

H = .0025
MM = .001


def smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def step(x, a, b):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


class Last:
    """Left foot and lower leg as a smooth solid: distance to the skin on a grid, gaps between the toes filled."""

    def __init__(self, heel=0.0, top=.16):
        self.heel = heel
        V, surf, _ = tip(heel)
        ids = fit.skin()[1]
        self.drop = drop = -float(V[ids[REF[ids, 1] < .03], 1].min())  # the raised foot hangs below the ground: stand it on y = 0
        self.V = V = V + [0, drop, 0]
        lo = np.array([.05 if top > .2 else .085, -.05, -.18])
        n = np.ceil((np.array([.325, top + .06 + heel, .29]) - lo) / H).astype(int)
        self.lo, self.n = lo, n
        self.ax = [lo[k] + np.arange(n[k]) * H for k in range(3)]
        G = np.stack(np.meshgrid(*self.ax, indexing="ij"), -1).reshape(-1, 3)
        sd = surf.signed_distance(G - [0, drop, 0])[0].reshape(n).astype(np.float32)
        far = sd >= .011
        d, ix = distance_transform_edt(~far, sampling=H, return_indices=True)
        sd = np.minimum(np.where(far, sd, sd[tuple(ix)] - d), sd).astype(np.float32)
        self.sd, self.soft = gaussian_filter(sd, 1.5), gaussian_filter(sd, 5.0)
        m = ids[(REF[ids, 0] > 0) & (REF[ids, 1] < .035)]
        z = REF[m, 2]
        hc, tc = V[m[z < z.min() + .03]].mean(0), V[m[z > z.max() - .035]].mean(0)
        a = (tc - hc) * [1, 0, 1]
        self.a = a = a / np.linalg.norm(a)
        self.l = np.array([a[2], 0, -a[0]])  # outwards (away from the other foot)
        t = V[m] @ a
        self.o = (hc - a * (hc @ a - t.min())) * [1, 0, 1]
        self.L = float(np.ptp(t))
        # height of the foot's underside along its length
        q = np.linspace(.02, self.L - .02, 60)
        y = []
        for s in (-.014, 0, .014):
            O = self.at(q, s, -.2)
            h, tr = surf.raycast(O - [0, drop, 0], np.tile([0, 1.0, 0], (len(q), 1)))
            y.append(np.where(tr >= 0, h - .2, 0))
        y = gaussian_filter1d(np.min(y, 0), 2.5, mode="nearest")
        self._bt = np.concatenate([[-.06], q, [self.L, self.L + .1]])
        self._by = np.concatenate([[y[0] + (y[0] - y[8]) / (q[8] - q[0]) * (q[0] + .06)], y, [0, 0]])
        if heel < .004:
            self._by[:] = 0

    def base(self, t):
        return np.interp(t, self._bt, self._by)

    def at(self, t, s, y):
        t, s, y = np.broadcast_arrays(np.asarray(t, float), s, y)
        return self.o + t[..., None] * self.a + s[..., None] * self.l + y[..., None] * np.array([0, 1.0, 0])

    def ts(self, P):
        Q = np.asarray(P)[..., :3] - self.o
        return Q @ self.a, Q @ self.l

    def val(self, G, P):
        c = (np.asarray(P)[..., :3] - self.lo) / H
        return map_coordinates(G, c.reshape(-1, 3).T, order=1, mode="nearest").reshape(c.shape[:-1])

    def hit(self, G, O, D, r, enter=False):
        """Distance along rays to the first place where the solid ends (or starts, with enter)."""
        f = self.val(G, O[..., None, :] + D[..., None, :] * r[:, None])
        if enter:
            f = -f
        k = (f[..., 1:] > 0) & (f[..., :-1] <= 0)
        j = np.where(k.any(-1), k.argmax(-1), len(r) - 2)
        f0, f1 = np.take_along_axis(f, j[..., None], -1)[..., 0], np.take_along_axis(f, j[..., None] + 1, -1)[..., 0]
        w = np.where(k.any(-1), np.clip(-f0 / np.where(np.abs(f1 - f0) < 1e-9, 1, f1 - f0), 0, 1), 1)
        return r[j] + (r[j + 1] - r[j]) * w, k.any(-1)


@functools.lru_cache(maxsize=3)
def last(heel, tall):
    return Last(heel, .46 if tall else .16)


class Shoe:
    """One left shoe in the making.

    heel       metres the heel is raised; sole: thickness under the ball of the foot, heel_sole: under the heel (default: the same)
    toe        dict(extra: metres beyond the toes, height: of the tip, round: edge radius, point: 2 round .. 1.2 pointed .. 3.5 square, side: shift of the tip, spring: lift of the tip)
    gap        metres of air plus material between skin and outside of the shoe, may be a function of (t / length, height above the sole)
    top        opening seen from the side: [(position 0 heel .. 1 toe, height in mm above the sole)]
    shaft      for boots: dict(top: height in metres, ease: extra width at the top, curve: function of the angle (0 front, pi back) for the upper edge)"""

    def __init__(self, heel=0.0, sole=.02, heel_sole=None, toe=None, gap=.004, top=None, shaft=None, M=144, K=20, margin=0.0):
        self.L = L = last(round(heel, 4), bool(shaft and shaft["top"] > .17))
        self.heel, self.sole, self.heel_sole, self.M, self.K = heel, sole, sole if heel_sole is None else heel_sole, M, K
        self.toe = dict(extra=.012, height=.044, round=.02, point=2.1, side=-.004, spring=.008, slope=.12, crown=.25, start=.60) | (toe or {})
        self.T = L.L + self.toe["extra"]
        self.top_line = top
        self.shaft = shaft
        X, Y, Z = np.meshgrid(*L.ax, indexing="ij")
        self.gt, self.gs = L.ts(np.stack([X[:, 0], 0 * X[:, 0], Z[:, 0]], -1))  # plan position of every column
        self.gy = Y - (L.base(self.gt) + self.spring(self.gt))[:, None, :]
        g = gap(self.gt[:, None, :] / L.L, self.gy) if callable(gap) else gap
        A = L.sd - g
        if shaft:
            e = shaft.get("ease", .012)
            h = np.clip((self.gy - .085) / max(shaft["top"] - .085, .03), 0, 1)
            w = step(self.gy, .075, .15)
            A = A * (1 - w) + (L.soft - g - e * h ** .8 - .003) * w
        out = self.rays(A, (.003, .010, .018, .026, .034), margin, True)
        self.box_outline = out
        U = smin(A, self.box(A, out), .010)
        self.U = gaussian_filter(U.astype(np.float32), .8)
        self.dU = np.gradient(self.U, H)
        self.C = self.rays(self.U, (.003, .008, .013), 0.0, False)
        n = np.roll(self.C, -1, 0) - np.roll(self.C, 1, 0)
        n = np.stack([n[:, 1], -n[:, 0]], 1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        self.Cn = n if (n * (self.C - self.C.mean(0))).sum() > 0 else -n
        c = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.concatenate([self.C, self.C[:1]]), axis=0), axis=1))])
        self.around = c[:-1]
        self.length = c[-1]
        self.ridge()

    # ---- outline
    def spring(self, t):
        x = np.clip((np.asarray(t) - .74 * self.L.L) / (self.T - .74 * self.L.L), 0, 1.15)
        return self.toe["spring"] * x ** 2.2

    def floor(self, t):
        """Top of the sole (where the foot stands) along the shoe."""
        return self.L.base(t) + self.spring(t)

    def rays(self, G, heights, margin, design):
        """Outline of a solid seen from above, M points from the middle of the heel round the outer side and the toes."""
        L, tz = self.L, self.toe
        e1, e2 = .15 * L.L, .66 * L.L
        sc = [0.0, 0.0]
        r = np.linspace(0, .15, 121)

        def cast(t, s, dt, ds):
            tt, ss = t[:, None] + dt[:, None] * r, s[:, None] + ds[:, None] * r
            f = np.min([L.val(G, L.at(tt, ss, self.floor(tt) + h)) for h in heights], 0)
            k = (f[:, 1:] > 0) & (f[:, :-1] <= 0)
            j = np.where(k.any(1), k.argmax(1), 0)
            i = np.arange(len(t))
            w = np.clip(-f[i, j] / np.where(np.abs(f[i, j + 1] - f[i, j]) < 1e-9, 1, f[i, j + 1] - f[i, j]), 0, 1)
            return r[j] + (r[1] - r[0]) * w

        for i, e in enumerate((e1, e2)):
            a = cast(np.array([e, e]), np.array([0.0, 0.0]), np.zeros(2), np.array([1.0, -1.0]))
            sc[i] = (a[0] - a[1]) / 2
        nh, ns, nt = 40, 90, 150
        b_, d = [], []
        th = np.linspace(np.pi, np.pi / 2, nh, endpoint=False)
        b_.append(np.tile([e1, sc[0]], (nh, 1))), d.append(np.stack([np.cos(th), np.sin(th)], 1))
        w = np.linspace(0, 1, ns, endpoint=False)[:, None]
        b_.append(np.array([e1, sc[0]]) * (1 - w) + np.array([e2, sc[1]]) * w), d.append(np.tile([0, 1.0], (ns, 1)))
        th = np.linspace(np.pi / 2, -np.pi / 2, nt)
        b_.append(np.tile([e2, sc[1]], (nt, 1))), d.append(np.stack([np.cos(th), np.sin(th)], 1))
        w = np.linspace(0, 1, ns, endpoint=False)[1:, None]
        b_.append(np.array([e2, sc[1]]) * (1 - w) + np.array([e1, sc[0]]) * w), d.append(np.tile([0, -1.0], (ns - 1, 1)))
        th = np.linspace(-np.pi / 2, -np.pi, nh, endpoint=False)
        b_.append(np.tile([e1, sc[0]], (nh, 1))), d.append(np.stack([np.cos(th), np.sin(th)], 1))
        b_, d = np.concatenate(b_), np.concatenate(d)
        rr = cast(b_[:, 0], b_[:, 1], d[:, 0], d[:, 1]) + margin
        if design:
            k = slice(nh + ns, nh + ns + nt)
            Wl, Wm, X = rr[nh + ns - 1], rr[nh + ns + nt], self.T - e2
            q = np.linspace(.001, .16, 320)
            x, s = d[k, 0:1] * q, d[k, 1:2] * q
            u = np.clip(x / X, 0, None)
            s = s - tz["side"] * u ** 2
            F = u ** tz["point"] + (np.abs(s) / np.where(s > 0, Wl, Wm)) ** max(tz["point"], 1.7)
            j = (F > 1).argmax(1)
            rd = q[j]
            rr[k] = .5 * (rr[k] + rd + np.sqrt((rr[k] - rd) ** 2 + .003 ** 2))
        P = b_ + d * rr[:, None]
        P = np.concatenate([P, P[:1]])
        q = evenly(np.c_[P, 0 * P[:, 0]], 900, True)[:, :2]
        q = gaussian_filter1d(q, 6.0, axis=0, mode="wrap")
        k = int(np.argmin(q[:, 0] + 0 * q[:, 1]))
        q = np.roll(q, -k, 0)
        if self.toe.get("even", True):
            return evenly(np.c_[np.concatenate([q, q[:1]]), np.zeros(901)], self.M, True)[:, :2]

    def box(self, A, out):
        """Toe box: the outline pulled up, closed by a falling, rounded top."""
        L, tz = self.L, self.toe
        dense = evenly(np.c_[np.concatenate([out, out[:1]]), np.zeros(len(out) + 1)], 2400, True)[:, :2]
        n = np.roll(dense, -1, 0) - np.roll(dense, 1, 0)
        n = np.stack([n[:, 1], -n[:, 0]], 1)
        if (n * (dense - dense.mean(0))).sum() < 0:
            n = -n
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        p = np.stack([self.gt, self.gs], -1).reshape(-1, 2)
        d, j = cKDTree(dense).query(p)
        d = (d * np.sign(np.einsum("nd,nd->n", p - dense[j], n[j]))).reshape(self.gt.shape)
        tb = tz["start"] * L.L
        q = np.linspace(tb - .01, tb + .01, 5)
        O = L.at(q, 0.0, L.base(q) + .16)
        Hb = float(np.median(.16 - L.hit(A, O, np.tile([0, -1.0, 0], (5, 1)), np.linspace(0, .16, 129), True)[0]))
        x = np.clip((self.gt - tb) / (self.T - tb), 0, 1.05)
        Ht = tz["height"] + (Hb - .002 - tz["height"]) * np.clip(1 - x, 0, 1) ** tz.get("ease", 1.5)
        mid = np.interp(self.gt, *self.middle(out))
        half = np.interp(self.gt, *self.middle(out, True))
        Ht = Ht * (1 - tz["crown"] * np.clip(np.abs(self.gs - mid) / np.maximum(half, .01), 0, 1) ** 2.2)
        r = np.minimum(tz["round"], .8 * tz["height"])
        d1 = d[:, None, :] + tz["slope"] * np.clip(self.gy, 0, None)
        d2 = self.gy - Ht[:, None, :]
        d3 = (tb - .015 - self.gt)[:, None, :]
        d1 = np.maximum(d1, d3)
        return (np.minimum(np.maximum(d1, d2) + r, 0) + np.hypot(np.maximum(d1 + r, 0), np.maximum(d2 + r, 0)) - r).astype(np.float32)

    def middle(self, out, half=False):
        """Middle line of an outline: positions along the shoe and the sideways middle (or half width)."""
        t = np.linspace(.012, out[:, 0].max() - .004, 60)
        k = int(out[:, 0].argmax())
        a, c = out[:k + 1], out[k:]
        s1 = np.interp(t, a[:, 0], a[:, 1])
        s2 = np.interp(t, c[::-1, 0], c[::-1, 1])
        return t, gaussian_filter1d(np.abs(s1 - s2) / 2 if half else (s1 + s2) / 2, 3)

    # ---- the solid
    def snap(self, P, rounds=3, off=0.0):
        """Move points onto the outside of the shoe."""
        P = np.array(P, float)
        for _ in range(rounds):
            g = np.stack([self.L.val(d, P) for d in self.dU], -1)
            f = self.L.val(self.U, P) - off
            P[..., :3] -= np.clip(f / np.maximum((g ** 2).sum(-1), .2), -.003, .003)[..., None] * g
        return P

    def normal(self, P):
        return geom.normalize(np.stack([self.L.val(d, P) for d in self.dU], -1))

    def height(self, P):
        """Metres above the inner sole."""
        t, _ = self.L.ts(P)
        return np.asarray(P)[..., 1] - self.floor(t)

    def opening(self, t, s):
        q = np.array(self.top_line, float)
        f = PchipInterpolator(q[:, 0], q[:, 1] * MM, extrapolate=False)
        x = t / self.L.L
        y = np.where(x > q[-1, 0], q[-1, 1] * MM + (x - q[-1, 0]) * 3 * self.L.L, np.where(x < q[0, 0], q[0, 1] * MM, np.nan_to_num(f(np.clip(x, q[0, 0], q[-1, 0])))))
        return y - .003 * (s > 0) * (x < .45)

    def upper(self, e1=.17, e2=None, relax=10):
        """Net (M, K, 3) from the sole edge to the opening (or to the ankle and on up the shaft)."""
        L, M, K = self.L, self.M, self.K
        e2 = e2 or self.top_line[-1][0] - .10
        mt, ms = self.middle(self.C)
        C = self.C
        Gt = np.clip(C[:, 0], e1 * L.L, e2 * L.L)
        G = np.stack([Gt, np.interp(Gt, mt, ms)], 1)
        d = G - C
        qg = np.linalg.norm(d, axis=1)
        d = d / qg[:, None]
        D3 = d[:, :1] * L.a + d[:, 1:] * L.l
        qc = np.clip(.55 * qg, np.minimum(.88 * qg, .035), .09)
        O = L.at(C[:, 0] + d[:, 0] * qc, C[:, 1] + d[:, 1] * qc, 0.0)
        hc = .026
        O[:, 1] = self.floor(L.ts(O)[0]) + hc
        drop = O[:, 1] - self.floor(C[:, 0])
        al = np.linspace(0, 1, 90)
        a0 = np.arctan2(-drop, qc)[:, None]
        an = a0 + (np.radians(166) - a0) * al
        Dr = -D3[:, None] * np.cos(an)[..., None] + np.sin(an)[..., None] * np.array([0, 1.0, 0])
        r, ok = L.hit(self.U, np.repeat(O[:, None], 90, 1), Dr, np.linspace(0, .17, 114))
        Q = O[:, None] + Dr * r[..., None]
        t, s = L.ts(Q)
        c = Q[..., 1] - self.floor(t) - self.opening(t, s)
        c[:, 0] = -1
        k = c > 0
        k[:, -1] = True
        j = np.maximum(k.argmax(1), 1)
        i = np.arange(M)
        w = np.clip(-c[i, j - 1] / np.maximum(c[i, j] - c[i, j - 1], 1e-9), 0, 1)
        end = Q[i, j - 1] + (Q[i, j] - Q[i, j - 1]) * w[:, None]
        end = gaussian_filter1d(end, 1.6, axis=0, mode="wrap")
        X = np.empty((M, K, 3))
        f = np.linspace(0, 1, K)
        for u in range(M):
            P = np.concatenate([Q[u, :j[u]], end[u:u + 1]])
            q = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            for a in range(3):
                X[u, :, a] = np.interp(f * q[-1], q, P[:, a])
        rows = K
        if self.shaft:
            X, rows = self.leg(X), X.shape[1]
        self.K0 = rows
        for _ in range(relax):  # even the net out, keep it on the solid
            Y = X.copy()
            Y[:, 1:-1] = .5 * X[:, 1:-1] + .125 * (np.roll(X, 1, 0) + np.roll(X, -1, 0))[:, 1:-1] + .125 * (X[:, 2:] + X[:, :-2])
            X = self.snap(Y, 1)
            X[:, 0], X[:, -1] = Y[:, 0], Y[:, -1]
        if self.shaft and self.shaft.get("folds"):  # real folds where the leather gives at the ankle
            y, a = X[..., 1] - self.floor(.05), np.arange(M)[:, None] / M * 2 * np.pi
            q = np.stack([np.broadcast_to(np.cos(a) * 1.1, y.shape), y * 42, np.broadcast_to(np.sin(a) * 1.1, y.shape)], -1)
            n = noise.fbm(q.reshape(-1, 3).astype(np.float64), 1.0, 2, seed=int(self.heel * 1000) + self.K).reshape(y.shape)
            t, _ = L.ts(X)
            h0 = self.shaft.get("fold_at", .115)
            w = np.exp(-((y - h0) / self.shaft.get("fold_width", .035)) ** 2) * step(-t, -.17, -.09)
            w[:, -2:] *= .3
            X = X + self.normal(X) * (self.shaft["folds"] * w * np.clip(n * 2.4, -.7, 1))[..., None]
        return X

    def leg(self, X):
        """Rows from the ankle up to the edge of the shaft."""
        L, sh, M = self.L, self.shaft, self.M
        E = X[:, -1]
        n = max(4, int((sh["top"] - E[:, 1].mean() + self.floor(.05)) / sh.get("row", .009)))
        ys = np.arange(.06, sh["top"] + .02, .01) + self.floor(.05)
        q = []
        for y in ys:
            k = int((y - L.lo[1]) / H)
            m = L.sd[:, min(k, L.sd.shape[1] - 1)] < 0
            m &= self.gt < .13
            a, c = np.nonzero(m)
            q.append([L.lo[0] + a.mean() * H, L.lo[2] + c.mean() * H])
        q = gaussian_filter1d(np.array(q), 2.5, axis=0)
        cen = lambda y: np.stack([np.interp(y, ys, q[:, 0]), np.interp(y, ys, q[:, 1])], -1)
        c0 = cen(E[:, 1])
        ang = np.unwrap(np.arctan2(E[:, 0] - c0[:, 0], E[:, 2] - c0[:, 1]))  # 0 = front, grows outwards
        k = np.sign(ang[-1] - ang[0])
        start = np.arctan2(E[0, 0] - c0[0, 0], E[0, 2] - c0[0, 1])
        even = ang[0] + k * np.arange(M) / M * 2 * np.pi
        curve = sh.get("curve", lambda a: 0 * a)
        out = [X]
        for r in range(1, n + 1):
            f = r / n
            w = min(1.0, r / 5)
            a = ang * (1 - w) + even * w
            y = E[:, 1] * (1 - f) + (sh["top"] + self.floor(.05) + curve(np.abs((a + np.pi) % (2 * np.pi) - np.pi))) * f
            c = cen(y)
            D = np.stack([np.sin(a), 0 * a, np.cos(a)], 1)
            O = np.stack([c[:, 0], y, c[:, 1]], 1)
            d, _ = L.hit(self.U, O, D, np.linspace(0, .14, 113))
            d = gaussian_filter1d(d, 1.0, mode="wrap")
            out.append((O + D * d[:, None])[:, None])
        self.cen = cen
        return np.concatenate(out, 1)

    # ---- chart of the instep
    def ridge(self):
        """Middle line from the tip over the instep and up the shin, and a chart around it: P[r, q] with r along, q sideways (metres)."""
        L = self.L
        y1 = L.ax[1][-1] - .012
        O = L.at(self.T + .015, 0.0, 0.0)
        O[1] = min(.30 + self.heel, y1)
        mt, ms = self.middle(self.C)
        a = np.linspace(-np.pi / 2 - .03, -np.pi - (.9 if self.shaft and self.shaft["top"] > .2 else .12), 260)
        D = np.cos(a)[:, None] * L.a + np.sin(a)[:, None] * np.array([0, 1.0, 0])
        r = np.linspace(.004, .42, 336)
        d, ok = L.hit(self.U, np.tile(O, (len(a), 1)), D, r, True)
        P = (O + D * d[:, None])[ok]
        P = P[self.height(P) > .004]
        t, _ = L.ts(P)
        # follow the middle line of the sole at the toe, the leg above
        sh = np.interp(t, mt, ms) * step(t, .05, .14)
        P = P + sh[:, None] * L.l
        P = self.snap(P, 2)
        k = np.concatenate([[True], np.linalg.norm(np.diff(P, axis=0), axis=1) < .02])
        P = P[:len(k) if k.all() else int(np.argmin(k))]
        P = evenly(gaussian_filter1d(evenly(P, 300), 3, axis=0, mode="nearest"), int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / .0015))
        T = geom.normalize(np.gradient(gaussian_filter1d(P, 4, axis=0, mode="nearest"), axis=0))
        l = geom.normalize(L.l - (T @ L.l)[:, None] * T)
        n = np.cross(l, T)
        n = np.where((np.einsum("nd,nd->n", n, self.normal(P)) < 0)[:, None], -n, n)
        n = geom.normalize(gaussian_filter1d(n, 6, axis=0, mode="nearest"))
        self.Rr = np.arange(len(P)) * .0015
        self.R, self.Rt = P, L.ts(P)[0]
        ps = np.radians(np.linspace(-118, 118, 119))
        R0 = np.clip(.45 * self.height(P), .008, .02)[:, None, None]
        D = np.cos(ps)[None, :, None] * n[:, None] + np.sin(ps)[None, :, None] * l[:, None]
        O = P[:, None] - n[:, None] * R0
        d, _ = L.hit(self.U, np.repeat(O, len(ps), 1), D, np.linspace(0, .09, 91))
        Q = O + D * d[..., None]
        c = np.linalg.norm(np.diff(Q, axis=1), axis=-1)
        c = np.concatenate([np.zeros((len(P), 1)), np.cumsum(c, 1)], 1)
        c = c - c[:, 59:60]
        self.qq = np.arange(-.075, .0751, .0015)
        self.chartP = np.stack([np.stack([np.interp(self.qq, c[i], Q[i, :, k]) for k in range(3)], -1) for i in range(len(P))])
        self.chartP = gaussian_filter(self.chartP, (1.2, 1.2, 0), mode="nearest")
        self.chartN = self.normal(self.chartP)
        self._tree = None

    def chart(self, r, q, h=0.0):
        """Point h metres above the shoe at r metres from the tip and q metres to the side."""
        r, q, h = np.broadcast_arrays(np.asarray(r, float), q, h)
        c = np.stack([r.ravel() / .0015, (q.ravel() + .075) / .0015])
        g = lambda A: np.stack([map_coordinates(A[..., k], c, order=1, mode="nearest") for k in range(3)], -1).reshape(r.shape + (3,))
        return g(self.chartP) + geom.normalize(g(self.chartN)) * h[..., None]

    def rq(self, P):
        """Chart position of points."""
        if self._tree is None:
            self._tree = cKDTree(self.chartP.reshape(-1, 3))
        P = np.asarray(P)[..., :3]
        S = P.reshape(-1, 3)
        far, j = self._tree.query(S)
        i, k = np.divmod(j, len(self.qq))
        i1, k1 = np.clip(i, 1, len(self.Rr) - 2), np.clip(k, 1, len(self.qq) - 2)
        a, c = (self.chartP[i1 + 1, k1] - self.chartP[i1 - 1, k1]) / .003, (self.chartP[i1, k1 + 1] - self.chartP[i1, k1 - 1]) / .003
        d = S - self.chartP[i, k]
        r = i * .0015 + np.clip(np.einsum("nd,nd->n", d, a) / np.maximum((a ** 2).sum(1), .1), -.004, .004)
        q = self.qq[k] + np.clip(np.einsum("nd,nd->n", d, c) / np.maximum((c ** 2).sum(1), .1), -.004, .004)
        q = np.where(far > .006, .2 * np.sign(q + 1e-9), q)  # not on the chart
        return r.reshape(P.shape[:-1]), q.reshape(P.shape[:-1])

    def r_at(self, x):
        """Chart position r of a place on the ridge given as a part of the foot length (0 heel .. 1 toes), on the foot side of the bend."""
        k = np.arange(len(self.Rt)) * .0015
        i = np.argmax(self.Rt < x * self.L.L)
        return float(k[i])

    def r_height(self, h):
        """Chart position where the shin line is h metres above the sole."""
        return float(self.Rr[np.argmax(self.height(self.R) * 0 + self.R[:, 1] - self.floor(.05) > h)]) if (self.R[:, 1] - self.floor(.05) > h).any() else float(self.Rr[-1])

    # ---- parts
    def cols(self, P, a=0.0, v=0.0, w=0.0):
        """Points with the columns the painter uses: t s y r q a v w."""
        t, s = self.L.ts(P)
        r, q = self.rq(P)
        z = np.zeros(P.shape[:-1])
        return np.concatenate([P[..., :3], np.stack([t, s, self.height(P), r, q, z + a, z + v, z + w], -1)], -1)

    def skin_part(self, X, name="upper", **k):
        """The upper as a part, cut open at the back, with a flat pattern."""
        d = np.concatenate([np.zeros((len(X), 1)), np.cumsum(np.linalg.norm(np.diff(X, axis=1), axis=-1), 1)], 1)
        a = np.repeat(self.around[:, None], X.shape[1], 1)
        P = self.cols(X, a, d, d[:, -1:] - d)
        p = grid(P, loop=True, name=name, **k)
        # cut the pattern like a shoemaker: vamp, two sides, and the shaft in two halves
        n, M = X.shape[1], len(X)
        i, j = np.divmod(p.uvF.min(1), n)
        front = (self.C[:, 0] > .60 * self.L.L)[np.minimum(i, M - 1)]
        piece = np.where(front, 1, np.where(i < M // 2, 0, 2))
        if self.shaft:
            piece = np.where(j >= self.K0 - 1, np.where(i < M // 2, 3, 4), piece)
        p.uvF = p.uvF + (piece * len(p.uv))[:, None].astype(np.int32)
        p.uv = np.tile(p.uv, (5, 1))
        p = tidy(p).outward()
        return upright(flatten(p), p.X[:, 5])

    def edge_loop(self, off, y):
        """The outline moved out by off, at height y (numbers or one per point)."""
        C = self.C + self.Cn * np.broadcast_to(off, (self.M,))[:, None]
        return self.L.at(C[:, 0], C[:, 1], y)

    def bottom(self, t):
        """Height of the underside of the sole along the shoe."""
        k = self.heel_sole
        x = step(t / self.L.L, .33, .62)
        flat = -self.sole + .85 * self.spring(t) + np.clip(.02 - t, 0, 1) * getattr(self, "heel_bevel", .10)
        if getattr(self, "arch", False):  # thin sole that follows the foot, the heel is a part of its own
            return self.floor(t) - (k * (1 - x) + self.sole * x)
        return flat

    def sole_part(self, cup=.006, welt=.0015, bulge=.0015, flare=.0, top_in=.006, rows=5, bev=.0015, fabric="rubber", color="#e8e6e0", area=3, foot=False, name="sole", bottom=True, bottom_color=None, bottom_fabric=None, top_fabric=None, bed_color=None, lug=None):
        """Side wall, upper rim and underside. cup: how far the wall rises above the inner sole (number or function of t), welt: how far it stands out."""
        t = self.C[:, 0]
        cu = cup(t / self.L.L) if callable(cup) else np.full(self.M, cup)
        we = welt(t / self.L.L) if callable(welt) else np.full(self.M, welt)
        fl = flare(t / self.L.L) if callable(flare) else np.full(self.M, flare)
        yt, yb = self.floor(t) + cu, self.bottom(t)
        up = 0.0
        if lug:  # cleats: every few columns the wall ends higher
            up, n = lug
            yb = yb + up * np.repeat([1, 0], [n, n + 1])[np.arange(self.M) % (2 * n + 1)]
        loops = [self.edge_loop(we - top_in, yt - .0008), self.edge_loop(we - bev, yt), self.edge_loop(we - bev * .3, yt - bev * .3), self.edge_loop(we, yt - bev)]
        for i in range(1, rows):
            f = i / rows
            loops.append(self.edge_loop(we + fl * f + bulge * np.sin(np.pi * f), (yt - bev) * (1 - f) + (yb + bev) * f))
        loops += [self.edge_loop(we + fl, yb + bev), self.edge_loop(we + fl - bev * .3, yb + bev * .3), self.edge_loop(we + fl - bev, yb)]
        P = np.stack(loops, 1)
        d = np.concatenate([np.zeros((self.M, 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=-1), 1)], 1)
        h = self.M // 2
        out = []
        A = np.concatenate([self.around, [self.length]])
        PP = np.concatenate([P, P[:1]])
        dd = np.concatenate([d, d[:1]])
        for i, (x, z) in enumerate(((0, h), (h, self.M))):
            q = PP[x:z + 1]
            a = np.repeat(A[x:z + 1, None], P.shape[1], 1)
            out.append(grid(self.cols(q, a, dd[x:z + 1], np.maximum(dd[x:z + 1, -1:] - dd[x:z + 1], 0)), a, dd[x:z + 1].mean(0, keepdims=True).repeat(z + 1 - x, 0), name=name, fabric=fabric, color=color, area=area))
        side = join(out, name)
        T = geom.triangulate(side.F)[0]
        c = self.C.mean(0)
        n = np.cross(side.V[T[:, 1]] - side.V[T[:, 0]], side.V[T[:, 2]] - side.V[T[:, 0]])
        if np.einsum("nd,nd->n", n, side.V[T].mean(1) - L_mid(self)).sum() < 0:
            side = side.flipped()
        parts = [side]
        if bottom:
            def under(Q):
                t = self.L.ts(Q)[0]
                Q = Q.copy()
                Q[:, 1] = self.bottom(t) + up
                return Q
            parts.append(ladder(self.cols(P[:, -1]), 8, name + "_under", (0, -1, 0), under, fabric=bottom_fabric or fabric, color=bottom_color or color, area=area))
        if foot:
            def bed(Q):
                t = self.L.ts(Q)[0]
                Q = Q.copy()
                Q[:, 1] = self.floor(t) - .0004
                return Q
            parts.append(ladder(self.cols(self.edge_loop(we - bev, yt)), 10, "footbed", (0, 1, 0), bed if foot is True else foot, fabric=top_fabric or fabric, color=bed_color or color, area=2))
        return parts

    def heel_block(self, breast=.27, height=None, shrink=(1.0, 1.0), back=0.0, curve=0.0, cap_h=.005, n=72, power=1.0, bev=.0012, fabric="leather", color="#2a1c14", area=3, tip_fabric="rubber", tip_color="#151515", inset=0.0, welt=.0015):
        """Heel from the underside of the sole to the ground. shrink: (length, width) of the foot of the heel compared with its top; back: metres it leans; curve: hollow breast."""
        L = self.L
        ground = -self.sole
        tb = breast * L.L
        C = self.C + self.Cn * (welt - inset)
        m = C[:, 0] < tb
        k = int(np.argmax(~m))
        j = len(C) - int(np.argmax(~m[::-1]))
        a = np.concatenate([C[j:], C[:k]])  # from the inner corner round the back to the outer corner
        x = lambda p, q: p + (q - p) * (tb - p[0]) / (q[0] - p[0])
        a = np.concatenate([x(C[j], C[j - 1])[None], a, x(C[k - 1], C[k])[None]])
        w = np.linspace(0, 1, 12)[1:-1, None]
        br = a[-1] * (1 - w) + a[0] * w
        br[:, 0] -= .006 * np.sin(np.pi * w[:, 0])
        loop = np.concatenate([a, br])
        q = evenly(np.c_[np.concatenate([loop, loop[:1]]), np.zeros(len(loop) + 1)], n, True)[:, :2]
        q = gaussian_filter1d(q, .7, axis=0, mode="wrap")
        c = q.mean(0)
        cb = np.array([q[:, 0].min(), c[1]])
        rows, vs = [], [0, .02, .06, .12, .22, .35, .5, .65, .8, .92, .985, 1.0]
        d = np.roll(q, -1, 0) - np.roll(q, 1, 0)
        nr = np.stack([d[:, 1], -d[:, 0]], 1) / np.linalg.norm(d, axis=1, keepdims=True)
        nr = nr if (nr * (q - c)).sum() > 0 else -nr
        for v in vs:
            f = v ** power
            sl, sw = 1 + (shrink[0] - 1) * f, 1 + (shrink[1] - 1) * f
            p = np.stack([cb[0] + (q[:, 0] - cb[0]) * sl + back * v, c[1] + (q[:, 1] - c[1]) * sw], 1)
            p[:, 0] += curve * np.sin(np.pi * min(v, 1)) * (1 - (p[:, 0] - p[:, 0].min()) / max(np.ptp(p[:, 0]), 1e-6))
            if v == 1.0:
                p = p - nr * bev
            top = self.bottom(np.clip(q[:, 0], .004, tb)) + .0005
            rows.append(L.at(p[:, 0], p[:, 1], top * (1 - v) + (ground + 0) * v))
        P = np.stack(rows, 1)
        d = np.concatenate([np.zeros((n, 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=-1), 1)], 1)
        p = grid(self.cols(P, 0, d, d[:, -1:] - d), loop=True, name="heel", fabric=fabric, color=color, area=area).outward()
        return [p, cap(self.cols(P[:, -1]), 3, normal=(0, -1, 0), name="heel_under", fabric=tip_fabric, color=tip_color, area=area)]

    def tongue(self, r0, r1, w0=.022, w1=.030, th=.004, sink=.0015, lean=.0, lift=.0, n=36, m=13, fabric="leather", color="#808080", area=1, puff=.0, name="tongue", ribs=None):
        """Padded tongue from r0 (hidden under the vamp) to r1 (its free upper end)."""
        r = np.linspace(r0, r1, n)
        x = np.linspace(-1, 1, m)
        f = (r - r0) / (r1 - r0)
        w = w0 + (w1 - w0) * f
        end = np.sqrt(np.clip(1 - ((f - .88) / .12).clip(0) ** 2, .12, 1))  # rounded upper corners
        q = x[None] * (w * end)[:, None]
        up = -sink + lift * step(f, .7, 1) + lean * step(f, .75, 1) ** 2
        t = th * (1 + puff * np.clip(1 - x ** 2, 0, 1)[None] * step(f, .05, .3)[:, None]) * np.clip(1 - np.abs(x[None]) ** 8, .15, 1) * np.clip((1 - f) / .05, .2, 1)[:, None]
        rr = np.repeat(r[:, None], m, 1)
        up = np.repeat(up[:, None], m, 1)
        top, low = self.chart(rr, q, up), self.chart(rr, q, up - t)
        P = np.concatenate([top, low[:, ::-1]], 1)
        P = P.transpose(1, 0, 2)
        cl = self.cols(P, np.concatenate([q, q[:, ::-1]], 1).T, np.concatenate([rr, rr], 1).T, np.concatenate([0 * q, 0 * q + 1], 1).T)
        body = grid(cl, loop=True, name=name, fabric=fabric, color=color, area=area)
        end = np.concatenate([top[-1:], low[-1:]])
        lid = grid(self.cols(end, q[-1], r[-1], 0), name=name, fabric=fabric, color=color, area=area)
        return [join([body.outward(), lid], name)]

    def lace(self, r_eye, q_eye, style="flat", width=.0062, thick=.0016, fabric="twill", color="#f2f0ea", area=3, cross=True, bow=True, sink=.002, top_r=None, loops=1.0, hook_from=99, over=.0012):
        """Criss-cross laces through eyelets at (r_eye[i], +-q_eye[i]) with a bow on top."""
        n = len(r_eye)
        prof = oval(width, thick, 10, 3 if style == "flat" else 2)
        out = []

        def run(pts, k=26, caps=True, w=None, nm="lace"):
            q = smooth_curve(np.array(pts), k)
            P = self.chart(q[:, 0], q[:, 1], q[:, 2])
            N = geom.normalize(self.chart(q[:, 0], q[:, 1], q[:, 2] + .004) - P)
            P = gaussian_filter1d(P, .8, axis=0, mode="nearest")
            out.append(tube(columns(P, np.zeros((len(P), 8))), prof, N, scale=w, caps=caps, name=nm, fabric=fabric, color=color, area=area))

        th = thick * .5 + over
        for i in range(n):
            r, q = r_eye[i], q_eye[i]
            if i == 0:
                run([(r, -q, -sink), (r, -q * .86, th), (r - .001, 0, th * .7), (r, q * .86, th), (r, q, -sink)])
            if i + 1 < n:
                R, Q = r_eye[i + 1], q_eye[i + 1]
                for s, up in ((1, 0.0), (-1, thick * 1.05)):
                    m = (r + R) / 2
                    if cross:
                        run([(r, s * q, -sink), (r + (R - r) * .06, s * q * .84, th), (m, 0, th * .6 + up), (R - (R - r) * .06, -s * Q * .84, th), (R, -s * Q, -sink)])
        r, q = r_eye[-1], q_eye[-1]
        if not cross:
            for i in range(1, n):
                run([(r_eye[i], -q_eye[i], -sink), (r_eye[i], -q_eye[i] * .86, th), (r_eye[i], 0, th * .7), (r_eye[i], q_eye[i] * .86, th), (r_eye[i], q_eye[i], -sink)])
        if bow:
            c = r + (top_r if top_r is not None else .006)
            h = th + thick
            for s in (1, -1):
                run([(r, s * q, -sink), (r + .002, s * q * .8, th), (c, s * .003, h)], 14)
                k = loops
                run([(c, s * .001, h + .001), (c + .001, s * .012 * k, h + .0045), (c - .006 * k, s * .030 * k, h + .003), (c - .017 * k, s * .036 * k, h + .001), (c - .019 * k, s * .026 * k, h + .0002), (c - .008 * k, s * .010 * k, h + .0025), (c - .001, s * .001, h + .002)], 34)
                run([(c, s * .001, h + .001), (c - .006, s * .008, h + .003), (c - .022 * k, s * .018 * k, h + .0005), (c - .040 * k, s * (.021 + .004 * s) * k, h - .0004), (c - .052 * k, s * (.020 + .006 * s) * k, h - .0004)], 30, w=np.r_[np.ones(25), np.linspace(1, .42, 5)])
            K = self.chart(np.array([c]), np.array([0.0]), np.array([h + .0025]))[0]
            N = self.chart(np.array([c]), np.array([0.0]), np.array([h + .01]))[0] - K
            rr = np.linspace(-1, 1, 9)
            P = self.chart(c + .0045 * rr, rr * .001, h + .002 + .0008 * (1 - rr ** 2))
            out.append(tube(columns(P, np.zeros((9, 8))), oval(.0075, .0058, 10), geom.normalize(N), scale=np.sqrt(np.clip(1 - (rr * .9) ** 2, .1, 1)), name="lace", fabric=fabric, color=color, area=area))
        return [dataclasses.replace(join(out, "lace", 0), keep=3)]

    def eyelets(self, r_eye, q_eye, radius=.0036, wire=.0011, fabric="steel", color="#b9babd", area=3, h=.0006):
        out = []
        for r, q in zip(r_eye, q_eye):
            for s in (1, -1):
                P, N = self.chart(r, s * q, h), None
                N = geom.normalize(self.chart(r, s * q, h + .003) - P)
                a = geom.normalize(np.cross(N, self.L.a))
                c = np.cross(N, a)
                th = np.arange(16) / 16 * 2 * np.pi
                C = P + radius * (np.cos(th)[:, None] * a + np.sin(th)[:, None] * c)
                out.append(tube(columns(C, np.zeros((16, 8))), oval(wire * 2, wire * 1.5, 6), N, closed=True, name="eyelet", fabric=fabric, color=color, area=area, keep=2))
        return [join(out, "eyelet", 0)]

    def ring(self, h, width, th=.002, off=.0005, name="strap", slope=0.0, a0=-np.pi, a1=np.pi, n=72, rows=5, **k):
        """Strap around the leg or ankle at height h (metres above the sole). slope: metres it falls towards the front."""
        L = self.L
        a = np.linspace(a0, a1, n + 1)
        loop = abs(a1 - a0 - 2 * np.pi) < 1e-6
        if loop:
            a = a[:-1]
        if not hasattr(self, "cen"):
            self.cen = lambda y: np.broadcast_to(self.L.at(.055, 0.0, 0.0)[[0, 2]], np.shape(y) + (2,))
        out = []
        for y in np.linspace(-width / 2, width / 2, rows):
            Y = h + self.floor(.05) + y - slope * np.cos(a)
            c = self.cen(Y)
            D = np.stack([np.sin(a), 0 * a, np.cos(a)], 1)
            O = np.stack([c[:, 0], Y, c[:, 1]], 1)
            d, _ = L.hit(self.U, O, D, np.linspace(0, .16, 129))
            d = gaussian_filter1d(d, 1.5, mode="wrap" if loop else "nearest")
            out.append(O + D * (d + off)[:, None])
        return self.band(np.stack(out, 1), th, loop, name, **k)

    def strap(self, r, q0, q1, width, th=.0022, off=.0004, slant=0.0, n=40, rows=5, name="strap", bend=0.0, taper=None, **k):
        """Strap over the instep at chart position r from q0 to q1. slant: change of r per metre of q; bend: metres its middle is moved towards the toes."""
        q = np.linspace(q0, q1, n)
        x = np.linspace(-1, 1, n)
        w = width * (np.ones(n) if taper is None else taper(np.abs(x)))
        P = np.stack([self.chart(r + slant * q - bend * (1 - x ** 2) + y * w, q, off) for y in np.linspace(-.5, .5, rows)], 1)
        return self.band(P, th, False, name, **k)

    def band(self, P, th, loop=False, name="strap", **k):
        """Leather strap from a net of points: closed all round with soft edges."""
        N = self.normal(P)
        m = P.shape[1]
        w = np.linspace(-1, 1, m)
        top = P + N * (th * (1 - .35 * np.abs(w) ** 6))[None, :, None]
        ring_ = np.concatenate([top, P[:, ::-1] + N[:, ::-1] * .0001], 1)
        d = np.concatenate([np.zeros((len(P), 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=-1), 1)], 1)
        along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, m // 2], axis=0), axis=1))])
        cl = self.cols(ring_, np.repeat(along[:, None], 2 * m, 1), np.concatenate([d, d[:, ::-1]], 1), np.concatenate([d[:, -1:] - d, (d[:, -1:] - d)[:, ::-1]], 1))
        cl[:, m:, 5] = -9  # lower side
        cl2 = cl.transpose(1, 0, 2)
        if loop:
            cl2 = np.concatenate([cl2, cl2[:, :1]], 1)
        p = grid(cl2, loop=True, name=name, **k).outward()
        if not loop:
            ends = [grid(np.stack([cl[i, :m], cl[i, m:][::-1]]), name=name, **k) for i in (0, -1)]
            p = join([p] + ends, name)
        else:
            p = join([p], name)
        return [p]


def biggest(p):
    """Only the largest connected piece."""
    lab = geom.connected_components(len(p.X), p.F)[1][p.F[:, 0]]
    m = lab == np.bincount(lab).argmax()
    return tidy(dataclasses.replace(p, F=p.F[m], uvF=p.uvF[m]))


def painted_laces(c, m, r_eye, q_eye, color="#f2f0ea", width=.006, cross=True):
    """Laces drawn on tongue and upper: seen only on the lowest tier, where the real ones are left out."""
    r, q = c.col(3), c.col(4)
    z = np.full(r.shape, 9.0, np.float32)

    def seg(a, b_):
        d = np.subtract(b_, a)
        t = np.clip(((r - a[0]) * d[0] + (q - a[1]) * d[1]) / (d @ d), 0, 1)
        return np.hypot(r - a[0] - t * d[0], q - a[1] - t * d[1])

    for i in range(len(r_eye)):
        if i == 0 or not cross:
            z = np.minimum(z, seg((r_eye[i], -q_eye[i]), (r_eye[i], q_eye[i])))
        if cross and i + 1 < len(r_eye):
            for k in (1, -1):
                z = np.minimum(z, seg((r_eye[i], k * q_eye[i]), (r_eye[i + 1], -k * q_eye[i + 1])))
    m = m & (np.abs(q) < np.interp(r, r_eye, q_eye) + .001)
    c.fill(m & (z < width / 2), color, 3)
    c.shade(1 - .45 * m * np.exp(-((z - width / 2 - .001) / .0012) ** 2))


def L_mid(s):
    return s.L.at(.45 * s.L.L, 0.0, -.4 * s.sole)


def on_front(cv, k=7):
    return np.abs(cv.col(k))
