"""Short, shaved and tied hair: a cap with a drawn hairline and a clean step where the hair gets longer, big locks that show how it is combed,
and the crest of a mohawk.

Directions are degrees round the head (0 = front, 180 = back) and degrees above the middle of the head."""
from __future__ import annotations

import numpy as np

from .. import geom
from . import palette as PL, template as T

LINE = np.array([(0, 20.5), (17, 21.0), (31, 14), (42, -2), (51, -21), (61, -27), (70, -15), (86, -11), (100, -31), (121, -51), (150, -60), (180, -62.0)])  # the hairline as it is drawn
REAL = np.array([(0, 27), (12, 28), (24, 24), (36, 8), (48, -16), (60, -28), (72, -13), (84, -14), (96, -16), (108, -45), (120, -52), (150, -60), (180, -61.0)])  # where hair starts on real heads
DROP = 6.5  # the front hairline of a figure lies lower


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def drawn(phi):
    return np.interp(np.abs(phi), LINE[:, 0], LINE[:, 1])


def ways(phi, e):
    a, e = np.radians(phi), np.radians(e)
    return np.stack([np.sin(a) * np.cos(e), np.sin(e) * np.ones_like(a), np.cos(a) * np.cos(e)], -1)


def angles(R):
    return np.degrees(np.arctan2(R[..., 0], R[..., 2])), np.degrees(np.arctan2(R[..., 1], np.hypot(R[..., 0], R[..., 2])))


class Cap:
    """Methods of `hair.Hair` for everything that does not hang."""

    def regrow(self, P):
        """Moves the front hair down to the lower hairline of the figure."""
        r = P[:, 0] - self.c
        phi, e = angles(r)
        rho = np.linalg.norm(r, axis=1)
        k = (1 - sstep(24, 48, np.abs(phi))) * (1 - sstep(46, 84, e))
        d0, d1 = ways(phi, e), ways(phi, e - DROP * k)
        i = np.nonzero(k > .01)[0]
        if not len(i):
            return P
        step = d1[i] * (rho[i] + self._scalp(d1[i]) - self._scalp(d0[i]))[:, None] - r[i]
        arc = np.concatenate([np.zeros((len(i), 1)), np.cumsum(np.linalg.norm(np.diff(P[i], axis=1), axis=2), 1)], 1)
        P = P.copy()
        P[i] += step[:, None] * (1 - sstep(.05, .20, arc))[..., None]
        return P

    def hairline(self, phi, half=8.0):
        """The drawn hairline, higher where this person's or this style's hair starts higher."""
        out, far = drawn(phi), np.zeros(len(phi))
        a, b = np.degrees(self.ra), self.rb
        for j, p in enumerate(phi):
            m = np.abs((a - p + 180) % 360 - 180) < half
            if m.sum() > 7:
                usual = np.interp(abs(p), REAL[:, 0], REAL[:, 1]) - DROP * (1 - sstep(24, 48, abs(p)))
                far[j] = np.percentile(b[m], 4) - usual
        far = .25 * np.roll(far, 1) + .5 * far + .25 * np.roll(far, -1) if len(phi) > 14 else far
        return out + np.clip(far - np.sign(far) * np.minimum(np.abs(far), 4.0), -4, 42)

    def shade_key(self, m):
        """Hair colour at strength m (0..1) over the skin: short hair lets the skin through."""
        m = round(float(np.clip(m, 0, 1)) * 8) / 8
        if m >= 1:
            return self.tone
        c = PL.lch(np.array([self.fig.skin[1:4], self.tone[1:4]]))
        a, b = (np.stack([x[0], x[1] * np.cos(x[2]), x[1] * np.sin(x[2])]) for x in c)
        q = a + (b - a) * m
        return PL.key("hair" if m > .55 else "skin", PL.rgb(np.array([q[0], np.hypot(q[1], q[2]), np.arctan2(q[2], q[1])])))

    def cap(self, P, L, tight=False, thin=None, shade=None):
        """P (strands, points, 3) of the whole head, L their lengths. tight: combed to a tie. thin: nothing thicker than this."""
        half = [0, 17, 31, 42, 51, 61, 70, 86, 100, 121, 150]
        phi = np.array(half + [180] + [-a for a in half[:0:-1]], float)
        n, side = len(phi), np.abs(phi)
        self._sample(P)
        line = self.hairline(phi)
        G = np.array([.03, .10, .19, .29, .40, .52, .65, .80, .97])
        e = line[:, None] + (89 - line[:, None]) * G[None]
        D = ways(np.repeat(phi, len(G)), e.ravel())
        rs = self._scalp(D)
        far, cnt = self._look(D, 9.0, 84)
        t = np.where(np.isfinite(far), far - rs, .002).reshape(n, -1).clip(0, .09)
        root = geom.normalize(P[:, 0] - self.c).astype(np.float32)
        near = D.astype(np.float32) @ root.T > np.cos(np.radians(12.0))
        have = near.sum(1)
        lr = np.array([np.median(L[m]) if k > 2 else 0 for m, k in zip(near, have)]).reshape(n, -1)
        have = have.reshape(n, -1) / max(np.median(have), 1)
        if thin is not None:
            t = np.minimum(t, thin)
        # a step between short sides and longer top
        hi, lo = t[:, 5:].max(1), t[:, 1:3].mean(1)
        us = np.array([G[np.argmax(q > .5 * (a + b))] for q, a, b in zip(t, lo, hi)])
        around = side > 48
        step = around & (hi > .012) & (lo < .50 * hi) & (us > .13)
        two = step[around].mean() > .45 and not tight
        U = np.tile([0, .13, .32, .54, .78], (n, 1))
        U[~around] = [0, .075, .28, .52, .77]
        if two:
            w = np.where(step, us, np.nan)
            w = np.where(np.isnan(w), np.nanmedian(w), w)
            for _ in range(2):
                w = np.where(around, .25 * np.roll(w, 1) + .5 * w + .25 * np.roll(w, -1), w)
            w = np.clip(w, .16, .62)
            U[around] = np.stack([0 * w, .52 * w, w - .035, w + .05, w + .05 + (.95 - w) * .52], 1)[around]
        ev = line[:, None] + (89 - line[:, None]) * U
        at = lambda q, u: np.stack([np.interp(u[j], G, q[j]) for j in range(n)])
        tv = at(t, U)
        if two:  # the ledge is crisp: thin below, full above
            tv[around, 2] = np.minimum(at(t, U - .06)[around, 2], .45 * hi[around])
            tv[around, 3] = np.maximum(at(t, U + .10)[around, 3], .80 * hi[around])
        tv = .22 * np.roll(tv, 1, 0) + .56 * tv + .22 * np.roll(tv, -1, 0)
        grow = 1 + (.10 if not tight else .03) * U + .5 * self.puff
        floor = np.where(at(lr, U) < .0015, .0026, .0040) if not tight else np.array([[.003, .0052, .0066, .0072, .0072]])
        tv = np.maximum(tv * grow, floor)
        tv[:, 0] = np.minimum(floor[:, 0], .0026)
        R = U.shape[1]
        D = ways(np.repeat(phi, R), ev.ravel())
        rs = self._scalp(D)
        V = self.c + D * (rs + tv.ravel())[:, None]
        apex = np.array([[0, 1.0, 0]])
        V = np.concatenate([V, self.c + apex * (self._scalp(apex)[0] + np.median(tv[:, -1]) * 1.04)])
        idx = lambda j, i: (j % n) * R + i
        # colour and cover of every corner
        shown = np.interp(at(lr, np.maximum(U, .03)), [.0004, .0012, .0030, .0060, .0100], [.16, .34, .62, .86, 1.0]) * np.clip(at(have, np.maximum(U, .03)) * 1.6, .5, 1)
        if tight:
            shown[:] = shade or 1
        few_ = {"balding": .70, "thin_crown": .55, "horseshoe": .55, "combover_bald": .40}.get(str(self.ch["hair.style"]), .22)  # a man called balding has to look it: with so few planes thin hair is either there or not
        bare = at(have, np.maximum(U, .03)) < few_ if self.group == "thinning" else np.zeros((n, R), bool)
        top_bare = bare[:, -1].mean() > .5
        F, tone, tint = [], [], []
        for j in range(n):
            k = (j + 1) % n
            if not top_bare:
                F.append([n * R, idx(j, R - 1), idx(k, R - 1)]), tone.append(.5 * (shown[j, -1] + shown[k, -1]) if not two else 1), tint.append(0)
            for i in range(R - 1):
                if bare[j, i] + bare[k, i] + bare[j, i + 1] + bare[k, i + 1] > 2:
                    continue
                m = [shown[j, i], shown[k, i], shown[j, i + 1], shown[k, i + 1]]
                F.append([idx(j, i), idx(k, i), idx(k, i + 1), idx(j, i + 1)])
                tone.append(1.0 if two and i >= 2 and around[j] and around[k] else float(np.mean(m)))
                tint.append(0)
        if bare.any():
            b = bare.ravel()
            V[:-1][b] = self.c + D[b] * (rs[b] + .0012)[:, None]
        # the rim goes into the skin, so the edge has a thickness and no gap
        inner, rim = [], np.arange(n) * R
        k0 = len(V)
        V = np.concatenate([V, self.c + D[rim] * (rs[rim] - .006)[:, None]])
        for j in range(n):
            if not (bare[j, 0] and bare[(j + 1) % n, 0]):
                inner.append([rim[j], rim[(j + 1) % n], k0 + (j + 1) % n, k0 + j])
        b = angles(V - self.c)[1]
        gloss = .15 * np.exp(-((b - 48) / 13) ** 2) * (1 if self.long > .02 or tight else .35)
        self.covers = not top_bare
        self.two = two
        keys = [self.shade_key(m) for m in tone]
        self.add(V, F, inner=inner, gloss=gloss, tint=np.array(tint), tone=keys + [self.shade_key(shown[:, 0].mean())] * len(inner))
        self.top_height = float(np.median(tv[:, -1]))

    # ---- big locks
    def locks(self, P, L, room=230):
        """A few big overlapping wedges. They sit evenly over the longer hair, and each one goes the mean way of the hairs around it."""
        shell = next((p for p in self.parts if p["kind"] == "shell"), None)
        if shell is None or self.curl > .5:
            return
        S = geom.Surface(shell["V"], T.quads(shell["F"]))
        root = angles(P[:, 0] - self.c)
        long = np.percentile(L, 85)
        good = np.nonzero((L > .55 * long) & (root[1] > 12) & (P[:, :, 1].min(1) > self.F.E[1] - .03))[0]
        if long < .026 or len(good) < 60:
            return
        Q = _even(P[good], 5)
        way = Q[:, 4] - Q[:, 0]
        X = np.concatenate([Q[:, 2] * 1.0, Q[:, 4] * .55, Q[:, 0] * .45, way * .35], 1)
        many = int(np.clip(round(room / 17), 5, 9 if long < .05 else 11))
        # even places: farthest points first, then a few rounds of averaging
        at = [int(np.argmax(Q[:, 2, 2] - .3 * np.abs(Q[:, 2, 0])))]
        d = np.linalg.norm(X - X[at[0]], axis=1)
        for _ in range(many - 1):
            at.append(int(np.argmax(d)))
            d = np.minimum(d, np.linalg.norm(X - X[at[-1]], axis=1))
        M = X[at]
        for _ in range(6):
            who = np.argmin(((X[:, None] - M[None]) ** 2).sum(2), 1)
            M = np.stack([X[who == k].mean(0) if (who == k).any() else M[k] for k in range(many)])
        mid = M[:, :3]
        gap = np.linalg.norm(mid[:, None] - mid[None], axis=2) + 9 * np.eye(many)
        order = np.argsort(M[:, 1])  # low ones first, upper ones lie over them
        brow = self.F.E[1] + .036
        for level, k in enumerate(order):
            m = who == k
            if m.sum() < 5:
                continue
            c = Q[m].mean(0)
            c = np.stack([c[0], .25 * c[0] + .5 * c[1] + .25 * c[2], .25 * c[1] + .5 * c[2] + .25 * c[3], .25 * c[2] + .5 * c[3] + .25 * c[4], c[4]])
            arc = float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())
            if arc < .018:
                continue
            c[-1] += geom.normalize(c[-1] - c[-2]) * np.clip(.055 - arc, .006, .016) * self.deep
            c[0] -= geom.normalize(c[1] - c[0]) * .010
            r = c - self.c
            u = geom.normalize(r)
            rad = np.linalg.norm(r, axis=1)
            hit, tri = S.raycast(np.tile(self.c, (5, 1)), u, 1e-4, .5)
            on = tri >= 0
            stack = .0022 * level / many
            lift = np.array([-.007, .0015, .0040, .0042, .0010]) * (.6 + .4 * self.deep) + stack
            rad = np.where(on, np.maximum(np.minimum(rad, hit + np.array([0, .003, .006, .010, .016])), hit + lift), np.maximum(rad, self._scalp(u) + .008))
            c = self.c + u * rad[:, None]
            front = (np.abs(c[:, 0]) < .062) & (c[:, 2] > self.zc + .05)
            c[:, 1] = np.where(front & (c[:, 1] < brow), brow + (c[:, 1] - brow) * .18, c[:, 1])
            f = geom.normalize(np.gradient(c, axis=0))
            N = geom.normalize(u - f * (u * f).sum(1, keepdims=True))
            s = np.cross(f, N)
            wide = np.clip(.62 * np.sort(gap[k])[:2].mean(), .013, .0275)
            ww = wide * np.array([.72, 1.0, .98, .66])[:, None]
            h = np.clip(.30 * wide + .06 * arc, .0055, .0110) * np.array([.3, 1, 1, .7])[:, None] * self.deep
            drop = np.where(on[:4, None], .0065, .0010)
            V = np.concatenate([c[:4] + s[:4] * ww - N[:4] * drop, c[:4] + N[:4] * h, c[:4] - s[:4] * ww - N[:4] * drop, c[4:]])
            F = []
            for i in range(3):
                F += [[i, i + 1, i + 5, i + 4], [i + 4, i + 5, i + 9, i + 8]]
                if i and (not (on[i] and on[i + 1]) or rad[i + 1] > hit[i + 1] + .009):
                    F.append([i, i + 8, i + 9, i + 1])
            F += [[3, 12, 7], [7, 12, 11], [3, 11, 12]]
            b = angles(V - self.c)[1]
            tint = np.full(len(F), .030 * (1 if level % 2 else -1))
            self.add(V, self._out_lock(V, F, c), kind="lock", gloss=.02 + .10 * np.exp(-((b - 48) / 16) ** 2), tint=tint)

    @staticmethod
    def _out_lock(V, F, c):
        """Faces of one lock turned away from its own middle line."""
        mid = np.concatenate([V[:4] + V[8:12], V[:4] + V[8:12], V[:4] + V[8:12], 2 * V[12:]]) * .5
        up = geom.normalize(V[4:8] - .5 * (V[:4] + V[8:12]))
        out = []
        for f in F:
            p = V[f]
            nn = np.cross(p[1] - p[0], p[2] - p[0])
            o = p.mean(0) - mid[f].mean(0)
            if len({i // 4 for i in f if i < 12} & {1}) == 0:  # the underside
                o = -up[min(f) % 4]
            out.append(f[::-1] if nn @ o < 0 else f)
        return out

    # ---- mohawk
    def crest(self, P, L):
        """A fin of thick spikes over short or shaved sides."""
        side = np.abs(P[:, 0, 0]) > .026
        keep, self.long = self.long, float(np.median(L[side])) if side.sum() > 20 else .001
        self.cap(P[side], L[side], thin=max(1.4 * self.long, .0015))
        self.long = keep
        M = P[~side].reshape(-1, 3)
        a, rho = np.degrees(np.arctan2(M[:, 1] - self.yc, M[:, 2] - self.zc)), np.hypot(M[:, 1] - self.yc, M[:, 2] - self.zc)
        lo, hi = np.percentile(np.degrees(np.arctan2(P[~side][:, 0, 1] - self.yc, P[~side][:, 0, 2] - self.zc)), [2, 98])
        A = np.linspace(max(lo, 24), min(hi, 205), 7)
        V, F = [], []
        for i, t in enumerate(A):
            r = np.radians(t)
            d, back = np.array([0, np.sin(r), np.cos(r)]), np.array([0, np.cos(r), -np.sin(r)])
            m = np.abs(a - t) < 11
            base = self._scalp(d[None])[0]
            h = float(np.clip((np.percentile(rho[m], 96) if m.sum() > 5 else base + .02) - base, .020, .11))
            h = min(h * 1.7, h + .034) * (1.05 + .5 * self.puff)  # the one thing everybody must see from far
            w = .0195 * np.sin(np.pi * (i + .9) / 7.6) ** .4
            z = (A[1] - A[0]) * np.pi / 180 * base * .74
            k = len(V)
            foot = self.c + d * (base - .003)
            V += [foot - back * z, foot + [w, 0, 0], foot + back * z, foot - [w, 0, 0]]  # a diamond on the skull
            q = self.c + d * (base + .55 * h) + back * h * .10
            V += [q - back * z * .92, q + [w * .80, 0, 0], q + back * z * .92, q - [w * .80, 0, 0], self.c + d * (base + h * (1.0 if i % 2 == 0 else .88)) + back * h * .34]
            F += [[k + j, k + (j + 1) % 4, k + 4 + (j + 1) % 4, k + 4 + j] for j in range(4)] + [[k + 4 + j, k + 4 + (j + 1) % 4, k + 8] for j in range(4)]
        self.add(np.array(V), F, kind="fin", push=False)


def _even(P, n):
    """Strands with n points at equal distances along them."""
    arc = np.concatenate([np.zeros((len(P), 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1)], 1)
    out = np.empty((len(P), n, 3))
    s = np.linspace(0, 1, n)
    for i, (p, a) in enumerate(zip(P, arc)):
        t = s * a[-1]
        for k in range(3):
            out[i, :, k] = np.interp(t, a, p[:, k])
    return out
