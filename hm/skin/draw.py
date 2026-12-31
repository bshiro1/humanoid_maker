"""Drawing on the skin in true millimetres: lines (wrinkles, scars, veins, eyeliner) and blobs (freckles, moles, spots).

Curves are given as points on the template body (or as front-view x, y in millimetres, or in eye or lip coordinates). `Places`
turns them into texture positions; the compiled kernels then draw at full resolution using the real size of every pixel.
"""
from __future__ import annotations

import functools

import numba as nb
import numpy as np
from scipy.spatial import cKDTree

from .atlas import atlas


class Places:
    """Finds the texture position (u, v; v runs down) of points on the template skin."""

    def __init__(self, part, size=1024):
        A = self.A = atlas(part, size)
        ys, xs = np.nonzero(A.mask)
        self.P = A["P"][ys, xs].astype(np.float64) * 1000
        self.N = A["N"][ys, xs].astype(np.float64)
        self.uv = np.stack([(xs + .5) / size, (ys + .5) / size], 1)
        self.yx = ys, xs
        self.part = part
        J = A["J"][ys, xs]
        self.area = np.abs(J[:, 0] * J[:, 3] - J[:, 1] * J[:, 2]) / size ** 2  # mm2 under each pixel
        self._t = {}

    def field(self, k):
        return self.A[k][self.yx]

    def _blend(self, tree, sel, q, k=4):
        d, i = tree.query(q, k=k)
        i = sel[i]
        w = 1 / (d + .02) ** 2
        near = np.abs(self.uv[i] - self.uv[i[:, :1]]).max(-1) < .02  # never average over a seam
        w = w * near
        w /= w.sum(1, keepdims=True)
        return np.einsum("nk,nkd->nd", w, self.uv[i]), np.einsum("nk,nkd->nd", w, self.P[i]), d[:, 0]

    def at(self, p):
        """uv and surface point for 3D template points in millimetres."""
        if "3d" not in self._t:
            self._t["3d"] = cKDTree(self.P)
        return self._blend(self._t["3d"], np.arange(len(self.P)), np.atleast_2d(p))

    def front(self, xy):
        """uv and surface point for x, y as seen from the front."""
        if "front" not in self._t:
            ok = self.N[:, 2] > .10
            if self.part == "head":
                ok &= (self.field("r_ear") < .3) & (self.field("r_cavity") < .3) & (self.P[:, 2] > 5)
            sel = np.nonzero(ok)[0]
            self._t["front"] = cKDTree(self.P[sel, :2]), sel
        t, sel = self._t["front"]
        return self._blend(t, sel, np.atleast_2d(xy))

    def eye(self, side, s, angle):
        """uv and surface point at s millimetres outside the lash line. angle: 0 outer corner, pi/2 above, pi inner corner, -pi/2 below. side: +1 left, -1 right."""
        key = "eye", side
        if key not in self._t:
            es = self.field("eye_s")
            sel = np.nonzero((self.P[:, 0] * side > 0) & (es > -3) & (es < 45) & (self.P[:, 2] > 40) & (self.field("r_cavity") < .5))[0]
            r = 12 + es[sel]
            self._t[key] = cKDTree(np.stack([r * self.field("eye_c")[sel], r * self.field("eye_n")[sel]], 1)), sel
        t, sel = self._t[key]
        r = 12 + np.asarray(s, float)
        q = np.stack(np.broadcast_arrays(r * np.cos(angle), r * np.sin(angle)), -1)
        return self._blend(t, sel, np.atleast_2d(q))

    def lip(self, upper, u, s):
        """uv and surface point in lip coordinates: u -1..1 from corner to corner, s millimetres inside the lip border (negative = on the skin around it)."""
        key = "lip", bool(upper)
        if key not in self._t:
            ls, ly = self.field("lip_s"), self.field("lip_y")
            sel = np.nonzero((ls > -14) & ((ly > 0) == bool(upper)) & (self.P[:, 2] > 90) & (np.abs(self.P[:, 0]) < 34) & (self.P[:, 1] < 1556) & (self.P[:, 1] > 1505))[0]
            self._t[key] = cKDTree(np.stack([self.field("lip_u")[sel] * 25, ls[sel]], 1)), sel
        t, sel = self._t[key]
        q = np.stack(np.broadcast_arrays(np.asarray(u, float) * 25, np.asarray(s, float)), -1)
        return self._blend(t, sel, np.atleast_2d(q))

    def walk(self, start, angle, length, bend=0.0, up=(0, 1, 0), step=.7):
        """Follow the surface from a 3D point. angle in radians from 'sideways away from the middle' toward `up`; bend = change of angle over the whole length."""
        n = max(3, int(length / step) + 1)
        p = np.asarray(self.at(start)[1][0])
        side = 1.0 if p[0] >= 0 else -1.0
        out = [p]
        up = np.asarray(up, float)
        for i in range(n - 1):
            _, j = self._t["3d"].query(out[-1])
            N = self.N[j]
            lat = np.cross(up, N) * side
            lat /= np.linalg.norm(lat) + 1e-9
            u = np.cross(N, lat) * side
            a = angle + bend * i / (n - 1)
            q = out[-1] + (np.cos(a) * lat + np.sin(a) * u) * length / (n - 1)
            out.append(self.at(q)[1][0])
        return np.array(out)

    def scatter(self, weight, n, r):
        """n random skin positions; weight is the wanted density per area for every pixel of the lookup."""
        w = np.maximum(weight, 0) * self.area
        c = np.cumsum(w)
        if c[-1] <= 0 or n < 1:
            return np.zeros((0, 2)), np.zeros(0, int)
        i = np.minimum(np.searchsorted(c, r.random(n) * c[-1]), len(w) - 1)
        s = self.A.size
        return self.uv[i] + (r.random((n, 2)) - .5) / s, i


@functools.lru_cache(maxsize=2)
def places(part) -> Places:
    return Places(part)


def smooth(points, step=.6):
    """Catmull-Rom curve through a few points, evenly spaced about `step` apart (units of the points)."""
    p = np.asarray(points, float)
    if len(p) < 3:
        n = max(2, int(np.linalg.norm(p[-1] - p[0]) / step) + 1)
        return p[0] + (p[-1] - p[0]) * np.linspace(0, 1, n)[:, None]
    q = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    out = []
    for i in range(len(p) - 1):
        a, b, c, d = q[i:i + 4]
        n = max(2, int(np.linalg.norm(c - b) / step) + 1)
        t = np.linspace(0, 1, n, endpoint=i == len(p) - 2)[:, None]
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.concatenate(out)


def wobble(n, r, waves, step=.6):
    """Smooth random offsets along a line. waves: list of (wavelength mm, amplitude mm)."""
    o = np.zeros(n)
    x = np.arange(n) * step
    for lam, amp in waves:
        k = max(4, int(x[-1] / lam * 2) + 4)
        o += amp * np.interp(x, np.linspace(0, max(x[-1], 1e-6), k), r.standard_normal(k))
    if n > 6:
        o = np.convolve(np.pad(o, 2, mode="edge"), [.1, .2, .4, .2, .1], "valid")
    return o


def taper(n, a=.25, b=.25):
    """1 in the middle, falling to 0 over the first `a` and last `b` of a line."""
    t = np.linspace(0, 1, n)
    k = np.minimum(np.clip(t / max(a, 1e-3), 0, 1), np.clip((1 - t) / max(b, 1e-3), 0, 1))
    return np.sin(k * np.pi / 2) ** 1.2


class Lines:
    """A bundle of lines ready for the kernels."""

    def __init__(self):
        self.uv, self.w, self.d, self.n = [], [], [], [0]

    def add(self, uv, width, depth):
        uv = np.asarray(uv, float)
        if len(uv) > 6:  # the lookup is a pixel lookup: smooth out its small steps
            k = np.array([1, 2, 3, 2, 1]) / 9
            uv = np.stack([np.convolve(np.pad(uv[:, i], 2, mode="reflect", reflect_type="odd"), k, "valid") for i in (0, 1)], 1)
        jump = np.nonzero(np.abs(np.diff(uv, axis=0)).max(1) > .02)[0]  # a seam: cut the line there
        width, depth = np.broadcast_to(np.asarray(width, float), len(uv)), np.broadcast_to(np.asarray(depth, float), len(uv))
        a = 0
        for b in list(jump + 1) + [len(uv)]:
            if b - a > 1:
                self.uv.append(uv[a:b])
                self.w.append(width[a:b])
                self.d.append(depth[a:b])
                self.n.append(self.n[-1] + b - a)
            a = b

    def __len__(self):
        return len(self.uv)

    def arrays(self):
        if not self.uv:
            return np.zeros((0, 2)), np.zeros(0), np.zeros(0), np.zeros(1, np.int64)
        return np.concatenate(self.uv), np.concatenate(self.w), np.concatenate(self.d), np.array(self.n, np.int64)


@nb.njit(cache=True)
def _box(J, u, v, R, S):
    """Metric at a texture position and the pixel box that holds everything within R millimetres."""
    c = J.shape[0]
    j = J[min(max(int(v * c), 0), c - 1), min(max(int(u * c), 0), c - 1)]
    a, b, e, f = float(j[0]), float(j[1]), float(j[2]), float(j[3])
    det = max(abs(a * f - b * e), 1e-3)
    return a, b, e, f, int(min(R * np.sqrt(f * f + b * b) / det * S, S / 8)) + 2, int(min(R * np.sqrt(e * e + a * a) / det * S, S / 8)) + 2


@nb.njit(cache=True)
def grooves(G, B, J, mask, uv, w, d, start, sharp):
    """G: depth of the deepest groove at each pixel, B: height of the skin pushed up beside it (both in the unit of d)."""
    S = G.shape[0]
    for l in range(len(start) - 1):
        for i in range(start[l], start[l + 1] - 1):
            wm = max(w[i], w[i + 1])
            if max(d[i], d[i + 1]) < .3:
                continue
            um, vm = .5 * (uv[i, 0] + uv[i + 1, 0]), .5 * (uv[i, 1] + uv[i + 1, 1])
            a, b, e, f, rx, ry = _box(J, um, vm, 4.2 * wm, S)
            su, sv = uv[i + 1, 0] - uv[i, 0], uv[i + 1, 1] - uv[i, 1]
            sx, sy = a * su + b * sv, e * su + f * sv
            L = max(sx * sx + sy * sy, 1e-9)
            x0, x1 = int(min(uv[i, 0], uv[i + 1, 0]) * S) - rx, int(max(uv[i, 0], uv[i + 1, 0]) * S) + rx
            y0, y1 = int(min(uv[i, 1], uv[i + 1, 1]) * S) - ry, int(max(uv[i, 1], uv[i + 1, 1]) * S) + ry
            for y in range(max(y0, 0), min(y1 + 1, S)):
                for x in range(max(x0, 0), min(x1 + 1, S)):
                    if not mask[y, x]:
                        continue
                    du, dv = (x + .5) / S - uv[i, 0], (y + .5) / S - uv[i, 1]
                    px, py = a * du + b * dv, e * du + f * dv
                    t = min(max((px * sx + py * sy) / L, 0.0), 1.0)
                    qx, qy = px - t * sx, py - t * sy
                    ww = max(w[i] + (w[i + 1] - w[i]) * t, 1e-3)
                    q = np.sqrt(qx * qx + qy * qy) / ww
                    if q > 4.2:
                        continue
                    dd = d[i] + (d[i + 1] - d[i]) * t
                    g = dd * np.exp(-q ** sharp)
                    if g > G[y, x]:
                        G[y, x] = g
                    s = dd * np.exp(-((q - 2.0) / .95) ** 2)
                    if s > B[y, x]:
                        B[y, x] = s


@nb.njit(cache=True)
def ribbons(C, J, mask, uv, w, d, start, soft):
    """C: coverage 0..1 of painted lines with half-width w (mm), strength d and an edge `soft` mm wide."""
    S = C.shape[0]
    for l in range(len(start) - 1):
        for i in range(start[l], start[l + 1] - 1):
            wm = max(w[i], w[i + 1]) + soft
            um, vm = .5 * (uv[i, 0] + uv[i + 1, 0]), .5 * (uv[i, 1] + uv[i + 1, 1])
            a, b, e, f, rx, ry = _box(J, um, vm, wm, S)
            su, sv = uv[i + 1, 0] - uv[i, 0], uv[i + 1, 1] - uv[i, 1]
            sx, sy = a * su + b * sv, e * su + f * sv
            L = max(sx * sx + sy * sy, 1e-9)
            x0, x1 = int(min(uv[i, 0], uv[i + 1, 0]) * S) - rx, int(max(uv[i, 0], uv[i + 1, 0]) * S) + rx
            y0, y1 = int(min(uv[i, 1], uv[i + 1, 1]) * S) - ry, int(max(uv[i, 1], uv[i + 1, 1]) * S) + ry
            for y in range(max(y0, 0), min(y1 + 1, S)):
                for x in range(max(x0, 0), min(x1 + 1, S)):
                    if not mask[y, x]:
                        continue
                    du, dv = (x + .5) / S - uv[i, 0], (y + .5) / S - uv[i, 1]
                    px, py = a * du + b * dv, e * du + f * dv
                    t = min(max((px * sx + py * sy) / L, 0.0), 1.0)
                    qx, qy = px - t * sx, py - t * sy
                    r = np.sqrt(qx * qx + qy * qy)
                    ww = w[i] + (w[i + 1] - w[i]) * t
                    k = min(max((ww + .5 * soft - r) / soft, 0.0), 1.0)
                    if k > 0:
                        k = k * k * (3 - 2 * k) * (d[i] + (d[i + 1] - d[i]) * t)
                        if k > C[y, x]:
                            C[y, x] = k


@nb.njit(cache=True)
def blobs(L, J, mask, uv, r, aspect, angle, rough, soft, seeds, value, dome):
    """Round spots with uneven borders. L (S, S, K) gets value[i, k] * coverage added; `dome` > 0 makes channel 0 a dome of that power instead of a flat patch."""
    S, K = L.shape[0], L.shape[2]
    for i in range(len(r)):
        a, b, e, f, rx, ry = _box(J, uv[i, 0], uv[i, 1], r[i] * max(aspect[i], 1.0) * (1 + 1.6 * rough[i]) + soft[i], S)
        ca, sa = np.cos(angle[i]), np.sin(angle[i])
        cx, cy = uv[i, 0] * S, uv[i, 1] * S
        p1, p2, p3, p4 = seeds[i, 0] * 6.283, seeds[i, 1] * 6.283, seeds[i, 2] * 6.283, seeds[i, 3] * 6.283
        for y in range(max(int(cy) - ry, 0), min(int(cy) + ry + 1, S)):
            for x in range(max(int(cx) - rx, 0), min(int(cx) + rx + 1, S)):
                if not mask[y, x]:
                    continue
                du, dv = (x + .5) / S - uv[i, 0], (y + .5) / S - uv[i, 1]
                px, py = a * du + b * dv, e * du + f * dv
                qx, qy = (ca * px + sa * py) / aspect[i], -sa * px + ca * py
                q = np.sqrt(qx * qx + qy * qy)
                t = np.arctan2(qy, qx)
                edge = r[i] * (1 + rough[i] * (.55 * np.sin(2 * t + p1) + .45 * np.sin(3 * t + p2) + .35 * np.sin(5 * t + p3) + .25 * np.sin(8 * t + p4)))
                k = min(max((edge + .5 * soft[i] - q) / soft[i], 0.0), 1.0)
                if k <= 0:
                    continue
                k = k * k * (3 - 2 * k)
                for c in range(K):
                    if c == 0 and dome > 0:
                        z = max(1 - (q / max(edge + .5 * soft[i], 1e-3)) ** 2, 0.0) ** dome
                        L[y, x, c] += value[i, c] * z
                    else:
                        L[y, x, c] += value[i, c] * k


@nb.njit(cache=True)
def spots(h, M, B, J, mask, uv, r, aspect, angle, rough, soft, seeds, val, cap):
    """Spots drawn straight onto relief (um), melanin and blood. val per spot: height, dome power, ln melanin, ln blood, how much of the micro-relief it levels."""
    S = h.shape[0]
    for i in range(len(r)):
        a, b, e, f, rx, ry = _box(J, uv[i, 0], uv[i, 1], r[i] * max(aspect[i], 1.0) * (1 + 1.6 * rough[i]) + soft[i], S)
        ca, sa = np.cos(angle[i]), np.sin(angle[i])
        cx, cy = uv[i, 0] * S, uv[i, 1] * S
        p1, p2, p3, p4 = seeds[i, 0] * 6.283, seeds[i, 1] * 6.283, seeds[i, 2] * 6.283, seeds[i, 3] * 6.283
        for y in range(max(int(cy) - ry, 0), min(int(cy) + ry + 1, S)):
            for x in range(max(int(cx) - rx, 0), min(int(cx) + rx + 1, S)):
                if not mask[y, x]:
                    continue
                du, dv = (x + .5) / S - uv[i, 0], (y + .5) / S - uv[i, 1]
                px, py = a * du + b * dv, e * du + f * dv
                qx, qy = (ca * px + sa * py) / aspect[i], -sa * px + ca * py
                q = np.sqrt(qx * qx + qy * qy)
                if q > r[i] * (1 + 1.6 * rough[i]) + soft[i]:
                    continue
                t = np.arctan2(qy, qx)
                edge = r[i] * (1 + rough[i] * (.55 * np.sin(2 * t + p1) + .45 * np.sin(3 * t + p2) + .35 * np.sin(5 * t + p3) + .25 * np.sin(8 * t + p4)))
                k = min(max((edge + .5 * soft[i] - q) / soft[i], 0.0), 1.0)
                if k <= 0:
                    continue
                k = k * k * (3 - 2 * k)
                if val[i, 4] > 0:
                    h[y, x] *= 1 - val[i, 4] * k
                if val[i, 0] != 0:
                    h[y, x] += val[i, 0] * max(1 - (q / max(edge + .5 * soft[i], 1e-3)) ** 2, 0.0) ** val[i, 1]
                if val[i, 2] != 0:
                    m = M[y, x] * np.exp(k * val[i, 2])
                    M[y, x] = m if val[i, 2] < 0 else min(m, max(M[y, x], cap))
                if val[i, 3] != 0:
                    B[y, x] = min(B[y, x] * np.exp(k * val[i, 3]), .14)


@nb.njit(cache=True)
def _rnd(i, j, k):
    n = (i * 374761393 + j * 668265263 + k * 1274126177) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = ((n ^ (n >> 15)) * 668265263) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFFFF) / 4294967296.0


@nb.njit(cache=True, parallel=True)
def flakes(h, rgb, metal, C, J, mask, colour, share, size, seed):
    """Glitter: a jittered grid of small hexagonal flakes, each lying at its own angle (a tilted plane in the relief)."""
    S, c = h.shape[0], J.shape[0]
    for y in nb.prange(S):
        for x in range(S):
            a = C[y, x]
            if a < .03 or not mask[y, x]:
                continue
            # the grid lives in texture space, its cells sized by the local scale (rounded to steps, so cells stay whole)
            by, bx = min(y * c // S, c - 1) // 64 * 64 + 32, min(x * c // S, c - 1) // 64 * 64 + 32
            j = J[min(by, c - 1), min(bx, c - 1)]
            sx, sy = np.sqrt(j[0] ** 2 + j[2] ** 2) / S, np.sqrt(j[1] ** 2 + j[3] ** 2) / S  # mm per pixel
            if sx < 1e-6 or sy < 1e-6:
                continue
            u, v = x * sx / (size * 1.25), y * sy / (size * 1.25)
            i0, j0 = int(np.floor(u)), int(np.floor(v))
            best, bi, bj, dx, dy = 1e9, 0, 0, 0.0, 0.0
            for q in range(-1, 2):
                for p in range(-1, 2):
                    i, k = i0 + p, j0 + q
                    ex, ey = u - (i + .2 + .6 * _rnd(i, k, seed)), v - (k + .2 + .6 * _rnd(i, k, seed + 1))
                    d = ex * ex + ey * ey
                    if d < best:
                        best, bi, bj, dx, dy = d, i, k, ex, ey
            if _rnd(bi, bj, seed + 2) > share * a * 1.1:
                continue
            t = np.arctan2(dy, dx) + 6.2832 * _rnd(bi, bj, seed + 3)
            t = (t % 1.0472) - .5236
            r = np.sqrt(best) * np.cos(t)
            if r > .42:
                continue
            tx, ty = _rnd(bi, bj, seed + 4) - .5, _rnd(bi, bj, seed + 5) - .5
            h[y, x] = .25 * h[y, x] + (tx * dx + ty * dy) * size * 1.25 * 1000 * .75 + 12
            metal[y, x] = 255
            b = .75 + .5 * _rnd(bi, bj, seed + 6)
            for k in range(3):
                rgb[y, x, k] = min(colour[k] * b, 1.0)
