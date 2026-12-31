"""Where hair is described: the template head.

Everything about a style (hairline, lengths, combing directions) is written once in centimetres on the shared base mesh and
looked up through each root's triangle, so one style fits every head. "Head centimetres" are
    h = (x, y - 150, z) * 100   on the template: x to the character's left, y up, z to the front
(eyes at y 10, top of the head y 20.8, natural hairline y 17.7, ear 4.4-10.3, chin -0.8, nape about 2.5).
"""
from __future__ import annotations

import functools

import numpy as np
from numba import njit, prange

from .. import geom, model

CENTRE = np.array([0.0, 12.8, 4.0])  # skull centre in head centimetres
TILT = np.radians(-25.0)  # the chart's pole leans back, so the scalp sits in the middle of the chart
POLE = np.array([0.0, np.cos(TILT), np.sin(TILT)])
FRONT = np.array([0.0, -np.sin(TILT), np.cos(TILT)])
CHART_R = 9.2  # cm per radian


def hcm(V):
    """Template points in metres -> head centimetres."""
    return np.asarray(V, np.float64) * 100.0 - np.array([0.0, 150.0, 0.0])


def chart(h):
    """Head centimetres -> flat scalp map (x to the left, y to the front), about true to size, in centimetres."""
    d = geom.normalize(np.asarray(h, np.float64) - CENTRE)
    r = np.arccos(np.clip(d @ POLE, -1, 1)) * CHART_R
    f = np.arctan2(d[..., 0], d @ FRONT)
    return np.stack([r * np.sin(f), r * np.cos(f)], -1)


def direction(az, el):
    """Unit vector from the skull centre: azimuth in degrees from the front to the left, elevation up."""
    a, e = np.radians(az), np.radians(el)
    return np.stack([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)], -1)


sstep = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x) - a) / (b - a), 0, 1))
nrm = geom.normalize


@functools.lru_cache(maxsize=1)
def template():
    """The template head in head centimetres with a search structure."""
    b = model.base()
    H = hcm(b.V)
    faces = b.F[b.faces_of("head", "body")]
    s = geom.Surface(H, faces)
    return dict(H=H, surf=s, N=geom.vertex_normals(H, faces))


def on_template(h):
    """Closest skin point on the template: base vertex triangle, bary, point."""
    t = template()
    tri, bary, _, pt = t["surf"].closest(np.asarray(h, float))
    return t["surf"].T[tri], bary, pt


def cast(h):
    """Slide rough points along the ray from the skull centre onto the template skin."""
    h = np.atleast_2d(np.asarray(h, float))
    d = nrm(h - CENTRE)
    t, tri = template()["surf"].raycast(CENTRE + d * 35, -d)
    return np.where((tri >= 0)[:, None], CENTRE + d * (35 - np.where(tri >= 0, t, 0))[:, None], h)


# ---------------------------------------------------------------- closed curves on the chart
def spline(P, n):
    """Closed Catmull-Rom through 2D points, n samples."""
    m = len(P)
    t = np.linspace(0, m, n, endpoint=False)
    i = t.astype(int)
    f = (t - i)[:, None]
    p0, p1, p2, p3 = (P[(i + k) % m] for k in (-1, 0, 1, 2))
    return p1 + .5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)))


@njit(cache=True, parallel=True, fastmath=True)
def _polydist(p, c, out):
    m = len(c)
    for i in prange(len(p)):
        x, y = p[i, 0], p[i, 1]
        best = 1e30
        inside = False
        for j in range(m):
            k = j + 1 if j + 1 < m else 0
            ax, ay, bx, by = c[j, 0], c[j, 1], c[k, 0], c[k, 1]
            if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
                inside = not inside
            ex, ey = bx - ax, by - ay
            t = ((x - ax) * ex + (y - ay) * ey) / (ex * ex + ey * ey + 1e-12)
            t = 0.0 if t < 0 else 1.0 if t > 1 else t
            dx, dy = ax + t * ex - x, ay + t * ey - y
            d = dx * dx + dy * dy
            if d < best:
                best = d
        out[i] = np.sqrt(best) if inside else -np.sqrt(best)


def inside_distance(poly, uv):
    """Signed distance in centimetres to a closed curve on the chart, positive inside."""
    out = np.empty(len(uv))
    _polydist(np.ascontiguousarray(uv, np.float64), np.ascontiguousarray(poly, np.float64), out)
    return out


# ---------------------------------------------------------------- noise
@njit(cache=True, fastmath=True)
def _h(ix, iy, iz, s):
    n = (np.uint32(ix) * np.uint32(73856093)) ^ (np.uint32(iy) * np.uint32(19349663)) ^ (np.uint32(iz) * np.uint32(83492791)) ^ (np.uint32(s) * np.uint32(2654435761))
    n = (n ^ (n >> np.uint32(13))) * np.uint32(1274126177)
    n = n ^ (n >> np.uint32(16))
    return np.float64(n & np.uint32(0xFFFFFF)) / 8388607.5 - 1.0


@njit(cache=True, fastmath=True)
def value3(x, y, z, s):
    """Smooth value noise in about -1..1, feature size 1."""
    fx, fy, fz = np.floor(x), np.floor(y), np.floor(z)
    ix, iy, iz = np.int64(fx), np.int64(fy), np.int64(fz)
    u, v, w = x - fx, y - fy, z - fz
    u, v, w = u * u * (3 - 2 * u), v * v * (3 - 2 * v), w * w * (3 - 2 * w)
    a = _h(ix, iy, iz, s) * (1 - u) + _h(ix + 1, iy, iz, s) * u
    b = _h(ix, iy + 1, iz, s) * (1 - u) + _h(ix + 1, iy + 1, iz, s) * u
    c = _h(ix, iy, iz + 1, s) * (1 - u) + _h(ix + 1, iy, iz + 1, s) * u
    d = _h(ix, iy + 1, iz + 1, s) * (1 - u) + _h(ix + 1, iy + 1, iz + 1, s) * u
    return (a * (1 - v) + b * v) * (1 - w) + (c * (1 - v) + d * v) * w


@njit(cache=True, parallel=True, fastmath=True)
def _vn(p, inv, seed, dim, out):
    for i in prange(len(p)):
        for k in range(dim):
            out[i, k] = value3(p[i, 0] * inv + 200.0, p[i, 1] * inv + 200.0, p[i, 2] * inv + 200.0, seed + 7919 * k)


def vnoise(p, size, seed=0, dim=1):
    """Smooth noise in -1..1 with the given feature size (same unit as p)."""
    out = np.empty((len(p), dim))
    _vn(np.ascontiguousarray(p, np.float64), 1.0 / size, int(seed) & 0x7FFFFFF, dim, out)
    return out[:, 0] if dim == 1 else out


def blend(where, values, h, radius):
    """Smooth mix of values given at a few places (rows of `where`), gaussian weights."""
    c, v = np.asarray(where, float), np.asarray(values, float)
    d2 = ((h[:, None] - c[None]) ** 2).sum(-1) if len(h) < 40000 else (h ** 2).sum(1)[:, None] - 2 * h @ c.T + (c ** 2).sum(1)[None]
    w = np.exp(-np.maximum(d2, 0) / (2 * radius ** 2)) + 1e-7 / (d2 + 1.0)
    return (w @ v) / (w.sum(1, keepdims=True) if v.ndim > 1 else w.sum(1))
