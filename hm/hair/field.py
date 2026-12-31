"""Distance grids of a character (so hair can lie on it), the map to the template head, and where hair may grow."""
from __future__ import annotations

import copy
import functools

import numpy as np
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from .. import geom, model
from . import kernels as K
from . import space as S


class Field:
    """Signed distance field around one body. `far=True` adds neck, shoulders and trunk for long hair."""

    def __init__(self, V, far=True, step=.0030):
        b = model.base()
        self.V = np.asarray(V, np.float64)
        faces = b.F[b.faces_of("head", "body")]
        self.surf = geom.Surface(self.V, faces)
        self.N = geom.vertex_normals(self.V, faces)
        H = S.template()["H"]
        head = np.unique(b.F[b.faces_of("head")])
        fit = head[(H[head, 1] > -1) & ~b.group("eye_sockets")[head] & ~b.group("mouth_sock")[head]]
        X = np.c_[self.V[fit], np.ones(len(fit))]
        self.A = np.linalg.lstsq(X, H[fit], rcond=None)[0].T  # (3, 4): metres on this body -> head centimetres on the template
        self.size = float(100 / np.cbrt(abs(np.linalg.det(self.A[:, :3]))))  # head size compared with the template
        hv = self.V[head[H[head, 1] > -3]]
        lo, hi = hv.min(0) - .028, hv.max(0) + .028
        self.gh, self.oh, self.ih = self._grid(lo, hi, step)
        if far:
            top = self.V[:, 1].max()
            self.gb, self.ob, self.ib = self._grid(np.array([-.30, top - .82, -.24]), np.array([.30, top - .16, .27]), .0075)
        else:
            self.gb, self.ob, self.ib = self.gh, self.oh, self.ih
        self.far = far

    @functools.cached_property
    def bare(self):
        """The same grids for a head without ears: the skin runs flat under them. For hair that is tucked behind the ear."""
        b = model.base()
        ear = np.zeros(len(b.V), bool)
        ear[b.group("ears")] = True
        f = b.F[b.faces_of("head", "body")]
        e = np.unique(np.sort(np.concatenate([f[:, [k, (k + 1) % f.shape[1]]] for k in range(f.shape[1])]), 1), axis=0)
        e = e[(e[:, 0] != e[:, 1]) & ear[e].any(1)]
        i, j = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
        ok = ear[i]
        i, j = i[ok], j[ok]
        free = np.nonzero(ear)[0]
        at = np.full(len(b.V), -1)
        at[free] = np.arange(len(free))
        n = len(free)
        inner = ear[j]
        A = sp.csr_matrix((np.ones(inner.sum()), (at[i[inner]], at[j[inner]])), shape=(n, n))
        rhs = np.stack([np.bincount(at[i[~inner]], self.V[j[~inner], k], n) for k in range(3)], 1)
        deg = np.bincount(at[i], minlength=n)
        V = self.V.copy()
        V[free] = spsolve((sp.diags(np.maximum(deg, 1).astype(float)) - A).tocsc(), rhs)
        s = geom.Surface(V, f)
        out = []
        for g, o, inv in ((self.gh, self.oh, self.ih),) + (((self.gb, self.ob, self.ib),) if self.far else ()):
            g = g.copy()
            for m in (V[free, 0] > 0, V[free, 0] <= 0):
                P = np.concatenate([self.V[free][m], V[free][m]])
                a = np.clip(np.floor((P.min(0) - .035 - o) * inv).astype(int), 0, None)
                c = np.minimum(np.ceil((P.max(0) + .035 - o) * inv).astype(int) + 1, g.shape[:3])
                ax = [o[k] + np.arange(a[k], c[k]) / inv for k in range(3)]
                X = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
                d = gaussian_filter(s.signed_distance(X.reshape(-1, 3))[0].reshape(X.shape[:3]), .8)
                q = np.concatenate([d[..., None], np.stack(np.gradient(d, 1 / inv), -1)], -1)
                z = tuple(slice(2 if a[k] else 0, -2 if c[k] < g.shape[k] else None) for k in range(3))
                g[a[0]:c[0], a[1]:c[1], a[2]:c[2]][z] = q[z]
            out += [np.ascontiguousarray(g), o, inv]
        return tuple(out) if self.far else tuple(out) * 2

    def _grid(self, lo, hi, h):
        n = np.ceil((hi - lo) / h).astype(int) + 1
        ax = [lo[k] + h * np.arange(n[k]) for k in range(3)]
        X = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        d = self.surf.signed_distance(X)[0].reshape(n)
        d = gaussian_filter(d, .8)
        g = np.stack(np.gradient(d, h), -1)
        return np.ascontiguousarray(np.concatenate([d[..., None], g], -1).astype(np.float32)), lo.astype(np.float64), 1.0 / h

    @property
    def grids(self):
        return self.gh, self.oh, self.ih, self.gb, self.ob, self.ib

    def without_ears(self):
        """This field with the ears taken out of its distance grids."""
        f = copy.copy(self)
        f.gh, f.oh, f.ih, f.gb, f.ob, f.ib = self.bare
        return f

    def h(self, P):
        """Points on this body -> head centimetres (approximate for free points)."""
        P = np.asarray(P)
        return P @ self.A[:, :3].T.astype(P.dtype) + self.A[:, 3].astype(P.dtype)

    def back(self, h):
        """Head centimetres -> points on this body."""
        return np.linalg.solve(self.A[:, :3], (np.asarray(h, float) - self.A[:, 3]).T).T

    def sdf(self, P, grids=None):
        P = np.ascontiguousarray(P, np.float64)
        out = np.empty((len(P), 4))
        _sdf(P, *(grids or self.grids), out)
        return out[:, 0], out[:, 1:]


from numba import njit, prange  # noqa: E402


@njit(cache=True, parallel=True, fastmath=True)
def _sdf(P, gh, oh, ih, gb, ob, ib, out):
    for i in prange(len(P)):
        out[i, 0], out[i, 1], out[i, 2], out[i, 3] = K.dist(gh, oh, ih, gb, ob, ib, P[i, 0], P[i, 1], P[i, 2])


# ---------------------------------------------------------------- roots
class Pool:
    """Every possible root of one region, evenly spread from the first one on."""

    def __init__(self, name):
        z = np.load(model.DATA / "hair" / "roots.npz")
        t = S.template()
        self.tri = z[name + "_tri"].astype(np.int64)
        u = z[name + "_bary"].astype(np.float64) / 65535
        self.bary = np.c_[u, np.maximum(1 - u.sum(1), 0)]
        self.area = float(z[name + "_area"])
        self.n = len(self.tri)
        self.h = np.einsum("nk,nkd->nd", self.bary, t["H"][self.tri])
        self.nt = S.nrm(np.einsum("nk,nkd->nd", self.bary, t["N"][self.tri]))
        self.rank = (np.arange(self.n) + .5) / self.n
        self.per_cm2 = self.n / self.area

    @functools.cached_property
    def uv(self):
        return S.chart(self.h)

    def on(self, V, N, idx=slice(None)):
        """Positions and normals of the roots on a body."""
        t, w = self.tri[idx], self.bary[idx]
        return np.einsum("nk,nkd->nd", w, np.asarray(V, np.float64)[t]), S.nrm(np.einsum("nk,nkd->nd", w, N[t]))


@functools.lru_cache(maxsize=None)
def pool(name):
    return Pool(name)


@functools.lru_cache(maxsize=1)
def rims():
    """Eyelid rims on the template, see tools/build_hair.py."""
    z = np.load(model.DATA / "hair" / "roots.npz")
    return {k[4:]: z[k].astype(np.float64) for k in z.files if k.startswith("rim_")}


# ---------------------------------------------------------------- hairline
LINE = dict(centre=(0, 17.0, 12.1), front=(2.6, 17.1, 11.5), mid=(4.4, 16.5, 10.3), corner=(5.8, 15.3, 9.3), temple=(6.5, 13.9, 8.75), peak=(7.0, 12.4, 8.3), burn_a=(7.25, 11.4, 7.35), burn_b=(7.4, 10.0, 6.65),
            burn_f=(7.45, 8.7, 6.3), burn_low=(7.4, 8.15, 5.75), burn_r=(7.5, 8.8, 5.3), ear_f=(7.6, 10.3, 5.0), ear_top=(7.7, 11.0, 3.6), ear_b=(7.6, 10.3, 1.7), behind=(7.1, 8.4, .4), mastoid=(6.55, 6.2, 0.0),
            neck=(5.3, 4.1, -1.4), nape=(3.1, 2.9, -2.8), nape_c=(0, 2.6, -3.4))
_NAMES = list(LINE)


@functools.lru_cache(maxsize=1)
def _line0():
    P = S.on_template(np.array(list(LINE.values()), float))[2]
    return S.chart(P)


def hairline(height=0.0, recession=0.0, peak=0.0, square=0.0, burn=0.0, nape=0.0, temple=0.0, lopsided=0.0, rng=None):
    """Closed hairline on the chart (cm). height: up; recession: corners move back; peak: widow's peak; square: straight front with sharp
    corners; burn: longer sideburns; nape: lower; temple: temple points forward; lopsided: natural left/right difference."""
    uv = _line0().copy()
    r = np.linalg.norm(uv, axis=1, keepdims=True)
    toward = -uv / r  # toward the crown
    move = lambda n, d: uv.__setitem__(_NAMES.index(n), uv[_NAMES.index(n)] + toward[_NAMES.index(n)] * d)
    for n, w in (("centre", 1), ("front", 1), ("mid", .95), ("corner", .55), ("temple", .2)):
        move(n, height * w)
    for n, w in (("front", .30), ("mid", .85), ("corner", 1.25), ("temple", .75), ("peak", .3), ("centre", .12)):
        move(n, recession * w)
    move("centre", -peak)
    move("front", peak * .25)
    for n, w in (("mid", -.55), ("corner", -.75), ("temple", -.35)):
        move(n, square * w)
    i = _NAMES.index
    uv[i("peak"), 1] += temple
    uv[i("burn_a"), 1] += .4 * temple
    down = S.nrm(uv[i("burn_low")] - uv[i("ear_top")])
    for n, w in (("burn_f", .85), ("burn_low", 1), ("burn_r", .85), ("burn_b", .45)):
        uv[i(n)] += down * burn * w
    for n, w in (("nape_c", 1), ("nape", .85), ("neck", .4)):
        move(n, -nape * w)
    L, R = uv, uv[1:-1][::-1] * [-1, 1]
    c = np.concatenate([L, R])
    if rng is not None and lopsided:
        t = np.linspace(0, 2 * np.pi, len(c), endpoint=False)
        w = sum(rng.normal() * np.sin(k * t + rng.uniform(0, 6.28)) / k for k in range(1, 5)) * .10 * lopsided
        front = np.clip(c[:, 1] / 8, 0, 1)
        c = c + S.nrm(c) * (w * front)[:, None]
    # keep the front centre smooth but let corners be corners
    return S.spline(c, 360)


def edge_distance(line, pl):
    """Centimetres inside (+) or outside (-) the hairline for each root of a pool. Skin on and right behind the ear is outside."""
    e = S.inside_distance(line, pl.uv)
    return e
