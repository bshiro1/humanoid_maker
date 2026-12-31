"""Where every nail sits on this body, its outline, its free edge in many shapes, and the meshes.

Nail space, in millimetres: x across the nail, y from the cuticle towards the finger tip, h upwards. The bed was measured on
sculpted reference hands and feet (tools/build_nails.py). One affine map per nail, found from the skin around it, carries nail
space to any body, so a plate always keeps its smooth curve and stays in its fold.
"""
from __future__ import annotations

import dataclasses
import functools
import pathlib

import numpy as np
import scipy.sparse as sp

from .. import geom, model

DATA = pathlib.Path(__file__).resolve().parents[2] / "data" / "nails"
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
NAMES = FINGERS + tuple(f"toe{i}" for i in range(1, 6))
Q = 2.3  # roundness of the cuticle line
ROOT = 1.1  # mm of plate hidden under the skin behind the cuticle
SHAPES = {  # taper of the half width along the free part, end curve in half widths, corner (from |s|)
    "round": (0.0, 1.0, .74, 2.0), "square": (0.0, 1.0, .05, 9.0), "squoval": (.05, 1.0, .26, 4.0), "oval": (.12, 1.0, .95, 2.0),
    "almond": (.62, 1.5, 1.05, 2.0), "coffin": (.44, 1.15, .06, 8.0), "stiletto": (.88, 1.2, 1.2, 1.6), "bitten": (0.0, 1.0, .40, 2.0),
}


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


@functools.lru_cache(maxsize=1)
def table():
    z = np.load(DATA / "nails.npz")
    return {k: z[k] for k in z.files}


def basis(x, y):
    x, y = x / 5, y / 6
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, x ** 3, x * x * y, x * y * y, y ** 3, x ** 4, x * x * y * y], -1)


@dataclasses.dataclass
class Nail:
    index: int  # 0-4 thumb to little finger, 5-9 big to little toe
    side: int  # +1 the character's left, -1 right
    p: np.ndarray  # x0 x1 (centre line) w0 w1 (half width) y0 y1 (cuticle, tip of the finger under the plate) k (cuticle arc) e
    poly: np.ndarray  # height of the plate over x, y
    frame: np.ndarray  # (4, 3): origin and x, y, h axes on this body, metres per mm
    bed: np.ndarray  # base vertices under the plate
    length: float = 1.0  # mm of free edge beyond the bed
    shape: str = "round"
    thick: float = .45
    droop: float = .012  # how much a long nail bends down, 1/mm
    rag: object = None  # rough free edge: function of 0 (left side) .. 1 (right side) -> mm

    toe = property(lambda s: s.index >= 5)
    name = property(lambda s: ("left_" if s.side > 0 else "right_") + NAMES[s.index])

    # ---- outline
    @property
    def bed_end(self):
        return self.p[5] - (1.0 if not self.toe else .7)

    def half_width(self, y):
        T = np.clip((y - self.p[4]) / (self.p[5] - self.p[4]), 0, 1)
        return self.p[2] + (self.p[3] - self.p[2]) * T

    def center(self, y):
        T = np.clip((y - self.p[4]) / (self.p[5] - self.p[4]), 0, 1.6)
        return self.p[0] + (self.p[1] - self.p[0]) * T

    def cuticle(self, s):
        return self.p[4] + self.p[6] * (1 - np.clip(1 - np.abs(s) ** Q, 0, 1) ** (1 / Q))

    def band(self, s):
        """Where the pink bed ends and the white edge begins."""
        return self.bed_end - (.30 if self.toe else .44) * self.p[3] * np.abs(s) ** 2.3

    def end(self, s):
        """The free edge."""
        taper, _, e, q = SHAPES[self.shape]
        w = self.p[3] * (1 - taper * min(1, self.length / 3))
        a = np.abs(s) * .992
        drop = w * e * ((1 - np.sqrt(np.clip(1 - a * a, 0, 1))) if q <= 2.0 else np.clip((a - .55) / .45, 0, 1) ** (q * .5))
        y = self.bed_end + self.length - drop
        if self.rag is not None:
            y = y + self.rag((s + 1) * .5)
        return np.maximum(y, self.band(s) + (.25 + .45 * min(max(self.length, 0), 1.2) if self.shape != "bitten" else -2.4))

    def tip(self):
        return float(self.end(np.linspace(-1, 1, 41)).max())

    # ---- surface
    def _taper(self, y):
        t, q, _, _ = SHAPES[self.shape]
        L = max(self.length, 1e-3)
        g = np.clip((y - self.bed_end) / L, 0, 1)
        return 1 - t * min(1, L / 3) * g ** q

    def place(self, s, y, sink=0.0):
        """Points in nail space. s -1 .. 1 across (the sides reach a little under the skin along the bed), y in mm."""
        yb = self.bed_end
        w = self.half_width(y) * self._taper(y) * (1 + .07 * (1 - smooth(yb - 2.2, yb - .2, y)))
        x = self.center(y) + s * w
        yy = np.clip(y, self.p[4] - .6, yb)
        h = basis(x, yy) @ self.poly
        mid = basis(np.full(2, self.center(yb)), np.array([yb - .8, yb])) @ self.poly
        slope = np.clip((mid[1] - mid[0]) / .8, -.55, .10)
        d = np.maximum(y - yb, 0)
        h = h + slope * d - .5 * self.droop * d * d - np.maximum(self.p[4] - .6 - y, 0) * .25 - sink
        return x, h

    def world(self, x, y, h):
        A = self.frame
        return A[0] + x[..., None] * A[1] + y[..., None] * A[2] + h[..., None] * A[3]


# ---------------------------------------------------------------- where the nails are on a body
@functools.lru_cache(maxsize=1)
def _near():
    """For the ten nails of the left side: skin vertices around each, and a weight for them."""
    b, t = model.base(), table()
    ids = np.unique(b.F[b.faces_of("body")])
    out = []
    for k in range(t["c"].shape[1]):
        c = t["c"][:, k].mean(0)
        r = .0125 if k == 0 else .0110 if k < 5 else .0170 if k == 5 else .0095
        d = np.linalg.norm(b.V[ids] - c, axis=1)
        if (d < r).sum() < 24:
            r = np.sort(d)[24]
        i = ids[d < r]
        out.append((i, np.exp(-.5 * (np.linalg.norm(b.V[i] - c, axis=1) / (r * .55)) ** 2)))
    return out


def nails(V, ref, sex):
    """All nails on a body. V: its skin points, ref: the points the nails were measured on (template plus hand and foot shape)."""
    b, t = model.base(), table()
    mix = lambda a: a[0] * (1 - sex) + a[1] * sex
    c, ax, p, poly = mix(t["c"]).astype(float), mix(t["axes"]).astype(float), mix(t["p"]).astype(float), mix(t["poly"]).astype(float)
    ax = ax / np.linalg.norm(ax, axis=2, keepdims=True)
    out = []
    for side in (1, -1):
        for k, (ids, w) in enumerate(_near()):
            i = ids if side > 0 else b.mirror[ids]
            m = np.array([side, 1, 1.0])
            P = (ref[ids].astype(float) - c[k]) * 200  # units of 5 mm around the nail; the right hand is the left one in a mirror, vertex by vertex
            A = np.c_[np.ones(len(P)), P] * w[:, None]
            Y = V[i].astype(float)
            y0 = np.average(Y, axis=0, weights=w)
            reg = np.diag([0, 1e-3, 1e-3, 1e-3])
            X = np.linalg.solve(A.T @ A + reg, A.T @ ((Y - y0) * w[:, None]) + reg @ np.r_[np.zeros((1, 3)), np.diag(m) / 200])
            fr = np.stack([X[0] + y0] + [ax[k, j] * .2 @ X[1:] for j in range(3)])
            q = P * 5
            x, y, h = q @ ax[k, 0], q @ ax[k, 1], q @ ax[k, 2]
            on = (np.abs(x - p[k, 0]) < p[k, 2] * .8) & (y > p[k, 4] + 1) & (y < p[k, 5] - .5) & (h > -3.5)
            bed = i[on] if on.sum() >= 3 else i[np.argsort(np.abs(x) + np.abs(y) + 2 * np.abs(h))[:4]]
            out.append(Nail(k, side, p[k], poly[k], fr, bed))
    return out


# ---------------------------------------------------------------- meshes
GRID = {1: (25, 14, .55, 14, 3), 2: (13, 7, 1.3, 6, 2), 3: (5, 2, 6.0, 2, 0), 4: (3, 1, 30.0, 1, 0)}  # columns, bed rows, mm per free row, most free rows, rows underneath


def split(n: Nail):
    """Share of the picture's height for bed, free edge and underside: the texel size stays about the same along the nail."""
    bed = n.bed_end - n.p[4] + ROOT
    free = max(n.tip() - n.bed_end, .5)
    vb = .9 * bed / (bed + free)
    return vb, .9


def rows(n: Nail, s, v):
    """y in mm for picture coordinates: v 0 .. vb the bed (from the hidden root), vb .. .9 the free edge."""
    vb, ve = split(n)
    a, m, e = n.cuticle(s) - ROOT, n.band(s), n.end(s)
    m = np.minimum(m, e)
    return np.where(v < vb, a + (m - a) * v / vb, m + (e - m) * (v - vb) / (ve - vb))


def mesh(n: Nail, tier):
    """V (metres), F, uv (0..1 in the nail's own picture), and per vertex 1 on the free part."""
    nu, nb, step, most, nunder = GRID[tier]
    if n.toe and tier <= 2:
        nu, nb = (nu * 3 // 4) | 1, max(nb * 3 // 4, 3)
    if tier >= 3 and n.length > 6:
        nb, step = nb, 5.0
    s = np.sin(np.linspace(-1, 1, nu) * 1.32) / np.sin(1.32)
    vb, ve = split(n)
    L = n.tip() - n.bed_end
    nf = int(np.clip(np.ceil(L / step), 1, most)) if tier < 4 or L > 1.5 else 0
    if tier <= 2:
        t = np.r_[0, np.linspace(ROOT * .8, n.bed_end - n.p[4] + ROOT, nb) / (n.bed_end - n.p[4] + ROOT)]
    else:
        t = np.linspace(ROOT / (n.bed_end - n.p[4] + ROOT) * .8, 1, nb + 1)
    v = np.r_[t * vb, vb + (ve - vb) * np.linspace(0, 1, nf + 1)[1:]] if nf else np.r_[t[:-1] * vb, ve]
    S, VV = np.meshgrid(s, v)
    Y = rows(n, S, VV)
    x, h = n.place(S, Y)
    if tier <= 2:
        h[0] -= .45  # the root dives under the skin
    P = n.world(x, Y, h).reshape(-1, 3)
    uv = np.stack([.5 + .485 * S, VV], -1).reshape(-1, 2)
    nv = len(v)
    I = np.arange(nv * nu).reshape(nv, nu)
    quad = lambda a: np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]], -1).reshape(-1, 4)
    F = [quad(I)]
    free = (VV >= vb - 1e-6).astype(float).ravel()
    if nunder and L > .25:
        # contour of the free part: down the left side, along the end, up the right side
        r0 = len(t) - 1
        N = geom.vertex_normals(P, F[0])
        N *= np.sign((N @ n.frame[3]).mean())
        up = np.linalg.norm(n.frame[3])  # metres per mm
        ru = np.unique(np.round(np.linspace(r0, nv - 1, nunder + 1)).astype(int))[::-1]
        U = I[ru]
        Pu = P[U] - N[U] * n.thick * up * np.where(np.abs(S[ru]) > .97, .55, 1)[..., None]
        Pu[-1] -= N[U[-1]] * .35 * up  # end of the underside: hidden in the flesh
        k0 = len(P)
        J = k0 + np.arange(U.size).reshape(U.shape)
        P = np.concatenate([P, Pu.reshape(-1, 3)])
        vu = ve + .035 + .06 * np.linspace(0, 1, len(ru))[:, None] * np.ones((1, nu))
        uv = np.concatenate([uv, np.stack([.5 + .485 * S[ru], vu], -1).reshape(-1, 2)])
        free = np.r_[free, np.ones(U.size)]
        F.append(quad(J))
        top = np.r_[I[ru[::-1], 0], I[nv - 1, 1:-1], I[ru, -1]]
        low = np.r_[J[::-1, 0], J[0, 1:-1], J[:, -1]]
        out = P[top] - n.world(np.array(n.center(n.bed_end)), np.array(n.bed_end - 1.0), np.array(0.0))
        nn = N[top]
        out = geom.normalize(out - nn * np.einsum("nd,nd->n", out, nn)[:, None])
        mid = .5 * (P[top] + P[low]) + out * .32 * n.thick * up
        K = len(P) + np.arange(len(top))
        P = np.concatenate([P, mid])
        um = uv[top].copy()
        um[:, 1] = ve + .018
        uv = np.concatenate([uv, um])
        free = np.r_[free, np.ones(len(top))]
        for a, c in ((top, K), (K, low)):
            F.append(np.stack([a[:-1], a[1:], c[1:], c[:-1]], -1))
    F = np.concatenate(F)
    a = P[F[0]]
    if np.cross(a[1] - a[0], a[2] - a[0]) @ n.frame[3] < 0:
        F = F[:, ::-1]
    return P.astype(np.float32), F.astype(np.int32), uv.astype(np.float32), free.astype(np.float32)


def bones(n: Nail, count):
    """Every point of a nail follows the mean of the skin under it, so the plate never bends."""
    b = model.base()
    w = np.full(len(n.bed), 1 / len(n.bed), np.float32)
    r = sp.csr_matrix((w, (np.zeros(len(w), int), n.bed)), shape=(1, b.nv))
    return sp.vstack([r] * count).tocsr() if count < 2 else r[np.zeros(count, int)]
