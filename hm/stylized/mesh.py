"""Collects the parts of the little character and turns them into one mesh: shading groups, painted light, swatch coordinates."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .. import geom


class Kit:
    """Parts are added one after another. Colours are keys of the palette; a face can bring its own uv instead."""

    def __init__(self, bones):
        self.bones, self.n = bones, 0
        self.V, self.W, self.F, self.key, self.hard, self.uv, self.part, self.lift = [], [], [], [], [], [], [], []
        self.light = []
        self.cells = {}  # face -> (colour numbers (2h, 2w), list of colour keys): a small picture
        self.morphs = {}  # name -> [(index, delta)]

    def add(self, V, W, F, key, name="", hard=0, uv=None, morphs=None, lift=0.0, light=None):
        """V (n, 3), W (n, bones) or one bone number, F (m, 3 or 4), key: one colour key or a list per face.

        hard: smoothing group, faces of different groups never share a normal. uv (m, 4, 2): own picture coordinates (nan = swatch).
        lift: added to the painted light of the faces (number or one per face), light: the same per point."""
        V = np.asarray(V, np.float64).reshape(-1, 3)
        F = np.asarray(F, np.int64)
        if not len(F):
            return self.n
        if F.shape[1] == 3:
            F = np.concatenate([F, F[:, 2:]], 1)
        if np.isscalar(W):
            w = np.zeros((len(V), self.bones), np.float32)
            w[:, int(W)] = 1
            W = w
        m, o = len(F), self.n
        self.V.append(V), self.W.append(np.asarray(W, np.float32)), self.F.append(F + o)
        self.key += [key] * m if isinstance(key, tuple) or key is None else list(key)
        self.hard.append(np.full(m, hard) if np.isscalar(hard) else np.asarray(hard))
        self.uv.append(np.full((m, 4, 2), np.nan) if uv is None else np.asarray(uv, float))
        self.part += [name] * m
        self.lift.append(np.full(m, lift) if np.isscalar(lift) else np.asarray(lift, float))
        self.light.append(np.zeros(len(V)) if light is None else np.broadcast_to(np.asarray(light, float), len(V)))
        for k, d in (morphs or {}).items():
            d = np.asarray(d, float)
            i = np.nonzero(np.abs(d).max(1) > 1e-6)[0]
            if len(i):
                self.morphs.setdefault(k, []).append((i + o, d[i]))
        self.n += len(V)
        return o

    def arrays(self):
        return np.concatenate(self.V), np.concatenate(self.W), np.concatenate(self.F)

    def triangles(self):
        F = np.concatenate(self.F)
        return int((1 + (F[:, 2] != F[:, 3])).sum())


def face_normals(V, F):
    """Area-weighted normal of every quad (one plane per quad, also when it is a little bent)."""
    return np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]]) + np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) * (F[:, 2] == F[:, 3])[:, None]


def split(V, F, hard, crease):
    """crease: degrees, one number or one per face."""
    return _split(V, F, hard, np.broadcast_to(np.asarray(crease, float), len(F)))


def _split(V, F, hard, crease):
    """Corners that share a smooth surface get one vertex. Returns source vertex of every new one, new faces, normals."""
    m = len(F)
    fn = face_normals(V, F)
    u = geom.normalize(fn)
    a, b, f, ka, kb = [], [], [], [], []
    for i in range(4):
        j = (i + 1) % 4
        ok = F[:, i] != F[:, j]
        r = np.nonzero(ok)[0]
        a.append(F[ok, i]), b.append(F[ok, j]), f.append(r), ka.append(r * 4 + i), kb.append(r * 4 + j)
    a, b, f, ka, kb = (np.concatenate(x) for x in (a, b, f, ka, kb))
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    swap = a > b
    ka, kb = np.where(swap, kb, ka), np.where(swap, ka, kb)
    o = np.lexsort((f, hi, lo))
    same = (lo[o][1:] == lo[o][:-1]) & (hi[o][1:] == hi[o][:-1])
    p, q = o[:-1][same], o[1:][same]
    k = ((u[f[p]] * u[f[q]]).sum(1) > np.cos(np.radians(np.minimum(crease[f[p]], crease[f[q]])))) & (hard[f[p]] == hard[f[q]])
    p, q = p[k], q[k]
    last = np.nonzero(F[:, 2] == F[:, 3])[0]  # both copies of a triangle's last corner are the same
    r = np.concatenate([ka[p], kb[p], last * 4 + 2])
    c = np.concatenate([ka[q], kb[q], last * 4 + 3])
    _, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(4 * m, 4 * m)), directed=False)
    new, first = np.unique(lab, return_index=True)
    lab = np.searchsorted(new, lab)
    src = F.ravel()[first]
    N = np.zeros((len(new), 3))
    w = np.repeat(fn, 4, 0)
    dup = np.zeros(4 * m, bool)
    dup[last * 4 + 3] = True
    np.add.at(N, lab[~dup], w[~dup])
    return src, lab.reshape(m, 4).astype(np.int32), geom.normalize(N)


def painted_light(V, F, N, src, height, strength=1.0, rays=40, ground=True):
    """0 dark .. 1 bright for every vertex: soft occlusion, light from above, a darker foot than head."""
    size = float(np.ptp(V[:, 1]))
    S = geom.Surface(V, F)
    P = V[src]
    ao = S.ambient_occlusion(P + N * .002 * size, N, rays, .16 * size, .0015 * size)
    far = S.ambient_occlusion(P + N * .002 * size, N, rays, .55 * size, .004 * size)
    ao = np.clip(ao, 0, 1) ** .9
    up = N[:, 1] * .5 + .5
    y = np.clip((P[:, 1] - V[:, 1].min()) / max(height, 1e-6), 0, 1)
    s = .62 + .30 * (up - .5) + .10 * (y - .55) - .42 * (1 - ao) - .20 * (1 - np.clip(far, 0, 1)) + .06
    return .62 + (s - .62) * strength
