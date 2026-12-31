"""Hair for game engines (tiers 2 to 4). The strands of the same style are gathered into ribbons that follow them, braids become tubes, and a thin cap on
the scalp carries the hairline and the partings. Everything shares one atlas drawn from the real strands (atlas.py)."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter
from scipy.spatial import cKDTree

from .. import geom, lod, model, tiers
from ..scene import Material, Mesh
from . import atlas as AT
from . import build as BL
from . import color as C
from . import engine as E
from . import extras as EX
from . import field as FD
from . import options as O
from . import space as S
from . import volume

sstep, nrm = S.sstep, S.nrm

# triangles for everything on the head, texture size, columns across a ribbon, longest ribbon in segments, share for flyaways
PLAN = {2: dict(tris=40000, size=4096, cols=3, seg=12, loose=.07, width=1.12, clear=.0010, cap=.0010), 3: dict(tris=13000, size=2048, cols=2, seg=9, loose=.05, width=1.28, clear=.0018, cap=.0014),
        4: dict(tris=3200, size=1024, cols=2, seg=6, loose=.0, width=1.55, clear=.0026, cap=.0018)}


PLAN[1] = dict(PLAN[2], tris=110000, seg=24, finer=1.8)  # for a camera right in front of the face: more and thinner locks, bent in twice as many places


class Body:
    """Skin of this tier, to lay flat things on it."""

    def __init__(self, scene, ch):
        b = model.base()
        ears = b.group("ears")  # hair lies in front of or behind the ear, never on it
        if scene.tier >= 3:
            r = tiers.reduced(scene.tier)
            V, F, out = r["fit"] @ ch.shape.V.astype(np.float64), r["F"][r["part"] != b.part_names.index("mouth")], ears[r["vertices"]]
        else:
            V, F, out = ch.shape.V.astype(np.float64), b.F[b.faces_of("head", "body")], ears
        F = F[~out[F].all(1)]
        self.surf = geom.Surface(V, F)
        self.N = geom.vertex_normals(V, F)

    def closest(self, P):
        tri, bary, _, q = self.surf.closest(P)
        n = nrm(np.einsum("nk,nkd->nd", bary, self.N[self.surf.T[tri]]))
        return q, n, np.einsum("nd,nd->n", np.asarray(P) - q, n)

    def seat(self, G, c, rounds=4):
        """Raise a grid of points (rows, cols, 3) until the flat faces between them clear the skin too."""
        G = np.array(G, np.float64)
        u = np.array([.0, .25, .5, .75, 1.0])
        r, k = G.shape[:2]
        for _ in range(rounds):
            need = np.zeros((r, k))
            _, n, _ = self.closest(G.reshape(-1, 3))
            for a in u:
                for b in u:
                    q = (G[:-1, :-1] * (1 - a) + G[1:, :-1] * a) * (1 - b) + (G[:-1, 1:] * (1 - a) + G[1:, 1:] * a) * b
                    miss = np.clip(c - self.closest(q.reshape(-1, 3))[2], 0, .003).reshape(r - 1, k - 1)
                    W = {(i, j): (a if i else 1 - a) * (b if j else 1 - b) for i in (0, 1) for j in (0, 1)}
                    all_ = sum(x * x for x in W.values())  # every corner lifts by its share, or the whole brow floats off the ridge
                    for (i, j), x in W.items():
                        np.maximum(need[i:r - 1 + i, j:k - 1 + j], miss * x / all_, out=need[i:r - 1 + i, j:k - 1 + j])
            if need.max() < 1e-5:
                break
            G += n.reshape(r, k, 3) * need[..., None]
        return G

    def clear(self, P, c, most=.004):
        """Lift points to at least c above the skin."""
        q, n, d = self.closest(P)
        return P + n * (np.maximum(c - d, 0) * (d > -most))[:, None]


def skin_patch(ch, body, tier, keep, chart, target, offset, clear, margin=-1.6):
    """A light mesh over part of the head that lies just above the skin: (V, F, N, template position). keep(ref) -> how far inside each vertex is (cm);
    chart(ref) -> flat coordinates used for the texture."""
    b = model.base()
    r = tiers.reduced(3 if tier == 2 else 4)
    ref = r["fit"] @ S.template()["H"]
    F = r["F"][r["part"] == b.part_names.index("head")]
    e = keep(ref)
    F = F[(e > margin)[F].any(1) & (e > (-4.0 if tier == 2 else -5.5))[F].all(1)]  # a big face can hold a corner of the hairline with none of its points near it: without it the hairline has notches
    if not len(F):
        return None
    if margin > -1:  # a beard: not over the slit of the mouth and not on the ear, whose skin folds back on itself and pushed the patch 20 mm off the face
        ear = b.group("ears")[r["vertices"]]
        lips = (np.abs(ref[:, 0]) < 2.9) & (np.abs(ref[:, 1] - 3.45) < .42) & (ref[:, 2] > 11.0)
        F = F[~ear[F].any(1) & ~lips[F].any(1)]
        if not len(F):
            return None
    ids, f = np.unique(F, return_inverse=True)
    f = f.reshape(-1, 4)
    V, ref = (r["fit"] @ ch.shape.V.astype(np.float64))[ids], ref[ids]
    if 2 * len(f) > target:
        L = lod.simplify(V, f, chart(ref), f, target=target, normal_limit=.45, even=1e-3)
        V, ref, f = V[L.vertices], ref[L.vertices], L.F
    q, N, _ = body.closest(V)
    X = q + N * offset
    w = np.array([(1, 1, 1), (4, 1, 1), (1, 4, 1), (1, 1, 4), (1, 1, 0), (0, 1, 1), (1, 0, 1)], float)
    w /= w.sum(1, keepdims=True)
    T, _ = geom.triangulate(f)
    most, X0 = {2: .0025, 3: .0035, 4: .0050}[tier], X
    share = w / (w * w).sum(1, keepdims=True)  # least lift of the three corners that raises the sample by one. Giving all of it to every corner lets the patch float: a beard stood 17 mm off the jaw
    for _ in range(6):  # flat faces must not cut into round skin
        c = np.einsum("sk,tkd->tsd", w, X[T])
        miss = np.clip(clear - body.closest(c.reshape(-1, 3))[2], 0, .003).reshape(len(T), len(w))
        if miss.max() < 5e-5:
            break
        up = np.zeros(len(X))
        for k in range(3):
            np.maximum.at(up, T[:, k], (miss * share[:, k]).max(1))
        X = X0 + N * np.minimum(((X - X0) * N).sum(1) + up, most)[:, None]
    return X, f, N, ref


class Parts:
    """Collects pieces of one mesh."""

    def __init__(self):
        self.V, self.F, self.uv, self.N, self.n = [], [], [], [], 0

    def add(self, V, F, uv, N):
        self.V.append(np.asarray(V, np.float32).reshape(-1, 3))
        self.uv.append(np.asarray(uv, np.float32).reshape(-1, 2))
        self.N.append(np.asarray(N, np.float32).reshape(-1, 3))
        self.F.append(np.asarray(F, np.int32) + self.n)
        self.n += len(self.V[-1])

    def grid(self, V, uv, N):
        """(..., rows, cols, 3) patches of quads."""
        r, c = V.shape[-3], V.shape[-2]
        m = int(np.prod(V.shape[:-3])) if V.ndim > 3 else 1
        i = np.arange(r * c).reshape(r, c)
        f = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
        self.add(V, (f[None] + (np.arange(m) * r * c)[:, None, None]).reshape(-1, 4), uv, N)

    def tris(self):
        return int(sum((1 + (f[:, 2] != f[:, 3])).sum() for f in self.F))

    def arrays(self):
        return tuple(np.concatenate(x) for x in (self.V, self.F, self.uv, self.N))


# ---------------------------------------------------------------- gathering strands
def even_points(P, L, M):
    from . import kernels as K

    out = np.empty((len(P), M, 3), np.float32)
    K.resample(np.ascontiguousarray(P, np.float32), np.asarray(L, np.float64).copy(), M, out, 1.0)
    return out


def gather(P, F, k, rounds=5, flat=2.2, extra=None):
    """Group strands (N, M, 3) into k bundles that stay together from root to tip. Returns the group of every strand."""
    N, M = P.shape[:2]
    k = int(min(k, max(N // 6, 1)))
    i = np.round(np.linspace(0, M - 1, 5)).astype(int)
    q = P[:, i].astype(np.float64)
    d = np.clip(F.sdf(q.reshape(-1, 3))[0].reshape(N, 5), 0, .12)
    X = np.concatenate([q.reshape(N, -1) * np.repeat([1.0, 1, 1, 1, .8], 3), flat * d] + ([extra] if extra is not None else []), 1)
    step = max(N // 14000, 1)
    Y = X[::step]
    c = Y[np.unique(np.linspace(0, len(Y) - 1, k).astype(int))].copy() if k > len(Y) // 3 else Y[:k].copy()
    k = len(c)
    for _ in range(rounds):
        g = cKDTree(c).query(Y, workers=4)[1]
        n = np.bincount(g, minlength=k)
        s = np.stack([np.bincount(g, Y[:, j], k) for j in range(Y.shape[1])], 1)
        c = np.where(n[:, None] > 0, s / np.maximum(n, 1)[:, None], c)
        lost = np.nonzero(n < 3)[0]
        if len(lost):  # start again in the middle of the biggest groups
            big = np.argsort(-n)[: len(lost)]
            for a, b in zip(lost, big):
                w = np.nonzero(g == b)[0]
                c[a] = Y[w[len(w) // 3]]
    return cKDTree(c).query(X, workers=4)[1]


class Ribbons:
    """Middle line, sideways direction and half width of each group."""

    def __init__(self, P, L, order, g, F, wmin, wmax, wide, seg=None, wavy=False):
        """seg(ribbons) -> mesh rows - 1 per ribbon. The axis is smoothed to what so few rows can show; finer waves go into the picture."""
        ids, g = np.unique(g, return_inverse=True)
        k, M = len(ids), P.shape[1]
        self.g, self.k, self.M = g, k, M
        n = np.bincount(g, minlength=k).astype(float)
        self.n = n
        mean = lambda A: np.stack([np.bincount(g, A[:, j], k) for j in range(A.shape[1])], 1) / n[:, None]
        X = P.reshape(len(P), -1).astype(np.float64)
        Cc = mean(X).reshape(k, M, 3)
        for _ in range(1 if wavy else 2):
            Cc[:, 1:-1] += .5 * (.5 * (Cc[:, :-2] + Cc[:, 2:]) - Cc[:, 1:-1])
        self.L = np.bincount(g, L, k) / n
        self.T = nrm(np.gradient(Cc, axis=1) + 1e-12)
        self.seg = np.full(k, 6) if seg is None else seg(self)
        for q in np.unique(self.seg):
            w = np.nonzero(self.seg == q)[0]
            Cc[w] = smooth_axis(Cc[w], .38 * (M - 1) / q)
        if wavy:  # an average of many hairs swings less than each of them
            slow = smooth_axis(Cc, .10 * (M - 1))
            swing = Cc - slow
            out_ = nrm(F.sdf(slow.reshape(-1, 3))[1].reshape(slow.shape) + 1e-9)
            out_ = (swing * out_).sum(-1, keepdims=True) * out_
            Cc = slow + (swing - out_) * 1.35 + .25 * out_  # cards wave sideways; in and out they would cut through each other and look like scales. That part of the wave is painted (height)
        T = nrm(np.gradient(Cc, axis=1) + 1e-12)
        # a ribbon starts at the first of its roots, the others join it one by one
        first = ((X[:, :3] - Cc[g, 0]) * T[g, 0]).sum(1)
        o = np.lexsort((first, g))
        a = np.r_[0, np.cumsum(np.bincount(g, minlength=k))[:-1]]
        self.back = np.clip(first[o][a + (.08 * n).astype(int)], -.35 * np.maximum(self.L, .01), 0)
        self.root = first
        Cc[:, 0] += T[:, 0] * self.back[:, None]
        o = (X.reshape(len(P), M, 3) - Cc[g])
        o -= (o * T[g]).sum(-1, keepdims=True) * T[g]
        co = np.empty((k, M, 3, 3))
        for a in range(3):
            for b in range(a, 3):
                co[..., a, b] = co[..., b, a] = mean(o[..., a] * o[..., b])
        w, v = np.linalg.eigh(co)
        big = v[..., 2]
        d, up = F.sdf(Cc.reshape(-1, 3))
        d, up = d.reshape(k, M), nrm(up.reshape(k, M, 3))
        up = nrm(up - (up * T).sum(-1, keepdims=True) * T + 1e-9)
        side = np.cross(up, T)
        near = np.exp(-np.maximum(d, 0) / .035)[..., None]
        big = big * np.where((big * side).sum(-1, keepdims=True) < 0, -1, 1)
        B = nrm(big * (1 - .85 * near) + side * (.35 + .5 * near))
        for _ in range(6):
            B[:, 1:-1] = nrm(B[:, 1:-1] + .5 * (B[:, :-2] + B[:, 2:]))
            B = nrm(B - (B * T).sum(-1, keepdims=True) * T)
        Nn = np.cross(T, B)
        flip = np.where((Nn * up).sum((1, 2)) < 0, -1.0, 1.0)[:, None, None]
        self.C, self.T, self.B, self.N, self.up, self.d = Cc, T, B * flip, Nn * flip, up, d
        half = 1.85 * np.sqrt(np.maximum(np.einsum("kma,kmab,kmb->km", B, co, B), 0)) * wide
        for _ in range(3):
            half[:, 1:-1] = .5 * half[:, 1:-1] + .25 * (half[:, :-2] + half[:, 2:])
        self.half = np.clip(half, wmin, wmax)
        self.deep = np.sqrt(np.maximum(np.einsum("kma,kmab,kmb->km", Nn, co, Nn), 0))
        self.Lmax = np.maximum(self.L, np.array([np.quantile(L[g == j], .96) if n[j] else 0 for j in range(k)])) if k < 3000 else self.L * 1.1
        self.order = np.bincount(g, order, k) / n

    def bend(self):
        t = self.T
        return np.arccos(np.clip((t[:, 1:] * t[:, :-1]).sum(-1), -1, 1)).sum(1)

    def local(self, P, L, i, j):
        """Strands i of the full resolution set, seen from the smooth axis of ribbon j: across -1..1, along 0..1, height."""
        M = P.shape[1]
        t = np.linspace(0, self.M - 1, M)
        a = np.minimum(t.astype(int), self.M - 2)
        f = (t - a)[:, None]
        at = lambda A: A[j, a] * (1 - f) + A[j, a + 1] * f
        o = P[i] - CubicSpline(np.arange(self.M), self.C[j])(t)[None]
        h = (self.half[j, a] * (1 - f[:, 0]) + self.half[j, a + 1] * f[:, 0])[None]
        x = (o * at(self.B)[None]).sum(-1) / h
        z = (o * at(self.N)[None]).sum(-1) / h
        s = np.linspace(0, 1, M)[None] * np.clip(L[i] / self.Lmax[j], .05, 1.0)[:, None]
        return x, s, z


def over_under(R):
    """How many other ribbons lie over and under each point of every ribbon, seen from outside: two pictures (k, M)."""
    k, M = R.k, R.M
    X, up, T, B = (A.reshape(-1, 3) for A in (R.C, R.up, R.T, R.B))
    half, step = R.half.reshape(-1), np.repeat(R.L / (M - 1), M)
    who = np.repeat(np.arange(k), M)
    tree = cKDTree(X)
    out = []
    for sign in (1.0, -1.0):
        j = tree.query(X + sign * up * .009, k=min(28, len(X)), workers=4)[1]
        v = X[j] - X[:, None]
        a = (v * up[:, None]).sum(-1)
        v = v - a[..., None] * up[:, None]
        hit = (sign * a > .0010) & (np.abs((v * T[j]).sum(-1)) < .6 * step[j]) & (np.abs((v * B[j]).sum(-1)) < .85 * half[j]) & (who[j] != who[:, None])
        out.append(hit.sum(1).reshape(k, M))
    return out


def stack(R, j, gap, most=.0045):
    """Lays the ribbons j over each other, those from further back on top, like the layers of a haircut. Hairs of a fringe all end at the same place in front of the brow: their
    middle lines crossed there, and where one ribbon dived through the next, a ragged step ran across the forehead."""
    j = j[np.argsort(R.L[j], kind="stable")]  # all end at one line: the longer, the further back it grows and the higher it lies
    step = np.linalg.norm(np.diff(R.C, axis=1), axis=2).mean(1)
    free = sstep(.004, .030, np.linspace(0, 1, R.M)[None] * (step[j] * (R.M - 1))[:, None])  # at its beginning it lies flat
    X, own = np.zeros((0, 3)), np.zeros(0)
    for n, a in enumerate(j):
        if len(X):
            v = X[None] - R.C[a][:, None]
            hit = (np.abs((v * R.T[a][:, None]).sum(-1)) < .75 * max(step[a], .003)) & (np.abs((v * R.B[a][:, None]).sum(-1)) < .8 * (R.half[a][:, None] + own[None]))
            need = np.where(hit, (v * R.up[a][:, None]).sum(-1) + gap, 0).max(1).clip(0, most)
            need = gaussian_filter1d(maximum_filter1d(need, 3, mode="nearest"), .06 * R.M, mode="nearest") * free[n]
            R.C[a] += R.up[a] * need[:, None]
            R.d[a] += need
        X, own = np.concatenate([X, R.C[a]]), np.concatenate([own, R.half[a]])


def smooth_axis(C, sigma):
    """Low pass along each line (k, M, 3); the ends stay where they are."""
    if sigma < .3:
        return C
    n = min(int(np.ceil(3 * sigma)), C.shape[1] - 1)
    X = np.concatenate([2 * C[:, :1] - C[:, n:0:-1], C, 2 * C[:, -1:] - C[:, -2:-n - 2:-1]], 1)
    return gaussian_filter1d(X, sigma, axis=1, truncate=3.0)[:, n:n + C.shape[1]]


def later(R, j, t):
    """Ribbons j begin at share t of their run."""
    t = (t[:, None] + (1 - t[:, None]) * np.linspace(0, 1, R.M)[None]) * (R.M - 1)
    a = np.minimum(t.astype(int), R.M - 2)
    for name in ("C", "T", "B", "N", "up", "d", "half", "deep", "hs"):
        A = getattr(R, name, None)
        if A is None:
            continue
        f = (t - a).reshape(t.shape + (1,) * (A.ndim - 2))
        A[j] = A[j[:, None], a] * (1 - f) + A[j[:, None], a + 1] * f


def earlier(R, j, ext, F):
    """Ribbons j begin ext metres before their roots, on top of the hair that lies there."""
    k = 5
    u = np.linspace(1, 0, k, endpoint=False)[None, :, None]
    X = R.C[j, :1] - R.T[j, :1] * ext[:, None, None] * u
    d, up = F.sdf(X.reshape(-1, 3))
    d, up = d.reshape(len(j), k), nrm(up.reshape(len(j), k, 3))
    want = np.maximum(np.minimum(R.d[j, :1], R.hs[j, :1]), .0012)
    X = X + up * (want - d)[..., None] * np.clip(ext[:, None, None] / .004, 0, 1)
    add = {"C": X, "up": up, "d": np.broadcast_to(want, d.shape)}
    M = R.M
    a = np.concatenate([ext[:, None] * (1 - u[..., 0]), ext[:, None] + np.linspace(0, 1, M)[None] * R.L[j][:, None]], 1)
    a = a + np.arange(M + k)[None] * 1e-7
    s = np.linspace(0, 1, M)[None] * a[:, -1:]
    i = np.clip((a[:, None, :] <= s[:, :, None]).sum(-1) - 1, 0, M + k - 2)
    f = np.clip((s - np.take_along_axis(a, i, 1)) / (np.take_along_axis(a, i + 1, 1) - np.take_along_axis(a, i, 1)), 0, 1)
    row = np.arange(len(j))[:, None]
    for name in ("C", "T", "B", "N", "up", "d", "half", "deep", "hs"):
        A = getattr(R, name)
        E_ = np.concatenate([add.get(name, np.broadcast_to(A[j, :1], (len(j), k) + A.shape[2:])), A[j]], 1)
        g = f.reshape(f.shape + (1,) * (A.ndim - 2))
        A[j] = E_[row, i] * (1 - g) + E_[row, i + 1] * g
    R.L[j] = R.L[j] + ext
    R.T[j] = nrm(np.gradient(R.C[j], axis=1) + 1e-12)
    R.B[j] = nrm(R.B[j] - (R.B[j] * R.T[j]).sum(-1, keepdims=True) * R.T[j])
    n = np.cross(R.T[j], R.B[j])
    R.N[j] = n * np.where((n * R.N[j]).sum(-1, keepdims=True) < 0, -1, 1)


def split_points(M, seg):
    """Which of the M samples become rows of the mesh."""
    return np.unique(np.round(np.linspace(0, M - 1, seg + 1)).astype(int))


def row_samples(R, n, j):
    """The same for every ribbon of its own, (len(j), n + 1): the rows stand where the lock bends. Hair falls round the head in the first hand's width and hangs straight from there: with equal
    steps the outline of a head of long hair was a box with corners, and the first piece cut through the head. Kept, the ribbon may move later."""
    keep_ = R.__dict__.setdefault("rows_", {})
    if n in keep_:
        return keep_[n]
    M, L = R.M, R.L[j]
    n, whole = min(n, M - 1), n
    T = nrm(np.diff(R.C[j], axis=1) + 1e-12)
    a = np.arccos(np.clip((T[:, 1:] * T[:, :-1]).sum(-1), -1, 1))
    a = np.pad(a, ((0, 0), (1, 1)), mode="edge")
    a = .25 * np.pad(a, ((0, 0), (1, 0)), mode="edge")[:, :-1] + .5 * a + .25 * np.pad(a, ((0, 0), (0, 1)), mode="edge")[:, 1:]
    a = np.minimum(a, .35)  # a single kink is noise
    w = .5 * (a[:, 1:] + a[:, :-1]) + (.55 + 1.1 * sstep(.30, .10, L))[:, None] / (M - 1) + 1e-6
    s = np.concatenate([np.zeros((len(j), 1)), np.cumsum(w, 1)], 1)
    s = s / s[:, -1:]
    x = np.linspace(0, 1, n + 1)
    r = np.stack([np.interp(x, q, np.arange(M)) for q in s])
    r = np.round(.25 * np.linspace(0, 1, n + 1)[None] ** (1 + .55 * sstep(.14, .40, L))[:, None] * (M - 1) + .75 * r).astype(int)
    for k in range(1, n + 1):
        r[:, k] = np.maximum(r[:, k], r[:, k - 1] + 1)
    r[:, -1] = M - 1
    for k in range(n - 1, -1, -1):
        r[:, k] = np.minimum(r[:, k], r[:, k + 1] - 1)
    keep_[whole] = r
    return r


def over_sheet(R, seg, F):
    """Lifts the first rows until the straight pieces between them lie on the sheet, not under it."""
    for n in np.unique(seg):
        j = np.nonzero(seg == n)[0]
        r = row_samples(R, n, j)
        a, b = r[:, :5], r[:, 1:6]
        a = a[:, :b.shape[1]]
        J = j[:, None]
        need = np.zeros((len(j), r.shape[1]))
        for t in (.3, .5, .7):
            m = np.round(a * (1 - t) + b * t).astype(int)
            t_ = (m - a) / np.maximum(b - a, 1)
            Q = R.C[J, a] * (1 - t_)[..., None] + R.C[J, b] * t_[..., None]
            d = F.sdf(Q.reshape(-1, 3))[0].reshape(m.shape)
            low = np.clip(R.hs[J, m] + .0005 - d, 0, .007) * (R.hs[J, m] > .0003) * sstep(.13, .08, m / (R.M - 1) * R.L[j][:, None])
            k = np.arange(a.shape[1])
            need[:, k] = np.maximum(need[:, k], low)
            need[:, k + 1] = np.maximum(need[:, k + 1], low)
        # further down a straight piece must not cut through a shoulder that the hair itself goes round
        a, b = r[:, :-1], r[:, 1:]
        for t in (.25, .5, .75):
            m = np.round(a * (1 - t) + b * t).astype(int)
            t_ = ((m - a) / np.maximum(b - a, 1))[..., None]
            low = (R.C[J, m] - R.C[J, a] * (1 - t_) - R.C[J, b] * t_)
            low = np.clip((low * R.up[J, m]).sum(-1) - .001, 0, .015) * sstep(.08, .13, m / (R.M - 1) * R.L[j][:, None])
            need[:, :-1] = np.maximum(need[:, :-1], low)
            need[:, 1:] = np.maximum(need[:, 1:], low)
        R.C[J, r] = R.C[J, r] + R.up[J, r] * need[..., None]


# ---------------------------------------------------------------- scalp hair
def grow(ch, scene, tier, opts):
    """Everything that does not depend on colour: mesh arrays and the raw atlas."""
    pl = PLAN[1 if tier == 2 and opts.get("close") else tier]
    size = opts.get("hair_texture_size")  # one picture holds hair, brows, lashes and beard: with half the points of a skin picture a beard is torn, so a caller who saves on all pictures still gets twice as many here
    size = int(size or np.clip(2 * int(opts.get("texture_size") or pl["size"]), pl["size"] // 2, pl["size"]))
    at = AT.Atlas(min(size, 4096))
    out = dict(atlas=at, meshes={}, chains=[], H=None)
    rng = ch.rng("hair", "cards")
    from . import facecards as FC

    body = Body(scene, ch)
    small = FC.build(ch, body, at, tier, out)
    H = EX.under_hat(ch, scene, BL.scalp_strands(ch, 2))
    if H is not None and len(H.P):
        out["H"] = H
        scalp(ch, H, body, at, tier, pl["tris"] - small, rng, out, pl)
        hat = EX.hat_room(ch, scene)
        if hat is not None and "hair" in out["meshes"]:  # cards are wide: their edges have to stay inside the hat as well, not only the strands they follow
            V, *rest = out["meshes"]["hair"]
            out["meshes"]["hair"] = (EX.pressed(hat, V).astype(np.float32), *rest)
        if hat is not None and EX.closed(scene):
            for name in ("hair", "hair_cap"):
                if name in out["meshes"]:
                    V, f, *rest = out["meshes"][name]
                    V = EX.pressed(hat, V).astype(np.float32) if name == "hair_cap" else V
                    gone = EX.hidden(hat, V, f)
                    out["meshes"][name] = (V, f if gone.all() else f[~gone], *rest)
        out["chains"] = EX.chains(ch, H)
    return out


def color_sets(ch, H):
    """Colour set per strand (0 main, 1 second, 2 streaks)."""
    pool = FD.pool("scalp")
    h = pool.h[H.unit]
    out = np.zeros(len(H.P), np.uint8)
    for i, (suffix, m, _) in enumerate(BL.split_colors(ch, H, h, np.zeros(len(h)))):
        out[m] = {"": 0, "_b": 1, "_c": 2}[suffix]
    return out


def scalp(ch, H, body, at, tier, budget, rng, out, pl):
    F = BL.body(ch)
    pool = FD.pool("scalp")
    h = pool.h[H.unit]
    N = len(H.P)
    sets = color_sets(ch, H)
    lot = rng.random(N)
    lot = BL.grey_tint(lot, h, O.tones(ch)["grey"], ch["hair.grey_pattern"]) if O.tones(ch)["grey"] > 0 else lot
    share = O.tones(ch)["grey"]
    mixed = share + (lot - share) * {2: .30, 3: .25, 4: .16}[tier] if share > 0 else lot  # a soft border between white and dark hairs; much softer and two thirds of all hairs turn grey
    tint = BL.lock_tint(np.full(N, .5), H, h, rng, .3)
    shade = (tint * 91.7) % 1.0
    B, base = Parts(), Parts()
    tube = np.asarray(H.meta.get("tube", np.full(N, -1)))
    tubes = H.meta.get("tubes") or []
    laid = lies(H, F)
    coily = (H.meta.get("wave") or {}).get("wl", 99) < 17 and not tubes and H.meta.get("tied") is None and not H.meta.get("from")
    plain = not coily and not tubes and H.meta.get("tied") is None and not H.meta.get("from")
    low = (H.kind == 0) & (H.L < SHORT)
    low = low if plain and low.sum() > .22 * (H.kind == 0).sum() else None
    big = volume.fits(H, F)  # a ball of curls has its own way
    laid = laid and not big and not coily and len(tubes) <= 6  # cornrows and box braids: the skin between them has to show
    skin = cap(ch, H, h, body, at, pl, tier, base, sets, shade, mixed, rng, big or coily or low is not None, .35 + .35 * share, all_tied(H) and len(tubes) <= 6, laid)  # cornrows are no combed sheet: the skin between the rows has to show
    flat = (body.closest(skin[0])[0] + skin[2] * pl["cap"], *skin[1:6]) if laid and low is not None else skin  # the layers of clipped sides start at the skin
    if big:
        out["meshes"]["hair_cap"] = base.arrays()
        volume.add(H, F, body, at, tier, budget - base.tris(), B, sets, shade, mixed, rng, out["slots"])
        out["meshes"]["hair"] = B.arrays()
        out["big"] = True
        return
    if low is not None:
        layers(H, F, at, tier, B, flat, low, sets, shade, mixed, rng)
        out["slots"][:] = [q for q in out["slots"] if q > 7]  # the first eight places of the atlas now hold the pictures of the short hair
    out["meshes"]["hair_cap"] = base.arrays()
    left = budget - base.tris()
    if coily and coils(H, F, at, tier, B, skin, sets, shade, lot, rng):
        out["meshes"]["hair"] = B.arrays()
        return
    left -= B.tris()
    start = int(H.meta.get("from", 0))
    if low is not None:
        left -= short_tufts(H, at, tier, B, low, min(left * (.9 if low.mean() > .6 else .5), left), sets, shade, mixed, rng, body)
    slots = out["slots"]
    # ---- braids, twists and locs
    if tubes:
        plait = tier < 4 and len(tubes) < 4 and all("strands" in t for t in tubes)
        n_tiles = 3 if plait else 4 if len(tubes) > 6 else min(len(tubes) * 2, 4)
        left -= add_tubes(H, *(plaits(H, tubes, tube, start) if plait else (tubes, tube)), start, at, [slots.pop() for _ in range(n_tiles)], tier, min(left, budget * (.80 if len(tubes) > 6 else .30)), B, sets, shade, lot, rng, body, pl)
    # ---- ribbons
    ok = (H.kind == 0) & (H.L > ((.014 if (H.L > SHORT).mean() > .10 else SHORT) if low is not None else .018 if coily else .007 if tier < 4 else .010)) & ~((tube >= 0) & (start == 0))
    if tubes and all_tied(H):
        ok &= tube < 0  # the cap shows the way to the braid, the braid is a tube: only loose locks are left
    if tier > 2 and all_tied(H):  # one thin lock beside the face is a stray thread on so few cards
        free_ = ok & ~np.asarray(H.meta["tied"], bool) & (H.L > .05)
        if tier == 4 or free_.sum() < .035 * len(ok):
            ok &= np.asarray(H.meta["tied"], bool)
    i = np.nonzero(ok)[0]
    P, L = H.P, H.L
    if len(i) > (60 if tubes else 200):
        cut = None
        if tubes and start:  # scalp part of a braided tail only
            cut = np.where(tube >= 0, start, P.shape[1] - 1)
        elif start and "from" in H.meta:
            cut = None
        some = share + (lot - share) * {2: .40, 3: .15, 4: .05}[tier] if share > 0 else lot
        left -= add_ribbons(ch, H, P, L, i, cut, F, at, slots, tier, left, B, sets, shade, some, rng, body, pl, start, skin if laid else None)
    if B.n:
        out["meshes"]["hair"] = B.arrays()


def all_tied(H):
    """All of the hair is combed to a tie (pony tails, buns, braids), not only a part of it (half up)."""
    t = H.meta.get("tied")
    return bool(t is not None and H.meta.get("from") and np.asarray(t, bool)[H.kind == 0].mean() > .80)


def lies(H, F):
    """Loose or half tied hair, long enough to lie over the head and not too curly for it: its top is one closed sheet with every hair painted on, the cards begin where it leaves the head."""
    if all_tied(H) or H.meta.get("tubes") and H.meta.get("tied") is None or (H.meta.get("wave") or {}).get("wl", 400) < 24:
        return False
    i = np.nonzero((H.kind == 0) & (H.L > SHORT))[0]
    if len(i) < 300 or len(i) < .15 * (H.kind == 0).sum() or float(np.median(H.L[i])) < .046:
        return False
    i = i[::5]
    d = F.sdf(even_points(H.P[i], np.minimum(H.L[i], .10) * .999, 5)[:, 2].astype(np.float64))[0]
    return float(np.percentile(d, 60)) < (.019 if np.median(H.L[i]) < .085 else .034)  # a quiff stands up


def to_tie(H):
    """Length of every strand up to its tie (whole length of loose ones)."""
    if H.meta.get("tied") is None or not H.meta.get("from"):
        return H.L
    k = int(H.meta["from"])
    return np.where(np.asarray(H.meta["tied"], bool), np.minimum(np.linalg.norm(np.diff(H.P[:, :k + 1], axis=1), axis=2).sum(1), H.L), H.L)


def risen(H, F, uv, e, X, f, Nn, laid=False):
    """The cap of combed hair, as high as the hair really lies: a closed smooth sheet of hair instead of many cards on the scalp."""
    i = np.nonzero((H.kind == 0) & (H.L > SHORT) if laid else np.asarray(H.meta["tied"], bool))[0][::3]
    P = even_points(H.P[i], np.minimum(to_tie(H)[i] * .999, .20) if laid else np.minimum(H.L[i], .13), 13 if laid else 9)[:, 1:].reshape(-1, 3).astype(np.float64)
    d = F.sdf(P)[0]
    ok = d < (.030 if laid else .024)
    c = S.chart(F.h(P[ok]))
    near = cKDTree(c).query(uv, k=30, workers=4)
    h = np.where(near[0][:, -1] < 1.6, np.quantile(d[ok][near[1]], .80 if laid else .72, axis=1), 0) * (sstep(.0, 2.6, e) if laid else sstep(.05, 1.7, e))
    E_ = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 3]], f[:, [3, 0]]]), 1), axis=0)
    E_ = E_[E_[:, 0] != E_[:, 1]]
    n = np.maximum(np.bincount(E_.ravel(), minlength=len(X)), 1)
    for _ in range(4):
        h = .5 * h + .5 * (np.bincount(E_[:, 0], h[E_[:, 1]], len(X)) + np.bincount(E_[:, 1], h[E_[:, 0]], len(X))) / n
    h = np.minimum(h, .026 if laid else .020)
    if laid:  # where the cards lie on it the sheet keeps below them
        h = h * (.55 + .45 * sstep(3.6, 7.0, e) * float(sstep(.055, .12, np.median(H.L[(H.kind == 0) & (H.L > SHORT)]))))
    X = X + Nn * h[:, None]
    return X, nrm(Nn + geom.vertex_normals(X, f) * .8), h


TUCK = (.010, .10, .045)  # hair on its way behind the ear: the cards begin so many metres inside the hairline, open from this share of their width within so many metres
SHORT = .040  # metres: hair below this is made of layers and tufts, not of ribbons, which look like thatch
MATS = ((.0, .20, .34, .54), (.34, .20, .68, .54))  # short hair: everything, and only what stands high
TUFTS = (.0, .0, .68, .20)


def layers(H, F, at, tier, B, skin, low, sets, shade, lot, rng):
    """Short hair as layers over the scalp, painted with single hairs, a pixel wide each. The scalp itself with its soft hairline is the cap."""
    X, f, Nn, e, a, R = skin
    i = np.nonzero(low)[0]
    P = even_points(H.P[i], H.L[i], 12)
    root = pool_uv(H)[i]
    d = np.clip(F.sdf(P.reshape(-1, 3).astype(np.float64))[0].reshape(len(i), 12), 0, None)
    tip = d.max(1)
    ref = (a * 2 - 1) * R
    dist_, near = cKDTree(root).query(ref, k=min(40, len(i)), workers=4)
    here = np.exp(-(dist_ / .8) ** 2)
    high = (tip[near] * here).sum(1) / np.maximum(here.sum(1), 1e-6) * np.clip(here.mean(1) * 3, 0, 1)
    high = high * sstep(-.25, .75, e)  # at the hairline the layers come down to the cap: cut off at their full height they are a staircase
    mine = tip[cKDTree(root).query(root, k=min(12, len(i)), workers=4)[1]].mean(1)
    up = d / np.maximum(mine, 6e-4)[:, None]
    c = S.chart(F.h(P.reshape(-1, 3))).reshape(len(i), 12, 2)
    c += (root - c[:, 0])[:, None] * np.linspace(1, 0, 12)[None, :, None]
    s = np.linspace(0, 1, 12)[None]
    x0, _, x1, _ = at.px(MATS[0])
    px = .95 / (x1 - x0)
    real = 2 * H.R[i].max(1) * 2.6 / (2 * R * .01)  # the game tiers have a third of the strands of a head
    q = np.nonzero(rng.random(len(i)) < real / px * 1.15)[0]
    x = c[q] / R * .5 + .5
    wide = np.maximum(real[q], px)[:, None] * np.ones((1, 12))
    for k, rect in enumerate(MATS):
        show = (up[q] > (.50 if k else .12)) * 1.0
        at.draw(rect, x[..., 0], 1 - x[..., 1], np.clip(.25 + .60 * up[q], 0, 1), wide * show, shade[i][q], lot[i][q], s * H.L[i][q][:, None] * 1000, np.broadcast_to(s, wide.shape), sets[i][q], ss={2: 3, 3: 4, 4: 4}[tier])
    n = {2: 5, 3: 4, 4: 3}[tier]
    keep = (high[f] > .0022).any(1)  # what is shorter lies flat enough to be painted on the cap
    for k in range(1, n + 1):
        t = 1.02 * k / n
        b = np.clip(a + rng.normal(0, .0032, 2) * (k > 1), 0, 1)  # or the same hairs would stand in every layer, one above the other, like scales
        B.add(X + Nn * (high * t)[:, None], f[keep], at.uv(MATS[int(t > .55)], b[:, 0], 1 - b[:, 1]), Nn)


def short_tufts(H, at, tier, B, low, budget, sets, shade, lot, rng, body):
    """Small cards with a few hairs each over the layers: they break the outline and carry the thin, single hairs of a balding head."""
    from . import facecards as FC

    i = np.nonzero(low & (H.L > .0065))[0]
    seg = {2: 3, 3: 2, 4: 1}[tier]
    G = int(min(budget / (2 * seg), {2: 3000, 3: 1100, 4: 400}[tier], len(i) / 3))
    if G < 20:
        return 0
    root = pool_uv(H)[i]
    each = {2: 10, 3: 12, 4: 16}[tier]
    cen = rng.permutation(len(i))[:G]
    near = cKDTree(root).query(root[cen], k=each, workers=4)
    g = np.repeat(np.arange(G), each)
    m, ok = near[1].ravel(), near[0].ravel() < {2: .22, 3: .32, 4: .45}[tier]
    ok |= np.arange(len(m)) % each == 0
    m, g = i[m[ok]], g[ok]
    P = even_points(H.P[m], H.L[m] * .999, 10)
    T = nrm(P[:, -1] - P[:, 0]).astype(np.float64)
    q, N, _ = body.closest(P[:, 0].astype(np.float64))
    V, uv, t, _ = FC.tufts(at, TUFTS, {2: 40, 3: 26, 4: 16}[tier], P, np.repeat(H.R[m].max(1)[:, None] * {2: 1.0, 3: 1.4, 4: 2.2}[tier], 10, 1) * (1 - .55 * np.linspace(0, 1, 10)), H.L[m].astype(np.float64), nrm(np.cross(N, T) + 1e-9), g, seg, 0, shade[m], lot[m], rng, {2: 2, 3: 3, 4: 4}[tier], roll=22.0)
    first = np.searchsorted(g, np.arange(G))
    B.grid(V.transpose(0, 2, 1, 3), uv.transpose(0, 2, 1, 3), np.broadcast_to(N[first][:, None, None], V.transpose(0, 2, 1, 3).shape))
    return G * 2 * seg


MAT = (.0, .0, .54, .54)  # second picture of the scalp, in the place of the first ribbons


def coils(H, F, at, tier, B, skin, sets, shade, lot, rng):
    """Tight curls are a mat, not locks: layers over the scalp that carry a picture of the little springs. Short hair needs nothing else (True); under a
    bigger shape two closed layers keep the scalp from showing between the ribbons."""
    X, f, Nn, e, a, R = skin
    tip = np.clip(F.sdf(H.P[:, -1].astype(np.float64))[0], 0, None)
    root = pool_uv(H)
    ref = (a * 2 - 1) * R
    near = cKDTree(root).query(ref, k=min(60, len(root)), workers=4)[1]
    high = np.quantile(tip[near], .80, axis=1) * sstep(-.15, .45, e)
    short = float(np.quantile(tip, .97)) < .021
    if not short:
        for k in (.34, .60):
            B.add(X + Nn * (high * k)[:, None], f, at.uv(AT.CAP, a[:, 0] + .002 * k, 1 - a[:, 1]), Nn)
        return False
    d = F.sdf(H.P.reshape(-1, 3).astype(np.float64))[0].reshape(H.P.shape[:2])
    up = d / np.maximum(np.quantile(tip, .75), 1e-4)
    c = S.chart(F.h(H.P.reshape(-1, 3))).reshape(*H.P.shape[:2], 2)
    c = (c + (root - c[:, 0])[:, None]) / R * .5 + .5
    body_ = np.nonzero((H.kind == 0) & (H.meta["edge"] > .06))[0]  # single fine hairs would be loose dots in front of the hairline
    q = np.concatenate([body_] * {2: 2, 3: 2, 4: 1}[tier])
    move = np.where(np.arange(len(q))[:, None] >= len(body_), rng.normal(0, .07, (len(q), 2)), 0) / R * .5
    x = c[q] + move[:, None]
    x0, _, x1, _ = at.px(MAT)
    wide = np.maximum(2 * H.R[q] * 1.3 / (2 * R * .01), {2: .9, 3: .9, 4: .9}[tier] / (x1 - x0))
    s = np.linspace(0, 1, c.shape[1])[None]
    at.draw(MAT, x[..., 0], 1 - x[..., 1], np.clip(.25 + .75 * up[q], 0, 1), wide * (up[q] > .28), shade[q], lot[q], s * H.L[q][:, None] * 1000, np.broadcast_to(s, wide.shape), sets[q], thick=0.0, ss={2: 2, 3: 3, 4: 4}[tier])
    n = {2: 6, 3: 4, 4: 3}[tier]
    for k in range(1, n + 1):
        t = (k / n) ** .9
        j = rng.normal(0, .0035, 2)  # every layer shows other springs
        b = np.clip(a + j, 0, 1)
        B.add(X + Nn * (high * t + .0002 * k)[:, None], f, at.uv(MAT, b[:, 0], 1 - b[:, 1]), Nn)
    return True


def cap(ch, H, h, body, at, pl, tier, B, sets, shade, lot, rng, coily=False, dark=.35, pulled=False, laid=False):
    """Skin tight layer with the first centimetres of every hair: hairline, partings, fades."""
    so = O.scalp(ch, 2)
    o = so[1]
    line = FD.hairline(rng=ch.rng("hairline"), lopsided=o["lopsided"], **o["line"])
    R = float(np.linalg.norm(line, axis=1).max() + 1.6)
    X, f, Nn, ref = skin_patch(ch, body, tier, lambda q: np.where(q[:, 1] > .5, S.inside_distance(line, S.chart(q)), -9.0), S.chart, {2: 2600 if pulled or laid else 1700, 3: 800 if pulled or laid else 640, 4: 280}[tier], pl["cap"], pl["cap"] * .5)
    uvc = S.chart(ref)
    e = S.inside_distance(line, uvc)
    a = np.clip(uvc / R * .5 + .5, 0, 1)
    high = np.zeros(len(X))
    if pulled or laid:
        X, Nn, high = risen(H, BL.body(ch), uvc, e, X, f, Nn, laid)
    B.add(X, f, at.uv(AT.CAP, a[:, 0], 1 - a[:, 1]), Nn)
    # the drawing
    M = 14
    reach = np.minimum(H.L, np.where(np.asarray(H.meta.get("tube", -1)) >= 0, .10, .034 + .026 * float(np.percentile(H.L, 60) > .10)))
    if H.meta.get("tied") is not None:
        reach = np.where(H.meta["tied"], np.minimum(H.L, .16), reach)
    if laid:
        M, reach = 26, np.minimum(to_tie(H) * .999, .22)
    cells = bool(H.meta.get("tubes")) and len(H.meta["tubes"]) > 6
    if coily:
        M, reach = 24, np.minimum(H.L, .040)
    P = even_points(H.P, reach, M)
    F = BL.body(ch)
    c = S.chart(F.h(P.reshape(-1, 3)))
    root = pool_uv(H)
    c = c.reshape(len(P), M, 2)
    c += (root - c[:, 0])[:, None] * np.linspace(1, 0, M)[None, :, None]
    inside = 1.0
    if H.meta.get("tuck") or laid:  # hair on its way behind the ear leaves the hairline: there it belongs to the cards, the cap ends with the hairline
        out_ = S.inside_distance(line, c.reshape(-1, 2)).reshape(len(P), M)
        inside = sstep(*((-.40, -.05) if tier == 2 else (-1.3, -.5)), out_)
        if laid and so[0].get("flow") != "back":  # hair that lies on the bare corner of the forehead lies there in the picture too; hair in the air beside the temple does not. Combed back it only makes a turn there: painted, that is a black spike in the forehead
            inside = np.maximum(inside, sstep(-1.35, -.9, out_) * sstep(.010, .006, F.sdf(P.reshape(-1, 3))[0].reshape(len(P), M)))
        inside = np.minimum.accumulate(np.maximum(inside, np.arange(M)[None] < 1), 1)
    c = c / R * .5 + .5
    s = np.linspace(0, 1, M)[None]
    # each of the (thinned out) strands of the game tiers stands for three hairs of its true width
    pd = E.part_distance(o["part"], h) if o["part"] is not None else np.full(len(P), 9.0)
    q = np.r_[np.arange(len(P)), np.repeat(np.arange(len(P)), 2), np.repeat(np.nonzero(pd < .45)[0], 1)]
    new = np.arange(len(q)) >= len(P)
    if laid or pulled:  # as many hairs as cover the head some six times: under more of them no gap between two locks is left, and the head looks like a helmet
        px_ = 2 * R * .01 / (at.px(AT.CAP)[2] - at.px(AT.CAP)[0])
        thick_ = np.maximum(2 * H.R.max(1) * 1.12, px_ * {2: 1.0, 3: 1.15, 4: 1.3}[tier])
        many = float((thick_[q] * reach[q]).sum()) / (np.pi * (.01 * (R - 1.6)) ** 2)
        some = np.nonzero(rng.random(len(q)) < 6.5 / max(many, 6.5))[0]
        near_ = np.nonzero((np.minimum(pd, np.maximum(H.meta["edge"], 0) * 1.1)[q] < 1.1) & (H.kind[q] != 2) & (np.asarray(H.meta["edge"])[q] > .06))[0]  # beside the parting and at the hairline begin fewer hairs than pass elsewhere: there all of them are drawn, for two centimetres
        brief = np.r_[np.zeros(len(some), bool), np.ones(len(near_), bool)]
        q, new = np.r_[q[some], q[near_]], np.r_[new[some], new[near_]]
    # single hairs in front of the hairline: where a pixel is wider than a hair they are a row of red dots or cracks in the forehead
    fine_ = float(2 * np.median(H.R.max(1))) / (2 * R * .01 / (at.px(AT.CAP)[2] - at.px(AT.CAP)[0]))  # width of a hair in pixels
    keep_ = (H.kind[q] != 1) | (np.asarray(H.meta["edge"])[q] > .35) | (rng.random(len(q)) < min({2: 1.0, 3: .30, 4: .0}[tier], 1.1 * fine_ - .25))
    q, new = q[keep_], new[keep_]
    brief = brief[keep_] if laid or pulled else None
    move = np.where(new[:, None], rng.normal(0, .075, (len(q), 2)) * np.clip(pd[q] / .12, 0, 1)[:, None], 0) / R * .5
    bend = np.where(new[:, None], rng.normal(0, .05, (len(q), 2)), 0) / R * .5
    x = c[q] + move[:, None] + bend[:, None] * s[..., None] ** 1.5
    wide = 2 * H.R.max(1) * 1.12 / (2 * R * .01)
    hole = None
    beside = [H.L[(pd < .8) & (H.kind == 0) & (H.side == q_)] for q_ in (-1, 1)]
    clipped = any(len(q_) > 20 and np.median(q_) < .012 for q_ in beside)  # beside clipped hair the long side simply ends, there is no line of bare skin
    if o["part"] is not None and not clipped:  # the parting: skin shows for a millimetre or two
        z = np.linspace(max(o["part"]["end"], -4), 12.4, 60)
        on = np.stack([E.part_line(o["part"], z), np.full(60, 20.0), z], 1)
        for _ in range(12):  # the point of the scalp straight below each x, z
            on[:, 1] = S.cast(on)[:, 1]
        line_ = S.chart(S.cast(on))
        hole, bare = parting_hole(at, AT.CAP, line_ / R * .5 + .5, R, o["part"]["gap"], rng, {2: .40, 3: .30, 4: .15}[tier], laid)  # a ragged edge of single pixels looks like a zip
        hole = 1 - (1 - hole) * ({2: .90, 3: .75, 4: .5}[tier] if laid else {2: 1.0, 3: .50, 4: .18}[tier])
        bare = 1 - (1 - bare) * ({2: .92, 3: .85, 4: .60}[tier] if laid else {2: .62, 3: .42, 4: .22}[tier])  # on coarse pictures a bare line is a row of white dots: from a few metres a parting is a soft lighter shade
    short = np.where(new, .65 + .35 * rng.random(len(q)), 1.0)
    if laid or pulled:
        short = np.where(brief, np.minimum(short, rng.uniform(.012, .030, len(q)) / reach[q]), short)
    along = s * reach[q][:, None] * 1000
    Z, tone = np.clip(.35 + .35 * H.order[q][:, None] + .30 * s, 0, 1), shade[q]
    if laid or pulled:  # locks of five and strands of two millimetres lie over and beside each other: their edges and shadows are what the eye reads as hair
        g = [cKDTree(root[rng.permutation(len(root))[:int(620 / a_ ** 2)]]).query(root[q] + rng.normal(0, .06 * a_, (len(q), 2)), workers=4)[1] for a_ in (.55, .20)]
        r1, r2 = (rng.random(g_.max() + 1)[g_] for g_ in g)
        t1, t2 = (rng.random(g_.max() + 1)[g_] for g_ in g)
        Z = np.where(H.L[q][:, None] > .03, np.clip(.16 + .84 * (.24 * H.order[q] + .34 * r1 + .28 * r2 + .14 * rng.random(len(q))), 0, 1)[:, None] * np.ones_like(s), Z)
        tone = np.clip(.5 + .55 * (shade[q] - .5) + .30 * (t1 - .5) + .42 * (t2 - .5), 0, 1)
    girth = wide[q] * np.where(new, .85, 1)
    if laid or pulled:
        girth = np.where(brief, girth * {2: 1.2, 3: 1.6, 4: 2.4}[tier], np.maximum(girth, {2: 1.0, 3: 1.15, 4: 1.3}[tier] / (at.px(AT.CAP)[2] - at.px(AT.CAP)[0])))
    at.draw(AT.CAP, x[..., 0], 1 - x[..., 1], np.where((sets[q] == 2)[:, None] & (ch["hair.streak_style"] == "chunky"), np.clip(Z + .12, 0, 1), Z), girth[:, None] * np.where(s <= short[:, None], 1 - .5 * sstep(.6, 1, s) * (H.L[q] < .03)[:, None], 0) * (inside if np.isscalar(inside) else inside[q]), tone, lot[q], along, along / 1000 / H.L[q][:, None], sets[q],
            fill=float(np.clip(np.percentile(H.L, 60) / .012, .25, 1.0)) * (.85 if cells else .97), blur=1.6 if cells else 15.0, dark=dark, ss={2: 2, 3: 4, 4: 6}[tier], start=.04 if coily else .12 if so[0].get("half") or (so[0].get("row") or {}).get("type") == "ring" else .15 if pulled and o["part"] is not None else .36, hole=hole)
    if laid or pulled:  # no bare spot where hairs part from each other: well inside the hairline the sheet is closed, but for the parting and for places that lost their hair
        x0, y0, x1, y1 = at.px(AT.CAP)
        k_ = max((x1 - x0) // 300, 1)
        gx, gy = np.meshgrid(np.arange(0, x1 - x0, k_) + k_ / 2, np.arange(0, y1 - y0, k_) + k_ / 2)
        p_ = at.pad()
        g_ = np.stack([((gx - p_) / (x1 - x0 - 2 * p_) - .5) * 2 * R, (.5 - (gy - p_) / (y1 - y0 - 2 * p_)) * 2 * R], -1).reshape(-1, 2)
        pool = FD.pool("scalp")
        near_ = cKDTree(pool.uv).query(g_, workers=4)[1]
        lost = o["loss"](pool)[0][near_]
        shut = (sstep(.7, 1.7, S.inside_distance(line, g_)) * sstep(.62, .30, lost)).reshape(gx.shape).astype(np.float32)
        shut = cv2.resize(shut, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        at.raw[y0:y1, x0:x1, 0] = np.maximum(at.raw[y0:y1, x0:x1, 0], (shut * 250).astype(np.uint8))
    if hole is not None:
        x0, y0, x1, y1 = at.px(AT.CAP)
        at.raw[y0:y1, x0:x1, 0] = (at.raw[y0:y1, x0:x1, 0] * bare).astype(at.raw.dtype)
    if tier < 4 and np.percentile(H.L, 70) < .016:  # very short hair: a second layer gives it depth
        lift = np.clip(np.interp(e, [0, 3], [.3, 1]) * np.percentile(H.L, 60) * .45, .0006, .004)
        if not coily:
            B.add(X + Nn * lift[:, None], f, at.uv(AT.CAP, a[:, 0] + .0015, 1 - a[:, 1] + .0011), Nn)
    return (X, f, Nn, e, a, R, high, line, uvc) if laid else (X, f, Nn, e, a, R)


def parting_hole(at, rect, uv, R, gap, rng, ragged=1.0, fine=False):
    """Pictures of the size of the cap. First: how much of the dark filling is left near a line on the chart, none on the line, all of it a few millimetres away.
    Second: the bare scalp itself, as wide and as ragged as the strands of tier 1 leave it."""
    x0, y0, x1, y1 = at.px(rect)
    p, w, h = at.pad(), x1 - x0, y1 - y0
    a = np.stack([p + uv[:, 0] * (w - 2 * p), p + (1 - uv[:, 1]) * (h - 2 * p)], 1)
    m = np.full((h, w), 255, np.uint8)
    cv2.polylines(m, [np.round(a * 8).astype(np.int32)], False, 0, 1, cv2.LINE_8, 3)
    mm = cv2.distanceTransform(m, cv2.DIST_L2, 5) * (20 * R / w)
    g = 10 * gap
    if fine:  # a closed sheet of hair with one thin line of skin in it: now a little wider, now narrower, hairs lie across, and towards the crown it closes
        t = np.linspace(0, 1, len(a))
        m = np.zeros((h, w), np.uint8)
        q = np.round(np.stack([np.interp(np.linspace(0, 1, 500), t, a[:, k]) for k in (0, 1)], 1) * 8).astype(np.int32)
        u = np.linspace(0, 1, 500)
        slow = lambda n: np.interp(u, np.linspace(0, 1, n), rng.random(n))
        half = (.22 + .55 * g) * (.62 + .55 * slow(16) + .35 * slow(50)) * (1 - .75 * sstep(.62, 1, u))  # millimetres
        open_ = np.zeros((h, w), np.float32)
        for lo in range(0, 499, 7):  # pieces of the line, each as wide as it is there
            i_ = slice(lo, min(lo + 9, 500))
            one = np.zeros((h, w), np.uint8)
            box = q[i_] // 8
            r_ = int(4 / (20 * R / w)) + 4
            x_0, x_1, y_0, y_1 = max(box[:, 0].min() - r_, 0), min(box[:, 0].max() + r_, w), max(box[:, 1].min() - r_, 0), min(box[:, 1].max() + r_, h)
            if x_1 <= x_0 or y_1 <= y_0:
                continue
            one = np.full((y_1 - y_0, x_1 - x_0), 255, np.uint8)
            cv2.polylines(one, [q[i_] - np.array([x_0, y_0], np.int32) * 8], False, 0, 1, cv2.LINE_8, 3)
            d_ = cv2.distanceTransform(one, cv2.DIST_L2, 5) * (20 * R / w)
            c_ = float(half[i_].mean())
            v_ = sstep(c_ + .30, max(c_ - .22, .02), d_) * float(1 - .55 * sstep(.70, 1, u[i_].mean()))
            np.maximum(open_[y_0:y_1, x_0:x_1], v_.astype(np.float32), out=open_[y_0:y_1, x_0:x_1])
        n_ = 46  # hairs that lie across it
        s_ = rng.integers(8, 490, n_)
        d_ = nrm((q[np.minimum(s_ + 6, 499)] - q[np.maximum(s_ - 6, 0)]).astype(float))
        n2 = np.stack([-d_[:, 1], d_[:, 0]], 1) * rng.choice([-1, 1], n_)[:, None]
        l_ = rng.uniform(2.2, 5.0, n_)[:, None] / (20 * R / w) * 8
        over = np.zeros((h, w), np.uint8)
        a_ = q[s_] - n2 * l_ * .5 - d_ * l_ * rng.uniform(-.5, .5, (n_, 1))
        for p0, p1 in zip(np.round(a_).astype(np.int32), np.round(a_ + n2 * l_ + d_ * l_ * rng.uniform(-.6, .6, (n_, 1))).astype(np.int32)):
            cv2.line(over, tuple(int(k) for k in p0), tuple(int(k) for k in p1), 255, 1, cv2.LINE_AA, 3)
        open_ = open_ * (1 - over.astype(np.float32) / 255 * .85)
        far_ = cv2.GaussianBlur(open_, (0, 0), .9 / (20 * R / w))
        return (1 - np.clip(far_ * 1.6, 0, 1)).astype(np.float32), (1 - open_).astype(np.float32)
    noise = sum(k * cv2.resize(rng.normal(size=(int(h * f), int(w * f))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) for k, f in ((.30, 2.2 * R / w), (.42, 12.0 * R / w)))
    return sstep(.6 + 1.2 * g, 2.6 + 4.0 * g, mm).astype(np.float32), sstep(.35 + .6 * g, 1.05 + 1.3 * g, mm + ragged * np.clip(noise, -.8, .8)).astype(np.float32)


def pool_uv(H):
    return FD.pool("scalp").uv[H.unit]


def on_forehead(ch, X):
    """Which hairs (N, M, 3) pass over the forehead below the hairline."""
    e = np.asarray(ch.anchors()["eyes"], float)
    return ((np.abs(X[..., 0]) < .050) & (X[..., 1] > e[1] + .018) & (X[..., 1] < e[1] + .062) & (X[..., 2] > e[2] - .014)).any(1)


def fringe_hairs(ch, X, L):
    """(over, stubs): which hairs make up what hangs over the forehead, and which of them end well above the line the scissors left. Those still growing
    hairs are one in eight; as cards of their own they were pale steps on top of a straight fringe."""
    over, stubs = on_forehead(ch, X), np.zeros(len(X), bool)
    if over.sum() < 40:
        return over, stubs
    far = over & (L > 1.6 * np.median(L[over]))
    if far.sum() < .2 * over.sum():  # a few long hairs from the side cross its edge: they belong to the hair beside the face
        over &= ~far
    n = np.nonzero(over)[0]
    n = n[np.argsort(X[n, -1, 0])]
    y = X[n, -1, 1]
    up = y - median_filter(y, min(41, len(y) | 1), mode="nearest")
    if (np.abs(up) < .004).mean() > .5:
        stubs[n[up > .007]] = True
    return over, stubs


def add_ribbons(ch, H, P, L, i, cut, F, at, slots, tier, budget, B, sets, shade, lot, rng, body, pl, start, sheet=None):
    M = 16 if sheet is None else 36  # on the round head the steps have to be short
    blunt = 1.0 if H.meta.get("hem") else 0.0
    if H.meta.get("tied") is not None and ch["hair.messiness"] < .3 and "messy" not in str(ch["hair.style"]):  # the few hairs that fell out of a neat ponytail: strands show them well, one card of them is a strip of tape on the temple
        out = ~np.asarray(H.meta["tied"], bool)[i] & (np.asarray(L)[i] > .03)
        if 0 < out.mean() < .20:
            i = i[~out]
    P0, L0 = P[i], L[i].astype(np.float64)
    if cut is not None:  # keep only the part up to the tie
        c = cut[i]
        Q = np.empty_like(P0)
        t = np.linspace(0, 1, P0.shape[1])[None] * c[:, None]
        a = np.minimum(t.astype(int), P0.shape[1] - 2)
        f = (t - a)[..., None]
        Q = np.take_along_axis(P0, a[..., None], 1) * (1 - f) + np.take_along_axis(P0, a[..., None] + 1, 1) * f
        P0 = Q.astype(np.float32)
        L0 = np.linalg.norm(np.diff(P0, axis=1), axis=2).sum(1)
    long_ = float(np.percentile(L0, 85))
    turns = long_ / ((H.meta.get("wave") or {}).get("wl", 400) * .001)
    wavy = 1.2 < turns < 9
    if winds(H, long_, turns) and cut is None and "hair" not in H.meta.get("no_ringlets", ()):
        at.light, at.fine = fair(ch), fine_streaks(ch, sets[i])
        return ringlets(H, P0, L0, i, F, at, slots, tier, budget, B, sets, shade, lot, rng, body, sheet)
    curls = not wavy and turns >= 9 and (H.meta.get("wave") or {}).get("r", 0) > 3  # hanging corkscrews: the ribbon runs straight, its picture shows two or three locks with every turn
    extra = (1.6 if wavy else 1.0) * pl.get("finer", 1.0)  # waves want more rows, tight curls live in the picture
    M = {2: 32, 3: 26, 4: 18}[tier] if wavy else M
    M = max(M, 48) if "finer" in pl else M
    X = even_points(P0, L0 * .9999, M)
    over = np.zeros(len(X), bool)
    if cut is None and not curls and long_ > .05:
        over, stubs = fringe_hairs(ch, X, L0)
        if stubs.any():
            i, P0, L0, X, over = i[~stubs], P0[~stubs], L0[~stubs], X[~stubs], over[~stubs]
    most = pl["seg"] + ({2: 9, 3: 5, 4: 2}[tier] * (2 if "finer" in pl else 1) if wavy else 0)
    seg_of = lambda R: np.clip(np.round((2 + 5.0 * np.sqrt(R.L / .25) + 1.6 * R.bend()) * extra), 2, most).astype(int)
    cols = pl["cols"]
    mean_seg = float(np.clip((2 + 5.0 * np.sqrt(np.percentile(L0, 60) / .25) + 1.8) * extra, 2, most))
    loose = pl["loose"] if long_ > .03 else 0
    k = int(np.clip(budget * (1 - loose) / (mean_seg * 2 * (cols - 1)), 8, 1500))
    two = len(np.unique(sets[i])) > 1
    at.fine = fine_streaks(ch, sets[i])
    ex = [1.2 * L0[:, None]] + ([.10 * sets[i][:, None]] if two else [])
    if wavy or curls:  # a ribbon carries one lock: hairs of two locks would cancel each other's waves
        lk, w = np.unique(H.lock[i], return_inverse=True)
        q = X[:, np.round(np.linspace(0, M - 1, 5)).astype(int)].reshape(len(X), -1).astype(np.float64)
        n = np.bincount(w, minlength=len(lk))
        ex.append(1.1 * np.stack([np.bincount(w, q[:, a], len(lk)) for a in range(q.shape[1])], 1)[w] / n[w][:, None])
    ex = np.concatenate(ex, 1)
    if over.sum() >= 40 and (~over).any():  # a fringe is one hair in seventy, but half of what one sees: shared out by numbers it got ten ribbons
        wide_ = (np.histogram(X[over][:, M // 2:, 0].mean(1), bins=np.linspace(-.06, .06, 13))[0] > 5).mean()
        kf = int(min({2: 56, 3: 28, 4: 14}[tier] * (1.7 if "finer" in pl else 1.0) * (.3 + .9 * wide_), over.sum() / 7, k * .4))
        g = np.zeros(len(X), int)
        g[over] = gather(X[over], F, kf, extra=ex[over])
        n_over = g[over].max() + 1
        g[~over] = n_over + gather(X[~over], F, k - kf, extra=ex[~over])
    else:
        g, n_over = gather(X, F, k, extra=ex), 0
    wmax = {2: .017, 3: .021, 4: .028}[tier] * (1.0 if long_ > .08 else .75) * (.62 if curls else 1.0)  # corkscrews hang one by one: a wide card of them is a strip of felt

    def rows_of(R):
        q = seg_of(R)
        tris = (q * 2 * (cols - 1)).sum()
        return np.maximum((q * budget * (1 - loose) / tris).astype(int), 2) if tris > budget * (1 - loose) * 1.05 else q

    ears = None
    tuck_ = bool(H.meta.get("tuck"))
    if tuck_ or H.meta.get("tied") is not None or H.meta.get("from"):  # also hair on its way to a tie: it goes behind the ear, not across it
         # hair behind the ear passes it on the inside, and no card is so wide that it cuts the ear
        F = F.without_ears()
        ears = cKDTree(ch.shape.V[model.base().group("ears")].astype(np.float64))
    R = Ribbons(X, L0, H.order[i], g, F, {2: .0022, 3: .0035, 4: .006}[tier], wmax, pl["width"], rows_of, wavy)
    # how far the hairs of a ribbon end along one line, as scissors leave them: a fringe, a bob
    off = ((X[:, -1] - R.C[R.g, -1]) * R.T[R.g, -1]).sum(1)
    o_ = np.lexsort((off, R.g))
    off = off - off[o_][np.r_[0, np.cumsum(np.bincount(R.g, minlength=R.k))[:-1]] + (.5 * R.n).astype(int)][R.g]
    even = sstep(.55, .80, np.bincount(R.g, np.abs(off) < .004, R.k) / R.n) * sstep(.035, .05, R.L) * (0.0 if curls else 1.0)
    if curls:  # the turns stand out around the middle line
        R.half *= 1 - .45 * sstep(.55, 1.0, np.linspace(0, 1, R.M))[None]
        R.C = R.C + R.up * (float((H.meta.get("wave") or {}).get("r", 6)) * .0008 * sstep(.03, .09, np.linspace(0, 1, R.M)[None] * R.L[:, None]) * sstep(-.004, .006, R.d))[..., None]
    if ears is not None:
        far_ = ears.query(R.C.reshape(-1, 3), workers=4)[0].reshape(R.half.shape)
        R.half = np.minimum(R.half, np.maximum(.75 * far_ - .001, .0030))
        w = sstep(.022, .008, far_)  # flat against the skull there, or it comes through the bowl of the ear
        R.C = R.C - R.up * (np.clip(R.d - .0012, 0, .02) * w)[..., None]
        R.deep = R.deep * (1 - .9 * w)
    if tier > 2 and long_ > .10 and H.meta.get("tied") is None:  # cards along the forehead begin further back, over hair that is already there; their open first centimetre would be a gap in the hairline
        e = np.bincount(g, np.asarray(H.meta["edge"])[i], R.k) / R.n
        part = (O.scalp(ch, 2)[1] or {}).get("part")
        room = np.full(R.k, 9.0) if part is None else np.bincount(g, np.minimum(E.part_distance(part, FD.pool("scalp").h[H.unit[i]]), 9.0), R.k) / R.n
        R.C[:, 0] -= R.T[:, 0] * np.minimum({3: .014, 4: .026}[tier] * sstep(2.4, 1.0, e), np.maximum(room - .5, 0) * .01)[:, None]
    if n_over:
        stack(R, np.arange(n_over), {2: .0006, 3: .0009, 4: .0014}[tier])
    wisps = np.zeros(R.k, bool)
    if H.meta.get("tied") is not None:  # locks that fell out of a ponytail: narrow, thin at the root, open pictures. As wide cards they hang in front of the ear like flags
        wisps = (np.bincount(g, np.asarray(H.meta["tied"], float)[i], R.k) / R.n < .5) & (R.L > .03)
        if (~np.asarray(H.meta["tied"], bool)[i]).mean() > .20:  # half of the hair is worn loose: that is no wisp
            wisps[:] = False
        along_ = np.linspace(0, 1, R.M)[None] * R.L[wisps][:, None]
        R.half[wisps] = np.minimum(R.half[wisps], {2: .0024, 3: .0040, 4: .0056}[tier]) * (.12 + .88 * sstep(0, .035, along_)) * (1 - .55 * sstep(.45, 1, along_ / R.L[wisps][:, None]))
        R.seg = np.where(wisps, np.maximum(R.seg, most), R.seg)  # it bends round the cheek: with few steps that is a kink
    seg = R.seg
    # ---- which picture a ribbon carries: a similar length, but not the one its neighbours have
    cset = np.array([np.bincount(sets[i][g == j]).argmax() if (g == j).any() else 0 for j in range(R.k)]) if two else np.zeros(R.k, int)
    if at.fine:
        cset[cset == 2] = 0
    R.above = np.where(cset == 2, .0008, 0.0)  # a streak lies on the hair from root to tip: diving in and out between dark ribbons it was a row of blots
    used = np.unique(cset)
    look = LAYER if long_ > .09 else [tuple(a + (b - a) * float(sstep(.09, .05, long_)) for a, b in zip(p, q)) for p, q in zip(LAYER, LAYER_SHORT)]
    look = [(a, min(f + {2: 0, 3: .10, 4: .30}[tier], .97), *q) for a, f, *q in look]  # the fewer cards, the less one may see through them
    half = H.meta.get("tied") is not None and float((~np.asarray(H.meta["tied"], bool)[i]).mean()) > .20  # half up: only the lower part of the head hangs down, few cards, so they are closed ones
    look = [(a, min(f + .35 * half, .97), *q) for a, f, *q in look]
    free = [s for s in slots]
    combed = all_tied(H) and any(t.get("kind") == "tie" for t in H.meta.get("ties", []))
    n_loose = (1 if sheet is not None and tier < 4 else 2) if loose and len(free) > 6 else 0
    loose_tiles = [free.pop() for _ in range(n_loose)]
    per = max(len(free) // len(used), 2)
    level = np.digitize(R.order, np.quantile(R.order, [.30, .70])) if R.k > 12 else np.ones(R.k, int)
    if R.k > 12 and long_ > .05:  # what really lies on top gets the light pictures: hair from low on the head is the outside wherever the hair above it has ended
        over, under = over_under(R)
        late = max(int(round(.12 * (R.M - 1))), 1)
        seen = np.quantile(.5 ** over[:, late:], .70, axis=1)  # how open its most visible third lies
        level = np.where(seen < .30, 0, 1)
        top_ = np.nonzero((seen > .80) & (under[:, late:].mean(1) > .9))[0]  # open pictures need hair below them
        level[top_[np.argsort(-R.order[top_])][: int({2: .34, 3: .28, 4: .16}[tier] * (.4 if half else 1) * R.k)]] = 2
    level[wisps] = 2
    if long_ > .16:  # a fringe in front of long hair: closed pictures, open ones are a comb on the forehead
        level[(R.L < .55 * long_) & ~wisps & (level == 2)] = 1
    level[(even > .5) & (R.L < .80 * long_) & ~wisps & (level == 2)] = 1
    tile = np.zeros(R.k, int)
    share = O.tones(ch)["grey"]
    pale = np.bincount(g, lot[i] < share, R.k) / R.n if .02 < share < .98 else np.zeros(R.k)  # white at the temples stays there: a ribbon carries a picture that is as grey as itself
    for q, st in enumerate(used):
        mine = free[q * per:(q + 1) * per]
        places = [max(int(round(len(mine) * f)), 1) for f in (.20, .42)]
        places.append(max(len(mine) - sum(places), 1))
        pos = 0
        for lv in range(3):
            ts = mine[pos:pos + places[lv]] or mine[-1:]
            pos += places[lv]
            m = np.nonzero((level == lv) & (cset == st))[0]
            if not len(m):
                continue
            src = []
            for z, part in enumerate(np.array_split(m[np.argsort(pale[m] if np.ptp(pale[m]) > .25 and len(ts) > 1 else R.L[m] * (1 - .3 * even[m]))], len(ts))):  # one full ribbon of every length class is the model
                part = part if len(part) else m
                part = part[~np.isin(part, src)] if (~np.isin(part, src)).any() else part
                src.append(int(part[np.argmax(R.n[part] * (.8 + .4 * rng.random(len(part))))]))
                ribbon_tile(at, AT.TILES[ts[z]], R, P0, L0, src[-1], i, H, sets, shade, lot, rng, lv, tier, st, blunt, look[lv], curls=curls, on_sheet=sheet is not None or combed, even=float(even[src[-1]]))
            far = np.abs(np.log(R.L[m][:, None] / R.L[src][None])) + 5.0 * np.abs(pale[m][:, None] - pale[src][None]) + 1.5 * np.abs(even[m][:, None] - even[src][None]) + .45 * rng.random((len(m), len(src)))
            tile[m] = np.array(ts[:len(src)])[far.argmin(1)]
    pulled = H.meta.get("tied") is not None
    ties = np.array([t["at"] for t in H.meta.get("ties", []) if t.get("kind") == "tie"])  # none when a hat covers them
    if all_tied(H) and len(ties):
        run = np.linspace(0, 1, R.M)
        way = np.linalg.norm(R.C[:, :, None] - ties[None, None], axis=-1).min(-1).argmin(1) / (R.M - 1) * R.L  # from the root to the tie
        near = np.nonzero(~wisps)[0]
        before = np.array([.020, .032, .045])[level[near]] * (.6 + .8 * rng.random(len(near)))  # one after the other, the upper ones first
        t = np.clip((way[near] - before) / np.maximum(R.L[near], .02), 0, .92)[:, None]
        t = (t + (1 - t) * run[None]) * (R.M - 1)
        a = np.minimum(t.astype(int), R.M - 2)
        for name in ("C", "T", "B", "N", "up", "d", "half", "deep"):
            A = getattr(R, name)
            f = (t - a).reshape(t.shape + (1,) * (A.ndim - 2))
            A[near] = A[near[:, None], a] * (1 - f) + A[near[:, None], a + 1] * f
        R.half[near] *= .20 + .80 * sstep(0, .030, run[None] * (R.L[near] - np.clip(way[near] - before, 0, None))[:, None])
    elif (tuck_ or pulled) and sheet is None:  # combed back from the temple the blunt starts of the cards would show as steps: they begin a finger inside, the cap paints the hairline
        e = np.bincount(g, np.asarray(H.meta["edge"])[i], R.k) / R.n
        near = np.nonzero((e < 3.8) & ((ears.query(R.C[:, 0])[0] < .125) | pulled) & ~wisps)[0]
        t = np.clip(((.016 if pulled else TUCK[0]) - R.back[near]) * sstep(3.8, 2.6, e[near]) / np.maximum(R.L[near], .02), 0, .4)[:, None]
        t = (t + (1 - t) * np.linspace(0, 1, R.M)[None]) * (R.M - 1)
        a = np.minimum(t.astype(int), R.M - 2)
        for name in ("C", "T", "B", "N", "up", "d", "half", "deep"):
            A = getattr(R, name)
            f = (t - a).reshape(t.shape + (1,) * (A.ndim - 2))
            A[near] = A[near[:, None], a] * (1 - f) + A[near[:, None], a + 1] * f
        a, b = (.10, .045) if pulled else TUCK[1:]
        R.half[near] *= a + (1 - a) * sstep(0, b, np.linspace(0, 1, R.M)[None] * R.L[near][:, None])
    ties_ = np.array([t["at"] for t in H.meta.get("ties", []) if t.get("kind") == "tie"])
    if sheet is not None:  # the top of the head is the painted sheet: a card begins a few centimetres before it leaves that sheet
        _, _, _, _, _, _, high, line, uvc = sheet
        c_ = S.chart(BL.body(ch).h(R.C.reshape(-1, 3)))
        dist_, near_ = cKDTree(uvc).query(c_, k=4, workers=4)
        w_ = 1 / (dist_ + .05)
        hs = ((high[near_] * w_).sum(1) / w_.sum(1)).reshape(R.d.shape)
        on = (S.inside_distance(line, c_).reshape(R.d.shape) > 2.3) & (R.d < hs + .0045)
        leave = np.where(on.all(1), R.M - 1, np.argmin(on, axis=1)) / (R.M - 1) * R.L
        lap = np.array([.018, .045, .060])[level] * {2: 1.0, 3: 1.15, 4: 1.3}[tier] * (.55 + 1.1 * rng.random(R.k))
        part = (O.scalp(ch, 2)[1] or {}).get("part")
        room = np.full(R.k, 9.0) if part is None else np.bincount(g, np.minimum(E.part_distance(part, FD.pool("scalp").h[H.unit[i]]), 9.0), R.k) / R.n
        R.hs = hs
        t = np.clip((leave - lap) / np.maximum(R.L, .02), 0, .85)
        if len(ties_) and H.meta.get("tied") is not None:  # what goes to the tie comes out of the sheet just before it
            way = np.linalg.norm(R.C[:, :, None] - ties_[None, None], axis=-1).min(-1).argmin(1) / (R.M - 1) * R.L
            leave = np.where(np.bincount(g, np.asarray(H.meta["tied"], float)[i], R.k) / R.n > .5, way, leave)
            t = np.clip((leave - lap) / np.maximum(R.L, .02), 0, .85)
        room[R.L < .55 * long_] = 9.0  # a fringe comes from both sides of the parting
        front_ = np.nonzero(leave < lap)[0]
        earlier(R, front_, np.clip(np.minimum((lap - leave)[front_], (room[front_] - .25) * .01), .0005, .045), F)
        later(R, np.arange(R.k), t)
        run = np.linspace(0, 1, R.M)[None] * (R.L * (1 - t))[:, None]
        R.half *= .22 + .78 * sstep(0, .045, run)
        low_ = sstep(.055, .010, run)
        R.C = R.C - R.up * (np.clip(R.d - R.hs - .0004, 0, .016) * low_)[..., None]
        R.deep, R.arch = R.deep * (1 - low_), 1 - .92 * low_  # its first centimetres lie flat on the sheet: any step there throws a shadow and looks like a roof tile
    elif long_ > .03 and not (tuck_ or pulled):  # a lock leaves the scalp as a narrow strand and opens on its way: no straight upper edge
        run = np.linspace(0, 1, R.M)[None] * R.L[:, None]
        R.half *= .42 + .58 * sstep(0, 1, run / np.minimum(.030, .35 * R.L + 1e-4)[:, None])
        if long_ > .09:
            R.C = R.C - R.up * np.clip(R.d - .0010 - .13 * run - .1 * sstep(.030, .080, run), 0, .015)[..., None]  # and lies down there, or the crown is a row of little tufts
    if sheet is not None:
        over_sheet(R, seg, F)
    if n_over:  # once more: their beginnings were pressed down on the sheet
        stack(R, np.arange(n_over), {2: .0006, 3: .0009, 4: .0014}[tier])
    ribbon_mesh(B, at, R, seg, cols, tile, rng, body, pl, level)
    used_tris = int((seg * 2 * (cols - 1)).sum())
    # ---- loose hairs
    if n_loose and sheet is not None:
        used_tris += strays(H, F, at, AT.TILES[loose_tiles[0]], B, sheet, shade, lot, rng, body, tier, share)  # a white hair among dark ones would be as wide as its strip, a worm on the head: only where most of the hair is white
    elif n_loose:
        fl = np.nonzero((H.kind == 2) & (H.L > max(.012, .45 * long_)))[0]  # short new hairs would stand up as a tuft on so few cards
        if len(fl) > 60:
            Xf, Lf = even_points(H.P[fl], H.L[fl] * .9999, M), H.L[fl].astype(np.float64)
            kf = int(np.clip(budget * loose / (5 * 2), 6, 160))
            gf = gather(Xf, F, kf, extra=(1.5 * Lf)[:, None], flat=1.0)
            Rf = Ribbons(Xf, Lf, H.order[fl], gf, F, .006, .022, 1.2, lambda R: np.clip(np.round(2 + 4 * np.sqrt(R.L / .25)), 2, 6).astype(int))
            sf = Rf.seg
            o = np.argsort(Rf.L)
            tf = np.zeros(Rf.k, int)
            for z, part in enumerate(np.array_split(o, n_loose)):
                if len(part):
                    tf[part] = loose_tiles[z]
                    loose_tile(at, AT.TILES[loose_tiles[z]], Rf, H.P[fl], Lf, part[np.argsort(-Rf.n[part])][:4], fl, H, shade, lot, rng, tier)
            ribbon_mesh(B, at, Rf, sf, 2, tf, rng, body, pl, np.full(Rf.k, 2))
            used_tris += int((sf * 2).sum())
    return used_tris


def fair(ch):
    """0 dark hair .. 1 fair or white hair."""
    from . import shade

    return float(np.clip((np.dot(np.asarray(shade(ch), float).reshape(-1)[:3], [.2126, .7152, .0722]) - .06) / .22, 0, 1))


def fine_streaks(ch, sets):
    """Share of the hairs that fine highlights colour, 0 for every other kind of streak. They lie among the others in every ribbon: whole ribbons in another colour are stripes, not highlights."""
    return float(np.mean(sets == 2)) if ch["hair.streaks"] > 0 and ch["hair.streak_style"] == "fine" else 0.0


def winds(H, long_, turns):
    """Round curls that hang: long curls, big curls, any long loose cut on curly hair."""
    w = H.meta.get("wave") or {}
    return H.meta.get("tied") is None and not H.meta.get("tubes") and long_ > .09 and turns > 2.6 and w.get("r", 0) >= 4 and w.get("wl", 400) <= 72 and w.get("flat", 0) >= .85


def ringlets(H, P0, L0, i, F, at, slots, tier, budget, B, sets, shade, lot, rng, body, sheet=None):
    """Corkscrew curls. Every lock is a ribbon wound round its own middle line, so it is a curl from all sides; as flat cards with curls painted on them, curly hair was a head of wet straps.
    Below the outer ones lie a few flat closed cards, so that no skin shows between the curls."""
    w = H.meta["wave"]
    big = {2: 1.0, 3: 1.30, 4: 1.75}[tier]  # fewer and thicker curls where triangles are few
    wl, r0 = max(w["wl"] * .001, .026) * 1.70 * big, min(w["r"] * .00104, .0130) * {2: 1.0, 3: 1.18, 4: 1.30}[tier]  # longer turns than the strands have: with flat ones the ribbons lie across the curl and look like wicker
    per, M = {2: 11, 3: 7, 4: 6}[tier], 40
    X = even_points(P0, L0 * .9999, M).astype(np.float64)
    X = smooth_axis(X, float(np.clip(.60 * w["wl"] * .001 / (np.median(L0) / (M - 1)), .5, 9)))
    Lc = np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1)
    turns = float(np.median(Lc)) / wl
    k = int(np.clip(budget * 1.25 / (2 * per * max(turns, 2)), 24, 900))
    R = Ribbons(X, Lc, H.order[i], gather(X.astype(np.float32), F, k, extra=1.3 * Lc[:, None]), F, .009, .009, 1.0)
    over = over_under(R)[0]
    seen = (.5 ** over[:, R.M // 5:]).mean(1)
    R.hs = np.zeros(R.d.shape)
    if sheet is not None:  # the painted top of the head is as high as the hair: the curls lie on it, not in it
        c_ = S.chart(F.h(R.C.reshape(-1, 3)))
        dist_, near_ = cKDTree(sheet[8]).query(c_, k=4, workers=4)
        w_ = 1 / (dist_ + .05)
        R.hs = np.where(dist_[:, 0] < 1.5, (sheet[6][near_] * w_).sum(1) / w_.sum(1), 0).reshape(R.d.shape)
    n_rows = np.clip(np.round(R.L / wl * per), 5, {2: 110, 3: 60, 4: 34}[tier]).astype(int)
    flat = seen < np.quantile(seen, .30)  # what lies below the others stays flat and closed
    rank = np.nonzero(~flat)[0][np.argsort(-seen[~flat])]
    fits = np.cumsum(2 * n_rows[rank]) < budget - flat.sum() * 2 * 6
    flat[rank[~fits]] = True
    # ---- pictures: three or more of the outside, one closed one, for every colour
    main = np.where(sets[i] == 2, 0, sets[i]) if getattr(at, "fine", 0) else sets[i]
    used = np.unique(main)
    cset = np.array([np.bincount(main[R.g == j]).argmax() if (R.g == j).any() else used[0] for j in range(R.k)])
    free, tile = [slots.pop() for _ in range(min(len(slots), max(5, 3 * len(used))))], np.zeros(R.k, int)
    for z, st in enumerate(used):
        ts = free[z::len(used)]
        who = i[main == st]
        for q, t in enumerate(ts):
            curl_tile(at, AT.TILES[t], q == 0, st, shade, lot, who[rng.integers(0, len(who), 700)], rng, tier, (2 * np.pi * r0) ** 2 + wl ** 2, wl, float(np.median(Lc)))
        m = cset == st
        tile[m & flat] = ts[0]
        tile[m & ~flat] = np.array(ts[1:] or ts)[rng.integers(0, max(len(ts) - 1, 1), int((m & ~flat).sum()))]
    # ---- the flat ones
    f = np.nonzero(flat)[0]
    if len(f):
        r = split_points(M, 6)
        x = np.array([-1.0, 1.0])[None, None, :, None]
        c = R.C[f][:, r] - R.up[f][:, r] * (.30 * np.clip(R.d[f][:, r] - .002, 0, .02))[..., None]
        h = (.013 * big * (.35 + .65 * sstep(0, .25, np.linspace(0, 1, 7))) * (1 - .45 * sstep(.7, 1, np.linspace(0, 1, 7))))[None, :, None, None]
        V = c[:, :, None] + x * h * R.B[f][:, r][:, :, None]
        V = body.clear(V.reshape(-1, 3), np.full(V.size // 3, .0015), .012).reshape(V.shape) if len(V) else V
        a = rng.choice([-1.0, 1.0], len(f))[:, None, None] * x[..., 0] * .5 + .5
        s = np.broadcast_to((r / (M - 1))[None, :, None] * .97 + .01, V.shape[:3])
        uv = np.empty(V.shape[:3] + (2,))
        for t in np.unique(tile[f]):
            m = tile[f] == t
            uv[m] = at.uv(AT.TILES[t], np.broadcast_to(a, V.shape[:3])[m], s[m])
        B.grid(V, uv, np.broadcast_to(R.up[f][:, r][:, :, None], V.shape))
    # ---- the curls
    start, ramp = w.get("start", 10) * .001, max(w.get("ramp", 50) * .001 * .7, .02)
    for n in np.unique(n_rows[~flat]):
        j = np.nonzero(~flat & (n_rows == n))[0]
        m = len(j)
        u = np.linspace(0, 1, n + 1)[None]
        pos = u * (M - 1)
        a = np.minimum(pos.astype(int), M - 2)
        q = (pos - a)[..., None]
        ip = lambda A: A[j[:, None], a] * (1 - (q if A.ndim > 2 else q[..., 0])) + A[j[:, None], a + 1] * (q if A.ndim > 2 else q[..., 0])
        c, up, d, hs = ip(R.C), nrm(ip(R.up)), ip(R.d), ip(R.hs)
        s = u * R.L[j][:, None]
        T = nrm(np.gradient(c, axis=1) + 1e-12)
        up = nrm(up - (up * T).sum(-1, keepdims=True) * T + 1e-9)
        side = np.cross(up, T)
        rj, wj = r0 * rng.uniform(.62, 1.22, (m, 1)), wl * rng.uniform(.80, 1.30, (m, 1))
        slow = lambda f_, k_: 1 + k_ * np.sin(2 * np.pi * (rng.random((m, 1)) + u * f_ * rng.uniform(.6, 1.4, (m, 1))))
        begin = start * .5 + wl * rng.uniform(0, .30, (m, 1))
        wound = sstep(begin, begin + np.clip({2: .24, 3: .28, 4: .42}[tier] * R.L[j], ramp, {2: .085, 3: .10, 4: .15}[tier])[:, None], s)  # at the roots the lock lies flat on the head, then it begins to wind: curls that start at once stand off the crown like shavings
        grow = .10 + .90 * wound
        r = rj * grow * (1 - .30 * sstep(.72, 1, u)) * slow(2.2, .22)
        way = np.concatenate([np.zeros((m, 1)), np.cumsum(.5 * (wound[:, 1:] + wound[:, :-1]) * np.diff(s, axis=1), 1)], 1)
        turn_ = rng.normal(0, .35, (m, 1)) + rng.choice([-1.0, 1.0], (m, 1)) * 2 * np.pi * (way / wj + .16 * slow(1.6, 1.0) * wound)
        e = np.cos(turn_)[..., None] * up + np.sin(turn_)[..., None] * side
        c = c + up * (np.clip(.85 * r + .0015 - d, 0, .02) * (d < .05))[..., None]
        c = c + up * (np.clip(hs + .45 * r + .0004 - np.maximum(d, .85 * r + .0015), 0, .016) * (d < .05) * sstep(.004, .03, s))[..., None]
        p = c + e * r[..., None]
        tau = nrm(np.gradient(p, axis=1) + 1e-12)
        wide = nrm(np.cross(e, tau) + 1e-12)
        tip_ = np.radians(28) * (slow(1.8, 1.0) - 1) * wound + np.radians(rng.normal(0, 11, (m, 1)))  # no lock lies on a cylinder all the way: it rolls over its edge here and there
        wide = nrm(wide * np.cos(tip_)[..., None] + np.cross(tau, wide) * np.sin(tip_)[..., None])
        slope = wj / np.sqrt(wj ** 2 + (2 * np.pi * r) ** 2)  # how far apart two turns lie across the ribbon
        h = (.0085 * big * (1 - grow) + np.minimum(.34 * wj * np.sqrt(1 - np.minimum(slope, .98) ** 2), .0155 * big) * grow) * (.40 + .60 * sstep(0, .02, s)) * (1 - .62 * sstep(.86, 1, u))
        V = p[:, :, None] + wide[:, :, None] * h[..., None, None] * np.array([-1.0, 1.0])[None, None, :, None]
        X_, near = V.reshape(-1, 3), np.repeat((d < .035)[..., None], 2, 2).ravel()
        X_[near] = body.clear(X_[near], np.full(int(near.sum()), .0012), .012)
        N = nrm(.62 * e + .55 * up)
        a = np.where(rng.random((m, 1, 1)) < .5, 1, -1) * np.array([-1.0, 1.0])[None, None] * .5 + .5
        a, sv = np.broadcast_to(a, V.shape[:3]), np.broadcast_to(u[..., None] * .975 + .008, V.shape[:3])
        uv = np.empty(V.shape[:3] + (2,))
        for t in np.unique(tile[j]):
            k_ = tile[j] == t
            uv[k_] = at.uv(AT.TILES[t], a[k_], sv[k_])
        B.grid(X_.reshape(V.shape), uv, np.broadcast_to(N[:, :, None], V.shape))
    return int(flat.sum() * 12 + 2 * n_rows[~flat].sum())


def curl_tile(at, rect, closed, st, shade, lot, who, rng, tier, turn2, wl, length):
    """The picture of one wound lock: hairs that run side by side in a few flat strands, which end one after the other."""
    light = getattr(at, "light", 0.0)  # light goes through fair hair, the grooves between its strands are not dark: with dark ones blond curls looked like noodles
    x0, _, x1, _ = at.px(rect)
    wpx = x1 - x0
    wide = .88 * wl * .8 * 1000  # millimetres
    thick = max(.085 / wide * wpx, {2: 1.0, 3: 1.05, 4: 1.15}[tier])
    n = int(np.clip((2.2 if closed else 1.25) * wpx / thick, 12, 700))
    kc, K_ = {2: 9, 3: 6, 4: 4}[tier], 26
    v = np.linspace(0, 1, K_)[None]
    c = np.sort(rng.uniform(-.86, .86, kc)) * .5 + np.linspace(-.80, .80, kc) * .5
    k = rng.integers(0, kc, n)
    sp = ((.30 if closed else .20) * 5 / kc * rng.uniform(.55, 1.6, kc))[k][:, None]
    a = np.clip(rng.normal(0, .5, n), -1.1, 1.1)[:, None]
    phase = rng.random((kc, 1))
    line = c[:, None] + .11 * np.sin(2 * np.pi * (phase + v * rng.uniform(1.0, 2.6, (kc, 1))))
    line = line * (1 - .45 * sstep(.80, 1.0, v))
    x = line[k] + a * sp * (1 - .55 * sstep(.62, 1.0, v)) + .018 * np.sin(2 * np.pi * (rng.random((n, 1)) + v * rng.uniform(2, 5, (n, 1))))
    x = np.sign(x) * np.where(np.abs(x) > .80, .80 + .17 * np.tanh((np.abs(x) - .80) / .17), np.abs(x))
    stop = (1 - (.05 if closed else .20) * rng.permutation(np.linspace(0, 1, kc)))[k] * (1 - .14 * rng.random(n) ** 1.6)
    y = .03 * rng.random((n, 1)) + v * stop[:, None] * .97
    dome = np.sqrt(np.clip(1 - (a / 1.15) ** 2, 0, 1))
    z = (.10 + .42 * rng.random((n, 1)) if closed else .26 + .42 * dome * np.ones_like(v) + .18 * (rng.permutation(kc) / max(kc - 1, 1))[k][:, None] + .12 * rng.random((n, 1)))
    tone = rng.permutation(np.linspace(-1, 1, kc))[k]
    q = who[rng.integers(0, len(who), n)]
    sh = np.clip(.5 + .16 * rng.normal() + .6 * (shade[q] - .5) + .16 * (1 - .5 * light) * tone + .14 * rng.normal(size=n), 0, 1)
    w_ = np.full(x.shape, thick / wpx) * np.where(rng.random(n) < .4, .6, 1)[:, None] * (1 - .5 * sstep(.8, 1, v))
    at.draw(rect, x * .5 + .5, y, np.broadcast_to(z, x.shape), w_, sh, lot[q], y * length * 1000, y, int(st) if st or not getattr(at, "fine", 0) else np.where(rng.random(kc)[k] < at.fine, 2, 0), fill=.95 if closed else .28, blur=9.0, thick=thick * .62, dark=min({2: .50, 3: .60, 4: .75}[tier] + .32 * light, .92), start=.26)


def strays(H, F, at, rect, B, sheet, shade, lot, rng, body, tier, grey=0.0):
    """Single hairs a little above the others: they break the outline of a head of hair. Each is a narrow strip with one or two hairs on it."""
    i = np.nonzero((H.kind == 2) & (H.L > .030))[0]
    n, seg = {2: (240, 7), 3: (90, 5)}[tier]
    if len(i) < 12:
        return 0
    i = i[rng.permutation(len(i))[:n]]
    n, M = len(i), 24
    L = np.minimum(H.L[i], rng.uniform(.05, .17, len(i)))
    X = even_points(H.P[i], np.minimum(H.L[i] * .9999, L + .04), M).astype(np.float64)
    a = rng.uniform(.05, .22, n)[:, None]  # their first piece lies under the others
    t = (a + (1 - a) * np.linspace(0, 1, seg + 1)[None]) * (M - 1)
    k = np.minimum(t.astype(int), M - 2)
    row = np.arange(n)[:, None]
    X = X[row, k] * (1 - (t - k))[..., None] + X[row, k + 1] * (t - k)[..., None]
    _, _, _, _, _, _, high, line, uvc = sheet
    d, up = F.sdf(X.reshape(-1, 3))
    d, up = d.reshape(n, seg + 1), nrm(up.reshape(n, seg + 1, 3))
    near = cKDTree(uvc).query(S.chart(F.h(X.reshape(-1, 3))), workers=4)
    hs = np.where(near[0] < 1.2, high[near[1]], 0).reshape(d.shape)
    s = np.linspace(0, 1, seg + 1)[None]
    off = hs - .0012 + (.0022 + .0065 * rng.random((n, 1)) ** 1.5) * np.sin(np.pi * (.08 + .74 * s)) * (d < .04)
    X = X + up * np.maximum(off - d, 0)[..., None]
    T = nrm(np.gradient(X, axis=1) + 1e-12)
    side = nrm(np.cross(up, T) + rng.normal(0, .55, (n, 1, 3)) * 1.0)
    side = nrm(side - (side * T).sum(-1, keepdims=True) * T)
    w = {2: .0016, 3: .0022}[tier]
    V = X[:, :, None] + side[:, :, None] * np.array([-w, w])[None, None, :, None]
    # the picture: eight columns with a hair or two in each
    C_ = 8
    m = 2 * C_
    y = np.linspace(0, 1, 20)[None]
    x = (np.repeat(np.arange(C_), 2)[:, None] + .5 + rng.uniform(-.26, .26, (m, 1)) + .12 * np.sin(2 * np.pi * (rng.random((m, 1)) + y * rng.uniform(.4, 1.3, (m, 1))))) / C_
    x0, _, x1, _ = at.px(rect)
    stop = np.where(np.arange(m) % 2 == 0, 1.0, rng.uniform(.35, .8, m))[:, None]
    q = i[rng.integers(0, n, m)]
    at.draw(rect, x, y * stop, np.full(x.shape, .80), np.full(x.shape, {2: 1.5, 3: 1.5}[tier] / (x1 - x0)) * (1 - .45 * y), shade[q], lot[q] if grey > .5 else np.maximum(lot[q], .97), y * 90, y * .8, 0, thick=.9)
    c = rng.integers(0, C_, n)[:, None, None]
    uv = at.uv(rect, np.broadcast_to((c + np.array([.04, .96])[None, None]) / C_, V.shape[:3]), np.broadcast_to(s[..., None], V.shape[:3]))
    B.grid(V, uv, np.broadcast_to(up[:, :, None], V.shape))
    return n * seg * 2


# how a picture of the inner, middle and outer layer looks: hairs side by side, dark filling, lowest and highest point, share of open ends
LAYER_SHORT = ((2.2, .60, .02, .55, .36), (1.8, .30, .16, .82, .42), (1.3, .0, .34, 1.0, .48))
LAYER = ((2.4, .97, .22, .72, .16), (1.9, .62, .24, .90, .26), (1.35, .0, .36, 1.0, .34))


def ribbon_tile(at, rect, R, P, L, j, i, H, sets, shade, lot, rng, lv, tier, st, blunt=0.0, layer=None, calm=0.0, curls=False, on_sheet=False, even=0.0):
    """Draws one ribbon with its own locks: every hair of it becomes a few close neighbours, locks get rounded, narrow toward their ends and stop at different lengths.
    even: 1 where all hairs were cut along one line. They end there side by side; pinched and of different lengths, a straight fringe was a comb."""
    blunt = max(blunt, even)
    dense, fill, low, high, open_ = layer or LAYER[lv]
    m = np.nonzero(R.g == j)[0]
    if curls:  # only its strongest locks, spread over the whole picture; hairs of many locks would fill each other's gaps and look like felt
        lk, n_ = np.unique(H.lock[i[m]], return_counts=True)
        m = m[np.isin(H.lock[i[m]], lk[np.argsort(-n_)[:1 if lv else 2]])]
    x, v, d = R.local(P, L, m, j)
    v = v * (1 - even) + np.linspace(0, 1, v.shape[1])[None] * even
    if curls:
        lo_, hi_ = np.quantile(x, [.03, .97])
        x = (x - .5 * (lo_ + hi_)) / max(.5 * (hi_ - lo_), .2) * .84
    x0, y0, x1, y1 = at.px(rect)
    wpx, w = x1 - x0, 2 * float(R.half[j].mean())
    hair = 2 * float(np.median(H.R[i].max(1))) / w * wpx  # one hair in pixels
    thick = max(hair * (1.10 if tier == 2 else 1.3), {2: .95, 3: 1.0, 4: 1.1}[tier])
    n = int(np.clip(dense * (.75 if curls else 1) * wpx / thick, 6, 900))
    N, M = x.shape
    # ---- locks: neighbours that end together
    c = np.clip(np.round(np.array([.4, .7, .95]) * (M - 1)).astype(int), 0, M - 1)
    key = x[:, c] * [.6, 1.0, 1.2]
    kc = int(np.clip(round(w * 1000 / {2: 5.0, 3: 6.0, 4: 7.5}[tier]), 2, 8))
    kc = min(kc, max(N // 4, 1))
    kc = min(2 if lv else 3, N) if curls else kc
    cen = key[np.argsort(key[:, 1])[np.linspace(0, N - 1, 2 * kc + 1).astype(int)[1::2]]]
    for _ in range(6):
        own = ((key[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
        for q in range(kc):
            if (own == q).any():
                cen[q] = key[own == q].mean(0)
    line = np.stack([x[own == q].mean(0) if (own == q).any() else np.zeros(M) for q in range(kc)])
    order = rng.permutation(kc) / max(kc - 1, 1)  # which lock lies on top
    tone = rng.permutation(np.linspace(-1, 1, kc)) if kc > 1 else np.zeros(1)
    stop = 1 - open_ * rng.permutation(np.linspace(0, 1, kc) ** 1.3) * (1 - .72 * blunt - .24 * even)
    thin_ = float(sstep(.07, .13, L[m].mean())) * (1 - blunt)
    # ---- more hairs next to the real ones
    q = rng.permutation(N)[:n] if N >= n else np.r_[np.arange(N), rng.integers(0, N, n - N)]
    copy = np.arange(len(q)) >= min(N, n)
    k = own[q]
    if curls:  # a few ropes of hairs that turn together, not many that cross each other
        lead = rng.permutation(N)[:kc]
        k = rng.integers(0, kc, len(q))
        q = lead[k]
        copy = np.arange(len(q)) >= kc
        line = x[lead]
    t = np.linspace(0, 1, M)[None]
    mm = 2.0 / (w * 1000)  # a millimetre across the tile
    near = np.where(copy, rng.normal(0, .55 + .02 * w * 1000, len(q)), 0)[:, None] * mm * (1 - .35 * t)
    wob = np.where(copy, rng.normal(0, .35, len(q)), 0)[:, None] * mm * np.sin(2 * np.pi * (rng.random((len(q), 1)) + t * rng.uniform(.6, 2.2, (len(q), 1))))
    X = x[q] + near + wob * (1 - calm)
    own_line = line[k]
    r = X - own_line
    r = r * (1 - calm) + r.mean(1, keepdims=True) * calm  # calm: hairs of a lock run side by side; many crossing ones look like a net
    if curls:
        X = x[q] + near * 2.0 * (1 - .35 * t)
    else:
        X = own_line + r * (1 - (.52 - .14 * thin_) * (1 - .75 * even) * sstep(.25, 1.0, v[q]))
        X = X * (1 - .16 * (1 - even) * sstep(.6, 1.0, v[q]))
    a = np.abs(X)
    X = np.sign(X) * np.where(a > .78, .78 + .19 * np.tanh((a - .78) / .19), a)  # nothing runs along the border
    # ---- ends and beginnings
    thin = float(sstep(.07, .13, L[m].mean())) * (1 - blunt)  # long hair that was not cut blunt: its hairs end one after the other over a third of the card, or the ends are strips of paper
    end = stop[k] * (1 - (.30 - .20 * blunt - .06 * even + .16 * thin) * rng.random(len(q)) ** (2.4 - 1.2 * thin - .9 * even))
    root = (R.root[m] - R.back[j]) / max(R.Lmax[j] - R.back[j], 1e-4)
    begin = np.clip(root[q] + np.where(copy, .010 * rng.normal(size=len(q)), 0), .0, .45)
    if L[m].mean() > (.03 if tier == 2 else .12):  # hairs of a wide card begin one after the other; all at once the starts of the cards look like roof tiles
        begin = np.minimum(begin + {2: .040, 3: .045, 4: .075}[tier] * rng.random(len(q)) ** 1.4, .45)
    ease = min(.030 / max(float(R.L[j]), .05), .30) if on_sheet else 0.0  # share of the picture in which its hairs begin
    if on_sheet:
        begin = np.minimum(ease * rng.random(len(q)) ** .8, .45)
    V = np.minimum(v[q], 1.0) * end[:, None]
    V = begin[:, None] + (1 - begin[:, None]) * V
    # ---- height: locks are round, hairs inside them mixed
    rad = np.array([np.sqrt(np.mean((x[own == q_] - line[q_]) ** 2)) * 1.9 + 1e-3 if (own == q_).any() else 1.0 for q_ in range(kc)])
    dome = np.sqrt(np.clip(1 - (r / rad[k][:, None]) ** 2, 0, 1))
    Z = .40 * dome + .30 * order[k][:, None] + .16 * np.clip(.5 + .5 * d[q], 0, 1) + .14 * rng.random((len(q), 1))
    if curls:  # the near side of every turn is light, the far side lies in its shade
        z_ = d[q] - d[q].mean(1, keepdims=True)
        z_ = z_ / (np.abs(z_).max(1, keepdims=True) * .8 + 1e-6)
        Z = np.clip(.52 + .46 * z_, 0, 1) * (.72 + .28 * order[k][:, None]) + .06 * rng.random((len(q), 1))
    if on_sheet:
        low, high = (a_ + (b_ - a_) * sstep(ease * 1.7, ease * .5, V) for a_, b_ in ((low, .30), (high, .98)))
    Z = low + (high - low) * np.clip(Z, 0, 1)
    g = i[m[q]]
    fine = np.where(rng.random(len(q)) < .5, .55, 1.0)
    wide = np.full(X.shape, thick / wpx) * (1 - (.6 - .3 * even) * sstep(.70, 1.0, t)) * np.where(copy, fine, 1)[:, None]
    sh = np.clip(.5 + .62 * (shade[g] - .5) + .20 * tone[k] + np.where(copy, .16 * rng.normal(size=len(g)), 0), 0, 1)
    lt = np.where(copy & (rng.random(len(g)) < .6), rng.random(len(g)) * .999, lot[g])
    which = st if st or not getattr(at, "fine", 0) else np.where(rng.random(61)[(np.floor((X.mean(1) * .5 + .5) * 9).astype(int) + 7 * k) % 61] < at.fine, 2, 0)
    # no dark filling where a lock begins: its single hairs run over what lies below, else every card starts with a dark ragged edge
    run_ = np.linspace(0, 1, y1 - y0)
    hole = np.repeat(((sstep(.02, min(.030 / max(float(R.L[j]), .03), .35) + .02, run_) if not on_sheet else sstep(ease * .45, ease * 1.25, run_)) * (1 - .90 * thin_ * sstep(.58, .88, run_)) * 1.0)[:, None], x1 - x0, 1).astype(np.float32) if L[m].mean() > .02 else None
    at.draw(rect, X * .5 + .5, V, Z, wide, sh, lt, t * L[m[q]][:, None] * 1000, t, which, fill=fill, blur=9.0, thick=thick * .62, dark={2: .55, 3: .66, 4: .80}[tier], start=.32 if lv == 2 else .24, hole=hole)


def loose_tile(at, rect, R, P, L, who, i, H, shade, lot, rng, tier):
    """A few single hairs."""
    a, s, src = [], [], []
    for j in who:
        m = np.nonzero(R.g == j)[0]
        x, v, _ = R.local(P, L, m, j)
        a.append(x)
        s.append(v)
        src.append(m)
    x, v, m = np.concatenate(a), np.concatenate(s), np.concatenate(src)
    x0, _, x1, _ = at.px(rect)
    thick = max(2 * float(np.median(H.R[i].max(1))) / (2 * float(np.mean(R.half[who]))) * (x1 - x0) * 1.2, {2: .9, 3: 1.0, 4: 1.1}[tier])
    q = rng.permutation(len(x))[:int(np.clip(.10 * (x1 - x0) / thick, 6, 60))]
    t = np.linspace(0, 1, x.shape[1])[None]
    at.draw(rect, np.clip(x[q], -.97, .97) * .5 + .5, v[q], np.full(x[q].shape, .8), np.full(x[q].shape, thick / (x1 - x0)) * (1 - .5 * sstep(.6, 1, t)), shade[i[m[q]]], lot[i[m[q]]], t * L[m[q]][:, None] * 1000, t, 0, thick=thick * .6)


def ribbon_mesh(B, at, R, seg, cols, tile, rng, body, pl, level):
    """Rows of vertices along each ribbon, a curved cross section when there are three columns. Returns the ribbon of every new vertex."""
    M = R.M
    who = []
    over = .03
    for n in np.unique(seg):
        j = np.nonzero(seg == n)[0]
        r = np.tile(split_points(M, n), (len(j), 1)) if getattr(R, "hs", None) is None else row_samples(R, n, j)
        J = j[:, None]
        Cc, Bb, Nn, up, h = R.C[J, r], R.B[J, r], R.N[J, r], R.up[J, r], R.half[J, r]
        x = np.linspace(-1, 1, cols)
        arch = .24 * (1 - x ** 2) if cols > 2 else np.zeros(cols)
        lift = (np.where(level[j] == 2, .0010, np.where(level[j] == 0, -.0006, 0)) + (0 if getattr(R, "above", None) is None else R.above[j]))[:, None]
        V = Cc[:, :, None] + (h[..., None] * x)[..., None] * Bb[:, :, None] + ((h[..., None] * arch * (1.0 if getattr(R, "arch", None) is None else R.arch[J, r][..., None])) + lift[..., None] + (.15 + .30 * (level[j] == 2))[:, None, None] * R.deep[J, r][..., None])[..., None] * Nn[:, :, None]
        sh = V.shape
        near = R.d[J, r] < .035
        X = V.reshape(-1, 3)
        w = np.nonzero(np.repeat(near[..., None], cols, 2).ravel())[0]
        root = np.minimum(np.arange(r.shape[1]), 1)[None, :, None]
        clear = np.broadcast_to(pl["clear"] * (.7 + 1.0 * root) + .0012 * (level[j][:, None, None] / 2), sh[:3]).ravel()
        X[w] = body.clear(X[w], clear[w], .012)
        a = np.where(rng.random(len(j)) < .5, 1, -1)[:, None, None] * x[None, None] * .5 + .5
        s = np.broadcast_to((r / (M - 1))[..., None], sh[:3]) * (1 - over) + over * .3
        uv = np.empty(sh[:3] + (2,))
        for t in np.unique(tile[j]):
            m = tile[j] == t
            uv[m] = at.uv(AT.TILES[t], np.broadcast_to(a[m], (m.sum(),) + sh[1:3]), s[m])
        tilt = .34 if cols > 2 else .26
        N = nrm(.22 * Nn[:, :, None] + .78 * up[:, :, None] + tilt * x[None, None, :, None] * Bb[:, :, None])
        B.grid(X.reshape(sh), uv, N)
        who.append(np.repeat(j, sh[1] * sh[2]))
    return np.concatenate(who)


def plaits(H, tubes, tube, start):
    """A thick braid as what it is, three strands that cross: as one tube with a drawing on it, it was a sausage. Returns the strands as tubes and whose hair is whose."""
    out, who = [], np.full(len(tube), -1)
    for j, t in enumerate(tubes):
        m = np.nonzero(tube == j)[0]
        Q = H.P[m][:, start:][:, ::5].astype(np.float64)
        d = np.stack([cKDTree(q["C"]).query(Q.reshape(-1, 3), workers=4)[0].reshape(Q.shape[:2]).mean(1) for q in t["strands"]])
        who[m] = len(out) + d.argmin(0)
        out += [dict(q, kind="strand", whole=t) for q in t["strands"]]
    return out, who


def add_tubes(H, tubes, tube, start, at, slots, tier, budget, B, sets, shade, lot, rng, body, pl):
    """Braids, twists and locs as round tubes; the crossing strands are in the texture."""
    ns = {2: 12, 3: 9, 4: 6}[tier] if tubes[0].get("kind") == "bun" else {2: 7, 3: 5, 4: 4}[tier]
    ln = np.array([np.linalg.norm(np.diff(t["C"], axis=0), axis=1).sum() for t in tubes])
    rad = np.array([float(np.median(t["r"])) for t in tubes])
    keep = np.nonzero((np.bincount(tube[tube >= 0], minlength=len(tubes)) > 8) & (ln > .008))[0]
    if not len(keep):
        return 0
    plait, coil = "whole" in tubes[0], tubes[0].get("kind") == "bun"
    rows = lambda i: np.clip(np.round(2 + ln[i] / (.024 if len(keep) < 25 else {2: .034, 3: .048, 4: .075}[tier])), 3, {2: 26, 3: 16, 4: 9}[tier]).astype(int)
    if plait:  # every bend of the strands
        rows = lambda i: np.clip(np.round(ln[i] / tubes[0]["whole"]["wl"] * {2: 7, 3: 4.6}[tier]), 6, {2: 90, 3: 56}[tier]).astype(int)
    if coil:  # a rope wound round itself
        rows = lambda i: np.array([max(int(round(tubes[k]["turns"] * {2: 24, 3: 16, 4: 8}[tier])), 6) for k in np.atleast_1d(i)]) if np.ndim(i) else max(int(round(tubes[i]["turns"] * {2: 24, 3: 16, 4: 8}[tier])), 6)
    cost = lambda i, ns: float((rows(i) * ns * 2).sum())
    while ns > {2: 5, 3: 3, 4: 3}[tier] and cost(keep, ns) > budget:  # many thin braids of few triangles look like braids, few thick ones like planks
        ns -= 1
    fat = 1.0
    if cost(keep, ns) > budget:  # fewer, thicker ones that still cover the head
        m = max(int(len(keep) * budget / cost(keep, ns)), 6)
        roots = np.array([tubes[i]["C"][0] for i in keep])
        pick = [int(np.argmax(ln[keep]))]
        d = np.linalg.norm(roots - roots[pick[0]], axis=1)
        while len(pick) < m:
            pick.append(int(d.argmax()))
            d = np.minimum(d, np.linalg.norm(roots - roots[pick[-1]], axis=1))
        fat = min(np.sqrt(len(keep) / m) * 1.05, 2.4)
        keep = keep[pick]
    order = keep[np.argsort(ln[keep])]
    n0 = B.tris()
    for z, part in enumerate([keep[keep % 3 == q] for q in range(3)] if plait else np.array_split(order, len(slots))):  # the same strand of two braids shares a picture
        if not len(part):
            continue
        full = np.bincount(tube[tube >= 0], minlength=len(tubes))
        j = part[np.argmax(full[part])]
        rect = AT.TILES[slots[z]]
        tube_tile(H, tubes[j], np.nonzero(tube == j)[0], start, at, rect, sets, shade, lot, rng, tier)
        for i in part:
            t = tubes[i]
            n = int(rows(i))
            s0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(t["C"], axis=0), axis=1))]
            s = s0[-1] * np.linspace(0, 1, n + 1) ** (1.5 if len(keep) >= 25 else 1.0)  # short steps where a braid leaves the scalp and bends down, or the crown is full of spikes
            ip = lambda A: np.stack([np.interp(s, s0, A[:, q]) for q in range(3)], 1)
            C_, N_ = ip(t["C"]), nrm(ip(t["N"]))
            T_ = nrm(np.gradient(C_, axis=0) + 1e-12)
            N_ = nrm(N_ - (N_ * T_).sum(1, keepdims=True) * T_)
            B_ = np.cross(T_, N_)
            r = np.interp(s, s0, np.broadcast_to(t["r"], s0.shape)) * fat
            r[-1] *= .55
            a = np.linspace(0, 2 * np.pi, ns + 1)
            dirn = np.cos(a)[None, :, None] * N_[:, None] * t.get("flat", 1.0) + np.sin(a)[None, :, None] * B_[:, None]
            V = C_[:, None] + r[:, None, None] * dirn
            q = body.clear(C_, r * .55, .02) - C_
            V = V + q[:, None]
            uv = at.uv(rect, np.broadcast_to(a / (2 * np.pi), V.shape[:2]), np.broadcast_to((s / s[-1] * .985)[:, None], V.shape[:2]))
            B.grid(V[None], uv, nrm(dirn))
    return B.tris() - n0


def tube_tile(H, t, i, start, at, rect, sets, shade, lot, rng, tier):
    P = H.P[i][:, start:].astype(np.float64)
    s0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(t["C"], axis=0), axis=1))]
    j = cKDTree(t["C"]).query(P.reshape(-1, 3), workers=4)[1]
    T = nrm(np.gradient(t["C"], axis=0) + 1e-12)
    N = nrm(t["N"] - (t["N"] * T).sum(1, keepdims=True) * T)
    Bn = np.cross(T, N)
    o = P.reshape(-1, 3) - t["C"][j]
    s = s0[j] + (o * T[j]).sum(1)
    x, y = (o * N[j]).sum(1) / t.get("flat", 1.0), (o * Bn[j]).sum(1)
    r = np.sqrt(x * x + y * y) / np.broadcast_to(t["r"], s0.shape)[j]
    sh = P.shape[:2]
    a = np.unwrap(np.arctan2(y, x).reshape(sh), axis=1)
    a -= 2 * np.pi * np.floor(a[:, :1] / (2 * np.pi))
    a = a / (2 * np.pi)
    s = np.maximum.accumulate((s / s0[-1]).reshape(sh), axis=1)
    s = np.minimum(s / np.clip(np.quantile(s[:, -1], .35), .5, 1.0), 1.02)  # hairs on the outside of a twist wind more and end earlier: what follows would be loose dots in the air
    z = np.clip(r.reshape(sh) * .92, 0, 1)
    if "whole" in t:  # shade where the strand dives under the next one
        w = t["whole"]
        jw = cKDTree(w["C"]).query(P.reshape(-1, 3), workers=4)[1]
        Tw = nrm(np.gradient(w["C"], axis=0) + 1e-12)
        Nw = nrm(w["N"] - (w["N"] * Tw).sum(1, keepdims=True) * Tw)
        ow = P.reshape(-1, 3) - w["C"][jw]
        out_ = np.hypot((ow * Nw[jw]).sum(1) / w.get("flat", 1.0), (ow * np.cross(Tw, Nw)[jw]).sum(1)) / np.broadcast_to(w["r"], len(w["C"]))[jw]
        z = z * (.25 + .75 * sstep(.35, .95, out_.reshape(sh)))
    x0, _, x1, _ = at.px(rect)
    thick = max(2 * float(np.median(H.R[i].max(1))) / (2 * np.pi * float(np.median(t["r"]))) * (x1 - x0) * 1.3, {2: .95, 3: 1.0, 4: 1.1}[tier])
    # a hair of a twist runs round it a dozen times: one copy for every turn, or the lower half of the picture stays empty
    back = [(k, np.nonzero(((a > k - .1) & (a < k + 1.1)).any(1))[0]) for k in range(int(np.floor(a.min())) - 1, int(np.ceil(a.max())) + 1)]
    rep = np.concatenate([a[m] - k for k, m in back])
    tl = lambda v: np.concatenate([v[m] for _, m in back])
    q = np.linspace(0, 1, sh[1])[None]
    mm = q * H.L[i][:, None] * 1000
    at.draw(rect, rep, tl(np.clip(s, 0, 1)), tl(z), np.full(rep.shape, thick / (x1 - x0)), tl(shade[i]), tl(lot[i]), tl(mm), np.broadcast_to(q, rep.shape), int(np.bincount(sets[i]).argmax()), fill=1.0, blur=9.0, thick=thick, dark=.40, start=.02)


# ---------------------------------------------------------------- into the scene
def rows(ch, H, face):
    """Colour rows of the atlas: hair, second colour, streaks, brows, lashes, beard."""
    v = ch.group("hair")
    t = O.tones(ch)
    lin = O._lin
    kw = {}
    if v["root_length"] > 0:
        kw = dict(root=t["natural"] if v["root_natural"] else C.dye_sigma(lin(v["root_color"])), root_mm=80 * v["root_length"])
    if v["ombre"] > 0:
        kw |= dict(tip=C.dye_sigma(lin(v["tip_color"])), tip_from=float(1 - v["ombre"]), tip_soft=float(.9 * v["ombre_softness"]))
    # the number of a colour is averaged where hairs of two colours share a pixel: between the main colour (0) and the streaks (2) lies 1, which must not be a third colour (it was a row of white dashes)
    between = dict(t, sigma=C.dye_sigma(lin(v["second_color"])), grey=0.0) if v["two_tone"] else dict(t, sigma=.5 * (np.asarray(t["sigma"], float) + C.dye_sigma(lin(v["streak_color"])))) if v["streaks"] > 0 else t
    hair = [AT.color_row(t, **kw), AT.color_row(between, **kw), AT.color_row(dict(t, sigma=C.dye_sigma(lin(v["streak_color"])), grey=t["grey"] * .3), **kw)]
    return np.stack(hair + [AT.color_row(face[k]) for k in ("brows", "lashes", "beard")])


def one_body(ch, V, F, N, own=.55):
    """A head of hair takes the light like one round body. With the normals of single cards every lock is lighter or darker than the next one, like strips of paper.
    What is round by itself (braids, twists, buns) keeps its own shape."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if N is None or not len(V):
        return N
    F = np.asarray(F)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]])
    card = connected_components(coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(len(V), len(V))), False)[1]
    N = np.asarray(N, np.float64)
    mean = np.stack([np.bincount(card, N[:, k]) for k in range(3)], 1) / np.bincount(card)[:, None]
    flat = sstep(.30, .60, np.linalg.norm(mean, axis=1))[card][:, None]
    c = np.asarray(ch.anchors()["eyes"], float) + [0, .015, -.085]
    r = nrm(V - np.stack([np.full(len(V), c[0]), np.clip(V[:, 1], c[1] - .30, c[1]), np.full(len(V), c[2])], 1))
    out = N * np.where((N * r).sum(1, keepdims=True) < 0, -1, 1)
    return nrm(N * (1 - flat) + nrm(r + own * out) * flat).astype(np.float32)


def add(ch, scene, tier, opts):
    from . import facecards as FC

    hw = scene.meta.get("headwear") or {}
    m = next((q for q in scene.meshes if q.name == hw.get("mesh")), None)
    key = f"cards{tier}" + BL.digest(BL.shape_key(ch), BL.person_key(ch), BL.geometry_key(ch, "hair", "brows", "lashes", "beard"), BL.split_key(ch), hw.get("mode"), round(FC.X.mascara(ch), 3), 0 if m is None else np.round(m.V, 4), opts.get("texture_size"), opts.get("hair_texture_size"), bool(opts.get("close")))
    G = BL.keep(key, lambda: grow(ch, scene, tier, opts), 24)
    EX.seat(scene, G["H"])
    tones = FC.tones(ch)
    wet = float(G["H"].meta.get("wet", 0)) if G["H"] is not None else 0.0
    shine = ch["hair.shine"] + (G["H"].meta.get("shine", 0) if G["H"] is not None else 0)
    tight = G["H"] is not None and (G["H"].meta.get("wave") or {}).get("wl", 99) < 17  # tight curls point everywhere: a head of them has no shine of its own, with one it looks like a wet cap
    rough = float(np.clip(.56 + (.12 if G.get("big") else 0) + (.22 if tight else 0) - .14 * shine - .22 * wet, .16, .86))
    maps = AT.paint(G["atlas"], rows(ch, G["H"], tones), rough, tier)
    names = {}
    for k, a in maps.items():
        names[k] = scene.add_texture("hair_" + k.replace("hair_", ""), a, "srgb" if k == "base_color" else "data")
    col = tuple(C.seen(O.tones(ch)["sigma"]))
    through = float(np.clip(.20 + .55 * np.mean(col) ** .5, .2, .5))  # light shines through fair hair
    scene.add_material(Material("hair", "hair_cards", col, roughness=rough, maps=dict(names), params={"alpha_cutoff": .34 if tier < 4 else .42, "anisotropic": 0.0 if tight else .35, "specular": .10 if tight else .28, "through": through}))
    scene.add_material(Material("hair_cap", "hair_cards", col, roughness=rough, maps=dict(names), params={"alpha_mode": "BLEND", "anisotropic": 0.0 if tight else .35, "specular": .06 if tight else .16, "through": through}))  # lies flat on the skin: soft edges need no sorting
    scene.add_material(Material("lashes", "hair_cards", tuple(C.seen(tones["lashes"]["sigma"])), roughness=.55, maps=dict(names), params={"alpha_mode": "BLEND", "anisotropic": 0.0, "specular": .25}))
    from . import clothes

    look = {"brows": "lashes", "lashes": "lashes", "hair_cap": "hair_cap", "beard_base": "hair_cap"}
    for name, (V, Fq, uv, N, *bind) in G["meshes"].items():
        if name in ("hair", "beard"):
            most = None if name == "hair" else .006 + .15 * float(np.percentile(FC.X.get(ch, "beard")["L"], 75))
            V = clothes.lift_cards(ch, scene, V, Fq, {2: .0030, 3: .0045, 4: .0065}[tier], most)
            N = one_body(ch, V, Fq, N) if name == "hair" else N
        me = Mesh(name if name != "hair" else "hair_cards", "lashes" if name in ("brows", "lashes") else "hair_cards", V, Fq, uv, Fq.copy(), look.get(name, "hair"), N=N, meta={"two_sided": name not in ("hair_cap", "beard_base", "brows")})
        if name in ("hair", "hair_cap"):
            me.W, me.morphs = EX.weights_at(ch, V), {}
            if G["chains"] and name == "hair":
                me.meta["chains"] = G["chains"]
        else:
            tiers.follow(me, bind[0])
        scene.add_mesh(me)
    if G["H"] is not None:
        EX.add_ties(ch, scene, G["H"], tier)
