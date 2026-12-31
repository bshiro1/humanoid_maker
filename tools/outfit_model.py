"""Building blocks for modelled things (shoes, jewellery, armour, bags): surfaces, tubes, plates, a canvas that paints them, and `build` that makes an item.

A Part is a piece of surface with a flat pattern in metres. Its points X are (n, 3+k): the extra columns are any coordinates the painter wants
to use later (distance along a seam, height above the sole ...); every operation carries them along."""
from __future__ import annotations

import dataclasses
import os
import pathlib
import shutil
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from outfit_kit import *  # noqa: E402, F403
from outfit_kit import Image, OWN, atlas, clean, cv2, flip, geom, kind_of, levels, library, normal_picture, np, rgb, separate, shade_map, slopes, sp, tris, unheel  # noqa: E402

from hm import noise  # noqa: E402
from hm.outfit import fabric  # noqa: E402


@dataclasses.dataclass
class Part:
    name: str
    X: np.ndarray  # (n, 3+k)
    F: np.ndarray
    uv: np.ndarray  # metres
    uvF: np.ndarray
    fabric: str = "leather"
    color: str = "#808080"
    area: int = 1  # colour control that dyes it: 1, 2, 3
    keep: int = 4  # last tier that still shows this part
    first: int = 1  # first tier that shows it (simple stand-ins for the lower tiers)
    opacity: float = 1.0
    region: str = ""
    smooth: float = 0.0
    plate: str = ""  # parts with the same name are one stiff thing that never bends (left and right count apart)
    ride: tuple = ()  # the bones that carry it: ((joint of the left side or the middle, share), ...); empty = the mean of what lies below it
    nets: tuple = ()  # ((kind, points, uv points, faces), ...) as nets of rows and columns, for outfit_nets.py; a face (i, j) runs (i, j), (i+1, j), (i+1, j+1), (i, j+1)
    edge: int = 0  # the rolled edge of the plate that stands so many places before it in the list
    rolled: bool = False  # it has such an edge
    lean: float = 0.0  # metres: another plate lies so close that its light versions may not move more

    @property
    def V(self):
        return self.X[:, :3]

    def flipped(self):
        return dataclasses.replace(self, F=flip(self.F), uvF=flip(self.uvF), nets=turn(self.nets))

    def outward(self, center=None):
        """Turn the faces so that they look away from the middle."""
        T = geom.triangulate(self.F)[0]
        c = self.V[T].mean((0, 1)) if center is None else np.asarray(center, float)
        a, b, d = (self.V[T[:, k]] - c for k in range(3))
        return self if np.einsum("nd,nd->n", a, np.cross(b, d)).sum() >= 0 else self.flipped()

    def moved(self, M=None, shift=(0, 0, 0), name=None):
        X = self.X.copy()
        if M is not None:
            X[:, :3] = X[:, :3] @ np.asarray(M).T
        X[:, :3] += shift
        q = dataclasses.replace(self, X=X, name=name or self.name)
        return q.flipped() if M is not None and np.linalg.det(M) < 0 else q


def turn(nets, kind=None):
    """The same nets seen from the other side."""
    return tuple((kind or k, i[:, ::-1], u[:, ::-1], f[:, ::-1]) for k, i, u, f in nets)


def moved_nets(nets, n=None, m=None, f=None):
    """Nets with other numbers: n, m, f are tables old -> new (-1 = gone) of points, uv points and faces. () when a point of them is gone."""
    out = []
    for k, i, u, q in nets:
        i, u = i if n is None else n[i], u if m is None else m[u]
        if (i < 0).any() or (u < 0).any():
            return ()
        out.append((k, i, u, q if f is None else np.where(q >= 0, f[q], -1)))
    return tuple(out)


def table(kept, n):
    t = np.full(n, -1)
    t[kept] = np.arange(len(kept))
    return t


def columns(X, *more):
    return np.concatenate([np.asarray(X, float)] + [np.asarray(m, float).reshape(len(X), -1) for m in more], 1)


def grid(P, U=None, V=None, loop=False, name="part", **k):
    """Surface from a net of points P (m, n, 3+k). U, V: pattern coordinates in metres (m, n); default: measured lengths. loop: the last column meets the first."""
    P = np.asarray(P, float)
    if loop:
        P = np.concatenate([P, P[:1]])
        if U is not None:
            U = np.concatenate([U, U[:1]]) if len(U) < len(P) else U
        if V is not None:
            V = np.concatenate([V, V[:1]]) if len(V) < len(P) else V
    m, n = P.shape[:2]
    if U is None:
        d = np.linalg.norm(np.diff(P[..., :3], axis=0), axis=-1)
        c = np.concatenate([np.zeros((1, n)), np.cumsum(d, 0)])
        c = c - c.mean(0, keepdims=True)
        U = c.mean(1, keepdims=True) * 1.0 + 0 * c
        U = np.repeat(np.concatenate([[0], np.cumsum(d.mean(1))])[:, None], n, 1)
    if V is None:
        d = np.linalg.norm(np.diff(P[..., :3], axis=1), axis=-1)
        V = np.repeat(np.concatenate([[0], np.cumsum(d.mean(0))])[None], m, 0)
    i, j = np.meshgrid(np.arange(m - 1), np.arange(n - 1), indexing="ij")
    a = (i * n + j).ravel()
    uvF = np.stack([a, a + n, a + n + 1, a + 1], 1)
    F = uvF % ((m - 1) * n) if loop else uvF
    X = P.reshape(-1, P.shape[2])
    if loop:
        X = X[:(m - 1) * n]
    count = len(F)
    F, uvF, kept = clean(F.astype(np.int32), uvF.astype(np.int32), np.arange(count))
    all_ = np.arange(m * n).reshape(m, n)
    net = ("net", all_ % ((m - 1) * n) if loop else all_, all_, table(kept, count).reshape(m - 1, n - 1))
    return Part(name, X, F, np.stack([U.ravel(), V.ravel()], 1), uvF, **{"nets": (net,)} | k)


def frames(C, up):
    """Tangent, side and up vectors along a curve C (n, 3); up: (3,) or (n, 3) wished for direction."""
    T = np.gradient(C, axis=0)
    T = geom.normalize(T)
    up = np.broadcast_to(np.asarray(up, float), C.shape)
    S = geom.normalize(np.cross(T, up))
    return T, S, np.cross(S, T)


def smooth_curve(P, n, closed=False):
    """n evenly spaced points on a smooth curve through P."""
    from scipy.interpolate import CubicSpline

    P = np.asarray(P, float)
    if closed:
        P = np.concatenate([P, P[:1]])
    s = np.concatenate([[0], np.cumsum(np.sqrt(np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1)))])
    f = CubicSpline(s, P, bc_type="periodic" if closed else "natural")
    q = f(np.linspace(0, s[-1], max(8 * n, 200)))
    return evenly(q, n, closed)


def evenly(q, n, closed=False):
    """n points at equal distances along a polyline (a closed one repeats its first point at the end; the repeat is left out of the result)."""
    c = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1))])
    t = np.linspace(0, c[-1], n + 1)[:-1] if closed else np.linspace(0, c[-1], n)
    return np.stack([np.interp(t, c, q[:, k]) for k in range(q.shape[1])], 1)


def oval(w, h, n=10, p=2.0):
    """Closed outline (n, 2) of a rounded profile, w wide and h high. p: 2 ellipse, more = boxier."""
    a = np.arange(n) / n * 2 * np.pi
    c, s = np.cos(a), np.sin(a)
    return np.stack([np.sign(c) * np.abs(c) ** (2 / p) * w / 2, np.sign(s) * np.abs(s) ** (2 / p) * h / 2], 1)


def tube(C, profile, up=(0, 1, 0), closed=False, scale=None, caps=True, name="tube", **k):
    """Sweep a closed profile (m, 2: sideways, up) along the curve C. scale: (n,) or (n, 2) size along the way."""
    C = np.asarray(C, float)
    ex = C[:, 3:]
    C = C[:, :3]
    if closed:
        T, S, U = frames(np.concatenate([C[-2:], C, C[:2]]), up if np.ndim(up) == 1 else np.concatenate([up[-2:], up, up[:2]]))
        T, S, U = T[2:-2], S[2:-2], U[2:-2]
    else:
        T, S, U = frames(C, up)
    pr = np.asarray(profile, float)
    sc = np.ones((len(C), 2)) if scale is None else np.asarray(scale, float).reshape(len(C), -1) * np.ones((1, 2))
    P = C[:, None] + S[:, None] * (pr[None, :, :1] * sc[:, None, :1]) + U[:, None] * (pr[None, :, 1:] * sc[:, None, 1:])
    n, m = len(C), len(pr)
    lens = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.concatenate([C, C[:1]]) if closed else C, axis=0), axis=1))])
    round_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.concatenate([pr, pr[:1]]), axis=0), axis=1))])
    nn = n + 1 if closed else n
    A, B = np.meshgrid(np.arange(nn - 1), np.arange(m), indexing="ij")
    A, B = A.ravel(), B.ravel()
    v = lambda i, j: (i % n) * m + j % m
    w = lambda i, j: i * (m + 1) + j
    F = np.stack([v(A, B), v(A, B + 1), v(A + 1, B + 1), v(A + 1, B)], 1)
    uvF = np.stack([w(A, B), w(A, B + 1), w(A + 1, B + 1), w(A + 1, B)], 1)
    uv = np.stack(np.meshgrid(round_, lens[:nn]), -1).reshape(-1, 2)
    X = columns(P.reshape(-1, 3), np.repeat(ex, m, 0)) if ex.shape[1] else P.reshape(-1, 3)
    i, j = np.meshgrid(np.arange(nn), np.arange(m + 1), indexing="xy")
    net = ("tube", v(i, j), w(i, j), np.arange(len(F)).reshape(nn - 1, m).T)
    if caps and not closed:
        for e, i in ((0, 0), (n - 1, 1)):
            c = len(X)
            mid = np.concatenate([C[e], ex[e]])
            X = np.concatenate([X, mid[None]])
            q = len(uv)
            uv = np.concatenate([uv, pr * sc[e] * .98 + [round_[-1] + .004 + np.abs(pr).max(), lens[0 if i == 0 else -1] + (1 if i else -1) * 0]]) if False else np.concatenate([uv, pr * sc[e] + np.array([[0, -.004 - np.abs(pr[:, 1]).max() if i == 0 else lens[-1] + .004 + np.abs(pr[:, 1]).max()]]), [[0, -.004 - np.abs(pr[:, 1]).max() if i == 0 else lens[-1] + .004 + np.abs(pr[:, 1]).max()]]])
            j = np.arange(m)
            r = e * m
            f = np.stack([r + (j + 1) % m, r + j, np.full(m, c), np.full(m, c)], 1)
            u = np.stack([q + (j + 1) % m, q + j, np.full(m, q + m), np.full(m, q + m)], 1)
            if i:
                f, u = f[:, [1, 0, 2, 3]], u[:, [1, 0, 2, 3]]
            F, uvF = np.concatenate([F, f]), np.concatenate([uvF, u])
    return Part(name, X, F.astype(np.int32), uv, uvF.astype(np.int32), **{"nets": (net,)} | k).outward()


def cap(L, rings=3, dome=0.0, normal=(0, 1, 0), name="cap", uv=None, **k):
    """Fill a closed loop L (n, 3+k) with rings that shrink to its middle. dome: metres the middle stands out."""
    L = np.asarray(L, float)
    n, c = len(L), L.mean(0)
    nn = np.zeros(L.shape[1])
    nn[:3] = normal
    X = [L]
    for r in range(1, rings):
        f = 1 - r / rings
        X.append(c + (L - c) * f + nn * dome * (1 - f * f))
    X = np.concatenate(X + [(c + nn * dome)[None]])
    j = np.arange(n)
    F = [np.stack([r * n + j, r * n + (j + 1) % n, (r + 1) * n + (j + 1) % n, (r + 1) * n + j], 1) for r in range(rings - 1)]
    r = rings - 1
    F.append(np.stack([r * n + j, r * n + (j + 1) % n, np.full(n, rings * n), np.full(n, rings * n)], 1))
    F = np.concatenate(F).astype(np.int32)
    if uv is None:  # flat view along the normal
        z = geom.normalize(np.asarray(normal, float))
        a = geom.normalize(np.cross([0, 0, 1.0] if abs(z[2]) < .9 else [1.0, 0, 0], z))
        uv = np.stack([X[:, :3] @ a, X[:, :3] @ np.cross(z, a)], 1)
    p = Part(name, X, F, uv, F.copy(), **k)
    T = geom.triangulate(F)[0]
    nr = np.cross(p.V[T[:, 1]] - p.V[T[:, 0]], p.V[T[:, 2]] - p.V[T[:, 0]]).sum(0)
    return p if nr @ np.asarray(normal, float) >= 0 else p.flipped()


def ladder(L, cols=8, name="cap", normal=(0, 1, 0), fill=None, **k):
    """Fill a long closed loop that starts at one end and is symmetrical: rungs from side to side. fill(points) may correct the inner points."""
    n = len(L)
    h = n // 2
    w = np.linspace(0, 1, cols + 1)[:, None]
    rows = [np.repeat(L[:1], cols + 1, 0)] + [L[i] * (1 - w) + L[n - i] * w for i in range(1, h)] + [np.repeat(L[h:h + 1], cols + 1, 0)]
    P = np.stack(rows)
    if fill is not None:
        q = P[1:-1, 1:-1]
        P[1:-1, 1:-1] = fill(q.reshape(-1, q.shape[-1])).reshape(q.shape)
    z = geom.normalize(np.asarray(normal, float))
    a = geom.normalize(np.cross([0, 0, 1.0] if abs(z[2]) < .9 else [1.0, 0, 0], z))
    b_ = np.cross(z, a)
    p = grid(P, P[..., :3] @ a, P[..., :3] @ b_, name=name, **k)
    F = p.F  # the two ends are single points
    m = np.arange(len(p.X))
    m[:cols + 1] = 0
    m[-cols - 1:] = len(p.X) - 1
    p.F, p.uvF = clean(m[F].astype(np.int32), p.uvF)
    p.nets = ()
    T = geom.triangulate(p.F)[0]
    nr = np.cross(p.V[T[:, 1]] - p.V[T[:, 0]], p.V[T[:, 2]] - p.V[T[:, 0]]).sum(0)
    return p if nr @ np.asarray(normal, float) >= 0 else p.flipped()


def triangles(p):
    """The same part with triangles only."""
    T, U = geom.triangulate(p.F)[0], geom.triangulate(p.uvF)[0]
    return dataclasses.replace(p, F=np.c_[T, T[:, 2]].astype(np.int32), uvF=np.c_[U, U[:, 2]].astype(np.int32), nets=())


def cut(p, f, keep="both"):
    """Split faces along f = 0 (one value per point). keep: "+" only where f > 0, "-" the other side, "both"."""
    f = np.where(np.abs(f) < 1e-7, 1e-7, np.asarray(f, float))
    p = triangles(p)
    T, U = p.F[:, :3], p.uvF[:, :3]
    s = f[T] > 0
    k = s.sum(1)
    mixed = np.nonzero((k == 1) | (k == 2))[0]
    X, uv = [p.X], [p.uv]
    F2, U2 = [T[(k == 0) | (k == 3)]], [U[(k == 0) | (k == 3)]]
    if len(mixed):
        t, u, sm = T[mixed], U[mixed], s[mixed]
        one = np.where((sm.sum(1) == 1)[:, None], sm, ~sm)  # the corner that is alone on its side
        a = one.argmax(1)
        r = np.arange(len(t))
        i, j, l = t[r, a], t[r, (a + 1) % 3], t[r, (a + 2) % 3]
        ui, uj, ul = u[r, a], u[r, (a + 1) % 3], u[r, (a + 2) % 3]
        w1, w2 = f[i] / (f[i] - f[j]), f[i] / (f[i] - f[l])
        n, m = len(p.X), len(p.uv)
        # one new point per cut edge
        key = np.concatenate([np.stack([np.minimum(i, j), np.maximum(i, j)], 1), np.stack([np.minimum(i, l), np.maximum(i, l)], 1)])
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        A = np.concatenate([p.X[i] + (p.X[j] - p.X[i]) * w1[:, None], p.X[i] + (p.X[l] - p.X[i]) * w2[:, None]])[first]
        ku = np.concatenate([np.stack([np.minimum(ui, uj), np.maximum(ui, uj)], 1), np.stack([np.minimum(ui, ul), np.maximum(ui, ul)], 1)])
        _, fu, iu = np.unique(ku, axis=0, return_index=True, return_inverse=True)
        iu = iu.reshape(-1)
        B = np.concatenate([p.uv[ui] + (p.uv[uj] - p.uv[ui]) * w1[:, None], p.uv[ui] + (p.uv[ul] - p.uv[ui]) * w2[:, None]])[fu]
        q = len(t)
        e, g, ue, ug = n + inv[:q], n + inv[q:], m + iu[:q], m + iu[q:]
        X.append(A), uv.append(B)
        F2 += [np.stack([i, e, g], 1), np.stack([e, j, l], 1), np.stack([e, l, g], 1)]
        U2 += [np.stack([ui, ue, ug], 1), np.stack([ue, uj, ul], 1), np.stack([ue, ul, ug], 1)]
        f = np.concatenate([f, np.zeros(len(A))])
    X, uv, F2, U2 = np.concatenate(X), np.concatenate(uv), np.concatenate(F2), np.concatenate(U2)
    side = f[F2].sum(1) > 0
    tri3 = lambda q: np.c_[q, q[:, 2]].astype(np.int32)
    if keep != "both":
        m = side if keep == "+" else ~side
        return tidy(dataclasses.replace(p, X=X, uv=uv, F=tri3(F2[m]), uvF=tri3(U2[m])))
    return tidy(dataclasses.replace(p, X=X, uv=uv, F=tri3(F2[side]), uvF=tri3(U2[side]))), tidy(dataclasses.replace(p, X=X, uv=uv, F=tri3(F2[~side]), uvF=tri3(U2[~side])))


def tidy(p):
    """Drop unused points and faces without area."""
    F, uvF, kept = clean(p.F, p.uvF, np.arange(len(p.F)))
    if not len(F):
        return dataclasses.replace(p, X=p.X[:0], F=F, uv=p.uv[:0], uvF=uvF, nets=())
    a, i = np.unique(F, return_inverse=True)
    c, j = np.unique(uvF, return_inverse=True)
    n = table(a, len(p.X))
    m = table(c, len(p.uv))
    for k in p.nets:  # where a net closes in one point its other uv points there are not in use
        q = m[k[2]]
        m[k[2][q < 0]] = 0
    return dataclasses.replace(p, X=p.X[a], F=i.reshape(F.shape).astype(np.int32), uv=p.uv[c], uvF=j.reshape(uvF.shape).astype(np.int32), nets=moved_nets(p.nets, n, m, table(kept, len(p.F))))


def shell(p, t, rim=3, inner="", **k):
    """Give a surface thickness t (number or per point): (outside with a rounded edge, inside). The given surface is the outer side."""
    N = geom.vertex_normals(p.V, p.F)
    t = np.broadcast_to(np.asarray(t, float), (len(p.X),))
    n = len(p.X)
    lo = p.X.copy()
    lo[:, :3] -= N * t[:, None]
    e = np.asarray(geom.boundary_edges(p.F))
    out = p
    if len(e) and rim:
        # directed border edges with their uv
        has = set(map(tuple, e[:, :2].tolist())) | set(map(tuple, e[:, 1::-1].tolist()))
        E, U, M = [], [], []
        for a in range(4):
            c = (a + 1) % 4
            for f in np.nonzero(p.F[:, a] != p.F[:, c])[0]:
                if (int(p.F[f, a]), int(p.F[f, c])) in has:
                    E.append((p.F[f, a], p.F[f, c])), U.append((p.uvF[f, a], p.uvF[f, c])), M.append(p.uv[p.uvF[f]].mean(0))
        E, U, M = np.array(E), np.array(U), np.array(M)
        # direction out of the surface at border points
        d = np.zeros((n, 3))
        tg = geom.normalize(p.V[E[:, 1]] - p.V[E[:, 0]])
        o = np.cross(tg, N[E].mean(1))
        np.add.at(d, E[:, 0], o), np.add.at(d, E[:, 1], o)
        d = geom.normalize(d)
        b_ = np.unique(E)
        at = np.full(n, -1)
        at[b_] = np.arange(len(b_))
        X, base = [p.X], n
        rows = [b_]
        for r in range(1, rim + 1):
            a = np.pi * r / rim
            Q = p.X[b_].copy()
            Q[:, :3] += -N[b_] * (t[b_] * .5 * (1 - np.cos(a)))[:, None] + d[b_] * (t[b_] * .5 * np.sin(a))[:, None]
            X.append(Q), rows.append(base + np.arange(len(b_)))
            base += len(b_)
        F, uvF, uv = [p.F], [p.uvF], [p.uv]
        i, j = at[E[:, 0]], at[E[:, 1]]
        # pattern: strips that go on beyond the edge
        bu, at_ = np.unique(U, return_inverse=True)
        at_ = at_.reshape(U.shape)
        mid = (p.uv[U[:, 0]] + p.uv[U[:, 1]]) / 2
        q = geom.normalize(np.c_[p.uv[U[:, 1]] - p.uv[U[:, 0]], np.zeros(len(U))])[:, :2]
        m = np.stack([q[:, 1], -q[:, 0]], 1)
        m = np.where(((mid - M) * m).sum(1, keepdims=True) < 0, -m, m)
        mu = np.zeros((len(bu), 2))
        np.add.at(mu, at_[:, 0], m), np.add.at(mu, at_[:, 1], m)
        mu = mu / np.maximum(np.linalg.norm(mu, axis=1, keepdims=True), 1e-9)
        tu = np.zeros(len(bu))
        tu[at_] = t[E]
        prev, nu = U, len(p.uv)
        rims = _loops(E, rows, at, U, at_, len(p.uv), len(bu), len(p.F))
        for r in range(1, rim + 1):
            uv.append(p.uv[bu] + mu * (tu * 1.57 * r / rim)[:, None])
            cur = nu + at_
            nu += len(bu)
            F.append(np.stack([rows[r - 1][j], rows[r - 1][i], rows[r][i], rows[r][j]], 1)), uvF.append(np.stack([prev[:, 1], prev[:, 0], cur[:, 0], cur[:, 1]], 1))
            prev = cur
        out = dataclasses.replace(p, X=np.concatenate(X), F=np.concatenate(F).astype(np.int32), uv=np.concatenate(uv), uvF=np.concatenate(uvF).astype(np.int32), nets=p.nets + rims if p.nets else ())
    inn = dataclasses.replace(p, X=lo, F=flip(p.F), uvF=flip(p.uvF), name=inner or p.name + "_in", **{"nets": turn(p.nets, "in")} | k)
    return out, inn


def _loops(E, rows, at, U, at_, first, count, faces):
    """The rounded rim of a shell as nets: along the border and over it. E: border edges (i, j), rows: points of every row, U and at_: their uv points on the sheet and among the new ones."""
    after, left, out = {int(a): k for k, a in enumerate(E[:, 0])}, set(range(len(E))), []
    while left:
        k0 = k = min(left)
        run = []
        while k in left:
            left.discard(k)
            run.append(k)
            k = after.get(int(E[k, 1]), -1)
        if k != k0 or len(run) < 3:
            return ()
        run = np.array(run)
        p = np.r_[E[run, 0], E[run[-1], 1]]
        ids = np.stack([rows[0][at[p]]] + [r[at[p]] for r in rows[1:]], 1)
        q = np.r_[at_[run, 0], at_[run[-1], 1]]
        uvs = np.stack([np.r_[U[run, 0], U[run[-1], 1]]] + [first + r * count + q for r in range(len(rows) - 1)], 1)
        f = np.stack([faces + r * len(E) + run for r in range(len(rows) - 1)], 1)
        out.append(("rim", ids[::-1], uvs[::-1], f[::-1]))
    return tuple(out)


def flatten(p, rounds=12):
    """Unroll a surface like a leather pattern: least distortion, true size. Uses the pieces of p.uvF (cut open where uvs differ)."""
    # one point per pair of vertex and uv
    key = p.F.astype(np.int64) * len(p.uv) + p.uvF
    k, inv = np.unique(key, return_inverse=True)
    G = inv.reshape(p.F.shape).astype(np.int32)
    X = p.V[k // len(p.uv)]
    out = np.zeros((len(k), 2))
    lab = geom.connected_components(len(k), G)[1]
    T = geom.triangulate(G)[0]
    for c in range(lab.max() + 1):
        t = T[lab[T[:, 0]] == c]
        ids, i = np.unique(t, return_inverse=True)
        out[ids] = _flat(X[ids], i.reshape(-1, 3), rounds)
    return dataclasses.replace(p, uv=out, uvF=G, nets=())


def _flat(X, T, rounds):
    from scipy.sparse.linalg import splu

    n = len(X)
    e1, e2 = X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]
    l1 = np.maximum(np.linalg.norm(e1, axis=1), 1e-9)
    x2 = np.einsum("nd,nd->n", e1, e2) / l1
    y2 = np.maximum(np.linalg.norm(np.cross(e1, e2), axis=1) / l1, 1e-9)
    L = np.stack([np.zeros((len(T), 2)), np.stack([l1, 0 * l1], 1), np.stack([x2, y2], 1)], 1)  # triangles laid flat
    ar = np.sqrt(l1 * y2)
    # conformal start
    W = np.roll(L, -2, 1) - np.roll(L, -1, 1)  # edge opposite to each corner
    r = np.repeat(np.arange(len(T)), 3)
    a, c_ = (W[..., 0] / ar[:, None]).ravel(), (W[..., 1] / ar[:, None]).ravel()
    j = T.ravel()
    m = len(T)
    A = sp.coo_matrix((np.concatenate([a, -c_, c_, a]), (np.concatenate([r, r, r + m, r + m]), np.concatenate([j, j + n, j, j + n]))), shape=(2 * m, 2 * n)).tocsr()
    d = X - X.mean(0)
    u, s, vt = np.linalg.svd(d[:: max(1, n // 3000)], full_matrices=False)
    q = d @ vt[0]
    p0, p1 = int(q.argmin()), int(q.argmax())
    pin = np.array([p0, p1, p0 + n, p1 + n])
    val = np.array([0, np.linalg.norm(X[p1] - X[p0]), 0, 0])
    free = np.setdiff1d(np.arange(2 * n), pin)
    Af, b_ = A[:, free], -A[:, pin] @ val
    z = np.zeros(2 * n)
    z[pin] = val
    z[free] = splu((Af.T @ Af + sp.eye(len(free)) * 1e-9).tocsc()).solve(Af.T @ b_)
    Z = np.stack([z[:n], z[n:]], 1)
    # as rigid as possible
    cot = []
    for k in range(3):
        a, b2 = L[:, (k + 1) % 3] - L[:, k], L[:, (k + 2) % 3] - L[:, k]
        cot.append(np.clip(np.einsum("nd,nd->n", a, b2) / np.maximum(np.abs(a[:, 0] * b2[:, 1] - a[:, 1] * b2[:, 0]), 1e-12), .05, 20) * .5)
    I = np.concatenate([T[:, (k + 1) % 3] for k in range(3)])
    J = np.concatenate([T[:, (k + 2) % 3] for k in range(3)])
    w = np.concatenate(cot)
    A = sp.coo_matrix((np.concatenate([w, w]), (np.concatenate([I, J]), np.concatenate([J, I]))), shape=(n, n)).tocsr()
    Lp = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    fac = splu((Lp + sp.eye(n) * 1e-7).tocsc())
    D = np.concatenate([L[:, (k + 1) % 3] - L[:, (k + 2) % 3] for k in range(3)])
    # one size for the start
    s = np.sqrt((np.linalg.norm(X[I] - X[J], axis=1) ** 2 * w).sum() / max((np.linalg.norm(Z[I] - Z[J], axis=1) ** 2 * w).sum(), 1e-12))
    Z = Z * s
    for _ in range(rounds):
        E = Z[I] - Z[J]
        S = np.zeros((m, 2, 2))
        for k in range(3):
            e, d_, wk = E[k * m:(k + 1) * m], D[k * m:(k + 1) * m], w[k * m:(k + 1) * m]
            S += wk[:, None, None] * e[:, :, None] * d_[:, None, :]
        ang = np.arctan2(S[:, 1, 0] - S[:, 0, 1], S[:, 0, 0] + S[:, 1, 1])
        c, s_ = np.cos(ang), np.sin(ang)
        R = np.stack([np.stack([c, -s_], 1), np.stack([s_, c], 1)], 1)
        B = np.zeros((n, 2))
        for k in range(3):
            q = np.einsum("nij,nj->ni", R, D[k * m:(k + 1) * m]) * w[k * m:(k + 1) * m][:, None]
            np.add.at(B, T[:, (k + 1) % 3], q), np.add.at(B, T[:, (k + 2) % 3], -q)
        Z = fac.solve(B + Z * 1e-7)
    # upright: longest side of the bounding box along u
    return Z


def upright(p, along):
    """Turn every piece of the pattern so that the coordinate `along` (one value per point) grows upwards."""
    lab = geom.connected_components(len(p.uv), p.uvF)[1]
    uv = p.uv.copy()
    g = np.zeros(len(uv))
    g[p.uvF.ravel()] = np.asarray(along, float)[p.F.ravel()]
    for c in range(lab.max() + 1):
        m = lab == c
        q = uv[m] - uv[m].mean(0)
        a = np.linalg.lstsq(np.c_[q, np.ones(len(q))], g[m], rcond=None)[0][:2]
        th = np.pi / 2 - np.arctan2(a[1], a[0])
        co, si = np.cos(th), np.sin(th)
        uv[m] = q @ np.array([[co, si], [-si, co]])
    return dataclasses.replace(p, uv=uv)


def lathe(profile, n=32, axis=1, name="lathe", close=False, **k):
    """Turn a profile (m, 2: radius, height) about an axis."""
    pr = np.asarray(profile, float)
    a = np.arange(n) / n * 2 * np.pi
    P = np.stack([pr[None, :, 0] * np.sin(a)[:, None], np.broadcast_to(pr[None, :, 1], (n, len(pr))), pr[None, :, 0] * np.cos(a)[:, None]], -1)
    if axis != 1:
        P = np.roll(P, axis - 1, -1)
    p = grid(P, loop=True, name=name, **k)
    # points on the axis become one
    m = np.arange(len(p.X))
    for j in np.nonzero(np.abs(pr[:, 0]) < 1e-7)[0]:
        m[np.arange(n) * len(pr) + j] = j
    count = len(p.F)
    p.F, p.uvF, kept = clean(m[p.F].astype(np.int32), p.uvF, np.arange(count))
    p.nets = moved_nets(p.nets, m, None, table(kept, count))
    return tidy(p).outward()


def plate(outline, t, bevel=.15, n_bevel=2, name="plate", **k):
    """A flat thing with rounded edges: outline (n, 2) in x, y; thickness t along z."""
    L = np.asarray(outline, float)
    c = L.mean(0)
    d = np.roll(L, -1, 0) - np.roll(L, 1, 0)
    nr = geom.normalize(np.c_[d[:, 1], -d[:, 0], 0 * d[:, 0]])[:, :2]
    if (nr * (L - c)).sum() < 0:
        nr = -nr
    b_ = t * bevel
    rows = []
    for s in (1, -1):
        r = []
        for q in range(n_bevel + 1):
            a = np.pi / 2 * q / n_bevel
            r.append(np.c_[L - nr * b_ * (1 - np.sin(a)), np.full(len(L), s * (t / 2 - b_ * (1 - np.cos(a))))])
        rows += r if s == 1 else r[::-1]
    side = grid(np.stack(rows, 1), loop=True, name=name, **k)
    top, bot = cap(rows[0], 2, normal=(0, 0, 1), name=name, **k), cap(rows[-1], 2, normal=(0, 0, -1), name=name, **k)
    return join([side.outward(), top, bot], name)


def join(parts, name=None, weld_=1e-6):
    """Several parts of one material as one part, sewn where points coincide."""
    X, F, uv, uvF, n, m, nets, f = [], [], [], [], 0, 0, (), 0
    w = max(p.X.shape[1] for p in parts)
    for p in parts:
        X.append(np.pad(p.X, ((0, 0), (0, w - p.X.shape[1])))), F.append(p.F + n), uv.append(p.uv + [m * 0, 0]), uvF.append(p.uvF + m)
        nets += tuple((k, i + n, u + m, np.where(q >= 0, q + f, -1)) for k, i, u, q in p.nets)
        n += len(p.X)
        m += len(p.uv)
        f += len(p.F)
    nets = nets if all(p.nets for p in parts) else ()
    out = dataclasses.replace(parts[0], name=name or parts[0].name, X=np.concatenate(X), F=np.concatenate(F), uv=np.concatenate(uv), uvF=np.concatenate(uvF), nets=nets)
    if weld_:
        from scipy.spatial import cKDTree

        pr = cKDTree(out.V).query_pairs(weld_, output_type="ndarray")
        if len(pr):
            _, lab = sp.csgraph.connected_components(sp.coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(out.X),) * 2), directed=False)
            first = np.full(lab.max() + 1, len(out.X))
            np.minimum.at(first, lab, np.arange(len(out.X)))
            out.F, out.uvF, kept = clean(first[lab][out.F].astype(np.int32), out.uvF, np.arange(f))
            out.nets = moved_nets(nets, first[lab], None, table(kept, f))
    return out


def band(P, N, th, loop=False, name="strap", low=.0, soft=.35, **k):
    """Strap closed all round: P (n, m, 3+k) its lower face, N directions away from the body, th thickness. Added columns: along, across (from the middle), side (1 outside, 0 inside)."""
    P, N = np.asarray(P, float), np.asarray(N, float)
    m = P.shape[1]
    w = np.linspace(-1, 1, m)
    t = np.broadcast_to(np.asarray(th, float), (len(P),))[:, None] * (1 - soft * np.abs(w) ** 6)[None]
    top = P[..., :3] + N * t[..., None]
    lo = P[..., :3] + N * low
    d = np.linalg.norm(np.diff(P[..., :3], axis=1), axis=-1)
    c = np.concatenate([np.zeros((len(P), 1)), np.cumsum(d, 1)], 1)
    c = c - c[:, -1:] / 2
    a = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, m // 2, :3], axis=0), axis=1))])[:, None] + 0 * c
    cat = lambda q, s: np.concatenate([q, np.stack([a, c, 0 * c + s], -1)], -1)
    net = np.concatenate([cat(top, 1.0), cat(lo, 0.0)[:, ::-1]], 1).transpose(1, 0, 2)
    if loop:
        net = np.concatenate([net, net[:, :1]], 1)
    p = grid(net, loop=True, name=name, **k).outward()
    if loop:
        return join([p], name)
    ends = [grid(np.stack([net[:m, i], net[m:, i][::-1]]), name=name, **k) for i in (0, -1)]
    return join([p] + ends, name)


def ball(c, r, n=12, m=7, name="ball", squash=(1, 1, 1), **k):
    a = np.linspace(0, np.pi, m)
    p = lathe(np.stack([np.sin(a), -np.cos(a)], 1) * 1.0, n, name=name, **k)
    p.X[:, :3] = p.X[:, :3] * r * np.asarray(squash, float) + np.asarray(c, float)
    p.uv = p.uv * r
    return p


def facets(p, gap=.004):
    """Flat faces with hard edges, for gems and crystals."""
    p = triangles(p)
    T = p.F[:, :3]
    Q = p.X[T]
    Q = Q + (Q.mean(1, keepdims=True) - Q) * gap
    i = np.arange(3 * len(T)).reshape(-1, 3)
    return dataclasses.replace(p, X=Q.reshape(-1, p.X.shape[1]), F=np.c_[i, i[:, 2]].astype(np.int32), uvF=np.c_[p.uvF[:, :3], p.uvF[:, 2]].astype(np.int32))  # one picture, hard edges


def gem(c, r, normal=(0, 0, 1), n=8, height=.7, name="gem", up=(0, 1, 0), stretch=1.0, **k):
    """Cut stone: table, crown and pavilion."""
    pr = np.array([[0, height * .55], [.55, height * .55], [.88, height * .25], [1.0, 0], [.55, -height * .5], [0, -height * .8]]) * r
    k = dict(fabric="glass", color="#eef4f8") | k
    p = lathe(pr[1:], n, name=name, **k)
    a = np.arange(n) / n * 2 * np.pi
    top = cap(np.stack([pr[1, 0] * np.sin(a), 0 * a + pr[1, 1], pr[1, 0] * np.cos(a)], 1), 1, 0, (0, 1, 0), name=name, **k)
    top.X[:, 1] += r * 1e-3
    body = facets(p.outward())
    p = join([body, top], name, 0)
    z = geom.normalize(np.asarray(normal, float))
    x = geom.normalize(np.cross(up, z))
    p.X[:, 2] *= stretch
    M = np.stack([x, z, np.cross(x, z)], 1)
    p.X[:, :3] = p.X[:, :3] @ M.T + np.asarray(c, float)
    return p


def turned(p, M, c=(0, 0, 0)):
    """Part with its points turned by the columns of M and moved to c."""
    return p.moved(np.asarray(M, float), c)


def basis(z, up=(0, 1, 0)):
    """Matrix whose columns are x, y, z of a frame that looks along z."""
    z = geom.normalize(np.asarray(z, float))
    x = geom.normalize(np.cross(up, z))
    return np.stack([x, np.cross(z, x), z], 1)


def links(C, N, length, width, wire, roll=(0.0, np.pi / 2), pitch=None, closed=True, n=14, m=6, flat=1.0, name="chain", **k):
    """Chain along the curve C (dense points). N: directions away from the body. roll: turn of the links, one after another."""
    C, N = np.asarray(C, float), np.asarray(N, float)
    q = np.concatenate([C, C[:1]]) if closed else C
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    pitch = pitch or length - 2.1 * wire
    cnt = max(3, round(d[-1] / pitch))
    if closed and cnt % len(roll):
        cnt += len(roll) - cnt % len(roll)
    s = (np.arange(cnt) + .5) * d[-1] / cnt
    nq = np.concatenate([N, N[:1]]) if closed else N
    at = lambda A, x: np.stack([np.interp(x, d, A[:, j]) for j in range(3)], 1)
    P, Z = at(q, s), geom.normalize(at(nq, s))
    T = geom.normalize(at(q, np.clip(s + pitch * .5, 0, d[-1])) - at(q, np.clip(s - pitch * .5, 0, d[-1])))
    B = geom.normalize(np.cross(Z, T))
    Z = np.cross(T, B)
    a = np.arange(n) / n * 2 * np.pi
    L, w = length / 2 - wire / 2, width / 2 - wire / 2
    e = np.stack([np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .75 * L, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .75 * w], 1)
    base = tube(np.c_[e[:, 0], 0 * a, e[:, 1]], oval(wire, wire * flat, m), (0, 1, 0), closed=True, name=name, **k)
    X, F, uv, uvF = [], [], [], []
    for i in range(cnt):
        r = roll[i % len(roll)]
        y = Z[i] * np.cos(r) + B[i] * np.sin(r)
        M = np.stack([T[i], y, np.cross(T[i], y)], 1)
        X.append(base.V @ M.T + P[i]), F.append(base.F + i * len(base.X))
    X = np.concatenate(X)
    uvF = np.concatenate([base.uvF] * cnt)  # all links share one picture
    return dataclasses.replace(base, X=X, F=np.concatenate(F).astype(np.int32), uvF=uvF)


class Solid:
    """Smooth stand-in for a region of the template body: distances on a grid, hollows narrower than 2 * close filled."""

    def __init__(self, lo, hi, close=.012, soft=1.5, h=.0035, V=None, faces=None):
        from scipy.ndimage import distance_transform_edt, gaussian_filter

        V = REF if V is None else V
        SF = fit.skin()[0] if faces is None else faces
        s = geom.Surface(V, SF)
        self.lo, self.h = np.asarray(lo, float), h
        n = np.ceil((np.asarray(hi, float) - self.lo) / h).astype(int)
        G = np.stack(np.meshgrid(*[self.lo[k] + np.arange(n[k]) * h for k in range(3)], indexing="ij"), -1)
        sd = s.signed_distance(G.reshape(-1, 3))[0].reshape(n).astype(np.float32)
        if close:
            far = sd >= close
            d, ix = distance_transform_edt(~far, sampling=h, return_indices=True)
            sd = np.minimum(np.where(far, sd, sd[tuple(ix)] - d), sd)
        self.G = G
        self.sd = gaussian_filter(sd.astype(np.float32), soft)
        self.grad()

    def grad(self):
        self.d = np.gradient(self.sd, self.h)
        return self

    def val(self, P, A=None):
        from scipy.ndimage import map_coordinates

        c = (np.asarray(P)[..., :3] - self.lo) / self.h
        return map_coordinates(self.sd if A is None else A, c.reshape(-1, 3).T, order=1, mode="nearest").reshape(c.shape[:-1])

    def normal(self, P):
        return geom.normalize(np.stack([self.val(P, a) for a in self.d], -1))

    def hit(self, O, D, far=.3, off=0.0, n=160):
        """Points where rays from inside leave the solid grown by off."""
        O, D = np.broadcast_arrays(np.asarray(O, float), np.asarray(D, float))
        r = np.linspace(0, far, n)
        f = self.val(O[..., None, :] + D[..., None, :] * r[:, None]) - (off[..., None] if np.ndim(off) else off)
        k = (f[..., 1:] > 0) & (f[..., :-1] <= 0)
        j = np.where(k.any(-1), k.argmax(-1), 0)
        f0, f1 = np.take_along_axis(f, j[..., None], -1)[..., 0], np.take_along_axis(f, j[..., None] + 1, -1)[..., 0]
        w = np.clip(-f0 / np.where(np.abs(f1 - f0) < 1e-9, 1, f1 - f0), 0, 1)
        return O + D * (r[j] + (r[1] - r[0]) * w)[..., None]

    def snap(self, P, off=0.0, rounds=4):
        P = np.array(P, float)
        for _ in range(rounds):
            g = np.stack([self.val(P, a) for a in self.d], -1)
            P[..., :3] -= np.clip((self.val(P) - off) / np.maximum((g ** 2).sum(-1), .2), -.01, .01)[..., None] * g
        return P

    def around(self, c, y, a, off=0.0, far=.3):
        """Points at heights y (n, m) and angles a (n, m; 0 front, + left) seen from the vertical axis c = (x, z) or function of y."""
        y, a = np.broadcast_arrays(np.asarray(y, float), np.asarray(a, float))
        q = np.stack([np.broadcast_to(v, y.shape) for v in (c(y) if callable(c) else c)], -1)
        O = np.stack([q[..., 0], y, q[..., 1]], -1)
        return self.hit(O, np.stack([np.sin(a), 0 * a, np.cos(a)], -1), far, off)


class Canvas:
    """Pictures of the finished pattern: colour, height and roughness, painted with fields that are measured in metres."""

    def __init__(self, parts, uv, uvF, F, X, part_of, metres, size, names):
        self.size, self.metres, self.texel = size, metres, metres / size
        R = self.R = geom.UVRaster(uv, uvF, size)
        self.mask = R.mask
        f = np.zeros(R.tri.shape, np.int64)
        f[R.mask] = R.face_of_tri[R.tri[R.mask]]
        self.part = np.where(R.mask, part_of[f], -1)
        self.names = names
        self.X = R.interpolate(X.astype(np.float32), F)  # (h, w, 3+k)
        self.P = self.X[..., :3]
        self.C = np.zeros((size, size, 3), np.float32) + .5
        self.H = np.zeros((size, size), np.float32)  # metres
        self.area = np.zeros((size, size), np.uint8)
        for i, p in enumerate(parts):
            m = self.part == i
            self.C[m] = rgb(p.color) / 255.0
            self.area[m] = p.area
        self.O = np.select([self.part == i for i, p in enumerate(parts) if p.opacity < 1], [p.opacity for p in parts if p.opacity < 1], 1.0).astype(np.float32) if any(p.opacity < 1 for p in parts) else None
        self.rng = np.random.default_rng(7)

    def at(self, *names):
        """Mask of the parts whose name starts with one of these."""
        ids = [i for i, n in enumerate(self.names) if n.startswith(names)]
        return np.isin(self.part, ids)

    def col(self, k):
        return self.X[..., 3 + k]

    def noise(self, freq, octaves=4, seed=0, P=None):
        P = self.P if P is None else P
        return noise.fbm(P.reshape(-1, 3).astype(np.float64) * freq, 1.0, octaves, seed=seed).reshape(self.mask.shape).astype(np.float32)

    def fill(self, m, color, area=None, soft=None):
        c = rgb(color) / 255.0 if isinstance(color, str) else np.asarray(color, np.float32)
        w = (m.astype(np.float32) if soft is None else np.clip(.5 + m / max(soft, 1e-9) * .5, 0, 1))[..., None]
        self.C = self.C + (c - self.C) * w
        if area is not None:
            self.area = np.where(w[..., 0] > .5, area, self.area).astype(np.uint8)

    def shade(self, w):
        """Multiply the colour."""
        self.C *= np.asarray(w, np.float32)[..., None]

    def edge(self, f, m, step=.0011, soft=.0004, dark=.35, shadow=.0016):
        """An upper layer that lies where f > 0: a step in height, a dark line where it ends and a worn rim."""
        w = np.clip(.5 + f / (2 * soft), 0, 1)
        w = w * w * (3 - 2 * w)
        self.H += step * w * m
        below = np.exp(-np.clip(-f, 0, None) / shadow) * (f <= 0) * m
        rim = np.exp(-((f - soft) / (soft * 1.2)) ** 2) * m
        self.shade(1 - dark * below - .12 * rim)

    def groove(self, f, m, width=.0008, depth=.0006, dark=.3):
        g = np.exp(-(f / width) ** 2) * m
        self.H -= depth * g
        self.shade(1 - dark * g)

    def ridge(self, f, m, width=.001, height=.0008):
        self.H += height * np.exp(-(f / width) ** 2) * m

    def lines(self, f, m, least=.012):
        """The line f = 0 inside m as polylines of pixel positions."""
        k = cv2.erode(m.astype(np.uint8), np.ones((3, 3)))
        g = ((f > 0) & m).astype(np.uint8)
        out = []
        near = np.abs(f) < 2.2 * self.texel
        for c in cv2.findContours(g, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
            c = c[:, 0]
            ok = near[c[:, 1], c[:, 0]] & (k[c[:, 1], c[:, 0]] > 0)
            if ok.all():
                runs = [np.concatenate([c, c[:1]])]
            else:
                s = int(np.nonzero(~ok)[0][0])
                c, ok = np.roll(c, -s, 0), np.roll(ok, -s)
                e = np.nonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))[0].reshape(-1, 2)
                runs = [c[a:b_] for a, b_ in e]
            for q in runs:
                if len(q) * self.texel > least:
                    q = q.astype(np.float64)
                    pad = 6
                    q = cv2.GaussianBlur(q.astype(np.float32).reshape(-1, 1, 2), (1, 0) if False else (1, 13), 3.0, borderType=cv2.BORDER_REPLICATE).reshape(-1, 2)
                    out.append(q)
        return out

    def stitch(self, f, m, color="#d8cfc0", length=.0030, gap=.0010, width=.00075, height=.00035, sink=.00035):
        """A seam along f = 0: threads that lie in a small valley."""
        z = np.zeros(self.mask.shape, np.uint8)
        t = self.texel
        for q in self.lines(f, m):
            c = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]) * t
            n = max(1, round(c[-1] / (length + gap)))
            s = np.arange(n) * c[-1] / n
            ln = c[-1] / n * length / (length + gap)
            at = lambda x: np.stack([np.interp(x, c, q[:, 0]), np.interp(x, c, q[:, 1])], 1)
            a, b_ = at(s), at(s + ln)
            for u, v in zip((a * 16).round().astype(int).tolist(), (b_ * 16).round().astype(int).tolist()):
                cv2.line(z, u, v, 255, max(1, round(width / t)), cv2.LINE_AA, 4)
        w = z.astype(np.float32) / 255
        if not w.any():
            return
        self.groove(f, m, width * 1.1, sink, .22)
        r = cv2.GaussianBlur(w, (0, 0), max(.6, width / t * .22))
        self.H += height * r
        c = rgb(color) / 255.0 * (.72 + .28 * r)[..., None]
        self.C = self.C + (c - self.C) * (w * .95)[..., None]

    def dots(self, f, m, spacing=.004, radius=.0008, depth=.0007, color=None, every=None):
        """Punched holes along f = 0. every: [radius, radius ...] pattern of sizes."""
        t = self.texel
        z = np.zeros(self.mask.shape, np.uint8)
        for q in self.lines(f, m):
            c = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]) * t
            for i, s in enumerate(np.arange(spacing / 2, c[-1], spacing)):
                r = (every or [radius])[i % len(every or [1])]
                cv2.circle(z, (int(np.interp(s, c, q[:, 0]) * 16), int(np.interp(s, c, q[:, 1]) * 16)), int(r / t * 16), 255, -1, cv2.LINE_AA, 4)
        self.holes(z, depth, color)

    def holes(self, z, depth=.0007, color=None):
        w = z.astype(np.float32) / 255
        self.H -= depth * cv2.GaussianBlur(w, (0, 0), .8)
        c = np.array([.05, .04, .035]) if color is None else rgb(color) / 255.0
        self.C = self.C + (c - self.C) * (w * .85)[..., None]

    def crease(self, w, along, across, depth=.0006, freq=130, seed=1, dark=.18):
        """Folds of worn leather. w: where (0..1), along: coordinate that runs along the folds, across: over them (metres)."""
        P = np.stack([along * freq * .16, across * freq, np.zeros_like(along)], -1)
        P[..., 1] += .8 * self.noise(40, 3, seed + 5) * 1.0
        n = noise.fbm(P.reshape(-1, 3).astype(np.float64), 1.0, 3, seed=seed).reshape(w.shape).astype(np.float32)
        n = np.abs(n)
        r = np.exp(-(n / .07) ** 2) * w  # narrow valleys between round bulges
        self.H += depth * (1.5 * np.minimum(n, .5) * w - .8 * r)
        self.shade(1 - dark * r)

    def worn(self, m, amount=.10, freq=22, seed=3):
        """Uneven colour."""
        self.shade(1 + m * (amount * (self.noise(freq, 5, seed)) + amount * .4 * self.noise(freq * 9, 3, seed + 1)))


def plates(parts, own, G, V):
    """(number of the stiff plate per point, 0 = bends; the bones chosen for plate 1, 2, ...)"""
    ids, ride, of = {}, [], np.zeros(len(parts), np.uint8)
    for i, p in enumerate(parts):
        if p.plate:
            right = bool(p.V[:, 0].mean() < -.02)  # the copy for the other side
            key = (p.plate, right)
            if key not in ids:
                ids[key] = len(ids) + 1
                ride.append({n.replace("left_", "right_") if right else n: w for n, w in p.ride})
            of[i] = ids[key]
    out = np.zeros(len(V), np.uint8)
    out[G] = of[own][:, None]
    return out, ride


def _from_nets(nets, parts, Y, G, uvG, region, own, src, isl, keys, old, want, count):
    """Faces of all tiers: what is a net from its rows and columns, the rest from the simplifier."""
    from outfit_kit import lighter

    on = np.zeros(count, bool)
    for q in nets.all:
        on[q[4][q[4] >= 0]] = True
    netted = np.zeros(len(parts), bool)
    netted[[q[0] for q in nets.all]] = True
    of = np.zeros(len(parts), region.dtype)
    of[own] = region
    keep, first = np.array([p.keep for p in parts]), np.array([p.first for p in parts])
    free, more = ~on[src], {}
    share = .5 * tris(G[free & ~netted[own]]) / max(tris(G), 1) if (free & ~netted[own]).any() else 0
    for t, n in want.items():
        q = free & (keep[own] >= t) & (first[own] <= t) & (~netted[own] | (t < 3))  # the end of a small tube goes at tiers 3 and 4
        g, u, r = G[q], uvG[q], region[q]
        if t > 1 and len(g) and tris(g) > max(share * n, 60):
            g, u, r = lighter(Y, g, np.asarray(NOW[0]), u, r, int(max(share * n, 60)))
        more[t] = geom.as_quads(g).astype(np.int32), geom.as_quads(u).astype(np.int32), r
    made, _ = nets.tiers(parts, Y, isl, keys, old, want, lambda t: tris(more[t][0]) if len(more[t][0]) else 0)
    out = {}
    for t, (F, U, w) in made.items():
        q, s = (keep[w] >= t) & (first[w] <= t), "" if t == 1 else str(t)
        out |= {"F" + s: np.concatenate([F[q], more[t][0]]).astype(np.int32), "uvF" + s: np.concatenate([U[q], more[t][1]]).astype(np.int32), "region" + s: np.concatenate([of[w[q]], more[t][2]]).astype(np.uint8)}
    return out


NOW = [None]  # the packed uv points of the item in the making


def build(info, parts, paint=None, size=None, heel=0.0, drop=0.0, mirror=False, body=None, max_size=2048, texel=.00028, lod=None, relief=1.0, ao_reach=.05, X_store=None, nets=False):
    """Make an item from parts. mirror: a second copy for the right side with the same picture. paint(canvas): draws the details.
    nets: tiers 1 to 4 are made from the rows and columns of the parts (outfit_nets.py) and not by the simplifier: for plates."""
    t0 = time.time()
    parts = [tidy(p) for p in parts if len(p.F)]
    w = max(p.X.shape[1] for p in parts)
    X, F, uv, uvF, own, n, m = [], [], [], [], [], 0, 0
    if nets:
        from outfit_nets import Nets

        nets = Nets()
    for i, p in enumerate(parts):
        for q in p.nets if nets else ():
            nets.add(i, q, n, m, sum(map(len, F)))
        X.append(np.pad(p.X, ((0, 0), (0, w - p.X.shape[1])))), F.append(p.F + n), uv.append(p.uv), uvF.append(p.uvF + m), own.append(np.full(len(p.F), i))
        n += len(p.X)
        m += len(p.uv)
    X, F, uv, uvF, own = np.concatenate(X), np.concatenate(F).astype(np.int32), np.concatenate(uv), np.concatenate(uvF).astype(np.int32), np.concatenate(own)
    # islands never share uv points and are never mirrored
    T = geom.triangulate(uvF)[0]
    isl = atlas.islands(uv, uvF)
    # long strips are cut into lengths, otherwise one unrolled strap decides how wide the picture is
    q = uv[T]
    side = 1.3 * np.sqrt(np.abs(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])).sum() / 2)
    lo, hi = np.full((isl.max() + 1, 2), np.inf), np.full((isl.max() + 1, 2), -np.inf)
    for c in range(4):
        np.minimum.at(lo, isl, uv[uvF[:, c]]), np.maximum.at(hi, isl, uv[uvF[:, c]])
    ax, ext = (hi - lo).argmax(1), np.maximum((hi - lo).max(1), 1e-9)
    cnt = np.ceil(ext / side).astype(int)
    mid = uv[uvF].mean(1)[np.arange(len(uvF)), ax[isl]]
    isl = np.unique(isl.astype(np.int64) * 4096 + np.clip(((mid - lo[isl, ax[isl]]) / ext[isl] * cnt[isl]).astype(int), 0, cnt[isl] - 1), return_inverse=True)[1].reshape(-1)
    key = isl[:, None].astype(np.int64) * (len(uv) + 1) + uvF
    k, inv = np.unique(key, return_inverse=True)
    uv_keys, uv_old = k, len(uv)
    uv, uvF = uv[k % (len(uv) + 1)].astype(float), inv.reshape(uvF.shape).astype(np.int32)
    T, fi = geom.triangulate(uvF)
    U = uv[T]
    d = (U[:, 1, 0] - U[:, 0, 0]) * (U[:, 2, 1] - U[:, 0, 1]) - (U[:, 1, 1] - U[:, 0, 1]) * (U[:, 2, 0] - U[:, 0, 0])
    neg = np.bincount(isl[fi], d, isl.max() + 1) < 0
    ui = np.zeros(len(uv), int)
    ui[uvF] = isl[:, None]
    uv[neg[ui], 0] *= -1
    uv, metres = atlas.pack(uv, uvF, isl, cells=560, pad=2)
    size = size or int(np.clip(2 ** np.ceil(np.log2(metres / texel) - .25), 128, max_size))
    # regions
    regs, rid = [], {}
    for p in parts:
        r = p.region or p.fabric
        if r not in rid:
            rid[r] = len(regs)
            regs.append({"name": r, "fabric": p.fabric, "dye": p.area})
    region = np.array([rid[p.region or p.fabric] for p in parts], np.uint8)[own]
    cv = Canvas(parts, uv, uvF, F, X, own, metres, size, [p.name for p in parts])
    if paint:
        paint(cv)
    info = {"metres": round(float(metres), 5), "ref": "template", "maps": {}, "shell": True, "subdiv": 0} | info
    folder = library.ITEMS.parent / ".build" / info["id"]  # the old item stays complete and usable until the new one is finished
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    pad = max(4, size // 256)
    col = geom.dilate((np.clip(cv.C, 0, 1) * 255 + .5).astype(np.uint8), cv.mask, pad)
    Image.fromarray(col).save(folder / "color.jpg", quality=92, subsampling=0)
    info["maps"]["color"] = "color.jpg"
    if cv.O is not None:
        Image.fromarray(geom.dilate((np.clip(cv.O, 0, 1) * 255).astype(np.uint8)[..., None], cv.mask, pad)[..., 0]).save(folder / "alpha.png", optimize=True)
        info["maps"]["alpha"] = "alpha.png"
    areas = sorted(set(np.unique(cv.area[cv.mask]).tolist()) - {0})
    info["colors"] = ["#%02x%02x%02x" % tuple(int(x) for x in np.median(col[cv.mask & (cv.area == a)], 0)) for a in areas]
    if len(areas) > 1:
        M = geom.dilate(np.stack([(cv.area == a) * np.uint8(255) for a in areas] + [np.zeros_like(cv.area)] * (3 - len(areas)), -1), cv.mask, pad)
        Image.fromarray(M).save(folder / "mask.png", optimize=True)
        info["maps"]["mask"] = "mask.png"
    for r in regs:
        r["dye"] = areas.index(r["dye"]) + 1 if r["dye"] in areas else 0
    if np.abs(cv.H[cv.mask]).max(initial=0) > 1e-6:
        # heights end at the border of each piece
        s = slopes(cv.H, cv.texel, cv.mask) * relief
        inner = cv2.erode(cv.mask.astype(np.uint8), np.ones((3, 3)))[..., None]
        normal_picture(np.clip(s, -1.6, 1.6) * inner, cv.mask, folder / "normal.jpg")
        info["maps"]["normal"] = "normal.jpg"
    V, G = X[:, :3], F
    # sew what belongs together
    from scipy.spatial import cKDTree

    pr = cKDTree(V).query_pairs(2e-6, output_type="ndarray")
    if len(pr):
        pt = np.zeros(len(V), int)
        pt[F] = own[:, None]
        pr = pr[pt[pr[:, 0]] == pt[pr[:, 1]]]
    if len(pr):
        _, lab = sp.csgraph.connected_components(sp.coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(V),) * 2), directed=False)
        first = np.full(lab.max() + 1, len(V))
        np.minimum.at(first, lab, np.arange(len(V)))
        G = first[lab][F].astype(np.int32)
        if nets:
            nets.map(first[lab])
    G, uvG, region, own, src = clean(G, uvF, region, own, np.arange(len(G)))
    shade_map(V, G, uv, uvG, folder, body, 1024 if size > 1024 else 512, ao_reach)
    info["maps"]["ao"] = "ao.png"
    keep, first_ = np.array([p.keep for p in parts])[own], np.array([p.first for p in parts])[own]
    Y = unheel(V - [0, drop, 0], G, heel) if heel else V
    used = np.unique(G)
    at = np.full(len(Y), -1)
    at[used] = np.arange(len(used))
    Y, G = Y[used], at[G].astype(np.int32)
    if nets:
        nets.map(at)
    one = first_ == 1
    mesh = dict(V=Y, F=G[one], uv=uv, uvF=uvG[one], region=region[one])
    if any(p.plate for p in parts):
        mesh["plate"], info["ride"] = plates(parts, own, G, Y)
    kind = kind_of(info)
    NOW[0] = uv
    from outfit_kit import LOD, lighter

    if nets:
        mesh |= _from_nets(nets, parts, Y, G, uvG, region, own, src, isl, uv_keys, uv_old, {1: 85000} | (lod or LOD[kind]), len(F))
        used = np.unique(np.concatenate([mesh[k].ravel() for k in ("F", "F2", "F3", "F4") if k in mesh]))
        at = table(used, len(Y)).astype(np.int32)
        Y = mesh["V"] = Y[used]
        mesh |= {k: at[mesh[k]] for k in ("F", "F2", "F3", "F4") if k in mesh} | ({"plate": mesh["plate"][used]} if "plate" in mesh else {})
    for t, want in (lod or LOD[kind]).items() if not nets else ():
        q = (keep >= t) & (first_ <= t)
        g, u, r = G[q], uvG[q], region[q]
        want = want // (2 if mirror else 1)
        if tris(g) > want * 1.1:
            g, u, r = lighter(Y, g, uv, u, r, want)
        elif (q == one).all():
            continue
        mesh |= {f"F{t}": geom.as_quads(g).astype(np.int32), f"uvF{t}": geom.as_quads(u).astype(np.int32), f"region{t}": r}
    if mirror:
        n = len(Y)
        mesh["V"] = np.concatenate([Y, Y * [-1, 1, 1]])
        for t in ("", "2", "3", "4"):
            if "F" + t in mesh:
                mesh["F" + t] = np.concatenate([mesh["F" + t], flip(mesh["F" + t]) + n])
                mesh["uvF" + t] = np.concatenate([mesh["uvF" + t], flip(mesh["uvF" + t])])
                mesh["region" + t] = np.concatenate([mesh["region" + t]] * 2)
    info["regions"] = regs
    info |= {k: v for k, v in OWN.items() if k not in info}
    library.save(info, mesh, folder)
    home, new = library.ITEMS / info["id"], sorted((f.name for f in folder.iterdir()), key=lambda n: (n == "item.json", n == "mesh.npz", n))
    home.mkdir(parents=True, exist_ok=True)
    for n in new:
        os.replace(folder / n, home / n)
    for f in home.glob("*.*"):
        if f.name not in new and f.name != "thumb.jpg":
            f.unlink()
    shutil.rmtree(folder, ignore_errors=True)
    if not any(folder.parent.iterdir()):
        folder.parent.rmdir()
    print(f"{info['id']}: {tris(mesh['F'])} triangles, {', '.join(str(tris(mesh['F' + t])) for t in '234' if 'F' + t in mesh)}, {metres:.2f} m, {size} px, {len(parts)} parts, {time.time() - t0:.1f} s", flush=True)
    return info
