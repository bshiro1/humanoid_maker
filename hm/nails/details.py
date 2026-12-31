"""What time and use write on hands and feet: raised veins, tendons, the hollows between them, creases over the toe joints.

Paths are laid on the template (left side, metres), so they sit at the same anatomical place on every body; each person gets own
wobble and branches. `paint` draws them into the skin pictures that hm/skin made, `hollows` is the coarse part as a sculpted offset
(tools/build_nails.py writes it to data/base/toes.npz as "old").
"""
from __future__ import annotations

import functools
import math

import numba as nb
import numpy as np
from scipy.spatial import cKDTree

from .. import geom, model
from ..noise import fbm
from .plate import smooth, table

FIVE = ("index", "middle", "ring", "pinky")


def _joint(name):
    b = model.base()
    return b.joints[b.joint_names.index("left_" + name)].astype(float)


@functools.lru_cache(maxsize=1)
def ground():
    """The template skin of the left hand's back and the left instep, and which way is out."""
    from . import template

    b = model.base()
    V = template(.5).astype(np.float64)
    F = b.F[b.faces_of("body")]
    F = F[(V[F][:, :, 0] > .1).all(1)]
    kn = [_joint(f"hand_{f}_1") for f in FIVE]
    out = geom.normalize(np.cross(kn[3] - kn[0], np.mean(kn, 0) - _joint("hand")))
    up = table()["axes"].mean(0)[2, 2]
    out = out if out @ up > 0 else -out
    return V, geom.Surface(V, F), kn, out


def _drop(P, n, far=.03):
    """Lay points onto the skin from outside along -n."""
    _, S, _, _ = ground()
    n = np.broadcast_to(n, P.shape)
    t, tri = S.raycast(P + n * far, -n, tmax=2 * far)
    return np.where((tri >= 0)[:, None], P + n * (far - np.where(tri >= 0, t, 0))[:, None], P)


def _curve(points, n, r=None, wob=0.0, step=.0006):
    """A smooth line through points, wobbling sideways like a vessel, laid on the skin."""
    from scipy.interpolate import CubicSpline

    Q = np.asarray(points, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    t = np.linspace(0, s[-1], max(int(s[-1] / step), 8))
    P = CubicSpline(s, Q)(t) if len(Q) > 2 else Q[0] + (Q[1] - Q[0]) * (t / s[-1])[:, None]
    n = np.asarray(n, float)
    if wob and r is not None:
        T = geom.normalize(np.gradient(P, axis=0))
        side = geom.normalize(np.cross(T, n))
        k = r.uniform(0, 6.28, 3)
        a = np.sin(t / .0088 + k[0]) * .55 + np.sin(t / .0051 + k[1]) * .30 + np.sin(t / .019 + k[2]) * .8
        P = P + side * (wob * a * np.sin(np.pi * np.clip(t / s[-1], 0, 1)) ** .5)[:, None]
    return _drop(P, n), t / s[-1]


def _uneven(t, r):
    """Vessels swell and sink along their way."""
    k = r.uniform(0, 6.28, 3)
    n = len(t) * .0006
    return np.clip(.78 + .20 * np.sin(t * n / .0062 + k[0]) + .16 * np.sin(t * n / .0027 + k[1]) + .12 * np.sin(t * n / .013 + k[2]), .25, 1.15)


def _foot():
    """Knuckles of the toes on the instep, the front of the ankle, up."""
    c = table()["c"].mean(0)[5:].astype(float)
    M = c + np.array([[-.004, 0, -.055], [-.004, 0, -.057], [-.003, 0, -.054], [-.001, 0, -.050], [.000, 0, -.046]])
    A = _joint("foot")
    return c, M, A


INSTEP = geom.normalize(np.array([0.10, 1.0, .32]))


def tendons(kind):
    """[(points, strength per point)]"""
    out = []
    if kind == "hand":
        _, _, kn, n = ground()
        w = _joint("hand")
        x = kn[0] - kn[3]
        for i, k in enumerate(kn):
            P, t = _curve([k + (k - w) * -.06, w + (k - w) * .5 + x * (.10 - .06 * i), w + (k - w) * .06 + x * (.10 - .05 * i)], n)
            out.append((P, smooth(0, .14, t) * smooth(1.0, .45, t) * (.9, 1.0, .85, .7)[i]))
    else:
        _, M, A = _foot()
        q = A + [0, .022, .040]
        for i, m in enumerate(M):
            P, t = _curve([m, .5 * m + .5 * q + [(-.006, -.001, .001, .002, .004)[i], .006, 0], q + [(-.010, -.002, .001, .003, .005)[i], 0, 0]], INSTEP)
            out.append((P, smooth(0, .15, t) * smooth(1.05, .5, t) * (1.25, .9, .85, .75, .45)[i]))
    return out


def veins(kind, r):
    """[(points, strength, half width in mm)] for one person's left side."""
    out = []
    j = lambda s=.0022: r.normal(0, s, 3)
    add = lambda pts, n, k, w: out.append((lambda c: (c[0], k * smooth(0, .12, c[1]) * smooth(1, .86, c[1]) * _uneven(c[1], r), w))(_curve(pts, n, r, .0011)))
    if kind == "hand":
        _, _, kn, n = ground()
        w = _joint("hand")
        x = kn[0] - kn[3]
        at = lambda a, c: w + a * (np.mean(kn, 0) - w) + (c - .5) * x  # along the hand 0 wrist .. 1 knuckles, across 0 little finger .. 1 index finger
        web = [at(.99, c) + j(.0012) for c in (.17, .50, .83)]
        m1, m2 = at(.52, .30) + j(), at(.50, .78) + j()
        add([web[0], at(.75, .20) + j(), m1, at(.20, .22) + j(), at(-.25, .20) + j()], n, 1.0, 1.55)
        add([web[1], at(.78, .43) + j(), m1], n, .85, 1.25)
        add([web[2], at(.74, .80) + j(), m2, at(.18, .92) + j(), at(-.28, 1.0) + j()], n, .95, 1.45)
        add([m1, at(.38, .52) + j(), m2 + (at(.2, .85) - m2) * .3], n, .70, 1.15)
        if r.random() < .6:
            add([web[1], at(.70, .62) + j(), m2], n, .55, 1.0)
        add([at(.86, 1.02) + j(), at(.60, 1.06) + j(), at(.18, .95) + j()], n, .6, 1.2)
    else:
        c, M, A = _foot()
        n = INSTEP
        arch = [m + [0, 0, -.021 - .006 * r.random()] + j(.0015) for m in M]
        add([arch[0] + [-.012, -.012, .012], arch[0], arch[1], arch[2], arch[3], arch[4], arch[4] + [.008, -.012, .0]], n, .95, 1.65)
        for i in range(4):
            if i == 0 or r.random() < .85:
                add([.5 * (M[i] + M[i + 1]) + [0, 0, .010], .5 * (M[i] + M[i + 1]) + [0, 0, -.006] + j(.001), (lambda q: arch[i] * (1 - q) + arch[i + 1] * q)(r.uniform(.25, .75))], n, .7, 1.15)
        add([arch[0], M[0] + [-.004, .02, -.048] + j(), A + [-.020, .012, .036] + j(), A + [-.026, .045, .022]], geom.normalize(np.array([-.55, .8, .4])), 1.0, 1.9)
        add([arch[2] + [0, 0, 0], A + [.004, -.02, .062] + j(), A + [-.012, .010, .042] + j()], n, .75, 1.35)
        add([arch[4], M[4] + [.004, .02, -.040] + j(), A + [.022, .010, .032] + j()], n, .65, 1.25)
    return out


def _field(lines, Q, pad=.009):
    """For points Q: summed soft ridges 0..1. lines: (points, strength, half width mm)."""
    H = np.zeros(len(Q), np.float32)
    for P, k, w in lines:
        lo, hi = P.min(0) - pad, P.max(0) + pad
        f = np.nonzero(((Q > lo) & (Q < hi)).all(1))[0]
        if not len(f):
            continue
        d, i = cKDTree(P).query(Q[f], distance_upper_bound=w * .0036, workers=2)
        ok = np.isfinite(d)
        h = np.asarray(k)[i[ok]] * np.exp(-((d[ok] * 1000 / w) ** 2))
        H[f[ok]] = np.maximum(H[f[ok]], h) + .15 * np.minimum(H[f[ok]], h)
    return H


def _drawn(lines, p, size):
    """The field of a patch. Veins are millimetres wide, so a quarter of the pixels of a big picture is enough."""
    import cv2

    q = max(size // 2048, 1)
    m = p.mask[::q, ::q]
    h = np.zeros(m.shape, np.float32)
    h[m] = _field(lines, np.stack([p.x[::q, ::q][m], p.y[::q, ::q][m], p.h[::q, ::q][m]], -1) * 1e-3)
    if q == 1:
        return h
    y, x = np.mgrid[0:p.shape[0], 0:p.shape[1]].astype(np.float32) / q
    return cv2.remap(h, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * p.mask


def hollows():
    """(nv, 3) metres: how the back of hands and feet sinks in between the tendons of a very old person (left and right)."""
    b = model.base()
    V, S, kn, n = ground()
    out = np.zeros((b.nv, 3), np.float32)
    ids = np.unique(b.F[b.faces_of("body")])
    ids = ids[V[ids, 0] > .1]
    N = np.zeros_like(V)
    N[:] = geom.vertex_normals(V, b.F[b.faces_of("body")])
    # hand
    w = _joint("hand")
    ax = np.mean(kn, 0) - w
    x = kn[0] - kn[3]
    ex, ez = geom.normalize(x - ax * (x @ ax) / (ax @ ax)), ax / (ax @ ax)
    P = V[ids] - w
    along, across = P @ ez, (P - np.outer(P @ ez, ax)) @ ex / np.linalg.norm(x) + .5
    zone = smooth(.05, .40, along) * smooth(1.02, .80, along) * smooth(-.18, .05, across) * smooth(1.40, 1.0, across) * smooth(.2, .7, N[ids] @ n)
    near = np.nonzero(zone > 0)[0]
    d = np.min([cKDTree(p).query(V[ids[near]])[0] for p, _ in tendons("hand")], 0) * 1000
    out[ids[near]] += (-N[ids[near]] * ((.0021 * smooth(1.5, 6.5, d) - .0007 * smooth(3.0, .5, d)) * zone[near])[:, None]).astype(np.float32)
    # joints of the fingers stay thick while the flesh between them goes
    for f in ("thumb",) + FIVE:
        J = [_joint(f"hand_{f}_{i}") for i in (1, 2, 3, 4)]
        for i in (1, 2):
            a, e = J[i], J[i + 1]
            u = (V[ids] - a) @ (e - a) / ((e - a) @ (e - a))
            r = np.linalg.norm(V[ids] - a - np.outer(u, e - a), axis=1)
            k = smooth(.013, .009, r) * np.clip(1 - np.abs(u - .5) / .5, 0, 1) * (.0006 if i == 1 else .0003)
            out[ids] -= (N[ids] * k[:, None]).astype(np.float32)
        for i, m in ((1, .0007), (2, .0004)):
            k = m * np.exp(-((V[ids] - J[i]) ** 2).sum(1) / .0065 ** 2 * .5) if f != "thumb" or i == 2 else np.zeros(len(ids))
            out[ids] += (N[ids] * (k * (np.linalg.norm(V[ids] - J[i], axis=1) < .016))[:, None]).astype(np.float32)
    # foot
    c, M, A = _foot()
    zone = smooth(A[2] + .030, A[2] + .060, V[ids, 2]) * smooth(M[:, 2].mean() + .012, M[:, 2].mean() - .010, V[ids, 2]) * smooth(.35, .75, N[ids] @ INSTEP) * (V[ids, 1] < .12)
    near = np.nonzero(zone > 0)[0]
    d = np.min([cKDTree(p).query(V[ids[near]])[0] for p, _ in tendons("foot")], 0) * 1000
    out[ids[near]] += (-N[ids[near]] * ((.0017 * smooth(2.0, 7.5, d) - .0009 * smooth(3.5, .5, d)) * zone[near])[:, None]).astype(np.float32)
    out[b.mirror[ids]] += out[ids] * np.array([-1, 1, 1], np.float32)
    return out


# ---------------------------------------------------------------- into the pictures
@functools.lru_cache(maxsize=8)
def _places(kind, side, size, new_toes):
    """Patches of the body picture with template points (millimetres, left side): the skin that carries veins."""
    from . import feet, template
    from .relief import Patch

    b, L = model.base(), model.base().level(1)
    V, _, kn, n = ground()
    if side < 0:
        V = V[b.mirror]
    p = L["part"] == b.part_names.index("body")
    F, U = L["faces"][p], L["uv_faces"][p]
    X = np.asarray(L["S"] @ V)
    C = X[F].mean(1)
    if kind == "hand":
        w = _joint("hand")
        a = np.mean(kn, 0) - w
        on = (np.abs(((C - w) @ a) / (a @ a) - .4) < .85) & (np.linalg.norm(C - w - a * .5, axis=1) < .095)
        o = n
    else:
        A = _joint("foot")
        on = (C[:, 2] > A[2] + .005) & (C[:, 1] < .16) & (C[:, 0] > .1)
        o = INSTEP
    # the other side of the body lies on the same template points: keep the faces whose real vertices are on this side
    real = np.asarray(L["S"] @ b.V)[F[:, 0], 0] * side > 0
    on &= real
    f = np.nonzero(on)[0]
    N = geom.normalize(np.cross(X[F[f, 2]] - X[F[f, 0]], X[F[f, 3]] - X[F[f, 1]])) * side
    f = f[N @ o > -.05]
    f = f[_largest(U[f])]
    out = [Patch(F[f], U[f], L["uv"], (X * 1000).astype(np.float32), size)]
    if kind == "foot" and new_toes:
        uv, uq, q = feet.uvs(side, 2)
        Y = feet._tie(.5)[0]
        out.append(Patch(q, uq, uv, (Y * 1000).astype(np.float32), size))
    return out


def _largest(U):
    """Faces of the biggest connected piece in the picture."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    k, i = np.unique(U, return_inverse=True)
    i = i.reshape(U.shape)
    a = np.repeat(np.arange(len(U)), 4)
    M = sp.csr_matrix((np.ones(len(a)), (a, i.ravel())), shape=(len(U), len(k)))
    _, lab = connected_components(M @ M.T, directed=False)
    return lab == np.bincount(lab).argmax()


def raise_skin(mat, scene, p, h):
    """Add a height layer in micrometres to the skin's displacement or normal picture."""
    from .relief import _bend

    if "displacement" in mat.maps:
        t = scene.textures[mat.maps["displacement"]]
        m = mat.params["displacement_scale"] * 1e6
        q = (t.data[p.at].astype(np.float32) / 65535 - .5) * m + np.where(p.mask, h, 0)
        need = float(np.abs(q).max()) * 2.004
        if need > m:  # the picture's range is too small for this: stretch it
            k = m / need
            d = t.data
            for y in range(0, len(d), 512):
                d[y:y + 512] = np.clip((d[y:y + 512].astype(np.float32) - 32767.5) * k + 32768, 0, 65535).astype(d.dtype)
            mat.params["displacement_scale"] = need * 1e-6
            m = need
        t.data[p.at] = np.where(p.mask, np.clip((q / m + .5) * 65535 + .5, 0, 65535), t.data[p.at]).astype(t.data.dtype)
    elif "normal" in mat.maps:
        _bend(scene.textures[mat.maps["normal"]].data, p, np.where(p.mask, h, 0).astype(np.float32))


def tint(scene, mat, p, k):
    """Multiply the skin's colour (linear light) by k."""
    t = scene.textures[mat.maps["base_color"]].data
    _multiply(t[p.at], p.mask, k.astype(np.float32))


@nb.njit(cache=True, fastmath=True)
def _multiply(c, mask, k):
    for y in range(c.shape[0]):
        for x in range(c.shape[1]):
            if mask[y, x]:
                for i in range(3):
                    q = k[y, x, i]
                    if q != 1:
                        c[y, x, i] = int(min(max(c[y, x, i] * max(q, 0.0) ** (1 / 2.2) + .5, 0.0), 255.0))


@nb.njit(cache=True, fastmath=True)
def _folds(on, b, x, wob, gap, at, bow, k, out):
    """Creases across a toe: thin furrows with soft lips."""
    for j in range(on.shape[0]):
        for i in range(on.shape[1]):
            if on[j, i] > 0:
                h = 0.0
                for m in range(len(at)):
                    d = b[j, i] - (at[m] + bow[m] * x[j, i] ** 2 + wob[j, i])
                    if abs(d) < 2.2:
                        h -= k[m] * (math.exp(-(d / .20) ** 2) - .30 * math.exp(-((abs(d) - .62) / .42) ** 2))
                out[j, i] = h * on[j, i] * gap[j, i]


def strength(ch):
    """How far veins and tendons stand out, 0..1.5: age, lean bodies, men, and the control for visible veins."""
    v = ch.values
    old = float(np.clip(ch.aging, 0, 1.2)) * v.get("body.age_effect", 1)
    fat = np.clip(v.get("body.weight", 0), -1, 1)
    want = v.get("marks.veins", .12) - .12
    vein = (.13 + .10 * ch.sex + .85 * old ** 1.1) * (1 - .55 * fat) + 1.0 * want
    cord = (.22 + .08 * ch.sex + .75 * old) * (1 - .6 * fat)
    return float(np.clip(vein, 0, 1.6)), float(np.clip(cord, 0, 1.4)), old


def paint(ch, scene, tier, toes):
    """Veins and tendons on hands and feet, creases over the toe joints."""
    mat = scene.materials.get("skin_body")
    if mat is None or "base_color" not in mat.maps or tier > 4:
        return
    size = scene.textures[mat.maps["base_color"]].data.shape[0]
    vein, cord, old = strength(ch)
    dark = 1 - float(np.clip(np.mean(mat.base_color) / .45, 0, 1))
    for side in (1, -1):
        for kind in ("hand", "foot"):
            r = ch.rng("cords", f"{kind}{side}")
            V = veins(kind, r)
            T = [(P, k, 1.7) for P, k in tendons(kind)]
            for p in _places(kind, side, size, bool(toes)):
                a, c = _drawn(V, p, size), _drawn(T, p, size)
                raise_skin(mat, scene, p, (430 if kind == "hand" else 620) * vein * a + 300 * cord * c)
                k = min(vein, 1.2) * a * (.8 + .5 * p.noise(6.0, 5, 2)) * (1 - .55 * dark) * (1 if kind == "hand" else .75)
                if kind == "foot":  # more blood shows in the toes and along the outer edge than on the instep
                    warm = smooth(92, 128, p.h) * smooth(60, 25, p.y) * (.75 + .25 * p.noise(7.0, 11)) * (1 - .7 * dark)
                    tint(scene, mat, p, 1 - warm[..., None] * np.array([.02, .15, .13], np.float32))
                tint(scene, mat, p, 1 - k[..., None] * np.array([.24, .09, .02], np.float32) + (cord * c * .04)[..., None])


CREASES = ((6.5, 8.2, 9.6, 11.4, 13.0, 15.0), (2.6, 3.9, 5.2, 11.5, 13.2, 15.0, 16.8))  # mm behind the cuticle: big toe, other toes


def toe_creases(ch, scene, nails, V, tier, toes):
    """Skin folds over the joints of the toes."""
    from .relief import _patches

    mat = scene.materials.get("skin_body")
    if mat is None or "base_color" not in mat.maps or not toes:
        return
    size = scene.textures[mat.maps["base_color"]].data.shape[0]
    old = float(np.clip(ch.aging, 0, 1))
    for n, p in _patches(nails, V, size, toes, reach=.021 if tier <= 2 else .015):
        r = ch.rng("toe creases", n.name)
        w = n.p[2]
        x = (p.x - n.center(np.array(n.p[4]))) / w
        b = n.p[4] - p.y
        big = n.index == 5
        width = 1.75 if big else 1.45
        on = smooth(width, width * .55, np.abs(x)) * smooth(-7.0, -2.5, p.h) * p.mask
        wob = p.noise(5.0, int(r.integers(1 << 30))) * .55 + p.noise(1.4, int(r.integers(1 << 30)), 2) * .16
        gap = np.clip(.55 + .8 * p.noise(3.5, int(r.integers(1 << 30)), 2), .1, 1.3)
        h = np.zeros(p.shape, np.float32)
        scale = 1.0 if big else (.92, .86, .80, .72)[n.index - 6]
        q = np.array([(y0 * scale + r.normal(0, .25), r.uniform(-.5, .9), r.uniform(.55, 1.1)) for y0 in CREASES[0 if big else 1]], np.float32)
        f32 = lambda a: np.ascontiguousarray(a, np.float32)
        _folds(f32(on), f32(b), f32(x), f32(wob), f32(gap), q[:, 0], q[:, 1], q[:, 2], h)
        raise_skin(mat, scene, p, (120 + 130 * old + 20 * ch.sex) * h)
        g = np.clip(-h, 0, 1)
        joint = on * smooth(3.0 if big else 1.0, 7.5 if big else 4.0, b) * smooth(20, 13, b)
        tint(scene, mat, p, 1 - (g * (.26 + .16 * old))[..., None] * np.array([.6, 1, 1], np.float32) - (joint * .09)[..., None] * np.array([.1, 1, .8], np.float32))
