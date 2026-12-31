"""Machine parts as real objects: shells with thickness, rounded edges and gaps, screws and vents, over a dark frame.

    apply(ch, scene, tier, opts)      face plates (face_plate.style), whole robots (fantasy.skin = metal), machine arms and legs

A design is a field over the template (centimetres, +X left): how far a point lies inside its plate. Seams and vents make it negative there, so one
field gives any number of plates. The skin is smoothed first: a shell is a made thing and does not repeat every wrinkle.
"""
from __future__ import annotations

import functools

import numpy as np
import scipy.sparse as sp

from .. import geom, model
from ..registry import linear
from ..scene import Material, Mesh
from .sculpt import step

GAP = .028  # half the gap between two plates, centimetres
LOOPS = {1: (.012, .035, .070, .110), 2: (.045, .110), 3: (.110,), 4: ()}  # edge loops of the rounded rim
LEVEL = {1: 2, 2: 1, 3: 0, 4: 0}


# ---------------------------------------------------------------- designs of the head
def _ellipse(P, c, r):
    """About the distance to an ellipse in centimetres, positive outside"""
    q = (P - np.array(c, float)) / np.array(r, float)
    n = np.linalg.norm(q, axis=1)
    return (n - 1) * np.minimum(np.linalg.norm(P - np.array(c, float), axis=1) / np.maximum(n, 1e-6), max(r))


def _slot(P, a, c, r):
    """Distance to a rounded slot from a to c, positive outside"""
    a, c = np.array(a, float), np.array(c, float)
    t = np.clip((P - a) @ (c - a) / ((c - a) @ (c - a)), 0, 1)
    return np.linalg.norm(P - a - t[:, None] * (c - a), axis=1) - r


def _slot2(a, b, p, q, r):
    """The same on a flat view with the coordinates a, b"""
    return _slot(np.stack([a, b, np.zeros_like(a)], 1), (*p, 0), (*q, 0), r)


def _vent(u, v, p, q, r, on):
    """A narrow opening from p to q on a flat view with coordinates u, v: (distance, positive outside; the lines to cut along)"""
    p, q = np.array(p, float), np.array(q, float)
    L = np.linalg.norm(q - p)
    e = (q - p) / L
    a = (u - p[0]) * e[0] + (v - p[1]) * e[1]
    n = -(u - p[0]) * e[1] + (v - p[1]) * e[0]
    c = .6 * r  # cut corners
    d = np.max([np.abs(n) - r, -a, a - L], 0)
    d = np.where(on, np.maximum(d, np.maximum(np.abs(n) - a - (r - c), np.abs(n) + a - L - (r - c)) * .7071), 99.0)
    near = on & (d < .5)
    far = lambda x: np.where(near, x, 99.0)
    return d, [(far(n), (-r, r)), (far(a), (0, L)), (far(np.abs(n) - a), (r - c,)), (far(np.abs(n) + a - L), (r - c,))]


def _smooth_edge(y, knots):
    from scipy.interpolate import PchipInterpolator

    k = np.array(knots, float)
    return PchipInterpolator(k[:, 0], k[:, 1], extrapolate=True)(np.clip(y, k[0, 0], k[-1, 0]))


HALF = [(147.6, 2.3), (150.0, 2.45), (152.6, 3.05), (155.0, 2.95), (157.2, 1.75), (159.0, 1.05), (161.5, .72), (164.0, 1.15), (167.0, 1.75), (170.0, 1.35)]  # height and distance from the middle of the inner edge of half a face


def _round(fields, r=.30):
    """Inside all of the fields at once, with rounded corners"""
    G = np.stack(np.broadcast_arrays(*fields))
    low = G.min(0)
    return np.where(low < r, r - np.sqrt((np.maximum(r - G, 0) ** 2).sum(0)), low)


def head_design(name, P):
    """At template points: (centimetres inside a plate, thickness in centimetres, lines to cut along: [(field, heights)])"""
    x, y, z = P.T
    ax = np.abs(x)
    s = -x if name == "half_right" else x
    Q = np.stack([s if name.startswith("half") else ax, y, z], 1)
    t = np.full(len(P), .17)
    eye = _ellipse(Q, (3.15, 160.45, 11.9), (2.05, 1.32, 3.0))
    ring_out = _ellipse(Q, (3.20, 160.45, 11.9), (2.62, 1.86, 3.4))
    back = z - 5.3 - .10 * (y - 157)
    both = (-GAP, GAP)
    if name.startswith("half"):
        edge = s - _smooth_edge(y, HALF)
        low = y - 148.6 - .30 * np.maximum(ax - 4, 0)
        ring = np.minimum(ring_out * -1, eye)
        seams = ((y - 161.9 - .10 * (s - 5.0)) + 99 * (s < 4.6), (s - 4.15 - .30 * (156.8 - y)) + 99 * ((y > 158.6) | (y < 152.7 + .30 * (s - 3.2))), (y - 152.7 - .30 * (s - 3.2)) + 99 * (s < 2.4), (y - 166.2 + .12 * s))
        shell = _round([edge, back, low, 170.4 - y, ring_out - GAP * 2, *(np.abs(d) - GAP for d in seams)])
        vents = [_vent(z, y, (9.1 - .10 * i, 155.45 - .46 * i), (7.0 - .05 * i, 156.10 - .46 * i), .085, s > 4) for i in range(4)]  # over the cheek
        shell = np.minimum(shell, np.min([d for d, _ in vents], 0))
        port = np.hypot(z - 8.1, y - 163.9) + 99 * (s < 4)  # a service port at the temple
        shell = np.where(port < 1.02, np.maximum(np.minimum(.97 - port, port - .44), .38 - port), np.minimum(shell, port - 1.02))
        g = np.where(ring > shell, ring, shell)
        t = np.where(ring > shell, .30, t)
        t = t + .07 * (port < .97) - .05 * (port < .36)
        t = t + .05 * step(.0, .08, -_slot2(s, y, (2.7, 168.0), (4.6, 167.3), .34) * (z > 5)) + .05 * step(.0, .08, -_slot2(z, y, (10.2, 151.6), (7.4, 152.6), .30) * (s > 3))
        return g, t, [(edge, (0,)), (back, (0,)), (low, (0,)), (170.4 - y, (0,)), (ring_out, (0, 2 * GAP)), (eye, (0,)), *((d, both) for d in seams), *(c for _, cs in vents for c in cs), (port, (.38, .44, .97, 1.02))]
    if name == "access":  # only the frame of the opening; what is seen in it: machines.works
        from .machines import opening

        d = opening(P)
        return np.minimum(.47 - d, d), np.full(len(P), .10), [(d, (0, .47))]
    if name == "temple":
        d = np.hypot(z - 7.4, y - 162.4) + 9 * (ax < 5)
        return np.maximum(1.30 - d, np.minimum(1.95 - d, d - 1.36)), np.where(d < 1.33, .26, .15), [(d, (1.30, 1.36, 1.95))]
    if name == "jaw":
        top, seam = 152.0 + .42 * np.maximum(ax - 2.4, 0) - y, ax - 2.5 - .22 * (152 - y)
        g = _round([top, z - 2.6, y - 147.4, np.abs(seam) - GAP], .40)
        vents = [_vent(z, y, (9.4 - .75 * i, 152.6 + .18 * i), (9.0 - .75 * i, 151.0 + .18 * i), .12, ax > 3.5) for i in range(3)]
        return np.minimum(g, np.min([d for d, _ in vents], 0)), t, [(top, (0,)), (z - 2.6, (0,)), (y - 147.4, (0,)), (seam, both), *(c for _, cs in vents for c in cs)]
    if name == "brow":
        lines = (y - 162.9 - .05 * ax, 168.4 - .10 * ax - y, 5.9 - ax)
        seam = ax - 1.9 - .25 * (y - 163)
        return _round([*lines, np.abs(seam) - GAP], .45), t, [*((d, (0,)) for d in lines), (seam, both)]
    if name == "cheeks":
        lines = (ax - 3.5 - .30 * np.maximum(155.0 - y, 0), 157.7 + .10 * ax - y, y - 151.6, z - 6.0)
        vents = [_vent(z, y, (10.4 - .1 * i, 155.0 - .55 * i), (8.0, 155.7 - .55 * i), .10, ax > 4) for i in range(2)]
        return np.minimum(_round(lines, .55), np.min([d for d, _ in vents], 0)), t, [*((d, (0,)) for d in lines), *(c for _, cs in vents for c in cs)]
    # the whole head as one machine
    low = y - 147.2 - .30 * (z - 3)
    lip = (y - 153.55 + .020 * ax ** 2) + 99 * (ax > 2.9) + 99 * (z < 11)
    g = np.minimum(np.minimum(eye, low), np.abs(lip) - .06)
    seams = ((z - 6.2 - .13 * (y - 157)) + 99 * (y < 150.6), (y - 170.2 + .03 * ax ** 2) + 99 * (z < 6.2), (ax - 3.05 - .16 * (153 - y)) + 99 * ((y > 152.9) | (z < 5.5)), (y - 158.1 + .22 * (ax - 5.0)) + 99 * ((ax < 5.0) | (z < 5.8)), x + 99 * (z > 1.5), (z - .8) + 99 * (y < 151))
    for d in seams:
        g = np.minimum(g, np.abs(d) - GAP)
    return g, t, [(eye, (0,)), (low, (0,)), (lip, (-.06, .06)), *((d, both) for d in seams)]


def head_outline(name, P):
    """The same without seams and vents: centimetres inside everything that is machine"""
    x, y, z = P.T
    ax = np.abs(x)
    s = -x if name == "half_right" else x
    if name.startswith("half"):
        edge = s - _smooth_edge(y, HALF)
        return _round([edge, z - 5.3 - .10 * (y - 157), y - 148.6 - .30 * np.maximum(ax - 4, 0), 170.4 - y])
    if name == "access":
        from .machines import opening

        return .40 - opening(P)
    if name == "temple":
        return 1.95 - np.hypot(z - 7.4, y - 162.4) - 9 * (ax < 5)
    if name == "jaw":
        return _round([152.0 + .42 * np.maximum(ax - 2.4, 0) - y, z - 2.6, y - 147.4], .40)
    if name == "brow":
        return _round([y - 162.9 - .05 * ax, 168.4 - .10 * ax - y, 5.9 - ax], .45)
    if name == "cheeks":
        return _round([ax - 3.5 - .30 * np.maximum(155.0 - y, 0), 157.7 + .10 * ax - y, y - 151.6, z - 6.0], .55)
    return y - 147.2 - .30 * (z - 3)


def under(p, S, name, rgb, rough, metal, h, keep, seed=3):
    """What hm.fantasy.skin paints below the shells, into the pictures given (in place): a dark frame that shows in the gaps, and beside it living
    skin that has healed around metal: a raised, dry, pale rim with a red line."""
    from ..skin.canvas import up
    from .skin import openings

    g = head_outline(name, p.P.reshape(-1, 3).astype(np.float64)).reshape(p.x.shape)
    n = p.fbm(1.1, seed) * .05 + p.fbm(4.0, seed + 1) * .02
    op = openings(p)
    if name == "full" or name.startswith("half"):  # the lids of a machine eye are its seal
        op = np.where((p.A["eye_s"] < 20) & (p.y > 157), 1, op)
    f = up(np.float32(step(-.02, .03, g) * op), S)
    q = g + n
    red = up(np.float32(np.exp(-((q + .055) / .045) ** 2) * (g < .02)), S)
    ridge = up(np.float32(np.exp(-((q + .17) / .085) ** 2) * (g < .05) * (1 + 3 * p.fbm(2.4, seed + 2))), S)
    near = up(np.float32(np.exp(np.minimum(q, 0) / .30) * (g < .02)), S)
    if name == "access":  # silicone does not heal: only the shadow of the frame
        red, ridge, near = red * 0, ridge * 0, near * 0
    lin = K_lut()[rgb]
    skin = lin * (1 - red[..., None] * np.array([.35, .72, .70], np.float32)) * (1 + .10 * ridge[..., None]) * (1 - near[..., None] * np.array([.02, .14, .12], np.float32))
    frame = np.array([.013, .0135, .0145], np.float32)
    out = skin * (1 - f[..., None]) + frame * f[..., None]
    rgb[:] = _to8(out)
    rough[:] = np.uint8(np.clip((rough / 255.0 + .12 * ridge) * (1 - f) + .58 * f, 0, 1) * 255 + .5)
    metal[:] = np.uint8(metal * (1 - f))
    h += (420 * np.clip(ridge, 0, 1.4) - 260 * red) * (1 - f)
    keep *= 1 - .95 * f


@functools.lru_cache(maxsize=1)
def K_lut():
    q = np.arange(256) / 255.0
    return np.where(q <= .04045, q / 12.92, ((q + .055) / 1.055) ** 2.4).astype(np.float32)


def _to8(x):
    x = np.clip(x, 0, 1)
    return np.uint8(np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-7) ** (1 / 2.4) - .055) * 255 + .5)


# ---------------------------------------------------------------- cutting a surface along a field
def _split(T, X, iso, col=0):
    """Cut triangles where a column of X passes iso. New points are mixed from the two ends of an edge; points nearly on the line are taken as on it."""
    s = X[:, col] - iso
    s = np.where(np.abs(s) < 2e-3, 0, s)
    up, down = s > 0, s < 0
    cut = up[T].any(1) & down[T].any(1) & (np.abs(s[T]).max(1) < 60)
    if not cut.any():
        return T, X
    C = T[cut]
    q = ~down[C]
    k = q.sum(1)
    lone = np.where(k == 1, np.argmax(q, 1), np.argmin(q, 1))
    r = np.arange(len(C))
    a, b, c = C[r, lone], C[r, (lone + 1) % 3], C[r, (lone + 2) % 3]
    E = np.concatenate([np.stack([a, b], 1), np.stack([a, c], 1)])
    U, inv = np.unique(np.sort(E, 1), axis=0, return_inverse=True)
    inv = inv.ravel()
    s0, s1 = s[U[:, 0]], s[U[:, 1]]
    d = s0 - s1
    f = np.clip(s0 / np.where(np.abs(d) < 1e-12, 1e-12, d), 0, 1)
    onto = np.where(f < 1e-9, U[:, 0], np.where(f > 1 - 1e-9, U[:, 1], -1))  # the line passes through a corner: no new point
    new = X[U[:, 0]] * (1 - f[:, None]) + X[U[:, 1]] * f[:, None]
    new[:, col] = iso
    ids = np.where(onto >= 0, onto, len(X) + np.cumsum(onto < 0) - 1)
    p, w = ids[inv[: len(C)]], ids[inv[len(C):]]
    out = np.concatenate([np.stack([a, p, w], 1), np.stack([p, b, c], 1), np.stack([p, c, w], 1)])
    out = out[(out[:, 0] != out[:, 1]) & (out[:, 1] != out[:, 2]) & (out[:, 2] != out[:, 0])]
    return np.concatenate([T[~cut], out]), np.concatenate([X, new[onto < 0]])


def _gradient(T, V, g):
    """Direction in which g grows along the surface, per point"""
    a, b, c = (V[T[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    A2 = np.maximum((n * n).sum(1, keepdims=True), 1e-24)
    d = (g[T[:, 0], None] * np.cross(n, c - b) + g[T[:, 1], None] * np.cross(n, a - c) + g[T[:, 2], None] * np.cross(n, b - a)) / A2
    out = np.zeros_like(V)
    w = np.sqrt(A2)
    for i in range(3):
        np.add.at(out, T[:, i], d * w)
    return geom.normalize(out)


def shells(ch, tier, part, design, calm=26, level=None):
    """Plates of one part of the skin: (V, F, N, uv, edge flag per face, template centre and component of every point)"""
    b = model.base()
    lv = LEVEL[tier] if level is None else level
    L = b.level(lv)
    S = L["S"]
    up = lambda q: np.asarray(q, np.float64) if S is None else S @ np.asarray(q, np.float64)
    P = up(b.V) * 100
    faces = L["faces"][L["part"] == b.part_names.index(part)]
    g = design(P)[0]
    near = (g > -.45)[faces].any(1)
    ids, F = np.unique(faces[near], return_inverse=True)
    F = F.reshape(-1, 4)
    if not len(F):
        return None
    V = up(ch.shape.V)
    N0 = geom.vertex_normals(V, faces)
    X = V[ids]
    k = {2: 1, 1: 3, 0: 8}[lv]
    A = geom.adjacency(len(ids), F)
    rim = np.zeros(len(ids), bool)
    e = geom.boundary_edges(F)
    rim[np.unique(e)] = True
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]
    for _ in range(max(calm * {2: 9, 1: 3, 0: 1}[lv], 1)):
        X = np.where(rim[:, None], X, .5 * X + .5 * (A @ X) / deg)
    n = geom.vertex_normals(X, F)
    lift = np.einsum("ij,ij->i", V[ids] - X, n)  # never below the skin it covers
    for _ in range(6 // k + 1):
        lift = np.maximum(lift, (A @ lift) / deg[:, 0])
    X = X + n * np.clip(lift, 0, .006)[:, None]
    T, _ = geom.triangulate(F)
    cuts = design(P[ids])[2]
    lines = [(i, q) for i, (_, at) in enumerate(cuts) for q in at]
    D = np.concatenate([np.stack([d for d, _ in cuts], 1), X, P[ids]], 1).astype(np.float64)
    m = len(cuts)
    for i, q in lines:
        T, D = _split(T, D, q, i)
    X = D[:, m:]

    def cut_at(T, X, q):  # lines at the same distance from every rim
        g = design(X[:, 3:6])[0]
        T, Y = _split(T, np.c_[g, X], q)
        return T, Y[:, 1:]

    T, X = cut_at(T, X, 0.0)
    T = T[design(X[T, 3:6].mean(1))[0] > 0]
    for q in LOOPS[tier]:
        T, X = cut_at(T, X, q)
    u, T = np.unique(T, return_inverse=True)
    T, X = T.reshape(-1, 3), X[u]
    P = X[:, 3:6]
    X = X[:, :3]
    g, t, _ = design(P)
    g = np.where(g < 4e-3, 0, g)
    own = geom.connected_components(len(X), np.c_[T, T[:, 2]])
    own = own[1] if isinstance(own, tuple) else own
    area = np.bincount(own[T[:, 0]], .5 * np.linalg.norm(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]), axis=1) * 1e4)
    ok = area[own[T[:, 0]]] > .12  # no crumbs
    T = T[ok]
    n = geom.vertex_normals(X, np.c_[T, T[:, 2]])
    e = -_gradient(T, X, g)
    e = geom.normalize(e - n * (e * n).sum(1, keepdims=True))
    # walls
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    key = np.sort(E, 1)
    _, first, count = np.unique(key, axis=0, return_index=True, return_counts=True)
    B = E[first[count == 1]]
    B = B[(g[B] < .012).all(1)]
    w, W = np.unique(B, return_inverse=True)
    W = W.reshape(-1, 2)
    m = len(X)
    d = np.cross(X[w[W[:, 1]]] - X[w[W[:, 0]]], .5 * (n[w[W[:, 0]]] + n[w[W[:, 1]]]))  # points out of the plate, as long as the piece of the rim
    ew = np.zeros((len(w), 3))
    for _ in range(3):
        old = ew[W].sum(1) * (.8 if _ else 0)
        ew = np.zeros((len(w), 3))
        q_ = geom.normalize(d + old * np.linalg.norm(d, axis=1, keepdims=True)) * np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 2e-5)
        np.add.at(ew, W[:, 0], q_), np.add.at(ew, W[:, 1], q_)
        ew = geom.normalize(ew)
    e[w] = ew
    r = .110
    q = np.clip((r - g) / r, 0, 1)
    h = t - r + r * np.sqrt(np.maximum(1 - q ** 2, 0))
    top = X + n * (h * .01)[:, None]
    N = geom.normalize(n * np.sqrt(np.maximum(1 - (q * .94) ** 2, 0))[:, None] + e * (q * .94)[:, None])
    low = X[w] - n[w] * .0012
    V2 = np.concatenate([top, top[w], low])
    N2 = np.concatenate([N, ew, ew])
    P2 = np.concatenate([P, P[w], P[w]])
    own2 = np.concatenate([own, own[w], own[w]])
    k = len(w)
    wall = np.stack([W[:, 1] + m, W[:, 0] + m, W[:, 0] + m + k, W[:, 1] + m + k], 1)
    F2 = np.concatenate([np.c_[T, T[:, 2]], wall])
    edge = np.concatenate([(g[T].max(1) < .055 if tier < 3 else np.zeros(len(T), bool)), np.ones(len(wall), bool)])
    used = np.unique(F2)
    back = np.full(len(V2), -1)
    back[used] = np.arange(len(used))
    return dict(V=V2[used], F=back[F2], N=N2[used], P=P2[used], own=own2[used], edge=edge, g=np.concatenate([g, g[w] * 0, g[w] * 0])[used], n=np.concatenate([n, n[w], n[w]])[used])


# ---------------------------------------------------------------- screws
def screws(s, tier, rng, every=3.3, most=9, r=.17):
    """Socket screws near the corners of the plates: (V, F, N, P) in metres"""
    if tier > 2 or s is None:
        return None
    c = np.nonzero(np.abs(s["g"] - .40) < .05)[0]
    if not len(c):
        return None
    X, taken = s["V"], []
    order = c[np.argsort(rng.random(len(c)))]
    for i in order:
        if all(np.linalg.norm(X[i] - X[j]) > every * .01 for j in taken):
            taken.append(i)
        if len(taken) >= most:
            break
    m = 28 if tier == 1 else 10
    a = np.linspace(0, 2 * np.pi, m, endpoint=False)
    hexa = .5 * r / np.cos((a % (np.pi / 3)) - np.pi / 6) * np.cos(np.pi / 6)
    rings = [(np.full(m, r), -.05), (np.full(m, r), .030), (np.full(m, r * .90), .045), (hexa, .045), (hexa * .97, -.05), (np.full(m, .001), -.05)]
    V, F, P, kv = [], [], [], 0
    for i in taken:
        n = s["n"][i]
        u = geom.normalize(np.cross(n, [.3, 1, .2]))
        w = np.cross(n, u)
        turn = rng.uniform(0, 6.28)
        for rad, h in rings:
            V.append(X[i] + ((np.cos(a + turn) * rad)[:, None] * u + (np.sin(a + turn) * rad)[:, None] * w + n * h) * .01)
        P.append(np.repeat(s["P"][i][None], m * len(rings), 0))
        q = np.arange(m)
        for k in range(len(rings) - 1):
            F.append(np.stack([k * m + q, k * m + (q + 1) % m, (k + 1) * m + (q + 1) % m, (k + 1) * m + q], 1) + kv)
        kv += m * len(rings)
    return np.concatenate(V), np.concatenate(F), np.concatenate(P)


# ---------------------------------------------------------------- surfaces that repeat
@functools.lru_cache(maxsize=4)
def _wear(S, seed=3):
    """Tileable pictures of use: fine scratches, long scratches, blotches (0..1)"""
    import cv2

    rng = np.random.default_rng(seed)
    big = np.zeros((S, S), np.uint8)

    def draw(n, L, width, value):
        im = np.zeros((S, S), np.uint8)
        for _ in range(n):
            x, y = rng.random(2) * S
            a = rng.uniform(0, np.pi)
            l = rng.exponential(L) * S + 2
            bend = rng.normal() * .15
            p = np.array([[x + t * l * np.cos(a + bend * t), y + t * l * np.sin(a + bend * t)] for t in np.linspace(0, 1, 6)])
            for ox in (-S, 0, S):
                for oy in (-S, 0, S):
                    q = p + [ox, oy]
                    if q.max() > 0 and q.min() < S:
                        cv2.polylines(im, [np.int32(q * 16)], False, int(rng.uniform(.3, 1) * value), width, cv2.LINE_AA, 4)
        return im.astype(np.float32) / 255

    def cloud(f, s):
        r = np.random.default_rng(s)
        out = np.zeros((S, S), np.float32)
        for k in range(5):
            n = min(f * 2 ** k, S)
            q = r.normal(size=(n, n)).astype(np.float32)
            q = np.pad(q, 2, mode="wrap")
            z = cv2.resize(q, None, fx=S / n, fy=S / n, interpolation=cv2.INTER_CUBIC)
            o = int(2 * S / n)
            out += z[o:o + S, o:o + S] * .55 ** k
        return (out - out.min()) / (out.max() - out.min())

    return draw(S * 2, .010, 1, 130), draw(26, .10, 1, 255), cloud(5, seed + 1), cloud(24, seed + 2)


def materials(ch, scene, tier, colour, finish):
    """panel_shell (painted or bare metal), panel_edge (where the paint is rubbed off), panel_frame (dark rubber)"""
    S = {1: 2048, 2: 1024, 3: 512, 4: 256}[tier]
    fine, long, blot, grain = _wear(S)
    c = np.array(colour, np.float32)
    bare = finish == "bare"
    dirt = np.clip((blot - .55) * 2.2, 0, 1) * .35
    k = 1 + .10 * (grain - .5) - .05 * fine
    C = c[None, None] * k[..., None] * (1 - dirt[..., None] * np.array([.30, .36, .45], np.float32))
    worn = np.clip(long * 1.2 - .25, 0, 1)[..., None]
    metal = np.array([.56, .55, .53], np.float32)
    C = C * (1 - worn * (0 if bare else .85)) + metal * worn * (0 if bare else .85)
    R = (.34 if bare else .42) + .16 * (grain - .5) + .16 * dirt + .12 * fine + .10 * long
    M = np.full((S, S), 1.0 if bare else 0.0, np.float32)
    M = np.maximum(M, worn[..., 0] * .9)
    H = -(.6 * fine + 1.6 * long) + .35 * grain
    n8 = lambda x: np.uint8(np.clip(x, 0, 1) * 255 + .5)
    srgb = lambda x: np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-6) ** (1 / 2.4) - .055)

    def put(name, C, R, M, H, base, kind="panel", **kw):
        gx, gy = np.roll(H, -1, 1) - np.roll(H, 1, 1), np.roll(H, -1, 0) - np.roll(H, 1, 0)
        q = np.stack([-gx * .5, gy * .5, np.ones_like(H)], -1)
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        m = Material(name, kind, tuple(float(x) for x in base), .4, params={"tile": 1} | kw)  # laid on again and again: without this Blender smears the last row
        m.maps.update(base_color=scene.add_texture(name + "_color", n8(srgb(C))), orm=scene.add_texture(name + "_orm", np.stack([np.full((S, S), 255, np.uint8), n8(np.clip(R, .05, 1)), n8(M)], -1), "data"), normal=scene.add_texture(name + "_normal", n8(q * .5 + .5), "data"))
        scene.add_material(m)

    put("panel_shell", C, R, M, H, c)
    rub = np.clip((grain * .7 + blot * .5 - .42) * 4, 0, 1)[..., None]
    put("panel_edge", (c[None, None] * (1 - rub) + metal * rub) * k[..., None], .38 - .10 * rub[..., 0] + .1 * grain, np.maximum(M, rub[..., 0]), H * .6, c * .5 + metal * .5)
    small = np.array([.020, .021, .023], np.float32)
    put("panel_frame", small[None, None] * (1 + .5 * (grain[..., None] - .5)), .62 + .2 * (grain - .5), np.zeros((S, S), np.float32), grain * .8, small)
    steel = np.array([.42, .42, .43], np.float32)
    put("panel_screw", steel[None, None] * k[..., None], .30 + .2 * (blot - .5), np.ones((S, S), np.float32), H * .4, steel)


# ---------------------------------------------------------------- into the scene
def _box_uv(V, N, size=.16):
    """Pictures laid on from the side a point faces, one repeat every 16 centimetres"""
    a = np.abs(N)
    k = np.argmax(a * [1.0, .9, 1.0], 1)
    uv = np.where((k == 0)[:, None], V[:, [2, 1]], np.where((k == 1)[:, None], V[:, [0, 2]], V[:, [0, 1]]))
    return uv / size


def _binding(ch, P, own, part):
    """Every plate moves as one stiff piece: (weights, bind)"""
    from scipy.spatial import cKDTree

    b = model.base()
    X = b.V * 100
    ids = np.unique(b.F[b.part == b.part_names.index(part)])
    tree = cKDTree(X[ids])
    W, B = [], []
    comps, inv = np.unique(own, return_inverse=True)
    names = b.deform_names
    for c in range(len(comps)):
        m = np.nonzero(inv == c)[0]
        pick = m[np.linspace(0, len(m) - 1, min(24, len(m))).astype(int)]
        i = ids[tree.query(P[pick])[1]]
        w = np.asarray(b.weights[i].mean(0)).ravel()
        one = np.zeros(len(names), np.float32)
        one[int(np.argmax(w))] = 1
        W.append(sp.csr_matrix(one))
        B.append(sp.csr_matrix((np.full(len(i), 1 / len(i), np.float32), (np.zeros(len(i), int), i)), shape=(1, b.nv)))
    return sp.vstack(W).tocsr()[inv], sp.vstack(B).tocsr()[inv]


def _fewer(s, target):
    """The same plates with fewer triangles, for the low tiers"""
    from .. import lod

    L = lod.simplify(s["V"], s["F"], target=target, fmat=s["edge"].astype(np.int32), total=True)
    F = geom.as_quads(np.asarray(L.F))
    out = {k: s[k][L.vertices] for k in ("V", "N", "P", "own", "g", "n")}
    return out | {"F": F, "edge": s["edge"][L.face_source]}


def add(ch, scene, tier, part, design, name, rng, calm=26, level=None):
    s = shells(ch, tier, part, design, calm, level)
    if s is None or not len(s["F"]):
        return
    if tier >= 3:
        s = _fewer(s, {3: 3600, 4: 1300}[tier])
    W, B = _binding(ch, s["P"], s["own"], part)
    k = np.argmax(np.abs(s["N"]) * [1.0, .9, 1.0], 1)
    # one direction of the picture per face, so nothing smears where it changes: corners get their own uv
    F = s["F"]
    side = k[F[:, 0]]
    V = s["V"]
    axes = np.array([[2, 1], [0, 2], [0, 1]])[side]
    uv = np.stack([V[F][np.arange(len(F))[:, None], np.arange(4)[None], axes[:, :1]], V[F][np.arange(len(F))[:, None], np.arange(4)[None], axes[:, 1:]]], -1) / .16
    m = Mesh(name, "accessory", V.astype(np.float32), F.astype(np.int32), uv.reshape(-1, 2).astype(np.float32), np.arange(len(F) * 4, dtype=np.int32).reshape(-1, 4), ["panel_shell", "panel_edge"], W, {}, N=s["N"].astype(np.float32), fmat=s["edge"].astype(np.int32), meta={"part": "fantasy"})
    tri = F[:, 2] == F[:, 3]
    m.uvF[tri, 3] = m.uvF[tri, 2]
    _follow(m, B, part)
    scene.add_mesh(m)
    if part == "head":
        calm_skin(ch, scene, s, B)
    q = screws(s, tier, rng)
    if q is not None:
        V, F, P = q
        own = np.zeros(len(V), int)
        from scipy.spatial import cKDTree

        own = s["own"][cKDTree(s["P"]).query(P)[1]]
        W, B = _binding(ch, P, own, part)
        uv = V[:, :2] / .05
        m = Mesh(name + "_screws", "accessory", V.astype(np.float32), F.astype(np.int32), uv.astype(np.float32), F.astype(np.int32), "panel_screw", W, {}, meta={"part": "fantasy", "flat": True})
        _follow(m, B, part)
        scene.add_mesh(m)


def calm_skin(ch, scene, s, B):
    """Skin below a stiff plate goes where the plate goes. With its own play of the face it would bulge out through the shell"""
    from scipy.spatial import cKDTree
    from .. import tiers

    b, tree = model.base(), cKDTree(s["P"])
    X = b.V.astype(np.float64) * 100
    for m in scene.meshes:
        if m.role != "body" or m.bind is None or not m.morphs:
            continue
        P = m.bind @ X
        d, i = tree.query(P, distance_upper_bound=4, workers=2)  # flat shells have few points at the low tiers
        a = np.zeros(len(P))
        near = np.nonzero(np.isfinite(d))[0]
        a[near] = step(-.05, .25, head_outline(head_style(ch), P[near]))  # at the rim the skin has its own way again
        a[near] *= step(0, .30, _ellipse(np.abs(P[near]) * [1, 0, 0] + P[near] * [0, 1, 1], (3.15, 160.45, 11.9), (2.05, 1.32, 3.0)))  # lids in the eye hole still close
        ids = np.nonzero(a > 0)[0]
        if not len(ids):
            continue
        w = a[ids, None]
        plate = tiers.morph_table(B[i[ids]])
        for n in m.morphs:
            j, q = m.morphs[n]
            D = np.zeros((len(m.V), 3), np.float32)
            D[j] = q
            D[ids] *= 1 - w
            if n in plate:
                k, q = plate[n]
                D[ids[k]] += w[k] * q
            j = np.nonzero(np.abs(D).max(1) > 2e-6)[0]
            m.morphs[n] = (j.astype(np.int32), D[j].astype(np.float32))


def _keep_strands(s, keep):
    n, k = s.P.shape[:2]
    s.P, s.radius = s.P[keep], s.radius[keep]
    if s.tint is not None:
        s.tint = s.tint[keep]
    if s.xform is not None:
        s.xform = s.xform[keep]
    if s.W is not None:
        s.W = s.W[np.repeat(keep, k) if s.W.shape[0] == n * k and k > 1 else keep]
    if s.surface is not None:
        s.surface = tuple(np.asarray(q)[keep] for q in s.surface)


def clear_hair(ch, scene, bald=None):
    """No hair grows out of a plate: locks and strands whose roots lie below one are taken away.
    bald: points of the average head (n, 3) in centimetres -> True where nothing may grow (default: below a face plate)"""
    from scipy.spatial import cKDTree

    st = head_style(ch)
    if st == "none" and bald is None:
        return
    b = model.base()
    ids = np.unique(b.F[b.part == b.part_names.index("head")])
    X = b.V[ids].astype(np.float64) * 100
    tree, on = cKDTree(ch.shape.V[ids]), bald(X) if bald is not None else head_outline(st, X) > -.10
    for s in list(scene.strands):
        keep = ~on[tree.query(s.P[:, 0], workers=2)[1]]
        if keep.all():
            continue
        _keep_strands(s, keep)
    for m in list(scene.meshes):
        if not str(m.role).startswith(("hair", "lash")) or not len(m.F):
            continue
        d, i = tree.query(m.V, workers=2)
        if m.name in ("hair_cap", "beard_base"):  # one sheet that lies on the skin
            f = ~(on[i] & (d < .012))[m.F].all(1)
        else:
            n, own = geom.connected_components(len(m.V), m.F)
            order = np.argsort(-d)
            first = np.zeros(n, int)
            first[own[order]] = order  # the point of every lock that lies closest to the skin
            f = ~(on[i[first]] & (d[first] < .02))[own[m.F[:, 0]]]
        if f.all():
            continue
        m.F, m.uvF = m.F[f], m.uvF[f]
        if m.fmat is not None:
            m.fmat = m.fmat[f]


def stray_locks(ch, scene):
    """A single lock that hangs free in the air beside the head (thrown over the big ear of a troll, say) looks like a bent wire: it is taken away.
    Looked for in thin level slices of the hair above the chin: a small island far from the skin with nothing beside it."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    b = model.base()
    chin = float(ch.shape.V[np.argmin(np.linalg.norm(b.V * 100 - [0, 149.8, 13.0], axis=1)), 1])
    size = float(np.ptp(ch.shape.V[:, 1])) / float(np.ptp(b.V[:, 1]))
    tree, h = cKDTree(ch.shape.V), .013 * size

    def lonely(X, own, n):
        """Which of n locks stand alone. X: points of the hair, own: the lock of each"""
        up = X[:, 1] > chin - .02 * size
        out = np.zeros(n, bool)
        if up.sum() < 50:
            return out
        X, own = X[up], own[up]
        q = np.floor((X - X.min(0)) / h).astype(int)
        grid = np.zeros(q.max(0) + 1, np.int32)
        np.add.at(grid, tuple(q.T), 1)
        flat = np.zeros((3, 3, 3), int)
        flat[:, 1] = 1  # only neighbours in the same slice belong together
        lab, k = ndimage.label(grid > 0, flat)
        many = np.bincount(lab.ravel(), grid.ravel(), k + 1)
        level = np.bincount(q[:, 1], minlength=grid.shape[1])
        i = lab[tuple(q.T)]
        free = (many[i] < .12 * level[q[:, 1]]) & (tree.query(X, workers=2)[0] > .030 * size)
        out = np.bincount(own, free, n) > .38 * np.maximum(np.bincount(own, minlength=n), 1)
        return out if out.sum() <= max(.03 * n, 1) else np.zeros(n, bool)

    for s in scene.strands:
        n, k = s.P.shape[:2]
        if not str(s.name).startswith("hair") or n < 200:
            continue
        j = np.unique(np.linspace(k // 4, k - 1, 9).round().astype(int))
        lone = lonely(np.asarray(s.P, float)[:, j].reshape(-1, 3), np.repeat(np.arange(n), len(j)), n)
        if lone.any():
            _keep_strands(s, ~lone)
    for m in scene.meshes:
        if m.name != "hair_cards" or not len(m.F):
            continue
        n, own = geom.connected_components(len(m.V), m.F)
        lone = lonely(np.asarray(m.V, float), own, n)
        if not lone.any():
            continue
        f = ~lone[own[m.F[:, 0]]]
        m.F, m.uvF = m.F[f], m.uvF[f]
        if m.fmat is not None:
            m.fmat = m.fmat[f]


def _follow(m, B, part):
    if part != "head":
        return
    from .. import tiers

    m.bind = B.astype(np.float32)
    m.morphs = tiers.morph_table(m.bind)


# ---------------------------------------------------------------- body
class _At:
    """Coordinates of skin.Place for loose template points (cm), so that skin.seams can be asked about them"""

    def __init__(self, P):
        self.part = "body"
        self.P = P[:, None].astype(np.float32)
        self.x, self.y, self.z = (self.P[..., i] for i in range(3))
        self.ax = np.abs(self.x)
        s, e = np.array([17.6, 137.1, -1.3]), np.array([53.2, 101.8, 3.5])
        d = (e - s) / np.linalg.norm(e - s)
        q = np.stack([self.ax - s[0], self.y - s[1], self.z - s[2]], -1)
        self.t = (q @ d).astype(np.float32)
        r = q - self.t[..., None] * d
        self.head = step(143, 147, self.y).astype(np.float32)
        self.arm = np.float32(step(14.5, 19.0, self.ax) * step(84, 90, self.y) * (np.linalg.norm(r, axis=-1) < 15))
        self.turn = np.arctan2(r @ np.cross(d, [0, 0, 1.0]), r[..., 2]).astype(np.float32)
        self.leg = np.float32(step(86, 78, self.y) * (self.arm < .5))


def _sides(which):
    return (which in ("left", "both", "hands"), which in ("right", "both", "hands"))


def body_field(p, arms="none", legs="none", whole=False):
    """Where the body is a machine: centimetres inside it (positive), for a skin.Place or _At"""
    g = np.full(p.x.shape, -9.0, np.float32)
    if whole:
        return g + 18
    left = p.x > 0
    if arms != "none":
        a, c = _sides(arms)
        g = np.where((p.arm > .5) & np.where(left, a, c), np.maximum(g, p.t - (46.6 if arms == "hands" else 3.8)), g)
    if legs != "none":
        a, c = _sides(legs)
        g = np.where((p.arm < .5) & np.where(left, a, c) & (p.y < 80), np.maximum(g, 71.0 - p.y), g)
    return np.float32(g)


def body_design(arms, legs, whole):
    from .skin import seams

    def f(P):
        p, lines = _At(P), []
        _, B = seams(p, "plates", 1.0, 1.0, lines)
        field = body_field(p, arms, legs, whole)
        g = np.where(B > 0, -.3, field)  # ribbed joints stay open
        for d in lines:
            g = np.minimum(g, np.abs(d) - GAP)
        ends = [60.0 - p.t + 99 * (p.arm < .5), p.y - 3.2, np.maximum(p.y - 8.6, 13.5 - p.z)]  # fingers bend: no shells there, nor on soles and toes
        vents = [_vent(p.turn[:, 0] * 4.2, p.t[:, 0], (5.3, 33.2 + .75 * i), (7.6, 33.2 + .75 * i), .13, p.arm[:, 0] > .5) for i in range(3)]
        for d in ends + [q[:, None] for q, _ in vents]:
            g = np.minimum(g, d)
        cuts = [(d[:, 0], (-GAP, GAP)) for d in lines] + [(d[:, 0], (0,)) for d in ends] + [c for _, cs in vents for c in cs] + ([] if whole else [(field[:, 0], (0,))])
        return g[:, 0].astype(np.float64), np.full(len(P), .20), [(np.float64(d), q) for d, q in cuts]

    return f


def under_body(p, S, arms, legs, whole, rgb, rough, metal, h, keep, seed=3):
    """The frame below the shells of machine limbs: dark, with ribs at the joints and rings of steel on the fingers"""
    from ..skin.canvas import up
    from .skin import seams

    g = body_field(p, arms, legs, whole)
    if g.max() <= 0:
        return
    n = p.fbm(1.1, seed) * .05 + p.fbm(4.0, seed + 1) * .02
    _, B = seams(p, "plates", 1.0, 1.0)
    f = up(np.float32(step(-.02, .03, g)), S)
    rib = np.where(B > 0, .5 - .5 * np.cos(2 * np.pi * (B - 1)), 0)
    finger = (p.arm > .5) & (p.t > 57.0)
    ring = np.where(finger, np.exp(-((np.abs(((p.t - 57.0) / 2.35) % 1 - .5) - .5) / .10) ** 2), 0)
    q = g + n
    red = up(np.float32(np.exp(-((q + .10) / .08) ** 2) * (g < .02)), S)
    ridge = up(np.float32(np.exp(-((q + .30) / .15) ** 2) * (g < .05)), S)
    near = up(np.float32(np.exp(np.minimum(q, 0) / .7) * (g < .02)), S)
    lin = K_lut()[rgb]
    skin = lin * (1 - red[..., None] * np.array([.35, .72, .70], np.float32)) * (1 + .10 * ridge[..., None]) * (1 - near[..., None] * np.array([.02, .14, .12], np.float32))
    ring, rib = up(np.float32(ring), S), up(np.float32(rib), S)
    frame = np.array([.013, .0135, .0145], np.float32) * (1 + .8 * rib[..., None]) + np.array([.30, .30, .31], np.float32) * ring[..., None]
    rgb[:] = _to8(skin * (1 - f[..., None]) + frame * f[..., None])
    rough[:] = np.uint8(np.clip(rough / 255.0 * (1 - f) + (.60 - .28 * ring) * f, 0, 1) * 255 + .5)
    metal[:] = np.uint8(np.clip(metal * (1 - f) + 255 * ring * f, 0, 255))
    h += (420 * ridge - 260 * red) * (1 - f) + (900 * rib + 260 * ring) * f
    keep *= 1 - .95 * f


def head_style(ch):
    v = ch.values
    if v["fantasy.skin"] == "metal" and v["fantasy.skin_area"] == "all" and v["fantasy.skin_amount"] > .5:
        return "full"
    return v["face_plate.style"]


def whole(ch):
    return head_style(ch) == "full" and ch.values["fantasy.skin"] == "metal"


def body_wanted(ch):
    v = ch.values
    return whole(ch) or v["cyber.arms"] != "none" or v["cyber.legs"] != "none"


def apply(ch, scene, tier, opts):
    v = ch.values
    st = head_style(ch)
    if tier > 4 or st == "none" and not body_wanted(ch):
        return
    rng = ch.rng("panels")
    c = v["face_plate.color"] or v["cyber.color"] or (v["fantasy.skin_color"] if whole(ch) else "")
    materials(ch, scene, tier, tuple(linear(c)) if c else (.105, .110, .118), "paint")
    if st != "none":
        add(ch, scene, tier, "head", functools.partial(head_design, st), "face_plate", rng)
    if whole(ch):  # machine arms and legs of people: machines.attach
        add(ch, scene, tier, "body", body_design("none", "none", True), "machine_body", rng, calm=12, level={1: 1, 2: 0, 3: 0, 4: 0}[tier])
