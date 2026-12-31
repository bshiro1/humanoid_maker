"""Feathers of bird people: overlapping rows of soft rounded feathers that lie on the curved body, small on the face, long at neck and shoulders.

    cards(ch, scene, tier)          tiers 1 to 4: every feather a strip of its own that follows the skin, with shaft, barbs and a frayed rim
    draw(ch, tier, part, S, ...)    the same kind of feathers stamped into the skin pictures: what is seen where no strip lies, and at tier 5
    colours(ch, P, N)               the colour of the coat by place: the disc of an owl, the pale nape of an eagle ...

A feather stands no closer to its neighbour than half its own size (rows() throws darts), its root lies under the feathers in front of it, its tip over the
ones behind. Feathers nearest to the beak lie on top. Round the beak grow bristles that run out over the horn, so that no line parts beak and face.
"""
from __future__ import annotations

import cv2
import numba as nb
import numpy as np
from scipy.spatial import cKDTree

from .. import geom, model, noise
from ..registry import linear
from ..scene import Material, Mesh
from .sculpt import EYE, step
from .wings import _noise1

# length in millimetres by place, see fur.LENGTH and fur._length
SIZES = dict(nose=3.6, muzzle=4.6, brow=6.0, cheek=9.0, ruff=22, scalp=13, neck=33, front=38, back=40, limbs=27, hands=9)
# how much of: a pale rim, a dark streak along the shaft, dark bars, a gloss of blue and violet; how unlike two neighbours are; roughness; length of the bristles at the beak (cm)
LOOKS = {
    "raven": dict(rim=.05, streak=.10, bars=.0, gloss=1.0, unlike=.16, rough=.46, bristle=2.3),
    "eagle": dict(rim=.50, streak=.60, bars=.0, gloss=.0, unlike=.30, rough=.72, bristle=.45),
    "owl": dict(rim=.34, streak=.70, bars=.75, gloss=.0, unlike=.26, rough=.80, bristle=1.9),
    "parrot": dict(rim=.12, streak=.10, bars=.0, gloss=.35, unlike=.16, rough=.60, bristle=.6),
    "songbird": dict(rim=.24, streak=.28, bars=.0, gloss=.0, unlike=.18, rough=.72, bristle=.8),
    "heron": dict(rim=.18, streak=.14, bars=.0, gloss=.0, unlike=.12, rough=.70, bristle=.6),
    "duck": dict(rim=.14, streak=.10, bars=.0, gloss=.2, unlike=.12, rough=.64, bristle=.6),
}
KINDS = ("contour", "contour", "contour", "contour", "hackle", "hackle", "soft", "soft")  # the columns of the picture
WIDE = {"contour": .70, "hackle": .36, "soft": .74}  # width of a strip, in its lengths
LEAN = {"contour": .40, "hackle": .24, "soft": .46}  # how far a barb rises on its way to the rim
MANY = {1: (24000, 3, 3), 2: (11500, 2, 2), 3: (2700, 1, 2), 4: (560, 1, 2)}  # feathers, steps along, points across


def look(ch):
    d = dict(LOOKS.get(ch.values["beak.style"], LOOKS["songbird"]))
    from .fur import shades

    own = shades(ch)[1]
    dark = float(own.mean())
    if dark < .02:  # black birds shine, whoever they are
        d.update(rim=.05, streak=.08, bars=0, gloss=1.0, rough=.46)
    elif dark > .45:  # white birds have hardly a pattern
        d.update(rim=.0, streak=.05, bars=d["bars"] * .4, unlike=.07)
    return d


def colours(ch, P, d):
    """0 pale .. .5 own colour .. 1 dark, from the general mask of birds and the kind of bird"""
    style = ch.values["beak.style"]
    e = np.minimum(*(np.linalg.norm((P - EYE * [k, 1, 1]) * [.9, .9, .55], axis=1) for k in (1, -1)))
    head = step(147, 151, P[:, 1]) * (np.abs(P[:, 0]) < 12)
    face = head * step(1.0, 5.0, P[:, 2])
    wob = .35 * noise.fbm(P, .8, 2, seed=9)
    if style == "owl":  # two pale discs with a dark frame, a white cross between the eyes
        low = np.minimum(*(np.linalg.norm((P - EYE * [k, 1, 1] - [.2 * k, -1.7, 0]) * [.86, .80, .50], axis=1) for k in (1, -1))) + wob
        disc = face * step(5.1, 4.2, low)
        ray = noise.fbm(P * [1, 1, .2], 1.6, 2, seed=17)
        d = d * (1 - disc) + (.29 + .10 * ray + .16 * step(3.0, 1.3, e)) * disc
        d = np.maximum(d, face * .95 * np.exp(-((low - 5.2) / .40) ** 2))
        d = d * (1 - .75 * face * np.exp(-((np.abs(P[:, 0]) - .8) / .70) ** 2) * step(158.0, 160, P[:, 1]) * step(166.8, 163.8, P[:, 1]))
    elif style == "eagle":
        nape = head * step(6.5, .5, P[:, 2]) * step(158, 164, P[:, 1])
        d = d * (1 - nape) + .34 * nape  # the golden nape
        d = np.maximum(d, face * .85 * np.exp(-(np.maximum(e - 1.2, 0) / .9) ** 2))
    elif style in ("songbird", "heron", "duck"):
        d = np.maximum(d, face * .80 * np.exp(-(np.maximum(e - 1.2, 0) / .6) ** 2))
    elif style == "parrot":  # the bare pale field round the eye
        d = d * (1 - .62 * face * step(2.5, 1.2, e + 1.4 * wob))
    return np.clip(d, 0, 1)


# ---------------------------------------------------------------- one feather
def _cell(h, w, kind, rng, L=3.0):
    """tone, how solid, pale rim, dark streak, dark bars, height (0..1) of one feather with its root at the bottom"""
    y = np.broadcast_to(((np.arange(h) + .5) / h)[::-1, None], (h, w))
    x = np.broadcast_to(((np.arange(w) + .5) / w * 2 - 1)[None], (h, w))
    s = .07 * rng.normal() * np.sin(y * 2.6) + .03 * rng.normal()
    dx = x - s
    ad, right = np.abs(dx), dx > 0
    if kind == "contour":
        wide = .95 * np.clip(y / .20, 0, 1) ** .5 * np.sqrt(np.clip(1 - np.clip((y - .56) / .435, 0, 1) ** 2.5, 0, 1))
    elif kind == "hackle":
        wide = .94 * step(-.05, .25, y) * np.clip((1.0 - y) / .74, 0, 1) ** .60
    else:
        wide = .93 * np.clip(y / .22, 0, 1) ** .5 * np.sqrt(np.clip(1 - np.clip((y - .42) / .57, 0, 1) ** 2.0, 0, 1))
    wide = np.where(right, np.minimum(wide, .985 - s), np.minimum(wide, .985 + s))
    t = y - LEAN[kind] * ad ** 1.25  # one barb = one t
    side = np.where(right, 0.0, 41.0)
    f = {"contour": 58, "hackle": 70, "soft": 26}[kind] * min(h / 220, 1)
    n0, n1, n2, n3 = _noise1(rng, t + side, 5.0), _noise1(rng, t + side, f * .35), _noise1(rng, t + side, f), _noise1(rng, t + side + .02 * ad, f * 2.1)
    rag = {"contour": (.03, .05, .06), "hackle": (.04, .10, .12), "soft": (.10, .18, .26)}[kind]
    edge = wide * (1 - rag[0] * (1 + n0) - rag[1] * np.abs(n1) - rag[2] * (.5 + .5 * n2)) - ad
    al = np.clip(edge * w / 3.0 + .5, 0, 1)
    for _ in range(int(rng.poisson({"contour": 1.5, "hackle": .8, "soft": 2.2}[kind]))):  # two barbs that have come apart
        tk, sg, d0 = rng.uniform(.30, .90), rng.random() < .5, rng.uniform(.25, .7)
        g = rng.uniform(.010, .026) * np.clip(ad / np.maximum(wide, .05) - d0, 0, 1) / (1 - d0)
        al = np.minimum(al, np.where(right == sg, np.clip((np.abs(t - tk) - g) * h / 2.2 + np.clip(1 - g * h, 0, 1), 0, 1), 1))
    loose = np.maximum(step(.34, .06, y), step(.20 if kind != "soft" else .55, .0, edge) * (.55 if kind != "soft" else .8))
    al = al * (1 - loose * (.72 * step(.0, .45, n2 + .35 * n3)))
    al = al * step(.0, .07, y)
    q = ad / np.maximum(wide, .05)
    tone = (1 + .055 * n0 + .06 * n1 + .11 * n2 + .07 * n3) * np.interp(y, [0, .30, .55, .85, 1], [.42, .66, .92, 1.03, 1.05]) * (1.02 - .10 * np.clip(q, 0, 1) ** 2)
    on = np.exp(-(dx * w / 2 / max(.0085 * w, .8)) ** 2) * step(.97, .85, y)
    rim = step({"contour": .30, "hackle": .34, "soft": .5}[kind], .04, np.minimum(edge, (1 - y) * 1.1) + .03 * n1) * step(.30, .62, y)
    streak = np.exp(-(ad / (.13 + .10 * step(.9, .4, y))) ** 2) * step(.12, .35, y) * step(1.02, .86, y)
    bars = step(.10, .55, np.sin((t + .10 * n0) * 6.283 * 3.1 + 1.2)) * step(.20, .34, y) * step(1.0, .93, y)
    H = .55 * y + .30 * (1 - np.clip(q, 0, 1) ** 2) + .16 * on + .025 * n2 + .02 * n1
    return tone, al, rim, streak, bars, H, on


def _paint(cells, own, pale, dark, k):
    """Linear rgb of one feather in one colour. k: look()"""
    tone, _, rim, streak, bars, _, on = cells
    m = np.clip(k["streak"] * streak + k["bars"] * bars, 0, .92)[..., None]
    r = np.clip(k["rim"] * rim * (1 - .5 * k["bars"] * bars), 0, 1)[..., None]
    c = own * (1 - m) + dark * m
    c = c * (1 - r) + pale * r
    c = c * tone[..., None]
    if k["gloss"]:  # blue and violet, most at the rim of the vane
        g = np.clip(k["gloss"] * (.35 + .65 * rim), 0, 1)[..., None]
        c = c * (1 + g * (k["tint"] - 1))
    shaft = own * .55 + (.10 * pale if own.mean() < .05 else 0)
    return c * (1 - .55 * on[..., None]) + shaft * .55 * on[..., None]


def covert(ch, h, w, pal, rng):
    """One small feather for the picture of a wing: colour, how solid, height in centimetres, roughness (as wings._feather)"""
    from . import fur

    k = look(ch) if fur.kind(ch) == "bird" else dict(rim=.10, streak=.08, bars=0.0, gloss=0.0, unlike=.10, rough=.7)
    q = _cell(h, w, "contour", rng)
    own = np.array(pal[0], float) * np.exp(.6 * k["unlike"] * rng.normal())
    pale, dark = _tones(own, k, rng)
    c = _paint(q, own, pale, dark * .5 + np.array(pal[1]) * .5, dict(k, tint=_tints(k, 1, rng)[0]))
    return c, q[1], .05 * q[5], k["rough"] + .05 * q[0] * 0


def _tones(c, k, rng):
    """Pale and dark partner of the colour of a feather"""
    m = c.mean(-1, keepdims=True)
    pale = np.clip(c * 1.5 + (m * np.array([1.12, 1.0, .82]) + .045 * np.array([1.05, .95, .75])) * .75, 0, .92)
    return pale, c * np.array([.26, .235, .23]) + .001


# ---------------------------------------------------------------- where they stand
@nb.njit(cache=True, nogil=True)
def _darts(p, r, order):
    """Takes the points in this order and drops every one that lies nearer to one that was taken than its own radius r"""
    h = r.max()
    lo0, lo1, lo2 = p[:, 0].min(), p[:, 1].min(), p[:, 2].min()
    n0, n1, n2 = int((p[:, 0].max() - lo0) / h) + 1, int((p[:, 1].max() - lo1) / h) + 1, int((p[:, 2].max() - lo2) / h) + 1
    first, nxt, ok = np.full(n0 * n1 * n2, -1, np.int64), np.full(len(p), -1, np.int64), np.zeros(len(p), np.bool_)
    for j in order:
        a, b, c = int((p[j, 0] - lo0) / h), int((p[j, 1] - lo1) / h), int((p[j, 2] - lo2) / h)
        free = True
        for i0 in range(max(a - 1, 0), min(a + 2, n0)):
            for i1 in range(max(b - 1, 0), min(b + 2, n1)):
                for i2 in range(max(c - 1, 0), min(c + 2, n2)):
                    k = first[(i0 * n1 + i1) * n2 + i2]
                    while k >= 0 and free:
                        d = (p[j, 0] - p[k, 0]) ** 2 + (p[j, 1] - p[k, 1]) ** 2 + (p[j, 2] - p[k, 2]) ** 2
                        if d < r[j] * r[j]:
                            free = False
                        k = nxt[k]
        if free:
            ok[j] = True
            q = (a * n1 + b) * n2 + c
            nxt[j] = first[q]
            first[q] = j
    return ok


def _way(X, N):
    """Which way feathers lie on the body: down the trunk and the legs, along the arms"""
    from .fur import body_parts

    arm, leg, _, front, _ = body_parts(X, N)
    s = np.sign(X[:, 0])
    out = np.stack([s * .645, np.full(len(X), -.755), np.full(len(X), .10)], 1)
    flat = step(8, 19, np.abs(X[:, 0])) * step(132, 142, X[:, 1])  # over the shoulders outwards
    d = np.stack([.10 * s + .75 * s * flat, np.full(len(X), -1.0), .05 - .10 * front], 1)
    a = arm[:, None]
    d = d * (1 - a) + out * a
    foot = step(13, 7, X[:, 1])[:, None]
    return d * (1 - foot) + np.array([0, -.25, 1.0]) * foot


def _length(ch, X, N):
    """Centimetres on the template"""
    from . import fur

    v = ch.values
    kd = dict(SIZES, um=62, whiskers=0, lift=10)
    for q in ("cheek", "ruff", "scalp", "neck", "front", "back", "limbs"):
        kd[q] = kd[q] * 1.6 ** float(v.get("fur.length", 0))
    for q in ("ruff", "neck"):
        kd[q] = kd[q] * 1.5 ** float(v.get("fur.ruff", 0))
    return fur._length(kd, X, N) * .1


def rows(ch, part, rng, scale=1.0, most=None, hidden=None, least=0.0, cover=2.7):
    """Darts: places on the skin of one part with at least half a feather between them.
    Returns dict(tri, w, uvi, X, N, d, L (cm on the template), W, kind (column), rgb, order)"""
    from . import fur

    b = model.base()
    faces = np.nonzero(b.part == b.part_names.index(part))[0]
    size = fur._size(ch)
    aspect = lambda L, X: np.where(_hackle(X, L) > .5, WIDE["hackle"] * 1.18 ** 2, WIDE["contour"])
    apart = lambda L, X: np.sqrt(.6 * aspect(L, X) / cover) * L  # template centimetres
    crowd = 6.0

    def dens(X, N, T):
        L = np.maximum(_length(ch, X, N) * scale, .16)
        k = crowd / (apart(L, X) * size) ** 2 * (L >= least)
        return np.minimum(k, 900) * (1.0 if hidden is None else ~hidden[T].all(1))

    tri, w, uvi = fur._sample(ch, faces, dens, rng)
    if not len(tri):
        return None
    X = np.einsum("nk,nkd->nd", w, b.V[tri].astype(np.float64)) * 100
    N = geom.normalize(np.einsum("nk,nkd->nd", w, fur._normals()[tri]))
    lid, _, _ = (np.einsum("nk,nk->n", w, q[tri]) for q in fur._bare_tables())
    if part == "head":
        from . import creature

        keep = (lid > .16) & (creature.seam(X) > .10) & (fur._scalp_free(ch, X) > .5)
    else:
        arm, leg, hand, _, t = fur.body_parts(X, N)
        keep = rng.random(len(X)) < np.clip(1.15 - 1.3 * np.maximum(hand, step(17, 8, X[:, 1])), 0, 1)  # fingers and toes are bare: skin with scales
    i = np.nonzero(keep)[0]
    tri, w, uvi, X, N = tri[i], w[i], uvi[i], X[i], N[i]
    L = np.maximum(_length(ch, X, N) * scale, .16)
    p = np.einsum("nk,nkd->nd", w, ch.shape.V.astype(np.float64)[tri]) * 100
    r = apart(L, X) * size
    if most and len(X) / (crowd * 1.28) > most:
        r = r * (len(X) / (crowd * 1.28) / most) ** .5
    g = np.nonzero(_darts(p, r, rng.permutation(len(p))))[0]
    tri, w, uvi, X, N, L, r = tri[g], w[g], uvi[g], X[g], N[g], L[g], r[g]
    d = fur._blend(fur.FLOW, X, 1.5, True) if part == "head" else _way(X, N)
    if part == "body":
        k = (step(136, 145, X[:, 1]) * (np.abs(X[:, 0]) < 15))[:, None]
        d = d * (1 - k) + fur._blend(fur.FLOW, X, 1.5, True) * k
    return _dress(ch, dict(tri=tri, w=w, uvi=uvi, X=X, N=N, d=geom.normalize(d), L=L, need=r / np.sqrt(.6 / cover)), rng)


def _hackle(X, L):
    """1 where the long narrow feathers of nape, throat and shoulders grow"""
    n = step(138, 145, X[:, 1]) * step(160, 152, X[:, 1] + 1.1 * np.maximum(X[:, 2] - 5, 0)) * (np.abs(X[:, 0]) < 17)
    return n * (L > 1.4)


def _dress(ch, q, rng):
    """Kind, width and colour of every feather"""
    from . import fur

    X, L, n = q["X"], q["L"], len(q["L"])
    k = look(ch)
    long = rng.random(n) < _hackle(X, L)
    small = L < .85 * rng.uniform(.8, 1.25, n)
    q["kind"] = np.where(long, 4 + rng.integers(0, 2, n), np.where(small, 6 + rng.integers(0, 2, n), rng.integers(0, 4, n)))
    name = np.array(KINDS)[q["kind"]]
    wide = np.array([WIDE[a] for a in KINDS])[q["kind"]]
    L = L * np.where(long, 1.22, 1.0)
    grow = np.maximum(q["need"] / np.maximum(np.sqrt(wide) * L, 1e-6), 1)  # fewer feathers have to be larger
    q["L"] = L * grow ** .95 * rng.uniform(.88, 1.10, n)
    q["W"] = q["L"] * wide * grow ** .1 * rng.uniform(.92, 1.10, n)
    lock = noise.fbm(X, .55, 2, seed=int(ch.rng("plumage").integers(1, 4000)))
    rgb = fur.undercoat(ch, X, q["N"], 1.0)
    q["rgb"] = np.asarray(rgb, float) * np.exp(k["unlike"] * (rng.normal(size=n) + .7 * lock))[:, None] * np.exp(k["unlike"] * .22 * rng.normal(size=n)[:, None] * np.array([1, .1, -1.1]))
    q["order"] = np.linalg.norm(X - [0, 157, 14], axis=1)
    return q


# ---------------------------------------------------------------- strips
def _cloud(ch, scene, beak=True):
    """Points with normals on the skin as it is drawn and on the beak: feathers lie on it"""
    b, rng, P, N = model.base(), np.random.default_rng(1), [], []

    def put(V, F, cell):
        V = np.asarray(V, np.float64)
        T = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
        c = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        A = .5 * np.linalg.norm(c, axis=1)
        T, A = T[A > 1e-12], A[A > 1e-12]
        n = np.zeros_like(V)
        c = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        for j in range(3):
            np.add.at(n, T[:, j], c)
        n = geom.normalize(n)
        many = np.floor(A / cell + rng.random(len(T))).astype(int)
        t = np.repeat(np.arange(len(T)), many)
        r = np.sort(rng.random((len(t), 2)), 1)
        w = np.stack([r[:, 0], r[:, 1] - r[:, 0], 1 - r[:, 1]], 1)
        P.append(np.einsum("nk,nkd->nd", w, V[T[t]])), N.append(geom.normalize(np.einsum("nk,nkd->nd", w, n[T[t]])))

    i = [b.part_names.index(x) for x in ("head", "body")]
    for a, cell in zip(i, (.10e-4, .30e-4)):
        put(ch.shape.V, b.F[b.part == a], cell)
    k = len(P[0]) + len(P[1])
    if beak:
        for m in scene.meshes:
            if m.name == "fantasy_beak":
                put(m.V, m.F, .06e-4)
    P, N = np.concatenate(P), np.concatenate(N)
    return cKDTree(P), P, N, k


def _settle(cloud, X, k=8):
    """Foot of each point on the surface and the smooth normal there"""
    tree, P, N, _ = cloud
    d, i = tree.query(X, k=k, workers=4)
    w = np.exp(-(d / (d[:, :1] + .0035)) ** 2)
    w /= w.sum(1, keepdims=True)
    n = geom.normalize((w[..., None] * N[i]).sum(1))
    h = (w * ((X[:, None] - P[i]) * N[i]).sum(2)).sum(1)
    return X - n * h[:, None], n


def _covered(scene, p, n, tier):
    """Under cloth?"""
    cloth = [np.asarray(m.V, np.float64) for m in scene.meshes if m.role == "garment"]
    out = np.zeros(len(p), bool)
    if cloth:
        c = np.concatenate(cloth)
        d, i = cKDTree(c).query(p + n * .006, distance_upper_bound={1: .010, 2: .014, 3: .025, 4: .04}[tier], workers=4)
        out = np.isfinite(d)
        out[out] = ((c[i[out]] - p[out]) * n[out]).sum(1) > -.002
    return out


def _bristles(ch, scene, cloud, rng, tier):
    """Feathers round the root of the beak that run out over the horn"""
    from . import fur

    b = model.base()
    m = next((m for m in scene.meshes if m.name == "fantasy_beak"), None)
    if m is None or tier > 3:
        return None
    k = look(ch)
    B = np.asarray(m.V, np.float64)
    tip = B[np.argmax(B[:, 2])]
    faces = np.nonzero(b.part == b.part_names.index("head"))[0]
    V = ch.shape.V.astype(np.float64)
    c = V[b.F[faces]].mean(1)
    d0 = cKDTree(B).query(c)[0]
    faces = faces[d0 < .024]
    tri, w, uvi = fur._sample(ch, faces, lambda X, N, T: np.full(len(X), {1: 46.0, 2: 24.0, 3: 5.0}[tier]), rng)
    p = np.einsum("nk,nkd->nd", w, V[tri])
    T, P, N, at = cloud
    bk = cKDTree(P[at:])
    d, i = bk.query(p)
    inside = ((p - P[at:][i]) * N[at:][i]).sum(1) < .0002
    reach = .013
    j = np.nonzero(~inside & (d < reach))[0]
    if len(j) < 8:
        return None
    tri, w, uvi, p, d = tri[j], w[j], uvi[j], p[j], d[j]
    X = np.einsum("nk,nkd->nd", w, b.V[tri].astype(np.float64)) * 100
    Nn = geom.normalize(np.einsum("nk,nkd->nd", w, fur._normals()[tri]))
    q = dict(tri=tri, w=w, uvi=uvi, X=X, N=Nn, d=None, L=np.full(len(X), .5), need=np.zeros(len(X)))
    q = _dress(ch, q, rng)
    n = len(X)
    q["kind"] = 4 + rng.integers(0, 2, n)
    q["L"] = (d * 100 + k["bristle"] * rng.uniform(.45, 1.1, n) * (1 - .35 * d / reach)) * (.8 + .2 * step(154, 159, X[:, 1]))
    q["W"] = np.clip(q["L"] * .22, .16, .34) * {1: 1, 2: 1.35, 3: 2.6}[tier]
    q["go"] = geom.normalize(tip - p) * .8 + geom.normalize(P[at:][bk.query(p)[1]] - p) * .55 + .22 * rng.normal(size=(n, 3))
    return q


def cards(ch, scene, tier):
    """Adds the mesh fantasy_coat. Returns how many triangles"""
    from .. import tiers
    from . import fur

    b, V = model.base(), ch.shape.V.astype(np.float64)
    many, steps, across = MANY[tier]
    cloud = _cloud(ch, scene)
    size, k = fur._size(ch), look(ch)
    least = {1: 0, 2: .42, 3: .9, 4: 1.4}[tier]
    got = []
    for part, share in (("head", .42 if tier < 4 else .25), ("body", .75)):
        q = rows(ch, part, ch.rng("plumage", part, tier), {1: 1.0, 2: 1.05, 3: 1.25, 4: 1.4}[tier], int(many * share), scene.hidden, least, {1: 2.7, 2: 2.6, 3: 2.0, 4: 1.7}[tier])
        if q is not None and len(q["L"]):
            q["go"] = None
            got.append(q)
    ring = _bristles(ch, scene, cloud, ch.rng("plumage", "bristles"), tier)
    if not got:
        return 0
    if ring is not None:
        got.append(ring)
    rng = ch.rng("plumage", "strips", tier)
    A = {n: np.concatenate([q[n] for q in got]) for n in ("tri", "w", "X", "N", "L", "W", "kind", "rgb", "order")}
    p = np.einsum("nk,nkd->nd", A["w"], V[A["tri"]])
    bristle = np.concatenate([np.full(len(q["L"]), q is ring) for q in got])
    # the direction on the template, carried over by the frame of the triangle
    foot, n = _settle(cloud, p)
    go = np.concatenate([q["go"] if q["go"] is not None else q["d"] for q in got])
    P, _, NB, at = cloud[1], None, cloud[2], cloud[3]
    out = np.zeros(len(p), bool)
    if at < len(P):  # nothing grows inside the beak
        d, i = cKDTree(P[at:]).query(p, distance_upper_bound=.03)
        near = np.isfinite(d)
        out[near] = ((p[near] - P[at:][i[near]]) * NB[at:][i[near]]).sum(1) < .0004
    keep = np.nonzero(~out & ~_covered(scene, p, n, tier))[0]
    if len(keep) < 8:
        return 0
    A = {a: q[keep] for a, q in A.items()}
    p, foot, n, go, bristle = p[keep], foot[keep], n[keep], go[keep], bristle[keep]
    m = len(p)
    L, W = A["L"] * .01 * size, A["W"] * .01 * size
    t = go + (.07 + .05 * (A["L"] < 1))[:, None] * rng.normal(size=(m, 3)) * ~bristle[:, None]
    t = geom.normalize(t - (t * n).sum(1, keepdims=True) * n)
    s = np.linspace(0, 1, steps + 1)
    tall = L * np.where(bristle, .05, .085 + .02 * rng.random(m)) + (.0006 if tier < 3 else .0012)  # how far the tip stands off
    roll, nod = .10 * rng.normal(size=m), .05 * rng.normal(size=m)
    if tier > 2:
        roll, nod = roll * .5, nod * .5
    c = np.linspace(-1, 1, across)
    PV, NV = np.zeros((m, steps + 1, across, 3)), np.zeros((m, steps + 1, across, 3))
    cur = foot - t * (.10 * L)[:, None]
    for j in range(steps + 1):
        f, nj = _settle(cloud, cur) if j or tier < 3 else (cur, n)
        tj = geom.normalize(t - (t * nj).sum(1, keepdims=True) * nj)
        side = np.cross(nj, tj)
        h = -.0010 * (1 - s[j]) ** 2 + tall * (1 - (1 - s[j]) ** 1.5)
        for a, x in enumerate(c):
            bend = np.where(bristle, .02, .075) * W * (1 - 2.0 * x * x if across > 2 else 0)
            PV[:, j, a] = f + side * (x * W * .5)[:, None] + nj * (h + bend + roll * x * W * .5)[:, None]
            NV[:, j, a] = geom.normalize(nj + side * (x * (.34 if across > 2 else .26) - roll)[:, None] + tj * (.05 + .12 * s[j] + nod)[:, None])
        t = tj
        cur = f + tj * (L * 1.10 / steps)[:, None]
    X = PV.reshape(-1, 3)
    r = np.arange((steps + 1) * across).reshape(steps + 1, across)
    one = np.concatenate([np.stack([r[j, :-1], r[j, 1:], r[j + 1, 1:], r[j + 1, :-1]], 1) for j in range(steps)])
    F = (np.arange(m)[:, None, None] * r.size + one[None]).reshape(-1, 4)
    LOCKS, SHADES = len(KINDS) if tier < 3 else 4, fur.TILES[tier][1]
    group, cols = fur._groups(A["rgb"], None, rng, SHADES)
    if len(cols) < SHADES:
        cols = np.concatenate([cols, np.repeat(cols[-1:], SHADES - len(cols), 0)])
    col = A["kind"] if tier < 3 else np.array([0, 1, 0, 1, 2, 2, 3, 3])[A["kind"]]
    flip = np.where(rng.random(m) < .5, -1, 1)
    pad = .012
    u = (col[:, None] + .5 + flip[:, None] * c[None] * (.5 - pad)) / LOCKS
    v = (group[:, None] + pad + (1 - 2 * pad) * s[None]) / SHADES
    S = {1: 4096, 2: 2048, 3: 1024, 4: 512}[tier]
    uv = np.stack([np.broadcast_to(u[:, None], (m, steps + 1, across)), np.broadcast_to(v[:, :, None], (m, steps + 1, across))], -1).reshape(-1, 2) * [S // LOCKS * LOCKS / S, S // SHADES * SHADES / S]
    C, al, nm = picture(cols, S, k, LOCKS, tier)
    mat = Material("fantasy_coat", "feather", tuple(float(a) for a in A["rgb"].mean(0)), k["rough"], params={"alpha_mode": "MASK", "alpha_cutoff": .40, "specular": .30 + .08 * k["gloss"], "sheen": .10, "translucent": .04 if tier < 4 else 0.0})
    mat.maps["base_color"], mat.maps["alpha"] = scene.add_texture("fantasy_coat_color", C), scene.add_texture("fantasy_coat_alpha", al, "data")
    if nm is not None:
        mat.maps["normal"] = scene.add_texture("fantasy_coat_normal", nm, "data")
    scene.add_material(mat)
    rep = np.repeat(np.arange(m), r.size)
    bind = geom.transfer_matrix(np.arange(len(rep)), A["w"][rep], A["tri"][rep], b.nv).astype(np.float32)
    mesh = Mesh("fantasy_coat", "accessory", X.astype(np.float32), F.astype(np.int32), uv.astype(np.float32), F.astype(np.int32), "fantasy_coat", (bind @ b.weights).astype(np.float32).tocsr(), tiers.morph_table(bind), N=NV.reshape(-1, 3).astype(np.float32), meta={"part": "fantasy", "two_sided": True}, bind=bind)
    scene.add_mesh(mesh)
    return 2 * len(F)


def _tints(k, n, rng):
    """The gloss of black and green birds: blue, violet or a breath of green, another one on every feather"""
    a = np.array([[.78, 1.02, 1.75], [1.05, .86, 1.70], [.74, 1.18, 1.38], [.90, .98, 1.45]])
    return a[rng.integers(0, len(a), n)] ** (1.0 if k["gloss"] > .5 else .5)


def picture(cols, S, k, LOCKS, tier):
    """Kinds of feathers in the columns, colours in the rows: colour, alpha, normals (tiers 1 and 2)"""
    from .fur import _to_srgb

    rng, SHADES = np.random.default_rng(5), len(cols)
    w, h = S // LOCKS, S // SHADES
    names = KINDS if LOCKS == len(KINDS) else ("contour", "contour", "hackle", "soft")
    cells = [_cell(h, w, n, rng) for n in names]
    C, al = np.zeros((S, S, 3), np.uint8), np.zeros((S, S), np.uint8)
    tint = _tints(k, SHADES, rng)
    pale, dark = _tones(np.asarray(cols), k, rng)
    for i in range(SHADES):
        y0, y1 = S - (i + 1) * h, S - i * h
        for c, q in enumerate(cells):
            C[y0:y1, c * w:(c + 1) * w] = np.uint8(np.clip(_to_srgb(np.clip(_paint(q, cols[i], pale[i], dark[i], dict(k, tint=tint[i])), 0, 1)), 0, 1) * 255 + .5)
            al[y0:y1, c * w:(c + 1) * w] = np.uint8(q[1] * 255)
    if tier > 2:
        return C, al, None
    H = np.concatenate([q[5] for q in cells], 1).astype(np.float32)
    gx, gy = np.gradient(H, axis=1) * w * .020, -np.gradient(H, axis=0) * h * .020
    q = 1 / np.sqrt(gx * gx + gy * gy + 1)
    one = np.uint8(np.stack([-gx * q, -gy * q, q], -1) * 127.5 + 127.5)
    nm = np.full((S, S, 3), (128, 128, 255), np.uint8)
    for i in range(SHADES):
        nm[S - (i + 1) * h:S - i * h, :w * LOCKS] = one
    return C, al, nm


# ---------------------------------------------------------------- feathers in the skin pictures
def draw(ch, tier, part, S, earless):
    """colour (S, S, 3) uint8, height (S, S) in micrometres, where something lies: as fur.drawn"""
    from . import fur
    from . import skin as FS

    b, rng, k = model.base(), ch.rng("plumage drawn", part), look(ch)
    V = ch.shape.V.astype(np.float64)
    fs = b.faces_of(part)
    area = lambda P, F: .5 * (np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1).sum() + np.linalg.norm(np.cross(P[F[:, 2]] - P[F[:, 0]], P[F[:, 3]] - P[F[:, 0]]), axis=1).sum())
    U3 = np.concatenate([b.uv, np.zeros((len(b.uv), 1))], 1).astype(np.float64)
    px = np.sqrt(area(V, b.F[fs]) / (area(U3, b.uv_faces[fs]) * S * S)) * 100  # centimetres a pixel is wide
    size = fur._size(ch)
    q = rows(ch, part, rng, max(1.0, .9 * px / .055), 26000, None, 0, 2.2)
    c1 = FS.coat_colour(ch, FS.place(part, 512, earless), part, earless)
    rgb = np.uint8(np.clip(fur._to_srgb(cv2.resize(c1, (S, S), interpolation=cv2.INTER_LINEAR) * .62), 0, 1) * 255)
    Z = np.zeros((S, S), np.float32)
    island = cv2.connectedComponents(cv2.dilate(FS.atlas(part, 512).mask.astype(np.uint8), np.ones((3, 3), np.uint8)))[1]
    big = cv2.resize(island.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST)
    if q is None:
        return rgb, Z, Z > 0
    tri, w = q["tri"], q["w"]
    n = geom.normalize(np.einsum("nk,nkd->nd", w, model.vertex_normals(ch.shape.V, b)[tri].astype(np.float64)))
    t = q["d"] + .10 * rng.normal(size=(len(n), 3))
    t = geom.normalize(t - (t * n).sum(1, keepdims=True) * n)
    side = np.cross(n, t)
    e1, e2 = V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]]
    u = b.uv[q["uvi"]].astype(np.float64)
    a11, a12, a22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
    det = np.maximum(a11 * a22 - a12 * a12, 1e-18)

    def flat(D):
        r1, r2 = (D * e1).sum(1), (D * e2).sum(1)
        al, be = (a22 * r1 - a12 * r2) / det, (a11 * r2 - a12 * r1) / det
        return (al[:, None] * (u[:, 1] - u[:, 0]) + be[:, None] * (u[:, 2] - u[:, 0])) * [S, -S]

    L, W = q["L"] * size, q["W"] * size
    go, ac = flat(t * (L * .01)[:, None]), flat(side * (W * .01)[:, None])
    for g, l in ((go, L), (ac, W)):  # a stretched corner of the map must not draw across the picture
        g *= np.minimum(1, 1.7 * l / px / np.maximum(np.linalg.norm(g, axis=1), 1e-9))[:, None]
    uv = np.einsum("nk,nkd->nd", w, u)
    A = np.stack([uv[:, 0] * S - .5, (1 - uv[:, 1]) * S - .5], 1) - go * .10
    home = island[np.clip((A[:, 1] * 512 / S).astype(int), 0, 511), np.clip((A[:, 0] * 512 / S).astype(int), 0, 511)]
    a0 = np.stack([uv[:, 0] * S - .5, (1 - uv[:, 1]) * S - .5], 1)
    home0 = island[np.clip((a0[:, 1] * 512 / S).astype(int), 0, 511), np.clip((a0[:, 0] * 512 / S).astype(int), 0, 511)]
    home = np.where(home0 > 0, home0, home)
    edge = cv2.distanceTransform((island > 0).astype(np.uint8), cv2.DIST_L2, 3) * S / 512
    rim = edge[np.clip((a0[:, 1] * 512 / S).astype(int), 0, 511), np.clip((a0[:, 0] * 512 / S).astype(int), 0, 511)] < 1.2 * np.linalg.norm(go, axis=1)
    order = np.argsort(-q["order"], kind="stable")
    r = np.random.default_rng(8)
    m = int(np.clip(np.percentile(np.linalg.norm(go, axis=1), 80) * 1.3, 16, 128))
    cells = np.float32([np.stack(_cell(m, m, a, r), -1) for a in KINDS])
    pale, dark = _tones(q["rgb"], k, r)
    tint = _tints(k, len(L), rng) if k["gloss"] else np.ones((len(L), 3))
    tall = np.minimum(L * 420, 1.15e4 * px)  # micrometres: steeper only sparkles
    table = np.uint8(np.clip(fur._to_srgb(np.linspace(0, 1, 4096)), 0, 1) * 255 + .5)
    _stamp(rgb, Z, big, order, A, go, ac, np.where(rim, .55, 0.0), home.astype(np.int64), q["kind"].astype(np.int64), cells, q["rgb"], pale, dark, tint, tall, float(k["rim"]), float(k["streak"]), float(k["bars"]), float(k["gloss"]), table)
    on = Z > 0
    return rgb, cv2.GaussianBlur(Z, (0, 0), .7), on


@nb.njit(cache=True, nogil=True)
def _stamp(rgb, Z, big, order, A, go, ac, back, home, kind, cells, own, pale, dark, tint, tall, k_rim, k_streak, k_bars, k_gloss, table):
    """Feather after feather into the picture; the arithmetic of _paint"""
    S, m = rgb.shape[0], cells.shape[1]
    q = np.zeros(cells.shape[3])
    for j in order:
        for turn in range(2):  # near a cut of the map: also those that come over it from the other side
            if turn == 0 and back[j] <= 0:
                continue
            f = back[j] if turn == 0 else 0.0
            ox, oy = A[j, 0] - go[j, 0] * f, A[j, 1] - go[j, 1] * f
            gx, gy, sx, sy = go[j, 0], go[j, 1], ac[j, 0], ac[j, 1]
            det = gx * sy - gy * sx
            if abs(det) < 1e-9:
                continue
            ex, ey = abs(sx) * .5, abs(sy) * .5
            x0, x1 = max(int(min(ox, ox + gx) - ex), 0), min(int(max(ox, ox + gx) + ex) + 2, S)
            y0, y1 = max(int(min(oy, oy + gy) - ey), 0), min(int(max(oy, oy + gy) + ey) + 2, S)
            light = (own[j, 0] + own[j, 1] + own[j, 2]) / 3 < .05
            for y in range(y0, y1):
                for x in range(x0, x1):
                    if big[y, x] != home[j]:
                        continue
                    dx, dy = x - ox, y - oy
                    s = (dx * sy - dy * sx) / det  # along the shaft 0..1
                    c = (gx * dy - gy * dx) / det + .5  # across 0..1
                    if s <= 0 or s >= 1 or c <= 0 or c >= 1:
                        continue
                    v, u = (1 - s) * m - .5, c * m - .5
                    v, u = min(max(v, 0.0), m - 1.001), min(max(u, 0.0), m - 1.001)
                    iv, iu = int(v), int(u)
                    fv, fu = v - iv, u - iu
                    for z in range(7):
                        q[z] = (cells[kind[j], iv, iu, z] * (1 - fu) + cells[kind[j], iv, iu + 1, z] * fu) * (1 - fv) + (cells[kind[j], iv + 1, iu, z] * (1 - fu) + cells[kind[j], iv + 1, iu + 1, z] * fu) * fv
                    a = min(max(q[1], 0.0), 1.0)
                    if a < .02:
                        continue
                    d = min(max(k_streak * q[3] + k_bars * q[4], 0.0), .92)
                    r = min(max(k_rim * q[2] * (1 - .5 * k_bars * q[4]), 0.0), 1.0)
                    g = min(k_gloss * (.35 + .65 * q[2]), 1.0)
                    on = min(max(q[6], 0.0), 1.0) * .55
                    for i in range(3):
                        w = own[j, i] * (1 - d) + dark[j, i] * d
                        w = (w * (1 - r) + pale[j, i] * r) * q[0] * (1 + g * (tint[j, i] - 1))
                        w = w * (1 - on) + (own[j, i] * .55 + (.10 * pale[j, i] if light else 0.0)) * on
                        w = table[int(min(max(w, 0.0), 1.0) * 4095)]
                        rgb[y, x, i] = np.uint8(rgb[y, x, i] * (1 - a) + w * a + .5)
                    Z[y, x] = Z[y, x] * (1 - a) + q[5] * tall[j] * a
