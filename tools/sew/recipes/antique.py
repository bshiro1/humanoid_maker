"""Clothes of old Greece and Rome: the long chiton; the toga over its tunic."""
from __future__ import annotations

import numpy as np

from hm import geom

from .. import blocks, details as D
from ..families import top
from ..garment import Seg
from ..robes import cinch, rope_belt


# ---------------------------------------------------------------- chiton
def _high_belt(up):
    def build(G, q):
        w = G.who
        G.notes["belt_up"] = up * w.H / 1.70
        t = float(w.ridge(np.linspace(q["neck"], q["neck"] + .1, 9))[0, 1])
        cinch(G, w.waist_y + G.notes["belt_up"] - t, .035, reach=.022)

    return build


def _chiton(f):
    rope_belt(f, f.who.waist_y + f.G.notes["belt_up"], r=.0046, ends=(.46, .40), region="belt", side=.03, tassel=.045)
    for p in ("front",):  # a round pin on each shoulder, just in front of the seam
        Q = f.grids[p].Q
        r = Q[-1]
        x1, x0 = r[:, 0].max(), f.G.notes["p"]["neck"]
        for s in (1, -1):
            x = s * (x0 + .52 * (x1 - x0))
            y = float(np.interp(x, r[:, 0], r[:, 1])) - .016
            D.tack(f, p, (x, y), d=.030, lift=.0016, region="buttons")


top("chiton_long", "Chiton, long Greek dress", who="female", slot="one_piece", cloth="satin", fit="relaxed", chest=1.42, length="floor", sleeve="none", strap=.150, neck_shape="boat", neck_front=.115, neck_back=.075, neck_open=.050, armhole_low=.05, band=.008, band_ratio=1.0, arm_band=0, rib="linen",
    hem_width=2.15, thick=.0007, grid=.0150, sim=dict(under=None), extra_build=_high_belt(.118), extra_finish=_chiton, main=dict(fabric="linen", color="#ece6d6"),
    more=dict(belt=dict(fabric="satin", color="#b08d3c", dye=2), buttons=dict(fabric="brushed_gold", color="#c9a24a", dye=2)),
    info=dict(tags=["chiton", "greek dress", "roman dress", "stola", "peplos", "ancient", "antique", "goddess", "priestess", "muse", "nymph", "elf", "white gown", "history"]))


# ---------------------------------------------------------------- toga
def _sweep(w, P, R=70, C=160, low=.205):
    """The big cloth as a net: from the left shoulder down the front to the right hip, round the back and up to the same shoulder. Its rows run along the folds: all of them meet on the shoulder and
    spread to the right, the lower ones sink deep before they climb. P: points of the tunic it lies on."""
    from scipy.interpolate import RegularGridInterpolator
    from scipy.ndimage import gaussian_filter

    k = w.H / 1.80
    v, t = np.linspace(0, 1, R + 1), np.linspace(0, 1, 260)  # v 0: lower edge, 1: upper edge
    ys, turn = np.linspace(max(P[:, 1].min() + .02, low * k), 1.36 * k, 44), np.radians(np.arange(-360, 95, 5))
    way = np.stack([np.sin(turn), np.cos(turn)])
    far = np.stack([(P[np.abs(P[:, 1] - y) < .022][:, [0, 2]] @ way).max(0) for y in ys])  # how far the tunic reaches in every direction
    far = gaussian_filter(np.maximum(gaussian_filter(far, (2.5, 2), mode="nearest"), far), (2, 1.5), mode="nearest")
    rad = RegularGridInterpolator((ys, turn), far, bounds_error=False, fill_value=None)
    xs = (.186 - .100 * v) * k  # where a row crosses the shoulder
    ridge = w.ridge(xs)
    ridge[:, 1] += .016
    rng = np.random.default_rng(4)
    ph = rng.uniform(0, 6.3, 8)
    X = np.zeros((R + 1, C + 1, 3))
    for i, q in enumerate(v):
        yr, yt = (low + (1.075 - low) * q ** .90) * k, (1.325 + .012 * q) * k
        y = yt - (yt - yr) * np.sin(np.pi * t) ** (.21 + .74 * q ** 1.7)
        a = np.radians(60 - 27 * q + (-300 + 54 * q) * (t + .030 * np.sin(2 * np.pi * t)))
        r = rad(np.stack([np.clip(y, ys[0], ys[-1]), a], -1)) + .011 + .012 * (1 - q)
        L = np.stack([np.sin(a) * r, y, np.cos(a) * r], -1)
        s = np.linspace(0, 1, 26)[:-1, None]
        f = ridge[i] * (1 - s) ** 2 + (ridge[i] * [1, 1, 0] + [0, .004, L[0, 2] * .92]) * 2 * s * (1 - s) + L[0] * s ** 2
        b = ridge[i] * (1 - s) ** 2 + (ridge[i] * [1, 1, 0] + [0, .004, L[-1, 2] * .95]) * 2 * s * (1 - s) + L[-1] * s ** 2
        A = np.concatenate([f, L, b[::-1]])
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]
        X[i] = np.stack([np.interp(np.linspace(0, l[-1], C + 1), l, A[:, c]) for c in range(3)], 1)
    for _ in range(6):  # calm
        X[1:-1, 1:-1] = .4 * X[1:-1, 1:-1] + .15 * (X[:-2, 1:-1] + X[2:, 1:-1] + X[1:-1, :-2] + X[1:-1, 2:])
    N = geom.normalize(np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0)))
    N = N * np.sign((N * (X * [1, 0, 1] + [0, .02, 0])).sum(-1).mean())
    u = np.linspace(0, 1, C + 1)[None]
    V = v[:, None]
    wide = np.linalg.norm(np.diff(X, axis=0), axis=-1).sum(0)[None]  # of the whole bundle at this place
    def ridges(n, warp, sharp=.62):
        return np.abs(np.cos(np.pi * (n * V + warp))) ** sharp
    soft = 1 + .30 * np.sin(2 * np.pi * (1.3 * u + V) + ph[0]) + .22 * np.sin(2 * np.pi * (2.4 * u - 1.6 * V) + ph[1])
    h = np.clip(.23 * wide / 8, .0016, .0185) * soft * ridges(8, .55 * np.sin(2 * np.pi * (.8 * u + .5 * V) + ph[2]) + .16 * np.sin(2 * np.pi * 2.1 * u + ph[3]))
    h = h + np.clip(.12 * wide / 15, .0007, .0060) * ridges(15, .7 * np.sin(2 * np.pi * (1.1 * u - .4 * V) + ph[4]), .8)
    edge = np.clip(np.minimum(V, 1 - V) / .05, 0, 1)  # the upper edge is rolled over, the lower one hangs in waves
    h = h * (.45 + .55 * edge) + .010 * np.exp(-((1 - V) / .045) ** 2) * np.clip(wide / .5, .25, 1)
    X = X + N * h[..., None]
    return X, N


def _toga(f):
    w = f.who
    ids = np.concatenate([f.G.panels[p].ids.ravel() for p in ("front", "back")])
    X, N = _sweep(w, f.base[ids])
    S = geom.Surface(f.base, f.G.faces([p for p in ("front", "back", "sleeve_l", "sleeve_r") if p in f.G.panels])[0])
    sh = X.shape
    for _ in range(4):  # never into the tunic
        tri, bary, dist, pts = S.closest(X.reshape(-1, 3), max_dist=.05)
        n = geom.normalize(np.einsum("nk,nkd->nd", bary, f.N[S.T[np.maximum(tri, 0)]]))
        need = np.where(tri >= 0, np.clip(.0065 - np.einsum("nd,nd->n", X.reshape(-1, 3) - pts, n), 0, .05), 0)
        D = (n * need[:, None]).reshape(sh)
        for _ in range(3):
            D[1:-1, 1:-1] = np.where((np.abs(D[1:-1, 1:-1]).sum(-1, keepdims=True) > 0), D[1:-1, 1:-1], .25 * (D[:-2, 1:-1] + D[2:, 1:-1] + D[1:-1, :-2] + D[1:-1, 2:]))
        X = X + D
    X = blocks.push_out(w, X, .010, 2)
    X[:, -1] = X[:, 0]
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=1), axis=-1).mean(0))]
    across = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=-1).max(1))]
    Q = np.stack(np.broadcast_arrays(along[None], across[:, None]), -1)
    P = f.add(X)
    P[:, -1] = P[:, 0]
    m = 5  # rows of the border
    f.grid("border", None, Q[:m + 1], region="border", ids=P[:m + 1])
    f.grid("toga", None, Q[m:], region="toga", ids=P[m:])
    f.slab("border", .0032, free=("bottom",))
    f.slab("toga", .0032, free=("top",))


top("toga", "Toga over a tunic", who="male", slot="one_piece", cloth="linen", fit="relaxed", ease=.22, length=1.12, sleeve="elbow", neck_shape="boat", neck_front=.085, neck_back=.030, neck_open=.030, band=.010, band_ratio=1.0, rib="linen", hem_width=1.55, thick=.0009, grid=.0190,
    sim=dict(under=None), extra_finish=_toga, main=dict(fabric="linen", color="#ece7da", dye=2), more=dict(toga=dict(fabric="flannel", color="#e9e2d0", dye=1), border=dict(fabric="flannel", color="#6a2238", dye=3)),
    info=dict(tags=["toga", "roman", "senator", "emperor", "consul", "citizen", "ancient rome", "greek philosopher", "himation", "antique", "history", "caesar", "orator"]))


# ---------------------------------------------------------------- tunic
top("tunic_antique", "Tunic, knee-long", who="male", slot="one_piece", cloth="linen", fit="relaxed", ease=.26, length=1.01, sleeve="elbow", neck_shape="boat", neck_front=.085, neck_back=.030, neck_open=.030, band=.010, band_ratio=1.0, rib="linen", hem_width=1.50, thick=.0009, grid=.0170,
    sim=dict(under=None), extra_build=_high_belt(.0), extra_finish=lambda f: rope_belt(f, f.who.waist_y + f.G.notes["belt_up"], r=.0062, ends=(.34, .29), region="belt", side=.05, tassel=.0), main=dict(fabric="linen", color="#cdbb98"), more=dict(belt=dict(fabric="canvas", color="#6b4a2c", dye=2)),
    info=dict(tags=["tunic", "roman", "greek", "ancient", "antique", "medieval", "peasant", "servant", "gladiator", "worker", "citizen", "history"]))
