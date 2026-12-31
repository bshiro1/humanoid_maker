"""The last layer on a being: what grows on it or clings to it. Moss and lichen, frost, slime, and mud where scales, stone or fur lie over the mud of hm/skin.

    lies(values)                                              which of them, "none" for nearly everybody
    apply(ch, p, S, mask, seed, mat, rgb, rough, h, keep)     called by skin._one after all other surfaces, before the pictures go back into the scene

Moss sits where rain and leaves stay: on what looks up (crown, shoulders, brow, back of the hands), in hollows and cracks, and never on lids, lips and palms.
Everything is drawn on the control grid (at most 1024) and refined by one tile of grain, so it costs a second, not a minute.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..registry import linear
from ..skin.canvas import up
from .sculpt import step

KINDS = ("moss", "lichen", "frost", "slime", "mud")
_OVER = ("scales", "fine_scales", "stone", "bark", "crystal", "metal", "bandages", "rotten")  # surfaces that hide the mud hm/skin has painted


def lies(v):
    k = v.get("fantasy.growth", "none")
    if k != "none" and float(v.get("fantasy.growth_amount", 0) or 0) > 0:
        return k
    return "mud" if float(v.get("marks.mud", 0) or 0) > 0 and v.get("fantasy.skin", "none") in _OVER and float(v.get("fantasy.skin_amount", 0) or 0) > .3 else "none"


def _grain(S, seed, soft=.9):
    """(S, S) numbers around 0, about -1 to 1: a tile of fine grain"""
    n = min(S, 1024)
    t = np.random.default_rng(seed).standard_normal((n, n)).astype(np.float32)
    if soft:
        t = cv2.GaussianBlur(np.pad(t, 8, mode="wrap"), (0, 0), soft)[8:-8, 8:-8]
    t = np.clip(t / (2.2 * t.std()), -1, 1)
    return np.tile(t, (S // n, S // n)) if S > n else t


def _lay(rgb, cover, colour, on):
    """Linear colour (n, 3) over the picture where `on` is true"""
    from . import kernels as K
    from .skin import _srgb

    for i in range(3):
        old = K.LUT[rgb[..., i][on]]
        rgb[..., i][on] = np.uint8(np.clip(_srgb(old + (colour[:, i] - old) * cover), 0, 1) * 255 + .5)


def _low(p, h):
    """Hollows of the relief (0..1) on the control grid"""
    a = cv2.resize(h, (p.C, p.C), interpolation=cv2.INTER_AREA)
    d = cv2.GaussianBlur(a, (0, 0), p.C / 110) - a
    return np.clip(d / (d[p.A.mask].std() * 2 + 1e-6), 0, 1).astype(np.float32)


def _up(p):
    """What looks up, 0..1"""
    return step(-.15, .75, p.N[..., 1])


def _moss(p, S, mask, k, seed, own, rgb, rough, h, keep, soft):
    from .skin import openings

    n1, n2, n3 = p.fbm(.13, seed + 31, 2) / .3, p.fbm(.55, seed + 32) / .3, p.fbm(2.3, seed + 33) / .3
    high = p.head * step(163, 171, p.y) + (1 - p.head) * (np.exp(-((p.y - 141) / 6) ** 2) + .25 * step(118, 126, p.y))
    w = .85 * _up(p) + .50 * _low(p, h) + .55 * n1 + .32 * n2 + .13 * n3 + .45 * high
    t = 2.2 - 2.3 * k
    f = np.float32(step(t - .06, t + .26, w) * openings(p, True))
    thick = np.float32(f * step(t, t + 1.0, w))
    tuft = np.clip(.5 + .42 * p.fbm(3.6, seed + 34) / .3, 0, 1).astype(np.float32)
    dry = np.clip(.5 + .55 * p.fbm(.32, seed + 35) / .3, 0, 1).astype(np.float32)
    F, T, U, D = up(f, S), up(thick, S), up(tuft, S), up(dry, S)
    g = _grain(S, seed + 36)
    F = F * step(.12, .55, F + .30 * g + .25 * (U - .5))  # the edge breaks up into single tufts
    on = (F > .02) & mask
    a, u, d, q = F[on], U[on], D[on], g[on]
    mid = np.array(linear(own)) if own else np.array([.066, .082, .024])
    deep, tip, straw = mid * .24, np.minimum(mid * 2.0 + .012, .8), mid * [2.0, 1.35, 1.4]
    x = np.clip(.18 + .62 * u + .26 * q, 0, 1)[:, None]
    c = deep + (mid - deep) * np.minimum(2 * x, 1) + (tip - mid) * np.maximum(2 * x - 1, 0)
    c = c + (straw * (.4 + .9 * x) - c) * (.55 * np.clip(2 * d - 1.05, 0, 1))[:, None]
    _lay(rgb, a * .97, np.float32(c), on)
    rough[on] = np.uint8(rough[on] * (1 - a) + 236 * a)
    h[on] = h[on] * (1 - .8 * a) + a * soft * (260 + 900 * T[on]) * (.35 + .9 * u + .30 * q)
    keep[on] *= 1 - .9 * a
    return f


def _lichen(p, S, mask, k, seed, own, rgb, rough, h, soft, sun=1.0):
    """Flat crusts: round spots with a scalloped, paler rim, pale grey-green and a few of ochre"""
    from scipy.spatial import cKDTree

    from .skin import openings

    rng = np.random.default_rng(seed + 41)
    at = np.nonzero(p.A.mask.ravel())[0]
    w = (.25 + _up(p).ravel()[at] + .5 * step(.2, -.5, p.N[..., 2]).ravel()[at]) * np.exp(1.5 * np.float64(p.fbm(.16, seed + 45, 2) / .3).ravel()[at])  # in colonies
    m = int(round((520 if p.part == "head" else 2400) * k * sun))
    if m < 1:
        return np.zeros_like(p.x)
    ids = rng.choice(at, m, p=np.float64(w) / np.float64(w).sum())
    r = np.float32(.16 + 1.15 * rng.random(m) ** 2.4)
    d = np.full(p.C * p.C, 9.0, np.float32)
    i = np.zeros(p.C * p.C, np.int64)
    P = p.P.reshape(-1, 3)
    for lo in range(0, len(at), 200_000):  # the nearest rim, not the nearest middle: large spots win over small ones
        s = at[lo:lo + 200_000]
        dd, ii = cKDTree(P[ids]).query(P[s], k=min(4, m), distance_upper_bound=1.6, workers=2)
        dd, ii = dd.reshape(len(s), -1), np.minimum(ii.reshape(len(s), -1), m - 1)
        e = dd / r[ii]
        b = e.argmin(1)
        d[s], i[s] = e[np.arange(len(s)), b], ii[np.arange(len(s)), b]
    d, i = d.reshape(p.C, p.C) + .20 * p.fbm(1.7, seed + 42) / .3 + .09 * p.fbm(5.5, seed + 43) / .3, i.reshape(p.C, p.C)
    f = np.float32(step(1.02, .90, d) * openings(p, True))
    F, E = up(f, S), up(np.float32(np.clip(d, 0, 2)), S)
    J = cv2.resize(np.float32(rng.random(m) < .22)[i], (S, S), interpolation=cv2.INTER_NEAREST)
    g = _grain(S, seed + 44, .7)
    on = (F > .02) & mask
    a, e, q = F[on] * .93, E[on], g[on]
    pale = np.array(linear(own)) if own else np.array([.33, .36, .24])
    c = np.where(J[on][:, None] > .5, np.array([.42, .235, .045]), pale)
    c = c * (.72 + .40 * step(.55, .92, e) - .25 * step(.35, .0, e) + .22 * q)[:, None]
    _lay(rgb, a, np.float32(c), on)
    rough[on] = np.uint8(rough[on] * (1 - a) + 228 * a)
    h[on] += a * soft * (90 + 90 * step(.5, .9, e) + 60 * q)
    return f


def _frost(p, S, mask, k, seed, own, rgb, rough, h, soft):
    from .skin import openings

    fern = p.fbm(1.1, seed + 51, 4) / .3
    out = p.head * (np.exp(-((p.y - 162.4) / .9) ** 2) * step(10, 12, p.z) + .8 * np.exp(-((p.ax - 5.6) / 1.6) ** 2 - ((p.y - 157.6) / 1.4) ** 2) + .7 * np.exp(-(p.ax / 1.4) ** 2 - ((p.y - 157) / 1.6) ** 2) * step(14, 15, p.z) + .7 * step(166, 172, p.y)) + (1 - p.head) * (.5 * step(10, 30, p.t) * p.arm + .7 * np.exp(-((p.y - 141) / 5) ** 2))
    w = .55 * _up(p) + .35 * _low(p, h) + .40 * p.fbm(.22, seed + 52, 2) / .3 + .30 * fern + .55 * out
    t = 1.75 - 1.9 * k
    f = np.float32(step(t, t + .75, w) * openings(p, True))
    F = up(f, S)
    g, fine = _grain(S, seed + 53, 0), _grain(S, seed + 54, 1.6)
    F = np.clip(F * (.72 + .55 * fine) + .20 * g * F, 0, 1)
    on = (F > .02) & mask
    a, q = F[on], g[on]
    c = (np.array(linear(own)) if own else np.array([.70, .78, .84])) * (.90 + .14 * q)[:, None]
    _lay(rgb, a * .90, np.float32(c), on)
    rough[on] = np.uint8(np.clip(rough[on] * (1 - a) + (150 + 60 * q) * a, 20, 245))
    h[on] += a * soft * (70 + 110 * np.abs(q))
    return f


def _slime(p, S, mask, k, seed, own, mat, rgb, rough, h, keep, soft):
    """A film over everything that gathers into ropes and drops and runs down"""
    from .. import noise
    from .skin import openings

    run = np.float32(noise.fbm(p.P * np.float32([1, .16, 1]), .95, 3, seed=seed + 61) / .3 + .35 * p.fbm(.35, seed + 62) / .3)
    t = 1.25 - 1.55 * k
    film = np.float32(step(t - .9, t - .3, run) * openings(p))
    rope = np.float32(step(t - .05, t + 1.0, run) * openings(p))
    F, T = up(film, S), up(rope, S)
    on = (F > .02) & mask
    a, b = F[on], T[on]
    tint = np.array(linear(own)) if own else np.array([.135, .205, .045])
    _lay(rgb, .34 * a + .42 * b, np.float32(tint * (.55 + .75 * b)[:, None]), on)
    rough[on] = np.uint8(rough[on] * (1 - a) + 26 * a)
    h[on] = h[on] * (1 - .55 * b) + soft * 950 * b ** 1.4
    keep[on] *= 1 - .30 * a - .55 * b
    mat.params.update(coat=max(float(mat.params.get("coat", 0) or 0), .9 * min(1.0, .4 + k)), coat_roughness=.05)
    return film


def _mud(p, S, mask, k, seed, own, rgb, rough, h, keep, soft):
    """As hm/skin paints it on bare skin, for bodies whose skin lies under something else"""
    from .skin import openings

    n = p.fbm(1 / 22.0, seed + 71, 5) / .33 + .35 * p.fbm(1 / 3.0, seed + 72) / .33 + .25 * _low(p, h) + .30 * (1 - p.head) * step(100, 40, p.y)
    t = 1.25 - 2.3 * k
    f = np.float32(step(t, t + .16, n) * openings(p))
    thick = np.clip(.55 + .5 * p.fbm(1 / 1.6, seed + 73) / .33, .1, 1.3).astype(np.float32)
    wet = np.float32(step(.1, 1.1, p.fbm(.3, seed + 74) / .3))
    d1, d2 = p.fbm(1.15, seed + 76, 2) / .3, p.fbm(2.4, seed + 77, 2) / .3  # where it has dried it is pale and breaks into flakes
    crack = np.float32(np.exp(-(np.minimum(np.abs(d1), np.abs(d2) * 1.3) / .055) ** 2) * (1 - wet))
    F, T, W, K_ = up(f, S), up(thick, S), up(wet, S), up(crack, S)
    g = _grain(S, seed + 75)
    on = (F > .02) & mask
    a, q, w_ = F[on], g[on], W[on]
    mid = np.array(linear(own)) if own else np.array([.062, .044, .028])
    c = (mid * [1.75, 1.85, 2.0] * (1 - w_)[:, None] + mid * .62 * w_[:, None]) * ((1 + .16 * q) * (.80 + .28 * T[on]) * (1 - .55 * K_[on]))[:, None]
    _lay(rgb, a * .97, np.float32(c), on)
    rough[on] = np.uint8(np.clip(rough[on] * (1 - a) + (222 - 150 * w_ + 14 * q) * a, 10, 250))
    h[on] = h[on] * (1 - .6 * a) + a * soft * (420 * T[on] + 45 * q - 170 * K_[on])
    keep[on] *= 1 - .6 * a
    return f


def apply(ch, p, S, mask, seed, mat, rgb, rough, h, keep):
    v = ch.values
    kind = lies(v)
    if kind == "none":
        return
    k = float(np.clip(v["marks.mud"] if v.get("fantasy.growth", "none") == "none" else v["fantasy.growth_amount"], 0, 1))
    own, soft = v.get("fantasy.growth_color") or None, 1.0 if S >= 2048 else .7
    if v.get("fantasy.growth", "none") == "none":
        own = None
    if kind == "moss":
        _lichen(p, S, mask, k * .7, seed, None, rgb, rough, h, soft, .15)
        _moss(p, S, mask, k, seed, own, rgb, rough, h, keep, soft)
    elif kind == "lichen":
        _lichen(p, S, mask, k * 1.4, seed, own, rgb, rough, h, soft)
    elif kind == "frost":
        _frost(p, S, mask, k, seed, own, rgb, rough, h, soft)
    elif kind == "slime":
        _slime(p, S, mask, k, seed, own, mat, rgb, rough, h, keep, soft)
    else:
        _mud(p, S, mask, k, seed, own, rgb, rough, h, keep, soft)
