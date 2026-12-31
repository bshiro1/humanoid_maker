"""Beings of the water and other wet skins: the streamlined face of merfolk, the broad face of an amphibian, dark back and pale belly, irregular flecks,
scales that rise from the skin one by one, gills of soft skin, fins that grow out of the head.

    mer_face(), newt_face(), dragon_face()      forms for sculpt.FORMS (template centimetres, see creature.py)
    calm_ears(ch)                               what makes this person's ears their own, taken back where the ears are drawn in
    shade(...), flecks(...), rise(...), gills(...)      layers for skin._one, drawn at the full size of the picture
    fin_ear(ch, tier, side, k)                  a fin instead of an ear, for parts.ears
"""
from __future__ import annotations

import functools

import numba as nb
import numpy as np

from .. import geom, model
from ..skin.kernels import _bil
from . import creature as C
from . import sculpt as S
from .kernels import ENC, LUT, _cell, _st, perlin
from .sculpt import step

# ---------------------------------------------------------------- faces: (place on the human face, place on the being)
_MER = [  # one line from the forehead over a low straight nose, eyes that look a little to the sides, a wide mouth without a lip line, a chin that runs into the throat
    ((0, 168.5, 11.3), (0, 168.2, 10.6)), ((0, 165.5, 13.0), (0, 165.4, 12.75)), ((3.2, 166.0, 11.9), (3.2, 165.9, 11.3)), ((0, 162.3, 13.87), (0, 162.3, 14.1)), ((1.5, 162.4, 13.84), (1.6, 162.6, 13.7)), ((3.3, 162.7, 13.3), (3.6, 163.0, 12.9)),
    ((0, 161.0, 13.74), (0, 161.0, 14.45)), ((0, 159.6, 14.4), (0, 159.6, 14.95)), ((1.1, 159.4, 13.6), (1.45, 159.4, 14.05)), ((0, 158.6, 15.1), (0, 158.6, 15.25)), ((1.3, 158.6, 14.0), (1.45, 158.5, 14.25)), ((2.2, 158.6, 13.0), (2.4, 158.6, 13.15)),
    ((0, 157.75, 15.75), (0, 157.85, 15.45)), ((0, 157.0, 16.01), (0, 157.15, 15.45)), ((0, 156.25, 15.85), (0, 156.55, 15.15)), ((0, 155.6, 14.95), (0, 155.95, 14.65)),
    ((.80, 157.6, 15.3), (.80, 157.7, 15.05)), ((1.05, 156.85, 15.45), (.88, 157.0, 14.95)), ((1.66, 156.5, 14.54), (1.28, 156.75, 14.35)), ((1.5, 157.1, 14.2), (1.4, 157.3, 14.2)), ((1.95, 156.4, 13.5), (1.85, 156.4, 13.75)),
    ((0, 154.8, 14.7), (0, 154.9, 14.5)), ((0, 154.05, 14.84), (0, 154.0, 14.45)), ((0, 153.4, 14.5), (0, 153.4, 14.15)), ((0, 152.75, 14.76), (0, 153.02, 14.2)), ((1.1, 154.1, 14.6), (1.5, 153.95, 14.2)), ((1.1, 152.8, 14.45), (1.5, 153.08, 13.95)),
    ((2.0, 154.1, 14.15), (2.6, 153.9, 13.5)), ((1.9, 152.7, 13.95), (2.45, 153.05, 13.35)), ((2.45, 153.35, 13.2), (3.25, 153.65, 12.65)), ((3.4, 154.2, 13.25), (4.0, 154.3, 12.5)), ((3.4, 153.1, 13.0), (4.0, 153.1, 12.1)), ((2.6, 155.0, 13.5), (3.0, 155.0, 13.35)), ((3.3, 156.3, 13.35), (3.4, 156.4, 13.3)), ((3.4, 151.9, 12.7), (3.7, 151.9, 11.9)),
    ((4.6, 157.3, 12.6), (4.9, 157.7, 12.45)), ((5.6, 157.6, 11.4), (6.0, 158.0, 11.2)), ((4.3, 154.4, 12.2), (4.5, 154.5, 11.8)),
    ((0, 151.4, 14.16), (0, 151.7, 13.6)), ((0, 150.2, 14.24), (0, 150.6, 13.0)), ((0, 149.1, 13.5), (0, 149.5, 11.9)), ((1.6, 151.4, 13.87), (1.8, 151.6, 13.2)), ((1.7, 149.7, 13.6), (1.6, 150.0, 12.4)), ((0, 148.2, 11.4), (0, 148.0, 10.6)),
    ((3.0, 150.2, 12.5), (2.9, 150.3, 11.5)), ((4.6, 151.2, 11.0), (4.4, 151.2, 10.3)),
]
_NEWT = [  # broad and flat like a salamander: a mouth from cheek to cheek, two small nostrils on a low mound, hardly a chin, a full throat
    ((0, 168.5, 11.3), (0, 168.0, 10.3)), ((0, 165.5, 13.0), (0, 165.1, 12.4)), ((3.2, 166.0, 11.9), (3.3, 165.7, 11.1)), ((0, 162.3, 13.87), (0, 162.0, 13.75)), ((1.5, 162.4, 13.84), (1.6, 162.2, 13.45)), ((3.3, 162.7, 13.3), (3.7, 163.1, 13.1)),
    ((0, 161.0, 13.74), (0, 160.7, 14.35)), ((0, 159.6, 14.4), (0, 159.2, 14.85)), ((1.1, 159.4, 13.6), (1.6, 159.1, 14.35)), ((0, 158.6, 15.1), (0, 158.0, 15.15)), ((1.3, 158.6, 14.0), (1.8, 158.0, 14.55)), ((2.2, 158.6, 13.0), (2.8, 158.0, 13.65)),
    ((0, 157.75, 15.75), (0, 157.0, 15.25)), ((0, 157.0, 16.01), (0, 156.35, 15.25)), ((0, 156.25, 15.85), (0, 155.9, 15.2)), ((0, 155.6, 14.95), (0, 155.5, 15.1)),
    ((.80, 157.6, 15.3), (.95, 156.9, 15.1)), ((1.05, 156.85, 15.45), (1.05, 156.25, 15.05)), ((1.66, 156.5, 14.54), (1.6, 156.0, 14.8)), ((1.5, 157.1, 14.2), (1.75, 156.7, 14.7)), ((1.95, 156.4, 13.5), (2.3, 156.0, 14.3)),
    ((0, 154.8, 14.7), (0, 154.6, 15.05)), ((0, 154.05, 14.84), (0, 153.75, 14.95)), ((0, 153.4, 14.5), (0, 153.1, 14.6)), ((0, 152.75, 14.76), (0, 152.75, 14.6)), ((1.1, 154.1, 14.6), (1.9, 153.7, 14.6)), ((1.1, 152.8, 14.45), (1.9, 152.85, 14.2)),
    ((2.0, 154.1, 14.15), (3.4, 153.65, 13.75)), ((1.9, 152.7, 13.95), (3.2, 152.85, 13.35)), ((2.45, 153.35, 13.2), (4.2, 153.25, 12.35)), ((3.4, 154.2, 13.25), (4.8, 154.1, 12.2)), ((3.4, 153.1, 13.0), (4.9, 152.8, 11.7)), ((2.6, 155.0, 13.5), (3.6, 155.1, 13.65)), ((3.3, 156.3, 13.35), (4.0, 156.4, 13.35)), ((3.4, 151.9, 12.7), (4.4, 152.0, 11.7)),
    ((4.6, 157.3, 12.6), (5.2, 157.2, 12.3)), ((5.6, 157.6, 11.4), (6.4, 157.5, 10.9)), ((4.3, 154.4, 12.2), (5.3, 154.8, 11.7)),
    ((0, 151.4, 14.16), (0, 151.7, 14.0)), ((0, 150.2, 14.24), (0, 150.5, 13.1)), ((0, 149.1, 13.5), (0, 149.2, 11.9)), ((1.6, 151.4, 13.87), (2.1, 151.6, 13.5)), ((1.7, 149.7, 13.6), (2.1, 149.8, 12.3)), ((0, 148.2, 11.4), (0, 147.7, 10.9)),
    ((3.0, 150.2, 12.5), (3.7, 150.2, 11.4)), ((4.6, 151.2, 11.0), (5.3, 151.3, 10.4)),
]
_SHELL = [  # a keel of bone from the nose to the crown, no wings of the nose, cheekbones like shields, hollow below them, a narrow mouth
    ((0, 168.5, 11.3), (0, 168.7, 11.6)), ((0, 165.5, 13.0), (0, 165.7, 13.4)), ((3.2, 166.0, 11.9), (3.1, 166.1, 11.2)), ((0, 162.3, 13.87), (0, 162.4, 14.5)), ((1.5, 162.4, 13.84), (1.6, 162.6, 14.0)), ((3.3, 162.7, 13.3), (3.6, 162.9, 13.7)), ((5.0, 162.0, 11.9), (5.5, 162.5, 12.0)),
    ((0, 161.0, 13.74), (0, 161.0, 14.7)), ((0, 159.6, 14.4), (0, 159.5, 15.0)), ((1.1, 159.4, 13.6), (1.25, 159.3, 14.2)), ((0, 158.6, 15.1), (0, 158.4, 15.2)), ((1.3, 158.6, 14.0), (1.3, 158.4, 14.3)), ((2.2, 158.6, 13.0), (2.2, 158.4, 13.0)),
    ((0, 157.75, 15.75), (0, 157.5, 15.2)), ((0, 157.0, 16.01), (0, 156.9, 15.1)), ((0, 156.25, 15.85), (0, 156.3, 14.95)), ((0, 155.6, 14.95), (0, 155.7, 14.7)),
    ((.80, 157.6, 15.3), (.80, 157.3, 14.95)), ((1.05, 156.85, 15.45), (.90, 156.7, 14.85)), ((1.66, 156.5, 14.54), (1.30, 156.5, 14.3)), ((1.5, 157.1, 14.2), (1.35, 157.1, 14.15)), ((1.95, 156.4, 13.5), (1.85, 156.4, 13.4)),
    ((0, 154.8, 14.7), (0, 154.7, 14.5)), ((0, 154.05, 14.84), (0, 153.85, 14.5)), ((0, 153.4, 14.5), (0, 153.3, 14.25)), ((0, 152.75, 14.76), (0, 152.95, 14.3)), ((1.1, 154.1, 14.6), (1.05, 153.8, 14.3)), ((1.1, 152.8, 14.45), (1.05, 152.95, 14.05)),
    ((2.0, 154.1, 14.15), (1.85, 153.7, 13.7)), ((1.9, 152.7, 13.95), (1.75, 152.85, 13.5)), ((2.45, 153.35, 13.2), (2.25, 153.1, 12.9)), ((2.6, 155.0, 13.5), (2.4, 154.9, 13.0)), ((3.3, 156.3, 13.35), (3.4, 156.5, 13.2)), ((3.4, 151.9, 12.7), (3.0, 151.8, 12.1)),
    ((4.6, 157.3, 12.6), (5.2, 157.7, 13.0)), ((5.6, 157.6, 11.4), (6.4, 158.2, 11.8)), ((4.3, 154.4, 12.2), (3.9, 154.5, 11.2)),
    ((0, 151.4, 14.16), (0, 151.5, 13.9)), ((0, 150.2, 14.24), (0, 150.1, 14.1)), ((0, 149.1, 13.5), (0, 148.8, 13.3)), ((1.6, 151.4, 13.87), (1.4, 151.4, 13.4)), ((1.7, 149.7, 13.6), (1.3, 149.5, 13.2)), ((0, 148.2, 11.4), (0, 148.1, 11.2)),
    ((3.0, 150.2, 12.5), (2.5, 150.3, 11.8)), ((4.6, 151.2, 11.0), (4.1, 151.4, 10.2)),
]
MIRROR = np.array([-1, 1, 1])


def _aside(table, turn, shift, still=5):
    """The face bent through a table, the eyes with their lids turned to the side (degrees) and moved as one piece"""
    from scipy.spatial.transform import Rotation

    X = S._points()[0]
    b = model.base()
    R, shift = Rotation.from_euler("y", turn, degrees=True).as_matrix(), np.array(shift, float)
    lids = [tuple(q) for q in S.EYE + np.array([(np.cos(a) * 1.55, np.sin(a) * 1.45, 1.35 - .12 * np.cos(a)) for a in np.linspace(0, 2 * np.pi, 9)[:-1]])]
    D = C._bend(table + [(q, tuple((np.array(q) - S.EYE) @ R.T + S.EYE + shift)) for q in lids + [(3.1, 160.4, 12.9)]] + [(q, q) for q in C._STILL[still:]], eyes=False)
    balls = b.group("left_eye") | b.group("right_eye")
    for s in (1, -1):
        q = X * [s, 1, 1] - S.EYE
        w = (1 - step(1.55, 2.9, np.linalg.norm(q, axis=1)))[:, None]
        piece = np.where(balls[:, None], q, q @ R.T) + S.EYE + shift
        D = np.where((X[:, 0] * s > 0)[:, None], (1 - w) * D + w * (piece * [s, 1, 1] - X), D)
    return D


@functools.lru_cache(maxsize=1)
def _mer():
    X = S._points()[0]
    Y = X + _aside(_MER, 7, (.22, .05, -.10))
    hole, _ = C._nostrils()
    left = hole & (X[:, 0] > 0)
    at = np.array([.80, 156.05, 14.78])
    c = Y[left].mean(0)
    Y[left] = c + (Y[left] - c) * [.55, 1, 1]  # nostrils that can close: two slits
    Y[b_mirror()[left]] = Y[left] * MIRROR
    free = np.maximum(*(S._ball(X, np.array([1.85 * s, 156.9, 13.8]), np.array([1.7, 1.9, 1.9]), .55) for s in (1, -1)))
    free = np.maximum(free, .8 * S._ball(X, np.array([0, 154.9, 14.6]), np.array([1.6, .8, 1.4]), .3))  # no wings of the nose, no groove above the lip
    return C._iron(Y, free, hole | hole[b_mirror()]) - X


def b_mirror():
    return model.base().mirror


def mer_face():
    """A face made for swimming: forehead and nose in one line, slits for nostrils, a wide mouth, a small chin"""
    return _mer().copy()


@functools.lru_cache(maxsize=1)
def _newt():
    X = S._points()[0]
    Y = X + _aside(_NEWT, 13, (.42, .30, -.10))
    hole, _ = C._nostrils()
    left = hole & (X[:, 0] > 0)
    c = Y[left].mean(0)
    Y[left] = c + (Y[left] - c) * [.7, .8, .8]
    Y[b_mirror()[left]] = Y[left] * MIRROR
    free = S._ball(X, np.array([0, 156.6, 14.4]), np.array([3.0, 3.4, 3.2]), .55)
    free = np.maximum(free, .9 * S._ball(X, np.array([0, 154.6, 14.4]), np.array([2.6, 1.0, 2.2]), .5)) * step(.10, .55, C.seam(X))
    return C._iron(Y, free, hole | hole[b_mirror()]) - X


def newt_face():
    """Broad and soft like a salamander: a mouth from cheek to cheek, two small nostrils, a full throat"""
    return _newt().copy()


@functools.lru_cache(maxsize=1)
def _shell():
    X = S._points()[0]
    Y = X + _aside(_SHELL, 5, (.15, .0, -.25))
    hole, _ = C._nostrils()
    left = hole & (X[:, 0] > 0)
    c = Y[left].mean(0)
    Y[left] = c + (Y[left] - c) * [.6, .9, .9]
    Y[b_mirror()[left]] = Y[left] * MIRROR
    free = np.maximum(*(S._ball(X, np.array([1.85 * s, 156.9, 13.8]), np.array([1.7, 1.9, 1.9]), .55) for s in (1, -1)))
    D = C._iron(Y, free, hole | hole[b_mirror()]) - X
    L = S._line
    D = D + L([(1.0, 162.4, 14.0), (1.5, 165.0, 13.2), (2.0, 168.0, 11.4), (2.3, 171.0, 8.8), (2.2, 174.0, 4.5), (1.9, 174.8, -1.0)], .62, 5.5, 1.3) + L([(4.6, 163.6, 12.4), (5.6, 166.0, 9.6), (6.2, 168.6, 5.4), (6.2, 170.0, 0.0)], .75, 5.5, 1.3)
    D = D - np.where(np.abs(X[:, :1]) < 6, 1, 1) * L([(3.0, 164.6, 12.6), (3.9, 167.4, 10.2), (4.4, 170.4, 7.0), (4.4, 172.5, 2.0)], .80, 3.0, 1.1)
    return D + L([(3.2, 157.4, 13.3), (5.0, 157.7, 12.3), (6.6, 158.2, 9.8), (7.4, 159.4, 6.6)], .70, 6.5, 1.2) - L([(4.2, 155.6, 12.4), (5.6, 155.4, 10.6), (6.8, 156.0, 7.6)], .75, 3.5, .7) + L([(2.6, 149.6, 12.6), (4.6, 150.6, 10.4), (6.3, 152.8, 6.8)], .55, 4.0, .9)


def shell_face():
    """A face under plates of bone: a keel from the nose over the crown, ridges at the temples, cheekbones like shields"""
    return _shell().copy()


def dragon_face():
    """To be laid over the snout: plates of bone over eyes, nose, cheeks and jaw, and jaws that are deeper and broader at the back"""
    L = S._line
    out = S._move((5.4, 151.2, 9.0), (4.2, 4.2, 5.4), (9, -5, 1), .1) + S._move((0, 150.4, 12.6), (4.2, 3.0, 4.6), (0, -5, 3), .1) + S._move((0, 159.0, 14.8), (2.0, 2.6, 2.6), (0, 3.0, 1.0), .1)
    out = out + L([(1.1, 162.3, 13.9), (2.3, 163.4, 13.7), (3.9, 164.3, 12.8), (5.2, 165.8, 10.9), (5.2, 168.0, 8.6)], .80, 6.5, 1.15)
    out = out + L([(5.2, 163.0, 12.0), (6.4, 163.4, 9.6), (7.2, 163.8, 6.6)], .55, 4.6, .6) + L([(3.4, 157.3, 13.2), (5.0, 157.4, 12.2), (6.4, 157.2, 9.8), (7.2, 156.6, 7.0)], .62, 5.5, 1.0)
    return out + L([(1.6, 149.2, 13.2), (3.4, 149.5, 11.8), (5.2, 150.4, 9.6), (6.6, 152.4, 6.6)], .66, 6.0, 1.25)


def meet(D):
    """Points of the upper and the lower lip that touch travel together, and the skin beside them goes along, so a long mouth closes"""
    from ..sculpt import _lip_line as pairs

    up, low = pairs()[:2]
    X = S._points()[0]
    A = S._smoother()
    want, n = np.zeros_like(D), np.zeros(len(D))
    mean = .5 * (D[up] + D[low])
    for i in (up, low):
        np.add.at(want, i, mean)
        np.add.at(n, i, 1)
    on = n > 0
    diff = np.zeros_like(D)
    diff[on] = want[on] / n[on, None] - D[on]
    q, near = diff.copy(), np.linalg.norm((X - [0, 153.3, 13.5]) / [4.5, 1.6, 4.0], axis=1) < 1
    for _ in range(6):
        q = np.where(on[:, None], diff, A @ q)
    return D + q * near[:, None]


def calmer(v, amounts):
    """Faces of the water leave little room for a human nose and human lips, see creature.calm"""
    m, n = (float(v.get("fantasy." + q, 0) or 0) for q in ("mer_face", "newt_face"))
    m = max(m, float(v.get("fantasy.shell_face", 0) or 0))
    a = dict(amounts)
    a["beast_nose"], a["cat_face"] = max(float(a["beast_nose"] or 0), .85 * m, .9 * n), max(float(a["cat_face"] or 0), .9 * m, n)
    return a


def calm_ears(ch):
    """Ears of every shape are drawn in to the same calm skin: (nv, 3) metres or None"""
    k = min(float(ch.values.get("fantasy.no_ears", 0) or 0), 1.0)
    if k <= 0:
        return None
    b = model.base()
    A, i, o = _ear_sheet()
    H = (ch.head_coefficients()[0] @ b.id_head).reshape(-1, 3)
    from .. import traits
    from ..character import _data

    d = _data()
    for sid, x in traits.sliders(ch).items():  # size, angle, lobe ... of the ears of this person
        if sid.startswith("ears."):
            j = d["at"][sid]
            if d["plus"][j] >= 0:
                c = d["minus"][j] if x < 0 and d["minus"][j] >= 0 else d["plus"][j]
                H = H + (d["M"][:, c] * np.float32(abs(x) if c == d["minus"][j] else x)).reshape(-1, 3)
    out = k * _smooth_side().astype(np.float32)
    out[i] += k * (A(H[o]) - H[i])
    if ch.values["animal_ears.style"] == "fin":
        out = out + _fin_root().astype(np.float32)
    return out.astype(np.float32)


@functools.lru_cache(maxsize=1)
def _smooth_side():
    """What is left of ear and lobe after no_ears, ironed flat (metres)"""
    X = S._points()[0]
    Y = X + S.field("no_ears") * 100.0
    free = np.maximum(*(S._ball(X, np.array([7.0 * s, 156.6, 3.6]), np.array([4.0, 6.4, 5.0]), .72) for s in (1, -1)))
    Z = C._iron(Y, free, np.zeros(len(X), bool), .0015)
    return (Z - Y) * .01


FIN_ROOT = [(6.9, 162.4, 2.4), (7.3, 160.4, 3.2), (7.4, 158.2, 3.5), (7.1, 156.0, 3.2), (6.5, 154.0, 2.2)]  # where a fin leaves the skull


@functools.lru_cache(maxsize=1)
def _fin_root():
    """A ridge of flesh along the root of the fin (metres); it lies on the skull without ears"""
    b = model.base()
    X = S._points()[0]
    Y = X + S.field("no_ears") * 100.0
    N = model.vertex_normals(Y.astype(np.float32), b).astype(float)
    P, out = np.array(FIN_ROOT), np.zeros(len(X))
    for s in (1, -1):
        q = Y * [s, 1, 1]
        d = np.min([np.linalg.norm(q - (a + np.clip((q - a) @ (c - a) / ((c - a) @ (c - a)), 0, 1)[:, None] * (c - a)), axis=1) for a, c in zip(P[:-1], P[1:])], axis=0)
        out = np.maximum(out, np.exp(-(d / .95) ** 2))
    return N * out[:, None] * .0052


@functools.lru_cache(maxsize=1)
def _ear_sheet():
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu

    b, (X, ears, inside, _) = model.base(), S._points()
    A = geom.adjacency(b.nv, b.F).tocsr().astype(float)
    free = ears & ~inside
    for _ in range(2):
        free = free | ((A @ free.astype(float)) > 0) & ~inside
    i = np.nonzero(free)[0]
    ring = ((A @ free.astype(float)) > 0) & ~free
    o = np.nonzero(ring)[0]
    L = splu((sp.diags(np.asarray(A[i].sum(1)).ravel()) - A[i][:, i]).tocsc())
    B = A[i][:, o]
    return (lambda Q: L.solve(np.asarray(B @ Q, np.float64))), i, o


# ---------------------------------------------------------------- dark back, pale belly
def back(p, seed):
    """0 where light never falls on a swimmer (throat, belly, inside of the arms) .. 1 on crown, back and the outside of the limbs"""
    f = p.fbm(.22, seed + 1) + .55 * p.fbm(.8, seed + 2) + .25 * p.fbm(2.6, seed + 3)
    if p.part == "head" or p.y.max() > 160:
        q = (p.y - 158.3) / 6.0 - (p.z - 6.0) / 11.0 + .30 * np.exp(-((p.ax - 0.0) / 1.0) ** 2) * step(155.5, 158, p.y) * step(10, 13, p.z)
        q = q + .30 * np.exp(-((p.ax - 3.1) / 1.6) ** 2 - ((p.y - 160.4) / 1.4) ** 2) * step(8, 10, p.z)  # round the eyes
        head = step(-.55, .95, q + .55 * f)
    else:
        head = 0.0
    n = p.N
    side = .75 * step(.45, -.65, n[..., 2]) + .55 * step(.0, .9, n[..., 1]) * step(100, 130, p.y)
    limb = .15 + .85 * step(-.55, .75, -np.cos(p.turn))
    q = side * (1 - p.arm) + limb * p.arm
    q = q + p.leg * .35 * step(.1, .9, n[..., 0] * np.sign(p.x)) + .4 * np.maximum(p.arm * step(34, 50, p.t), step(24, 6, p.y))
    return np.float32(np.clip(p.head * head + (1 - p.head) * step(-.05, 1.10, q + .34 * f), 0, 1))


@nb.njit(cache=True, parallel=True)
def _shade(w, dark, mask, rgb):
    S_ = mask.shape[0]
    for y in nb.prange(S_):
        for x in range(S_):
            if mask[y, x]:
                a = _bil(w, (x + .5) / S_, (y + .5) / S_)
                for c in range(3):
                    q = LUT[rgb[y, x, c]] * (1 - a + a * dark[c])
                    rgb[y, x, c] = ENC[int(np.sqrt(min(max(q, 0.0), 1.0)) * 4096 + .5)]


@nb.njit(cache=True, parallel=True)
def _flecks(Px, Py, Pz, w, dark, pale, mask, amount, big, seed, rgb):
    """Spots as animals have them: three sizes, none round, many run into each other, some washed out, and fine pale dust between"""
    S_ = mask.shape[0]
    F = (.55, 1.25, 3.1)
    for y in nb.prange(S_):
        v = (y + .5) / S_
        for x in range(S_):
            if not mask[y, x]:
                continue
            u = (x + .5) / S_
            a = _bil(w, u, v)
            if a < .02:
                continue
            X, Y, Z = _bil(Px, u, v), _bil(Py, u, v), _bil(Pz, u, v)
            n1 = perlin(X * 1.5, Y * 1.5, Z * 1.5, seed + 1)
            n2 = perlin(X * 4.2, Y * 4.2, Z * 4.2, seed + 2)
            n3 = perlin(X * 12.0, Y * 12.0, Z * 12.0, seed + 3)
            m, d = 0.0, 0.0
            for k in range(3):
                f = F[k]
                d1, d2, rid, ox, oy, oz = _cell((X + .22 * n1) * f, (Y + .22 * n2) * f, (Z - .22 * n1) * f, seed + 11 * k)
                r2 = (rid * 7919.0) % 1.0
                share = a * (big if k == 0 else .62 if k == 1 else .75)
                if rid > share:
                    continue
                r = (.12 + .34 * r2 * r2) * (.55 + .45 * a)
                q = d1 * (1 + .55 * n2 + .30 * n3 + .5 * n1)
                soft = .035 + .16 * ((rid * 104729.0) % 1.0)
                s = (1 - _st(r - soft, r + soft, q)) * (.30 + .70 * ((rid * 1299709.0) % 1.0))
                s *= .72 + .5 * _st(r * .3, r, q)  # often darker at the rim
                m = max(m, min(s, 1.0))
            e1, _, r3, _, _, _ = _cell(X * 5.2, Y * 5.2, Z * 5.2, seed + 70)
            if r3 < .30 * a:
                d = (1 - _st(.12, .30, e1 + .1 * n3)) * .8
            m = m * amount * min(a * 1.8, 1.0)
            for c in range(3):
                q = LUT[rgb[y, x, c]] * (1 - m + m * dark[c])
                q = q + (min(q * pale[c], .6) - q) * d * amount * (1 - m)
                rgb[y, x, c] = ENC[int(np.sqrt(min(max(q, 0.0), 1.0)) * 4096 + .5)]


def _c(a):
    return np.ascontiguousarray(a, dtype=np.float32)


def dry_lips(p, S_, amount, rough):
    """No line of light where wet lips meet"""
    from ..skin.canvas import up

    q = up(np.float32(min(amount * 3, 1.0) * step(.5, 3.0, p.A["lip_s"])), S_)
    rough[:] = np.uint8(rough * (1 - q) + 150 * q)


def shade(p, mask, amount, target, base, seed, rgb, keep):
    """target, base: linear colours of the dark back and of the skin as it is"""
    dark = np.clip(np.asarray(target, float) / np.maximum(np.asarray(base, float), .01), .02, 1.4)
    _shade(_c(back(p, seed) * min(amount, 1.0) * (1 - .55 * _lips(p))), dark, mask, rgb)
    if p.part == "head":  # no red lips, no pink rims round the eyes
        from .kernels import stain

        b, t = np.asarray(base, float), np.asarray(target, float)
        k = .16 / max(float(b @ [.3, .6, .1]), .02)
        a = min(amount * 3.0, 1.0)
        stain(_c(.88 * a * _lips(p)), k * .92 * b, rgb)
        stain(_c(.30 * a * step(2.0, 6.5, p.A["lip_s"])), k * (.25 * b + .5 * t), rgb)  # darker only where the lips meet
        stain(_c(.9 * a * step(4.6, 7.4, p.A["lip_s"])), k * (.10 * b + .20 * t), rgb)
        g = np.exp(-(((p.ax - 1.75) / .75) ** 2 + ((p.y - 156.7) / 1.1) ** 2) ** 2) * step(11.5, 12.5, p.z)
        stain(_c(.8 * a * g), k * .92 * b, rgb)
        _calm_nose(p, a, rgb, keep)
        slit = step(1.25, .8, ((p.ax - 3.1) / 1.48) ** 2 + ((p.y - 160.25) / .68) ** 2) * step(9, 10.5, p.z)
        stain(_c(.94 * a * np.maximum(step(1.5, .1, p.A["eye_s"]), slit) * step(9, 10, p.z)), k * (.12 * b + .55 * t), rgb)


def _calm_nose(p, a, rgb, keep):
    """The drawn crease round the wings of a human nose goes: colour and height are smoothed there"""
    import cv2

    from ..skin.canvas import up

    S_ = rgb.shape[0]
    g = a * step(2.0, 1.0, np.sqrt(((p.ax - 1.9) / .75) ** 2 + ((p.y - 156.9) / 1.15) ** 2)) * step(11.5, 12.5, p.z) * (1 - p.A["r_nostril"]) * step(.55, .95, np.hypot(p.ax - .8, (p.y - 156.1) * 1.2))
    g = up(np.float32(g), S_)
    ys, xs = np.nonzero(g > .01)
    if not len(ys):
        return
    m = S_ // 40
    box = slice(max(ys.min() - m, 0), ys.max() + m), slice(max(xs.min() - m, 0), xs.max() + m)
    q, w = rgb[box].astype(np.float32), g[box][..., None]
    soft = cv2.GaussianBlur(q, (0, 0), S_ / 180)
    rgb[box] = np.uint8(np.clip(q + (soft - q) * w * .85, 0, 255))
    keep[box] *= 1 - .92 * g[box]


def _lips(p):
    return step(-1.6, .6, p.A["lip_s"]) if p.part == "head" else 0.0


def spots(p, mask, amount, colour, base, seed, rgb, wet=False):
    """Flecks, thick on crown, temples, neck and shoulders, rare on the face"""
    f = p.fbm(.20, seed + 5) + .5 * p.fbm(.7, seed + 6)
    h = p.head * np.clip(.16 + .75 * step(162.5, 169.5, p.y) + .65 * step(4.0, 7.2, p.ax) * step(12, 6, p.z) + .55 * step(6, -2, p.z), 0, 1)
    n = p.N
    b = (1 - p.head) * np.clip(.10 + .85 * step(132, 141, p.y) * step(.4, -.3, n[..., 2] - .8 * n[..., 1]) + .75 * step(.2, -.6, n[..., 2]) * (1 - p.arm) + .8 * p.arm * step(-.4, .6, -np.cos(p.turn)) + .5 * p.leg * step(.0, .8, n[..., 0] * np.sign(p.x)), 0, 1)
    from .skin import openings

    w = np.clip((h + b) * (1 + 1.1 * f), 0, 1) * (.25 + .75 * openings(p))
    dark = np.clip(np.asarray(colour, float) / np.maximum(np.asarray(base, float), .01), .10, 1.5)
    _flecks(p.x, p.y, p.z, _c(w), dark, np.array([1.5, 1.45, 1.35]), mask, float(min(amount, 1.2)), .55, int(seed), rgb)


# ---------------------------------------------------------------- scales that come up out of the skin
def rows(p, amount, seed):
    """Where scales gather: from the brow over the temples to the ears, along the cheekbones, down the sides of the neck, shoulders, forearms, hips and shins"""
    f = p.fbm(.45, seed + 3) + .5 * p.fbm(1.6, seed + 4)
    y, z, ax = p.y, p.z, p.ax
    g = lambda q, s: np.exp(-(q / s) ** 2)
    line = lambda pts, s: _near(p, pts, s)
    w = p.head * np.maximum.reduce([
        line([(4.9, 164.9, 11.0), (6.3, 163.4, 8.6), (7.0, 160.5, 6.4), (6.8, 157.0, 5.0)], 1.35), .92 * line([(4.6, 157.7, 12.4), (6.0, 157.4, 10.2), (6.8, 156.4, 7.2)], .85), .80 * line([(1.4, 169.5, 10.6), (3.6, 167.8, 10.4), (5.2, 165.0, 10.4)], 1.0),
        1.0 * line([(6.3, 152.0, 3.4), (5.7, 148.0, 1.8), (6.0, 143.5, 0.5)], 1.7), .95 * step(6.5, -.5, z - .35 * np.maximum(y - 168, 0)), .55 * g(ax, .55) * step(164, 168, y)])
    b = (1 - p.head) * np.maximum.reduce([g(y - 140, 6.5) * step(8, 14, ax) * (.55 + .45 * step(.5, -.3, p.N[..., 2])), .95 * p.arm * step(-.15, .8, -np.cos(p.turn)) * (.45 + .55 * step(18, 30, p.t)) * step(50, 45, p.t), .75 * step(.1, -.7, p.N[..., 2]) * step(8, 1.5, ax) * (1 - p.arm),
                                       .8 * g(y - 94, 8) * step(9, 15, ax) * (1 - p.arm), .85 * p.leg * step(.0, .8, p.N[..., 0] * np.sign(p.x)) * (.5 + .5 * step(50, 36, y)) * step(8, 12, y), .8 * step(147, 143, y) * step(.5, -.5, p.N[..., 2])])
    return np.float32(np.clip((w + b) * (.55 + .8 * amount) - .12 + .46 * f, 0, 1))


def _near(p, pts, s):
    d = np.full(p.y.shape, 1e9, np.float32)
    for a, b in zip(pts[:-1], pts[1:]):
        a, q = np.array(a, np.float32), np.subtract(b, a).astype(np.float32)
        r = np.stack([p.ax - a[0], p.y - a[1], p.z - a[2]], -1)
        t = np.clip(r @ q / (q @ q), 0, 1)[..., None]
        d = np.minimum(d, ((r - t * q) ** 2).sum(-1))
    return np.exp(-d / (s * s))


@nb.njit(cache=True, parallel=True)
def _rise(Px, Py, Pz, mask, near, cen, rad, nor, dire, grow, open_, tone, seed, relief, rgb, rough, h, keep):
    """Every scale has a size of its own (grow, 0 = still under the skin). Its front end stays in the skin, its free end lifts."""
    S_, G, K = mask.shape[0], near.shape[0], near.shape[2]
    for y in nb.prange(S_):
        v = (y + .5) / S_
        for x in range(S_):
            if not mask[y, x]:
                continue
            u = (x + .5) / S_
            ok = _bil(open_, u, v)
            if ok < .03:
                continue
            X, Y, Z = _bil(Px, u, v), _bil(Py, u, v), _bil(Pz, u, v)
            gy, gx = min(int(v * G), G - 1), min(int(u * G), G - 1)
            best, bi, ba, bc, be, under = -9.0, -1, 0.0, 0.0, 0.0, 0.0
            for q in range(K):
                i = near[gy, gx, q]
                g = grow[i]
                if g < .02:
                    continue
                r = rad[i] * (.34 + .72 * g)
                dx, dy, dz = X - cen[i, 0], Y - cen[i, 1], Z - cen[i, 2]
                d2 = dx * dx + dy * dy + dz * dz
                if d2 > 3.4 * r * r:
                    continue
                if abs(dx * nor[i, 0] + dy * nor[i, 1] + dz * nor[i, 2]) > 2.2 * r + .2:
                    continue
                al = (dx * dire[i, 0] + dy * dire[i, 1] + dz * dire[i, 2]) / r
                bx, by, bz = nor[i, 1] * dire[i, 2] - nor[i, 2] * dire[i, 1], nor[i, 2] * dire[i, 0] - nor[i, 0] * dire[i, 2], nor[i, 0] * dire[i, 1] - nor[i, 1] * dire[i, 0]
                ac = (dx * bx + dy * by + dz * bz) / r
                e = ac * ac / 1.25 + (al - .1) * (al - .1) / 1.55
                if e > 1.0:
                    if e < 1.5 and al > 0:  # the shadow a free end throws on what lies behind it
                        under = max(under, (1 - (e - 1) / .5) * g * _st(0.0, .7, al))
                    continue
                z = 1 + .42 * al - .15 * ac * ac + .2 * g
                if z > best:
                    best, bi, ba, bc, be = z, i, al, ac, e
            if bi < 0:
                if under > 0:
                    k = 1 - .34 * under * ok
                    for c in range(3):
                        rgb[y, x, c] = ENC[int(np.sqrt(LUT[rgb[y, x, c]] * k) * 4096 + .5)]
                    h[y, x] -= 18 * under * relief * ok
                continue
            g = grow[bi]
            r1, r2 = (bi * 2654435761 & 1023) / 1023.0, (bi * 1103515245 >> 5 & 1023) / 1023.0
            r = rad[bi] * (.34 + .72 * g)
            free = _st(-.8, .75, ba)
            inside = 1 - _st(.80, 1.0, be)
            a = ok * inside * (.35 + .65 * free) * _st(.02, .22, g)
            lines = perlin(bc * 7.0 + r1 * 50, ba * 1.6, r2 * 40, seed + 4)  # fine ribs that run to the free edge
            rings = np.sin(be * 26.0 + r1 * 6.0)
            grain = perlin(X * 16, Y * 16, Z * 16, seed + 8)
            k = (.74 + .48 * r1) * (1 + .13 * lines + .05 * rings * free + .10 * grain) * (1 + .16 * _st(.45, .78, be) * free - .50 * _st(.80, 1.0, be))
            t = min(.30 + .60 * g + .25 * (r2 - .5), 1.0) * a
            o0, o1, o2 = LUT[rgb[y, x, 0]], LUT[rgb[y, x, 1]], LUT[rgb[y, x, 2]]
            l = o0 * .3 + o1 * .6 + o2 * .1
            for c in range(3):
                o = o0 if c == 0 else o1 if c == 1 else o2
                q = (o * (1 - t) + (.45 * tone[c] + .55 * tone[c] * l / .12) * t) * (1 - a + a * k)
                rgb[y, x, c] = ENC[int(np.sqrt(min(max(q, 0.0), 1.0)) * 4096 + .5)]
            rough[y, x] = int(min(max(rough[y, x] * (1 - a) + 255 * a * (.34 + .16 * r2 + .05 * grain + .2 * _st(.8, 1, be)), 20), 250))
            h[y, x] += relief * ok * inside * (r * 1e4 * (.026 + .070 * free) * (.5 + .5 * g) * np.sqrt(max(1 - be * .8, 0.0)) + 5 * lines + 4 * grain)
            keep[y, x] *= 1 - .8 * a


def rise(p, mask, plates, name, area, amount, zoom, tone, seed, relief, rgb, rough, h, keep):
    """plates: data of tools/build_fantasy.py; name: "fine_earless" ...; area: rows() or the cover of skin.py on the grid of p"""
    import cv2
    from . import fur

    z = plates
    near = z[f"{name}_{p.part}"]
    n = len(z[name + "_r"])
    first = near[..., 0].ravel()
    small = np.float32(cv2.resize(area, near.shape[1::-1], interpolation=cv2.INTER_AREA)).ravel()
    count = np.bincount(first, minlength=n)
    w = np.where(count > 0, np.bincount(first, small, n) / np.maximum(count, 1), 0)
    luck = np.random.default_rng(seed + 5).random(n)
    grow = step(0, .42, w - .42 * luck ** 1.5 + .02) * (.55 + .45 * step(.2, .9, w)) * (.86 + .14 * np.random.default_rng(seed + 6).random(n))
    grow[w < .03] = 0
    _rise(p.x, p.y, p.z, mask, near, z[name + "_P"].astype(np.float64), np.minimum(z[name + "_r"], .21 if p.part == "head" else .30).astype(np.float64), z[name + "_N"].astype(np.float64), z[name + "_d"].astype(np.float64), grow.astype(np.float32), _c(fur.openings(p)),
          np.asarray(tone, np.float64), int(seed), float(relief), rgb, rough, h, keep)


# ---------------------------------------------------------------- gills
def gills(p, size, amount, seed):
    """Three folds of skin on each side of the neck, bent like the jaw above them: (height in micrometres, inside 0..1, edge of the fold 0..1)"""
    from ..skin.canvas import up

    y, z = p.y, p.z
    f = p.fbm(.5, seed + 1) * .22
    g = (z + .50 * (y - 147.5) + .070 * (y - 147.5) ** 2 - .4) / 1.45 + f  # grows from the nape to the throat
    k = np.clip(np.round(g), 0, 2)
    d = (g - k) * 1.45  # centimetres to the slit, + = towards the throat
    mid = 147.6 - .45 * k
    half = np.array([2.3, 2.7, 2.0])[k.astype(int)]
    along = np.abs(y - mid) / half
    on = step(1.0, .55, along) * step(3.4, 4.4, p.ax) * (p.ax < 9) * (np.abs(d) < 1.0)
    a, D = up(np.float32(on), size), up(np.float32(np.where(on > 0, d, 1.0)), size)
    slit = np.exp(-(D / .17) ** 2) * a
    # skin that lies over the slit from the front: thick and round at its edge, running out towards the throat
    lip = step(-.04, .20, D) * step(1.05, .20, D) * a
    hollow = np.exp(-((D + .22) / .22) ** 2) * a
    return np.float32(amount * (-2300 * slit + 2300 * lip - 900 * hollow)), np.float32(step(-.62, -.02, D) ** 1.6 * step(.13, .02, D) * a), np.float32(np.exp(-((D - .14) / .10) ** 2) * a)


# ---------------------------------------------------------------- fins
def fin_ear(ch, tier, side, k):
    """A fin in the place of the ear: a fleshy root along the skull, bony rays that sweep back, thin skin hanging between them"""
    from .parts import _grid, ground

    rng = ch.rng("fin", 0)
    rays = 7
    m, n = rays * {1: 8, 2: 4, 3: 2, 4: 1}[tier], {1: 26, 2: 10, 3: 5, 4: 3}[tier]
    t, q = np.meshgrid(np.linspace(0, 1, m + 1), np.linspace(0, 1, n + 1))
    # the root: a line that bends round the place of the ear
    s = np.linspace(0, 1, 9)
    root = np.stack([np.interp(s, np.linspace(0, 1, 5), np.array(FIN_ROOT)[:, i]) for i in range(3)], 1) * [side, 1, 1]
    R = np.asarray(ground(root) @ ch.shape.V.astype(float))
    R = np.stack([np.polyval(np.polyfit(s, R[:, i], 3), t[0]) for i in range(3)], 1)  # one clean line, whatever became of the ear below
    long = np.interp(t[0], [0, .18, .42, .7, 1], [2.2, 4.7, 4.4, 3.2, 1.5])
    lean = np.radians(np.interp(t[0], [0, .5, 1], [38, 4, -48]))  # up at the top, down at the bottom
    each = np.interp(t[0], np.linspace(0, 1, rays + 1), 1 + .09 * rng.normal(size=rays + 1))
    ray = np.abs(np.sin(np.pi * t[0] * rays)) ** .85  # 0 on a ray
    L = long * each * k * .01
    r = L[None] * q * (1 - .15 * ray[None] * q ** 1.5)  # the skin ends in arcs between the rays
    out = np.radians(44 - 30 * q)  # leaves the head at a slant, then bends back along it
    d = np.stack([np.sin(out) * side, np.sin(lean)[None] * np.cos(out), -np.cos(lean)[None] * np.cos(out)], -1)
    P = R[None] - np.array([side * .0035, 0, -.002]) + np.cumsum(np.concatenate([np.zeros_like(d[:1]), .5 * (d[1:] + d[:-1]) * np.diff(r, axis=0)[..., None]]), 0)
    P[..., 0] += side * (.0022 * k * np.sin(np.pi * ray)[None] * q + .0010 * np.sin(6 * t + 9 * q) * q)  # slack skin
    F, G = _grid(n, m)
    uv = np.stack([t, q], -1).reshape(-1, 2)
    V = P.reshape(-1, 3)
    N = geom.vertex_normals(V, F)
    th = (.0026 * (1 - step(.0, .34, q)) + .00030 + .0013 * (1 - ray[None]) ** 2 * (1 - q) ** 1.3).reshape(-1, 1) * k
    if side > 0:
        F, G, N = F[:, ::-1], G[:, ::-1], -N
    return [(V + N * th, F, uv, G, "fin", "head", None), (V - N * th, F[:, ::-1], uv, G[:, ::-1], "fin", "head", None)]


def fin_picture(U, V, col, rim, seed, rays=7):
    """colour, roughness, height of a fin: skin at the root, rays of bone, thin veined skin with torn dots and a worn edge"""
    from .paint import fbm

    P = np.stack([U * 9, V * 6, U * 0], -1).astype(np.float32)
    d = np.abs((U * rays + .5) % 1.0 - .5) * 2
    ray = np.exp(-(d / (.10 + .10 * (1 - V))) ** 2)
    f, g = fbm(P, .8, seed), fbm(P, 4.0, seed + 1)
    vein = step(.07, .0, np.abs(fbm(np.stack([U * 26, V * 5.0, U * 0], -1).astype(np.float32), 1.0, seed + 3))) * step(.1, .4, V)
    joint = np.sin(V * 90 + 6 * f) * ray * step(.15, .4, V)  # the rays of a fin are made of short pieces
    c, r = np.array(col, float), np.array(rim, float)
    t = step(.25, .95, V + .22 * f)[..., None]
    k = c * (1 - .75 * t) + r * .75 * t
    k = k * (1 + .35 * f + .22 * g)[..., None]
    k = k * (1 - .30 * ray - .22 * vein + .06 * joint)[..., None]
    spot = step(.18, .34, fbm(P, 1.7, seed + 5)) * step(.2, .5, V)
    k = k * (1 - .38 * spot)[..., None] * (1 - .35 * step(.94, 1.0, V))[..., None]
    return np.clip(k, .003, .8), np.clip(.40 + .10 * g + .06 * ray, .1, .9), .0007 * ray + .00018 * vein + .00012 * joint + .00010 * g, None
