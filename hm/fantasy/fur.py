"""Real fur: every hair with its own length, direction and colour, from the velvet on the nose to the ruff at the neck.

    kind(ch)                       "cat", "wolf", "fox" ... : whose coat it is, None without fur
    coat(ch, part, per_cm2, rng)   the hairs of one part: where they stand, which way they lie, how long they are, their colours
    lay(ch, tier, part, ...)       all tiers: the same hairs drawn into the skin pictures one by one, colour and height
    apply(ch, scene, tier, opts)   tier 1: hairs on head, body, beast ears, tail, and whiskers. Tiers 2-4: locks as cards where the coat is long

Everything is written for template centimetres (Y up, +Z front, +X the left side) and mirrored. Ears and tails of people without fur get hair too,
in the colour of their own hair.
"""
from __future__ import annotations

import functools

import cv2
import numba as nb
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .. import geom, model, noise
from ..registry import linear
from ..scene import Material, Mesh, Strands
from .sculpt import EYE, step

# hair length in millimetres
KINDS = {
    "cat": dict(nose=2.0, muzzle=3.2, brow=5.0, cheek=14, ruff=36, scalp=11, neck=26, front=17, back=12, limbs=9, hands=4.5, lift=24, whiskers=84, um=72),
    "wolf": dict(nose=2.8, muzzle=5.0, brow=7.5, cheek=17, ruff=56, scalp=24, neck=52, front=38, back=34, limbs=20, hands=8, lift=31, whiskers=42, um=94),
    "fox": dict(nose=2.4, muzzle=4.0, brow=6.0, cheek=15, ruff=50, scalp=15, neck=46, front=34, back=28, limbs=16, hands=6, lift=28, whiskers=52, um=78),
    "rabbit": dict(nose=2.6, muzzle=4.5, brow=6.5, cheek=11, ruff=16, scalp=11, neck=20, front=20, back=16, limbs=12, hands=7, lift=30, whiskers=55, um=58),
    "bat": dict(nose=1.6, muzzle=2.6, brow=5.0, cheek=8, ruff=14, scalp=9, neck=18, front=15, back=13, limbs=7, hands=2.5, lift=32, whiskers=0, um=58),
    "bear": dict(nose=3.0, muzzle=5.0, brow=10, cheek=22, ruff=44, scalp=24, neck=48, front=36, back=36, limbs=26, hands=10, lift=33, whiskers=0, um=96),
    "mouse": dict(nose=1.4, muzzle=2.6, brow=4.5, cheek=9, ruff=13, scalp=9, neck=14, front=13, back=12, limbs=6, hands=2, lift=30, whiskers=62, um=54),
    "horse": dict(nose=.9, muzzle=1.4, brow=2.6, cheek=3.0, ruff=3.6, scalp=3.6, neck=4.0, front=4.2, back=4.2, limbs=4.2, hands=3, lift=16, whiskers=0, um=80),
    "deer": dict(nose=1.6, muzzle=3.0, brow=5.0, cheek=8, ruff=14, scalp=8, neck=20, front=15, back=12, limbs=8, hands=4, lift=22, whiskers=0, um=84),
    "goat": dict(nose=1.8, muzzle=3.2, brow=6.0, cheek=10, ruff=20, scalp=13, neck=28, front=24, back=20, limbs=16, hands=6, lift=24, whiskers=0, um=90, beard=78),
    "pig": dict(nose=.6, muzzle=2.4, brow=7.0, cheek=10, ruff=18, scalp=22, neck=26, front=17, back=26, limbs=14, hands=5, lift=27, whiskers=0, um=135),
    "bird": dict(nose=2.0, muzzle=3.0, brow=6.5, cheek=11, ruff=19, scalp=11, neck=21, front=27, back=27, limbs=17, hands=4, lift=13, whiskers=0, um=62),
    "ape": dict(nose=.4, muzzle=.5, brow=4.0, cheek=14, ruff=34, scalp=26, neck=36, front=26, back=40, limbs=42, hands=9, lift=27, whiskers=0, um=98),
}
LENGTH = [  # where on the head, which length, factor
    ((0, 158.6, 15.0), "nose", .9), ((0, 157.4, 16.2), "nose", .8), ((0, 160.6, 14.0), "nose", 1.2), ((1.0, 159.2, 13.8), "nose", 1.1), ((1.6, 156.9, 14.0), "muzzle", .7), ((1.5, 155.1, 14.4), "muzzle", .75), ((0, 154.8, 15.0), "muzzle", .6), ((2.6, 154.6, 13.4), "muzzle", 1.1),
    ((0, 163.6, 14.0), "brow", .80), ((2.8, 163.0, 13.2), "brow", .85), ((0, 166.4, 13.0), "brow", 1.5), ((3.8, 165.8, 12.0), "brow", 1.7), ((6.4, 163.5, 8.5), "brow", 2.2), ((0, 169.0, 11.5), "scalp", .75), ((0, 171.5, 9.5), "scalp", .9), ((0, 175, 2.0), "scalp", 1.0), ((5.5, 170, 3.0), "scalp", 1.0), ((0, 167, -8.3), "scalp", 1.3),
    ((3.2, 158.0, 13.0), "cheek", .32), ((5.0, 158.0, 11.4), "cheek", .60), ((4.0, 155.6, 12.4), "cheek", .75), ((6.6, 158.2, 8.0), "cheek", 1.25), ((5.6, 153.8, 10.2), "cheek", 1.45), ((6.7, 153.6, 6.8), "ruff", .95), ((7.2, 156.6, 3.8), "ruff", .85), ((6.2, 151.0, 7.6), "ruff", 1.0), ((4.0, 149.9, 11.0), "ruff", .55),
    ((0, 149.4, 13.6), "cheek", 1.0), ((1.9, 149.8, 13.0), "cheek", 1.05), ((0, 151.3, 14.2), "muzzle", 1.7), ((0, 147.6, 10.0), "neck", .55), ((0, 143.0, 9.0), "neck", .9), ((5.5, 146.5, 3.5), "neck", 1.0), ((0, 156.0, -7.6), "neck", .85), ((0, 146.0, -6.0), "neck", 1.05), ((5.5, 150, -3), "neck", .95)]
FLOW = [  # where on the head, which way the hair lies
    ((0, 157.4, 16.2), (0, .8, -.5)), ((0, 159.0, 14.9), (0, .95, -.25)), ((0, 161.4, 13.9), (0, 1, .05)), ((.9, 158.6, 14.2), (.55, .65, -.5)), ((1.4, 160.2, 13.1), (.5, .8, -.2)), ((0, 165.0, 13.9), (0, .92, -.38)), ((3.0, 163.0, 13.2), (.55, .60, -.55)), ((3.2, 166, 12.4), (.40, .62, -.65)),
    ((5.6, 163.6, 10.2), (.38, .25, -.88)), ((0, 171.5, 9.5), (0, .45, -.88)), ((0, 175.0, 2.0), (0, -.05, -1)), ((5.0, 171, 3.0), (.35, -.25, -.90)), ((0, 168, -8.2), (0, -.9, -.4)), ((5.6, 163, -2.0), (.12, -.75, -.65)), ((0, 156, -7.6), (0, -1, -.12)), ((3.2, 157.8, 13.1), (.80, -.12, -.58)), ((5.4, 157.8, 11.0), (.58, -.18, -.80)),
    ((7.0, 158.4, 7.0), (.52, -.34, -.78)), ((1.6, 156.9, 14.0), (.80, .20, -.56)), ((1.7, 155.0, 14.2), (.86, -.18, -.48)), ((.35, 154.8, 15.0), (.70, -.66, -.1)), ((4.3, 154.6, 12.0), (.62, -.42, -.66)), ((6.0, 152.6, 8.4), (.70, -.58, -.46)), ((7.2, 156.0, 4.0), (.78, -.50, -.42)), ((0, 151.8, 14.2), (0, -1, .1)), ((2.0, 150.3, 13.0), (.42, -.82, -.38)),
    ((0, 149.2, 13.4), (0, -.95, -.3)), ((0, 146.0, 9.0), (0, -1, .08)), ((4.4, 148.8, 8.5), (.30, -.90, -.30)), ((5.6, 145.5, 3.0), (.25, -.95, -.12)), ((6.4, 150.5, -1.0), (.25, -.90, -.35))]
# (where, 0 pale .. .5 the colour of the coat .. 1 dark), the face every one of them has
MASKS = {
    "wolf": [((0, 159.6, 14.6), .62), ((0, 157.6, 16.0), .80), ((1.1, 159.2, 13.6), .42), ((0, 163.6, 14.0), .60), ((0, 167.0, 13.0), .86), ((3.8, 166.0, 12.2), .84), ((2.0, 162.9, 13.5), .40), ((4.6, 162.6, 12.2), .66), ((0, 174, 5), .92), ((5.6, 170, 3), .80), ((0, 167, -8.2), .85), ((6.8, 162.6, 7.4), .74), ((5.6, 159.4, 11.0), .72),
             ((3.0, 158.0, 13.1), .33), ((4.6, 157.2, 12.0), .20), ((6.2, 157.4, 9.0), .42), ((1.7, 155.6, 14.0), .24), ((3.0, 154.4, 13.2), .11), ((5.4, 154.0, 10.6), .18), ((6.8, 154.0, 6.4), .48), ((7.2, 157.5, 3.8), .60), ((0, 151.6, 14.2), .03), ((2.4, 150.2, 12.8), .05), ((0, 146.0, 9.2), .06), ((4.0, 147.6, 8.5), .18), ((5.6, 146, 3), .50), ((0, 150, -6.8), .85), ((5.6, 151, -3), .66)],
    "fox": [((0, 159.6, 14.6), .55), ((0, 157.6, 16.0), .62), ((0, 163.6, 14.0), .52), ((0, 167.0, 13.0), .55), ((3.8, 166.0, 12.2), .52), ((2.7, 163.2, 13.3), .48), ((0, 174, 5), .60), ((5.6, 170, 3), .55), ((0, 167, -8.2), .60), ((6.8, 162.6, 7.4), .50), ((5.6, 159.6, 11.0), .50), ((3.0, 158.2, 13.1), .42), ((4.8, 157.4, 11.9), .36), ((6.6, 158.0, 8.6), .46),
            ((1.9, 157.6, 13.5), .74), ((1.6, 155.6, 14.2), .02), ((3.0, 154.4, 13.2), .0), ((4.6, 155.0, 12.0), .04), ((5.8, 153.8, 9.8), .02), ((6.9, 154.0, 6.4), .16), ((7.3, 157.5, 3.8), .52), ((0, 151.6, 14.2), .0), ((2.4, 150.2, 12.8), .0), ((0, 146.0, 9.2), .0), ((4.4, 147.4, 8.0), .06), ((5.8, 146, 3), .40), ((0, 150, -6.8), .60), ((5.6, 151, -3), .52)],
    "cat": [((0, 159.6, 14.6), .48), ((0, 157.6, 16.0), .50), ((0, 164.0, 14.0), .55), ((0, 168.0, 12.5), .62), ((3.8, 166.0, 12.2), .56), ((2.7, 162.9, 13.3), .30), ((0, 174, 5), .68), ((5.6, 170, 3), .60), ((0, 167, -8.2), .66), ((6.8, 162.6, 7.4), .54), ((5.6, 159.4, 11.0), .55), ((3.0, 158.3, 13.1), .26), ((4.8, 157.0, 11.9), .40), ((6.6, 157.0, 8.6), .50),
            ((1.5, 155.4, 14.3), .06), ((3.0, 154.4, 13.2), .20), ((4.8, 154.2, 11.6), .34), ((6.8, 153.8, 6.4), .46), ((0, 151.6, 14.2), .02), ((2.4, 150.2, 12.8), .10), ((0, 146.0, 9.2), .16), ((4.4, 147.4, 8.0), .30), ((5.8, 146, 3), .50), ((0, 150, -6.8), .66), ((5.6, 151, -3), .58)],
}
_SPOTS = dict(bridge=(0, 159.6, 14.6), front=(0, 157.6, 16.0), root=(0, 163.6, 14.0), brow=(0, 167.0, 13.0), temple=(3.8, 166.0, 12.2), inner=(2.0, 162.9, 13.5), outer=(4.6, 162.6, 12.2), crown=(0, 174, 5), top=(5.6, 170, 3), nape=(0, 167, -8.2), side=(6.8, 162.6, 7.4), under=(5.0, 159.0, 11.6), below=(3.0, 158.0, 13.1),
              cheek=(5.6, 156.6, 10.2), lip=(1.7, 155.4, 14.0), pads=(3.0, 154.4, 13.2), jaw=(5.4, 153.6, 10.4), ruff=(7.0, 155.0, 5.0), chin=(0, 151.4, 14.2), chin2=(2.4, 150.2, 12.8), throat=(0, 146.0, 9.2), throat2=(4.2, 147.4, 8.2), neck=(5.8, 146, 3), back=(0, 150, -6.8), back2=(5.6, 151, -3))
_faces = lambda rest, **more: [(p, more.get(n, rest)) for n, p in _SPOTS.items()]
MASKS |= {
    "bear": _faces(.56, bridge=.40, front=.34, lip=.32, pads=.40, below=.46, chin=.42, chin2=.48, root=.52, throat=.52, inner=.62, outer=.66, back=.64, crown=.60),
    "rabbit": _faces(.55, inner=.20, outer=.24, under=.30, below=.34, lip=.22, pads=.36, cheek=.44, jaw=.34, ruff=.50, chin=.04, chin2=.08, throat=.10, throat2=.24, bridge=.55, crown=.62, nape=.66, back=.62),
    "mouse": _faces(.56, lip=.30, pads=.36, cheek=.46, jaw=.34, chin=.08, chin2=.12, throat=.12, throat2=.24, crown=.64, nape=.62, back=.62),
    "horse": _faces(.55, front=.84, lip=.80, pads=.66, chin=.80, chin2=.66, bridge=.60, crown=.60, back=.58, nape=.60, below=.52),
    "deer": _faces(.54, bridge=.66, front=.70, root=.68, brow=.74, inner=.26, outer=.24, under=.36, lip=.16, pads=.36, chin=.02, chin2=.06, throat=.06, throat2=.22, jaw=.44, crown=.66, nape=.58),
    "goat": _faces(.50, bridge=.58, front=.56, inner=.34, below=.30, lip=.30, chin=.40, crown=.60, nape=.64, back=.66, throat=.40),
    "pig": _faces(.56, crown=.80, nape=.86, back=.88, brow=.64, lip=.46, pads=.44, jaw=.42, cheek=.50, throat=.44),
    "bird": _faces(.55, crown=.62, nape=.64, back=.64, throat=.44, throat2=.48, below=.50, cheek=.50),
    "ape": _faces(.62, crown=.70, nape=.72, back=.72, ruff=.66, throat=.55),
}
SKIN_FACE = ("ape",)  # the bare face of an ape: skin, only the frame of it is haired


def kind(ch):
    v = ch.values
    if v["fantasy.skin"] != "fur" or v["fantasy.skin_amount"] <= 0:
        return None
    if float(v.get("fantasy.bird_face", 0) or 0) > .3:
        return "bird"
    return "ape" if float(v.get("fantasy.ape_face", 0) or 0) > .3 and v["animal_ears.style"] == "none" else _named(v["animal_ears.style"])


def _named(s):
    return s if s in KINDS else "cat"


def lengths(ch, name=None):
    """Hair lengths in millimetres with the wishes of the character"""
    kd, v = dict(KINDS[name or kind(ch) or "cat"]), ch.values
    longer = 1.9 ** float(v.get("fur.length", 0))
    for q in ("cheek", "ruff", "scalp", "neck", "front", "back", "limbs"):
        kd[q] *= longer
    for q in ("ruff", "neck"):
        kd[q] *= 1.8 ** float(v.get("fur.ruff", 0))
    if float(v.get("fantasy.goat_face", 0) or 0) < .3:
        kd.pop("beard", None)
    kd["mane"] = float(v.get("fur.mane", 0) or 0)
    from . import hooves

    if hooves.worn(ch) != "none":
        kd["fetlock"] = max(kd["limbs"], 6) + 62 * float(v.get("hooves.hair", 0) or 0)
    if v.get("fantasy.skin_area") in ("legs", "limbs"):
        kd["only"] = v["fantasy.skin_area"]
    m = mane(ch)
    kd["scalp"] *= 1 + 3.4 * m
    kd["neck"] *= 1 + .5 * m
    return kd


def mane(ch):
    """A cat with a full ruff is a lion: long dark hair from the crown to the breast. 0 .. 1"""
    v = ch.values
    return float(np.clip((float(v.get("fur.ruff", 0)) - .6) / .4, 0, 1)) if v["fantasy.skin"] == "fur" and v["animal_ears.style"] == "cat" else 0.0


def strip(P):
    """1 where the mane of a horse grows: from the forelock over the crown and down the back of the neck. Template centimetres"""
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
    behind = np.where(y > 166, step(12.0, 10.6, z), step(1.0, -3.0, z)) * step(136, 142, y)
    return step(2.0, .9, x + .5 * noise.fbm(P, .8, 2, seed=77)) * behind


def _fall(p, n, L, points, rng, front):
    """Long hair of a mane: it rises a little, lies over to the left side and hangs down; the forelock (front 1) falls over the brow"""
    s = np.linspace(0, 1, points)
    j = .16 * rng.normal(size=(len(p), 3))
    side = np.array([.86, .10, -.16]) * (1 - front)[:, None] + np.array([.16, .12, .95]) * front[:, None] + j
    down = np.array([.16, -1.0, .06]) * (1 - front)[:, None] + np.array([.05, -1.0, .30]) * front[:, None] + .6 * j
    d = np.empty((len(p), points - 1, 3))
    for i in range(points - 1):
        q = (s[i] + s[i + 1]) / 2
        a, b = step(.0, .16, q), step(.10, .55, q)
        d[:, i] = geom.normalize(n * (1 - a) * 1.1 + side * a * (1 - b) + down * b)
    return np.concatenate([p[:, None], p[:, None] + np.cumsum(d, 1) * (L / (points - 1))[:, None, None]], 1)


def _clear(ch, mid, clear=.003, between=4, rounds=4):
    """Hanging locks (n, points, 3) come to lie on the head and the neck: neither their points nor what lies between two of them stays below the skin.
    A lock of one or two pieces otherwise takes the short way through the forehead, and nobody sees it."""
    V, N = ch.shape.V.astype(np.float64), model.vertex_normals(ch.shape.V, model.base()).astype(np.float64)
    tree, r = cKDTree(V), np.arange(len(mid))
    t = np.linspace(1 / between, 1, between)[None, :, None]
    for _ in range(rounds):
        for j in range(1, mid.shape[1]):
            Q = mid[:, j - 1, None] * (1 - t) + mid[:, j, None] * t
            i = tree.query(Q.reshape(-1, 3), workers=4)[1].reshape(Q.shape[:2])
            deep = np.clip(clear - ((Q - V[i]) * N[i]).sum(2), 0, .03) / t[..., 0]  # the end goes farther than the place in between
            b = deep.argmax(1)
            mid[r, j] += N[i[r, b]] * np.minimum(deep[r, b], .03)[:, None]
    return mid


def _mirror(rows, vec=False):
    c = np.array([r[0] for r in rows], float)
    v = np.array([r[1] for r in rows], float)
    s = c[:, 0] > .1
    c2 = np.concatenate([c, c[s] * [-1, 1, 1]])
    return c2, np.concatenate([v, v[s] * [-1, 1, 1] if vec else v[s]])


def _blend(rows, P, radius, vec=False):
    from ..hair import space as SP

    c, v = _mirror(rows, vec)
    return SP.blend(c, v, P, radius)


def body_parts(P, N):
    """Weights of arm, leg, hand or foot, front and back for template points of the body"""
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
    s, e = np.array([17.6, 137.1, -1.3]), np.array([53.2, 101.8, 3.5])
    d = (e - s) / np.linalg.norm(e - s)
    q = np.stack([x - s[0], y - s[1], z - s[2]], 1)
    t = q @ d
    arm = step(14.5, 19.0, x) * step(84, 90, y) * (np.linalg.norm(q - t[:, None] * d, axis=1) < 15)
    leg = step(88, 76, y) * (1 - arm)
    hand = np.maximum(arm * step(42, 50, t), step(13, 7, y))
    front = step(-.15, .75, N[:, 2]) * (1 - arm)
    return arm, leg, hand, front, t


def mask(name, P, N):
    """How dark the coat is: 0 pale, .5 its own colour, 1 dark"""
    head = step(141.5, 146.5, P[:, 1]) * (np.abs(P[:, 0]) < 15)
    d = np.full(len(P), .5)
    i = head > 0
    if i.any():
        d[i] = _blend(MASKS.get(name, MASKS["cat"]), P[i], 1.25)
        e = np.minimum(*(np.linalg.norm((P[i] - EYE * [k, 1, 1]) * [.80, 1.15, .7], axis=1) for k in (1, -1)))
        d[i] = np.maximum(d[i], 1.0 * np.exp(-(np.maximum(e - 1.30, 0) / .44) ** 2))  # dark rims of the lids
    arm, leg, hand, front, t = body_parts(P, N)
    mid = np.abs(P[:, 0]) + 5.5 * noise.fbm(P, .16, 3, seed=29)
    belly = front * step(11, 4, mid) * (1 - leg)
    inner = leg * step(.1, .8, -N[:, 0] * np.sign(P[:, 0])) + arm * step(.1, .8, -N[:, 1])
    out = .78 - .74 * belly - .55 * np.clip(inner, 0, 1) - .14 * leg - .12 * arm
    if name == "fox":
        out = .56 - .56 * belly - .16 * np.clip(inner, 0, 1)
        out = np.maximum(out, 1.0 * np.maximum(arm * step(24, 40, t), step(42, 20, P[:, 1])))  # black stockings
    if name == "cat":
        out = .60 - .50 * belly - .30 * np.clip(inner, 0, 1)
        out = out * (1 - .7 * hand) + .16 * hand  # pale paws
    low = np.maximum(arm * step(26, 46, t), step(46, 22, P[:, 1]))
    if name in ("bear", "ape"):
        out = .58 - .10 * belly + .14 * np.maximum(arm, leg)
    elif name == "horse":
        out = np.maximum(.56 - .06 * belly, .94 * low)  # black points
    elif name == "bird":
        out = .58 - .14 * belly
    elif name in ("deer", "rabbit", "mouse"):
        out = .57 - .52 * belly - .24 * np.clip(inner, 0, 1)
    elif name in ("goat", "pig"):
        out = np.maximum(.56 - .16 * belly, .82 * low)
    if name == "bird":
        d = d * 0 + .55
    d = d * head + np.clip(out, 0, 1) * (1 - head)
    return d


def shades(ch, own=None):
    """Pale, own and dark colour of the coat, linear rgb"""
    v = ch.values
    lin = lambda c: np.array(linear(c), float)
    if own is None:
        own = lin(v["fantasy.skin_color"]) if v["fantasy.skin_color"] else lin(v["skin.color"]) if v["skin.color"] else np.array([.17, .115, .070])
    own = np.asarray(own, float)
    dark = lin(v["fantasy.skin_color2"]) if v["fantasy.skin_color2"] and v["fantasy.skin"] == "fur" else own * [.15, .13, .12] + .003
    pale = (own * .3 + own.mean() * .7) * .22 + np.array([.80, .725, .615]) * np.clip(.66 + 1.5 * own.mean(), .66, 1.08) * np.clip(own.mean() / .06, .12 if v["fantasy.skin"] == "fur" else .7, .92)  # a black panther has no white chin
    return pale, own, dark


def _ramp(d, three):
    """0 pale, .5 own colour, 1 dark"""
    pale, own, dark = (np.log(np.maximum(c, 1e-3)) for c in three)
    a, c = step(.16, .46, d)[:, None], step(.56, .88, d)[:, None]
    return np.exp(pale * (1 - a) + (own * (1 - c) + dark * c) * a)


def undercoat(ch, P, N, soft=0.0, mix=None):
    """Linear rgb (n, 3) of the coat at template points (centimetres)"""
    P, N = np.asarray(P, np.float64), np.asarray(N, np.float64)
    seed = int(ch.rng("fur", "coat").integers(1, 4000))
    d = mask(kind(ch) or "cat", P, N)
    if kind(ch) == "bird":
        from . import plumage

        d = plumage.colours(ch, P, d)
    f = noise.fbm(P, .55, 3, seed=seed).astype(float) * .16 + noise.fbm(P, 2.2, 2, seed=seed + 1).astype(float) * .15
    if soft > 0 and kind(ch) == "wolf":  # locks on cards cast no light into each other: the dark parts would be black
        d = np.minimum(d, 1 - .27 * soft)
    if mix is not None:  # single hairs lighter and darker than their neighbours, most where the coat is grey
        f = f + mix * {"wolf": .24, "fox": .12}.get(kind(ch), .12) * step(-.05, .30, d)
    return _ramp(np.clip(d + f * (1 - soft), 0, 1), shades(ch))


def _marks(ch, part, earless, S=1024):
    """Stripes, rosettes and dots: (strength (S, S) 0..1, colour) or None"""
    v = ch.values
    if v["fantasy.markings"] == "none" or v["fantasy.markings_amount"] <= 0:
        return None
    from . import kernels as K
    from . import skin as FS

    p = FS.place(part, 512, earless)
    m, phase, w = FS.pattern(p, v["fantasy.markings"])
    zoom, tears = 1.0, None
    if v["fantasy.markings"] == "leopard":  # rosettes on the body, small full spots on the head
        zoom = 1.22
        if part == "head":
            m, w = 2, np.float32(.64 * FS.openings(p) * (1 - .75 * step(3.2, 1.6, p.ax) * step(160.0, 157.5, p.y) * step(9, 12, p.z)))
    elif v["fantasy.markings"] == "mask" and part == "head" and kind(ch) == "bear":  # a panda: drops that hang from the eyes to the cheeks
        x, y = p.ax - 3.75, p.y - 159.7
        a, b = .60 * x - .80 * y, .80 * x + .60 * y
        w = np.float32(.80 * p.head * step(1.22, .86, np.sqrt((a / (2.75 + .5 * (a < 0))) ** 2 + (b / 1.75) ** 2) + .16 * p.fbm(1.1, 4)) * step(3, 6, p.z) * step(.5, 2.0, p.A["eye_s"]))
    elif v["fantasy.markings"] == "spots" and part == "head":
        zoom = 1.35
        if kind(ch) == "cat" and v["fantasy.cat_face"] > .3:  # the black tear line of a cheetah
            q = np.stack([p.ax, p.y], -1).reshape(-1, 2)  # seen from the front
            L = np.array([(1.62, 160.0), (1.95, 158.2), (2.45, 156.2), (2.85, 154.2)])
            d = np.full(len(q), 9.0)
            for a, b in zip(L[:-1], L[1:]):
                t = np.clip((q - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
                d = np.minimum(d, np.linalg.norm(q - a - t[:, None] * (b - a), axis=1))
            tears = np.float32((1 - step(.16, .40, d.reshape(p.x.shape) + .06 * p.fbm(1.4, 5))) * step(9, 11, p.z))
    c = np.array(linear(v["fantasy.markings_color"]) if v["fantasy.markings_color"] else (.020, .014, .011), np.float64)
    w = w * (1 - np.exp(-((p.y - 161.8) / .60) ** 2) * p.head * (p.ax < 9)) * (1 - .92 * p.head * step(12.4, 13.6, p.z) * step(160.5, 159.0, p.y))
    white, all_ = np.full((S, S, 3), 255, np.uint8), np.ones((S, S), bool)
    K.marks(p.x * np.float32(zoom), p.y * np.float32(zoom), p.z * np.float32(zoom), phase, np.float32(w * v["fantasy.markings_amount"]), all_, m, np.zeros(3), int(ch.rng("fantasy skin", 0).integers(1, 4000)), white)
    a = 1 - geom_linear(white[..., 1].astype(np.float32) / 255)
    return (a if tears is None else np.maximum(a, cv2.resize(tears, (S, S)))), c


# ---------------------------------------------------------------- roots
def _sample(ch, faces, per_cm2, rng):
    """Random points on base faces, as many as per_cm2(place, normal, vertices) asks for: vertex ids, bary, ids into the uv table"""
    b, V = model.base(), ch.shape.V.astype(np.float64) * 100
    F, G = b.F[faces], b.uv_faces[faces]
    quad = F[:, 2] != F[:, 3]
    T = np.concatenate([F[:, [0, 1, 2]], F[quad][:, [0, 2, 3]]])
    U = np.concatenate([G[:, [0, 1, 2]], G[quad][:, [0, 2, 3]]])
    A = .5 * np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
    X = b.V[T].astype(np.float64).mean(1) * 100
    N = geom.normalize(np.cross(b.V[T[:, 1]] - b.V[T[:, 0]], b.V[T[:, 2]] - b.V[T[:, 0]]).astype(np.float64))
    n = np.floor(A * per_cm2(X, N, T) + rng.random(len(T))).astype(np.int64)
    k = np.repeat(np.arange(len(T)), n)
    r = rng.random((len(k), 2))
    s = np.sqrt(r[:, 0])
    return T[k], np.stack([1 - s, s * (1 - r[:, 1]), s * r[:, 1]], 1), U[k]


@functools.lru_cache(maxsize=1)
def _bare_tables():
    """Per base vertex: lips, ears and how far the rim of the lids is"""
    from ..hair import field as FD
    from ..hair import space as SP

    b = model.base()
    X = SP.hcm(b.V)
    lid = cKDTree(np.concatenate([v[:, 1:4].reshape(-1, 3) for v in FD.rims().values()])).query(X, workers=2)[0]
    lips = (b.group("upper_lip") | b.group("lower_lip")).astype(float)
    lipd = cKDTree(X[lips > 0]).query(X, workers=2)[0]
    return lid, lipd, b.group("ears").astype(float)


def _bare(ch, P, N, tri, w):
    """0 where no hair grows .. 1, on the head"""
    from . import creature

    lid, _, ears = (np.einsum("nk,nk->n", w, q[tri]) for q in _bare_tables())
    v = ch.values
    k = step(.10, .42, lid) * step(.13, .28, creature.seam(P))  # right up to the line of the mouth: beasts show no red lips
    if creature.padded(v) > .2:
        k = k * step(1.0, 1.10, creature.pad(P)) * step(.6, 1.0, creature.cleft(P))
    elif kind(ch) in creature.SOFT:
        k = k * step(.72, 1.02, creature.nostril(P)) * (.35 + .65 * step(.7, 1.3, creature.pad(P)))
    if kind(ch) in SKIN_FACE:
        k = k * framed(P)
    under = (np.abs(P[:, 0]) < 1.05) & (P[:, 1] < 156.9) & (P[:, 1] > 155.2) & (N[:, 1] < -.5)
    k = k * ~under
    return k * (1 if v["fantasy.no_ears"] > .5 else 1 - ears)


def framed(P):
    """0 on the bare face of an ape: eyes, nose and mouth lie in one field of skin with a soft edge"""
    q = np.asarray(P, np.float64).reshape(-1, 3)
    e = np.linalg.norm((np.abs(q) * [1, 0, 0] + q * [0, 1, 1] - [0, 156.8, 13.0]) / [5.7, 7.2, 8.6], axis=1) + .16 * noise.fbm(q, .55, 3, seed=12)
    return step(.80, 1.16, e).reshape(np.shape(P)[:-1])


def openings(p):
    """Where the drawn coat lies: everywhere but on lids, lips, in nostrils, on palms and soles. For a skin.Place"""
    from . import creature

    if p.part != "head":
        return np.float32(1 - .8 * p.A["r_palm"] - .8 * p.A["r_sole"])
    return np.float32(step(.5, 2.0, p.A["eye_s"]) * step(.05, .13, creature.seam(p.P)) * (1 - .9 * p.A["r_nostril"]))


def _scalp_free(ch, P):
    """0 where human hair grows on the head"""
    from ..hair import field as FD
    from ..hair import options as O
    from ..hair import space as SP

    if ch.values["hair.style"] in ("bald", "none"):
        return np.ones(len(P))
    e = SP.inside_distance(FD.hairline(), SP.chart(P - [0, 150.0, 0]))
    return step(.35, -.5, e)


def _length(kd, P, N):
    """Millimetres of hair at template points"""
    head = step(140.5, 146.5, P[:, 1]) * (np.abs(P[:, 0]) < 15)
    L = np.zeros(len(P))
    i = head > 0
    if i.any():
        L[i] = np.exp(_blend([(p, np.log(kd[n] * f)) for p, n, f in LENGTH], P[i], 1.35))
        if kd.get("beard"):
            L[i] = np.maximum(L[i], kd["beard"] * np.exp(-(np.linalg.norm((P[i] - [0, 149.6, 12.9]) / [1.7, 1.2, 1.7], axis=1)) ** 4))
    m = kd.get("mane", 0)
    if m:
        k = strip(P)
        grown = (52.0 if m < 0 else 60 + 95 * m) * (.45 + .55 * min(abs(m) * 1.5, 1)) * np.where(P[:, 1] > 172, .9, 1) * np.where((P[:, 2] > 6) & (P[:, 1] > 166), .72 if m > 0 else .4, 1)
    arm, leg, hand, front, _ = body_parts(P, N)
    B = kd["front"] * front + kd["back"] * (1 - front)
    limb = np.clip(arm + leg, 0, 1)
    B = B * (1 - limb) + kd["limbs"] * limb
    hand = np.maximum(hand, leg * step(27, 5, P[:, 1]))  # the coat gets short over half the shin: no rim of long hair around the ankle
    B = np.exp(np.log(np.maximum(B, .3)) * (1 - hand) + np.log(max(kd["hands"], .3)) * hand)
    if kd.get("fetlock"):  # a skirt of hair falls over the hoof
        B = np.maximum(B, kd["fetlock"] * step(12.5, 8.0, P[:, 1]) * step(4.4, 5.6, P[:, 1]) * (1 - arm) * (.55 + .45 * step(1, -5, P[:, 2])))
        B = np.where((P[:, 1] < 4.2) & (np.abs(P[:, 0]) < 32), 0.0, B)  # what lies inside the hoof is bare
    L = L * head + B * (1 - head)
    L = np.maximum(L, grown * k) if m else L
    if kd.get("only"):  # a coat on the legs, or on forearms and shins; the rest is bare
        t = (P[:, 0] * np.sign(P[:, 0]) - 17.6) * .605 - (P[:, 1] - 137.1) * .60  # centimetres along the arm
        L = L * (1 - head) * (step(100, 93, P[:, 1]) * (1 - arm) if kd["only"] == "legs" else np.maximum(arm * step(12, 20, t), step(58, 48, P[:, 1]) * (1 - arm)))
    return L


def flare(X, k=1.0):
    """Degrees by which the ruff on the cheeks stands out more than other hair"""
    d = np.linalg.norm((np.abs(X) * [1, 0, 0] + X * [0, 1, 1] - [6.8, 154.6, 5.2]) / [3.0, 5.2, 4.6], axis=1)
    return 24.0 * k * np.exp(-d ** 3)


def _hairs(ch, p, n, t, L, um, rng, lift, clump=.5, points=8, curl=0.0):
    """Curved hairs on the skin points p with normals n that lie along t, gathered into small locks"""
    from ..hair import kernels as K
    from ..hair.facial import sweep

    S = len(p)
    t = t + .20 * rng.normal(size=(S, 3))
    t = geom.normalize(t - (t * n).sum(1, keepdims=True) * n)
    e0 = np.radians(np.clip(lift + 14 + 10 * rng.normal(size=S), 6, 80))
    e1 = np.radians(np.clip(lift * .45 + 8 * rng.normal(size=S), -4, 50))
    turn = .34 * rng.normal(size=S)
    P = sweep(p - n * .0003, n, t, np.cross(n, t), -.4 * turn, turn, e0, e1, L + .0003, points)
    s = np.linspace(0, 1, points)[None]
    drop = np.clip((L - .012) / .035, 0, 1)
    P[..., 1] -= (.20 * drop * L)[:, None] * s ** 2  # long hair hangs
    if clump > 0:  # locks: hairs lean toward the middle hair of their tuft, the tips meet
        big = np.clip(.0011 + .075 * L, .0011, .0042)
        cell = np.zeros(S, np.int64)
        order = rng.permutation(S)
        keep = np.zeros(S, bool)
        area = 1.0 / np.maximum(_density(p, order), 1e-9)
        keep[rng.random(S) < np.clip(area / (3.2 * big ** 2), 0, 1)] = True
        c = np.nonzero(keep)[0]
        if len(c) > 2:
            cell = cKDTree(p[c]).query(p + .25 * big[:, None] * rng.normal(size=(S, 3)), workers=4)[1]
            a = np.clip(clump * (1 + .55 * rng.normal(size=len(c)))[cell], 0, .95) * np.clip(.12 + (L - .0025) / .008, .12, 1)
            a[c] = 0
            ds = L / (points - 1)
            K.clump(P, ds, cell, P[c].copy(), ds[c], a, 1.15, .0, L, np.full(S, .30), 0)
            far = L[c] > .010  # long fur: small locks lean together into larger ones with gaps between them
            if far.sum() > 30:
                o = c[far]
                o = o[rng.random(len(o)) < .11]
                if len(o) > 3:
                    d, cell = cKDTree(p[o]).query(p + .0012 * rng.normal(size=(S, 3)), workers=4)
                    a = np.clip(.62 * (1 + .4 * rng.normal(size=len(o)))[cell], 0, .9) * np.clip((L - .009) / .012, 0, 1) * (d < .02)
                    a[o] = 0
                    K.clump(P, ds, cell, P[o].copy(), ds[o], a, 1.5, .0, L, np.full(S, .34), 0)
    K.frizz(P, L / (points - 1), .035 * L + .00012, np.maximum(.45 * L, .002), np.maximum(.25 * L, .001).mean(), 17)
    q = np.linspace(0, 1, points)[None]
    um = um * np.clip(rng.normal(1, .22, S), .5, 1.7)
    R = um[:, None] * .5e-6 * np.interp(q, [0, .25, .65, 1], [.72, 1, .82, .10])  # guard hairs are thickest above the middle and end in a fine tip
    return P, R.astype(np.float32)


def _density(p, order):
    """Hairs per square metre around every root, from a sample"""
    k = min(12, len(p) - 1)
    m = order[: min(6000, len(p))]
    T = cKDTree(p)
    d = T.query(p[m], k + 1, workers=4)[0][:, -1]
    rho = k / (np.pi * np.maximum(d, 1e-5) ** 2)
    return rho[cKDTree(p[m]).query(p, workers=4)[1]]


# ---------------------------------------------------------------- colour groups
def _groups(rgb, tip, rng, n=9):
    """Few materials for all hairs: (group of each hair, colours)"""
    x = np.log(np.maximum(rgb, 2e-3))
    pick = x[rng.permutation(len(x))[:20000]]
    c = pick[rng.permutation(len(pick))[:n]].copy()
    for _ in range(12):
        g = cKDTree(c).query(pick)[1]
        for i in range(len(c)):
            if (g == i).any():
                c[i] = pick[g == i].mean(0)
    return cKDTree(c).query(x)[1], np.exp(c)


def _add(scene, name, P, R, W, surface, rgb, dark_tip, rng, shine=.0):
    """Strands of one place, split into a few colours. dark_tip 0..1: how likely a hair ends in a dark tip"""
    from ..hair import color as C
    from ..scene import Material

    g, col = _groups(rgb, dark_tip, rng)
    band = (rng.random(len(rgb)) < dark_tip).astype(int)
    lum = lambda c: float(c @ [.25, .65, .10])
    for i in range(len(col)):
        for k in (0, 1):
            m = np.nonzero((g == i) & (band == k))[0]
            if not len(m):
                continue
            c = col[i]
            s = C.dye_sigma(c)
            root = C.dye_sigma(np.clip(c * .55 + np.array([.10, .085, .065]) * min(lum(c) * 3 + .15, 1) * .45, .004, .9))
            tip = C.dye_sigma(np.maximum(c * [.20, .17, .15], .004)) if k else s * .80
            mat = f"{name}_{i}{'ab'[k]}"
            scene.add_material(Material(mat, "hair", tuple(C.seen(s)), roughness=.45, params=dict(sigma=tuple(s), sigma_root=tuple(root), root_mm=float(np.percentile(np.linalg.norm(P[m[:4000], -1] - P[m[:4000], 0], axis=1), 20) * 1000 * .25), sigma_tip=tuple(tip), tip_from=.74 if k else .85, tip_soft=.35, var=.55, grey=0.0,
                                                                                                 hair_roughness=.30 - .08 * shine, radial_roughness=.42)))
            w = W[m] if W.shape[0] == len(rgb) else W
            scene.add_strands(Strands(f"{name}_{i}{'ab'[k]}", "fur", P[m], R[m], mat, rng.random(len(m)).astype(np.float32), w, None if surface is None else (surface[0][m], surface[1][m]), meta={"part": "fantasy"}))


def geom_linear(x):
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def _look_up(img, uv):
    S = img.shape[0]
    x, y = np.clip(uv[:, 0] * S - .5, 0, S - 1.001), np.clip((1 - uv[:, 1]) * S - .5, 0, S - 1.001)
    i, j = x.astype(int), y.astype(int)
    f, g = (x - i)[:, None], (y - j)[:, None]
    return (img[j, i] * (1 - f) + img[j, i + 1] * f) * (1 - g) + (img[j + 1, i] * (1 - f) + img[j + 1, i + 1] * f) * g


def coat(ch, part, per_cm2, rng, hidden=None, soft=0.0):
    """Every hair of one part. per_cm2(L, head): how many for a length in millimetres and a weight 0 body .. 1 head"""
    from ..hair import facial as FC

    b, kn, kd = model.base(), kind(ch), lengths(ch)
    on_head = lambda X: step(138, 146, X[:, 1]) * (np.abs(X[:, 0]) < 15)
    dens = lambda X, N, T: per_cm2(_length(kd, X, N), on_head(X)) * (1.0 if hidden is None else ~hidden[T].all(1))
    tri, w, uvi = _sample(ch, np.nonzero(b.part == b.part_names.index(part))[0], dens, rng)
    X = np.einsum("nk,nkd->nd", w, b.V[tri].astype(np.float64)) * 100
    N = geom.normalize(np.einsum("nk,nkd->nd", w, _normals()[tri]))
    L = _length(kd, X, N)
    if part == "head":
        k = _bare(ch, X, N, tri, w) * _scalp_free(ch, X)
        keep = rng.random(len(k)) < np.clip(k * 1.8, 0, 1)
        L = L * (.30 + .70 * k)
        d = _blend(FLOW, X, 1.5, True)
    else:
        pl, code, names, dirs, ddens, _ = FC._body_space()
        near = cKDTree(pl.h).query(X - [0, 150.0, 0], workers=4)[1]
        d = dirs[near]
        neck = step(136, 145, X[:, 1])[:, None] * (np.abs(X[:, :1]) < 15)
        d = d * (1 - neck) + _blend(FLOW, X, 1.5, True) * neck
        toe, bare = X[:, 1] < 12, np.isin(names[code[near]], ["hands", "legs"]) & (ddens[near] <= 0)
        ahead = np.where(toe[:, None], [0.0, -.25, 1.0], np.stack([.70 * np.sign(X[:, 0]), np.full(len(X), -.70), np.full(len(X), .05)], 1))
        if kd.get("fetlock"):
            low = step(16, 11, X[:, 1])[:, None]
            toe, bare = toe & False, bare & ~toe
            d = d * (1 - low) + geom.normalize(np.stack([.22 * N[:, 0], np.full(len(X), -1.0), .22 * N[:, 2]], 1)) * low
        d = np.where(bare[:, None], ahead, d)
        up = step(88, 95, X[:, 1]) * step(152, 147, X[:, 1]) * step(19, 15, np.abs(X[:, 0])) * step(-.55, -.15, d[:, 1])  # human hair turns upwards on belly and collar; in a coat that is a bare parting across the chest
        d = d * (1 - up[:, None]) + np.stack([.3 * d[:, 0], np.full(len(X), -.7), np.full(len(X), .10)], 1) * up[:, None]
        keep = ~(bare & (N[:, 1] < np.where(toe, -.45, -.05)))  # toes and the backs of the fingers are furred, palms and soles are leather
    i = np.nonzero(keep & (L > .25))[0]
    if not len(i):  # a coat on the legs only: nothing grows on the head
        o, o3 = np.zeros(0), np.zeros((0, 3))
        return dict(tri=np.zeros((0, 3), np.int64), w=o3, uvi=np.zeros((0, 3), np.int64), uv=np.zeros((0, 2)), L=o, d=o3, X=o3, N=o3, rgb=o3, tip=o, head=o, mane=o)
    tri, w, uvi, L, d, X, N = tri[i], w[i], uvi[i], L[i], d[i], X[i], N[i]
    d = d + .60 * np.stack([noise.fbm(X, .32, 2, seed=61 + c) for c in range(3)], 1)
    rgb_mane = 1.25 * mane(ch) * step(20, 46, L) * on_head(X)
    L = L * rng.uniform(.62, 1.12, len(L)) * (1 + .44 * noise.fbm(X, .7, 2, seed=71)) * .001 * _size(ch)
    uv = np.einsum("nk,nkd->nd", w, b.uv[uvi].astype(np.float64))
    size = np.clip(1.1 + .11 * L * 1000, 1.6, 6.0) * .1  # centimetres a lock is wide
    c = np.nonzero(rng.random(len(X)) < np.clip(1 / np.maximum(_density(X, rng.permutation(len(X))), 1e-9) / size ** 2, 0, 1))[0] if len(X) > 50 else np.zeros(1, int)
    lock = rng.normal(size=len(c))[cKDTree(X[c]).query(X + .12 * size[:, None] * rng.normal(size=X.shape), workers=4)[1]] if len(c) else np.zeros(len(X))
    rgb = undercoat(ch, X, N, soft, .65 * rng.normal(size=len(X)) + .85 * lock) * np.exp((.26 + .06 * step(.006, .02, L)) * lock * (1 - .4 * soft) + (1 - soft) * (.26 * step(.012, .004, L)) * (rng.normal(size=len(X)) - .3))[:, None]
    rgb = rgb * np.exp(-rgb_mane[:, None] * [.85, 1.05, 1.25])
    m = mask(kn, X, N)
    q = _marks(ch, part, part == "head" and ch.values["fantasy.no_ears"] > .5)
    if q is not None:
        a = _look_up(q[0][..., None], uv)[:, 0]
        a = (np.clip(a * 1.15 + (.45 * (rng.random(len(a)) - .5) + .12 * lock) * (a > .03), 0, 1) * (1 - .16 * soft))[:, None]
        rgb = rgb * (1 - a) + q[1] * a
        m = np.maximum(m, a[:, 0])
    long = strip(X) * (L > .030) if kd.get("mane") else np.zeros(len(X))
    if long.any():  # black, or striped like the neck
        dark_ = shades(ch)[2] * 1.6 + .004
        rgb = np.where((long > .3)[:, None] & (ch.values["fantasy.markings"] != "zebra"), dark_ * np.exp(.25 * rng.normal(size=len(X)))[:, None], rgb)
    # dark tips come in patches: the grey of a wolf is pale hair with black ends
    tip = np.clip((m - .46) * 1.25 + (.40 + .45 * on_head(X)) * noise.fbm(X, 1.1, 2, seed=83), 0, .80) * step(.22, .48, m) if kn != "cat" else np.full(len(m), .12)
    tip = np.maximum(tip, .22 * step(.08, .20, m)) if kn == "wolf" else tip
    return dict(tri=tri, w=w, uvi=uvi, uv=uv, L=L, d=d, X=X, N=N, rgb=np.asarray(rgb, float), tip=tip * (L > .004), head=on_head(X), mane=long)


@functools.lru_cache(maxsize=1)
def _normals():
    b = model.base()
    return model.vertex_normals(b.V, b).astype(np.float64)


def _size(ch):
    b = model.base()
    g = b.group("head")
    return float(np.cbrt(np.ptp(ch.shape.V[g], axis=0).prod() / np.ptp(b.V[g], axis=0).prod()))


# ---------------------------------------------------------------- drawn into the skin pictures
@nb.njit(cache=True, parallel=True)
def _draw(A, B, C, wide, z0, z1, col, tip, home, islands, rgb, Z):
    """Hairs as strokes, the higher one wins. A, B, C: root, bend and tip in pixels; col: (n, 3) sRGB 0..255"""
    S, n, k = Z.shape[0], len(A), islands.shape[0]
    bands = 16
    for t in nb.prange(bands):
        y0, y1 = t * S // bands, (t + 1) * S // bands
        for i in range(n):
            r0 = wide[i] * .5
            lo = min(A[i, 1], C[i, 1], B[i, 1]) - r0 - 1
            hi = max(A[i, 1], C[i, 1], B[i, 1]) + r0 + 1
            if hi < y0 or lo > y1:
                continue
            m = max(int((abs(B[i, 0] - A[i, 0]) + abs(B[i, 1] - A[i, 1]) + abs(C[i, 0] - B[i, 0]) + abs(C[i, 1] - B[i, 1])) * 1.35), 2)
            for j in range(m + 1):
                s = j / m
                a, b, c = (1 - s) * (1 - s), 2 * s * (1 - s), s * s
                x, y = a * A[i, 0] + b * B[i, 0] + c * C[i, 0], a * A[i, 1] + b * B[i, 1] + c * C[i, 1]
                r = r0 * (1.0 if s < .6 else 1 - .75 * (s - .6) / .4)
                q = min(s / .55, 1.0)
                shade = .72 + .28 * q * q * (3 - 2 * q)
                if tip[i] and s > .62:
                    shade *= 1 - .62 * min((s - .62) / .2, 1.0)
                z = z0[i] + (z1[i] - z0[i]) * s
                for py in range(max(int(np.ceil(y - r - .5)), y0), min(int(np.floor(y + r + .5)) + 1, y1)):
                    for px in range(max(int(np.ceil(x - r - .5)), 0), min(int(np.floor(x + r + .5)) + 1, S)):
                        if islands[py * k // S, px * k // S] != home[i]:
                            continue
                        d = ((px - x) ** 2 + (py - y) ** 2) / max(r * r, .25)
                        h = z - .25 * (z1[i] - z0[i]) * min(d, 1.0)
                        if d <= 1.6 and h > Z[py, px]:
                            Z[py, px] = h
                            f = shade * (1 - .22 * min(d, 1.0))
                            rgb[py, px, 0], rgb[py, px, 1], rgb[py, px, 2] = min(col[i, 0] * f, 255), min(col[i, 1] * f, 255), min(col[i, 2] * f, 255)


def _to_srgb(x):
    return np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-6) ** (1 / 2.4) - .055)


def _gather(p, L, tips, rng, share=.6):
    """Locks: the ends of neighbouring hairs lean toward the end of the hair in the middle"""
    big = np.clip(.0011 + .075 * L, .0011, .0045)
    order = rng.permutation(len(p))
    c = np.nonzero(rng.random(len(p)) < np.clip(1 / np.maximum(_density(p, order), 1e-9) / (3.0 * big ** 2), 0, 1))[0]
    if len(c) < 3:
        return tips, np.zeros(len(p), int)
    cell = cKDTree(p[c]).query(p + .25 * big[:, None] * rng.normal(size=(len(p), 3)), workers=4)[1]
    k = np.clip(share * (1 + .5 * rng.normal(size=len(c)))[cell], 0, .95)[:, None]
    goal = p[c][cell] + tips[c][cell] * np.minimum(L / L[c][cell], 1.4)[:, None] - p
    return tips * (1 - k) + goal * k, cell


def drawn(ch, tier, part, S, earless):
    """The coat as a picture: colour (S, S, 3) uint8, height (S, S) in micrometres (0 = skin), where hair lies"""
    from . import skin as FS

    if kind(ch) == "bird":
        from . import plumage

        return plumage.draw(ch, tier, part, S, earless)
    b, rng, kd = model.base(), ch.rng("fur drawn", part), lengths(ch)
    fs = b.faces_of(part)
    V = ch.shape.V.astype(np.float64)
    cm = lambda P, F: .5 * (np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1).sum() + np.linalg.norm(np.cross(P[F[:, 2]] - P[F[:, 0]], P[F[:, 3]] - P[F[:, 0]]), axis=1).sum())
    U3 = np.concatenate([b.uv, np.zeros((len(b.uv), 1))], 1).astype(np.float64)
    px = np.sqrt(cm(V, b.F[fs]) / (cm(U3, b.uv_faces[fs]) * S * S))  # metres a pixel is wide
    um = max(kd["um"] * 1e-6 * 1.25, 1.35 * px)
    per = lambda L, k: np.clip(3.4 / (np.clip(L, .8, 60) * .1 * um * 100), 0, .55 / (um * 100) ** 2)
    q = coat(ch, part, per, rng, soft=0.0 if tier == 1 else .5)
    tri, w, L = q["tri"], q["w"], q["L"]
    p = np.einsum("nk,nkd->nd", w, V[tri])
    n = geom.normalize(np.einsum("nk,nkd->nd", w, model.vertex_normals(ch.shape.V, b)[tri].astype(np.float64)))
    t = q["d"] + .20 * rng.normal(size=(len(p), 3))
    t = geom.normalize(t - (t * n).sum(1, keepdims=True) * n)
    tips, cell = _gather(p, L, t * L[:, None], rng)
    tips -= (tips * n).sum(1, keepdims=True) * n
    e1, e2 = V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]]
    u = b.uv[q["uvi"]].astype(np.float64)
    a11, a12, a22, r1, r2 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1), (tips * e1).sum(1), (tips * e2).sum(1)
    det = np.maximum(a11 * a22 - a12 * a12, 1e-18)
    al, be = (a22 * r1 - a12 * r2) / det, (a11 * r2 - a12 * r1) / det
    go = (al[:, None] * (u[:, 1] - u[:, 0]) + be[:, None] * (u[:, 2] - u[:, 0])) * [S, -S]
    most = 1.6 * L / px  # a stretched corner of the map must not draw a line across the picture
    go *= np.minimum(1, most / np.maximum(np.linalg.norm(go, axis=1), 1e-9))[:, None]
    A = np.stack([q["uv"][:, 0] * S - .5, (1 - q["uv"][:, 1]) * S - .5], 1)
    side = np.stack([-go[:, 1], go[:, 0]], 1) * (.16 * rng.normal(size=len(p)))[:, None]
    island = cv2.connectedComponents(cv2.dilate(FS.atlas(part, 512).mask.astype(np.uint8), np.ones((3, 3), np.uint8)))[1].astype(np.int32)
    home = island[np.clip((A[:, 1] * 512 / S).astype(int), 0, 511), np.clip((A[:, 0] * 512 / S).astype(int), 0, 511)]
    A = A - go * (.85 * rng.random(len(p)))[:, None]  # hairs come in over the cuts of the map from outside, else only dark roots lie along them (a ring round the arm)
    lock = np.exp(.10 * rng.normal(size=cell.max() + 1))[cell]
    col = _to_srgb(np.clip(q["rgb"] * (lock * np.exp(.16 * rng.normal(size=len(p))))[:, None], 0, 1)) * 255
    H = np.clip(L * 1e6 * .045, 25, 1.15e6 * px)  # steeper than this only sparkles
    z0 = H * .7 * rng.random(len(p)) + 1
    c1 = FS.coat_colour(ch, FS.place(part, 512, earless), part, earless)
    rgb = np.uint8(np.clip(_to_srgb(cv2.resize(c1, (S, S), interpolation=cv2.INTER_LINEAR) * (.30 if tier == 1 else .64)), 0, 1) * 255)
    Z = np.zeros((S, S), np.float32)
    f = np.float32
    _draw(f(A), f(A + go * .5 + side), f(A + go), f(np.full(len(p), um / px)), f(z0), f(z0 + H), f(col), rng.random(len(p)) < q["tip"], home.astype(np.int32), island, rgb, Z)
    on = Z > 0
    m = cv2.boxFilter(on.astype(f), -1, (9, 9))  # along the cuts of the map few hairs arrive: go on with what lies beside them
    for c in range(3):
        q = cv2.boxFilter(rgb[..., c].astype(f) * on, -1, (9, 9))
        rgb[..., c] = np.where(on | (m < .02), rgb[..., c], np.minimum(q / np.maximum(m, .02) * .9, 255)).astype(np.uint8)
    Z = np.where(on, Z, cv2.boxFilter(Z, -1, (9, 9)) / np.maximum(m, .02) * (m >= .02))
    return cv2.GaussianBlur(rgb, (0, 0), .5), cv2.GaussianBlur(Z, (0, 0), .7), on


def lay(ch, tier, part, earless, cover, mask_, rgb, rough, keep):
    """Draws the coat over the skin pictures where `cover` (a small picture 0..1) says so. Returns its height in micrometres or None"""
    S = rgb.shape[0]
    if kind(ch) == "bird":  # between the feathers of the face the drawn ones are seen at tier 1 too
        tier = max(tier, 2)
    s = min(S, 2048 if tier == 1 else 4096)  # below real hairs a rough picture is enough
    col, Z, _ = drawn(ch, tier, part, s, earless)
    if s != S:
        col = cv2.resize(col, (S, S), interpolation=cv2.INTER_LINEAR)
    a = cv2.resize(np.float32(cover), (S, S), interpolation=cv2.INTER_LINEAR) * mask_
    a = np.where(a > .01, step(.01, .28, a), 0).astype(np.float32) if tier > 1 else a  # no pink skin between drawn hairs
    if part == "body" and ch.values["fantasy.skin_area"] == "all" and float(cover[np.float32(cover) > .02].mean() if (cover > .02).any() else 0) > .8:  # the pads: dark leather instead of human palms and soles
        k = cv2.resize(np.float32(1 - step(.30, .85, np.float32(cover))), (S, S), interpolation=cv2.INTER_LINEAR) * mask_ * .88
        for y in range(0, S, 512):
            q = k[y:y + 512, :, None]
            rgb[y:y + 512] = np.uint8(rgb[y:y + 512] * (1 - q) + np.float32([62, 51, 47]) * q + .5)
        del k
    dim = .66 if tier == 1 else 1.0
    if tier == 1:  # under real hairs lies only their shade
        col = cv2.GaussianBlur(col, (0, 0), S / 420)
    for y in range(0, S, 512):
        k = a[y:y + 512, :, None]
        rgb[y:y + 512] = np.uint8(rgb[y:y + 512] * (1 - k) + col[y:y + 512] * dim * k + .5)
        rough[y:y + 512] = np.uint8(rough[y:y + 512] * (1 - k[..., 0]) + 200 * k[..., 0])
        keep[y:y + 512] *= 1 - .85 * k[..., 0]
    if tier == 1:
        return None
    return (cv2.resize(Z, (S, S), interpolation=cv2.INTER_LINEAR) if s != S else Z) * a


# ---------------------------------------------------------------- tier 1: hairs
def _bone(n, name):
    b = model.base()
    return sp.csr_matrix((np.ones(n, np.float32), (np.arange(n), np.full(n, b.deform_names.index(name)))), shape=(n, len(b.deform_names)))


def strands(ch, scene, budget=1.0):
    """The coat of head and body as hairs. Returns how many"""
    from ..hair import build as BL
    from ..hair import facial as FC
    from ..hair import kernels as K

    kd, body, total = lengths(ch), BL.body(ch), 0
    near = lambda L, k: k * (1 - .70 * step(6, 18, L))  # 1: fine short hair of the face, looked at from a hand's width; 0: fewer, thicker hairs on the body and in the ruff, where locks must show
    um = lambda k: kd["um"] * (1 + 1.5 * (1 - k))
    per = lambda L, k: np.clip((3.8 * near(L, k) + 1.0 * (1 - near(L, k))) / (np.clip(L, .5, 15) * .1 * um(near(L, k)) * 1e-4), 26, np.where(k > .5, 1100 - 910 * step(5, 17, L), 110)) * budget
    for part in ("head", "body") if kind(ch) != "bird" else ("head",):  # a bird has fine bristles between the small feathers of the face
        rng = ch.rng("fur", part)
        q = coat(ch, part, per, rng, scene.hidden)
        if not len(q["L"]):
            continue
        if not len(q["L"]):
            continue
        if kind(ch) == "bird":
            q["L"] = np.minimum(q["L"] * .55, .0055)
        tri, w, L = q["tri"], q["w"], q["L"]
        p = np.einsum("nk,nkd->nd", w, ch.shape.V.astype(np.float64)[tri])
        n = geom.normalize(np.einsum("nk,nkd->nd", w, body.N[tri]))
        if part == "head":
            p, n, _ = FC.skin(ch).closest(p)
        guard = rng.random(len(L)) < .07 * q["head"]  # some stand out of the coat: longer, twice as thick, darker or paler. They make fur of a smooth surface
        L = L * (1 + .35 * guard)
        q["rgb"] = q["rgb"] * np.exp(guard * (.45 * rng.normal(size=len(L)) - .45))[:, None]
        P, R = _hairs(ch, p, n, q["d"], L, um(near(L * 1000, q["head"])) * (1 + 1.1 * guard), rng, kd["lift"] * np.interp(L * 1000, [2, 12, 40], [.75, 1, 1.05]) + (flare(q["X"]) + 26 * mane(ch) * step(.020, .040, L) if part == "head" else 0), points=7 if part == "body" else 9)
        w_ = np.nonzero(q["mane"] > .3)[0]
        if len(w_):
            if kd["mane"] > 0:
                P[w_] = _fall(p[w_], n[w_], L[w_], P.shape[1], rng, step(6, 9, q["X"][w_, 2]) * step(166, 169, q["X"][w_, 1]))
            else:  # a brush
                up = geom.normalize(n[w_] + .10 * rng.normal(size=(len(w_), 3)) + [0, .12, 0])
                P[w_] = p[w_][:, None] + up[:, None] * (L[w_][:, None] * np.linspace(0, 1, P.shape[1]))[..., None]
        long = np.nonzero(L > .009)[0]
        if len(long):
            Q = P[long].copy()
            K.push_out(Q, np.full(len(long), .0006), *body.grids, 1, 2)
            P[long] = Q
        _add(scene, "fur_" + part, P, R, FC.body_weights(dict(tri=tri, bary=w)), (tri, w), q["rgb"], q["tip"], rng)
        total += len(P)
    return total


def _sheet(G, n, rng, weight):
    """n points on a grid of points (rows from root to tip): place, along, across, and the coordinates q (0 root .. 1 tip) and u (-1 .. 1)"""
    a, c = G.shape[:2]
    dq, du = np.gradient(G, axis=0), np.gradient(G, axis=1)
    mid = lambda M: .25 * (M[:-1, :-1] + M[1:, :-1] + M[:-1, 1:] + M[1:, 1:])
    Q, U = np.meshgrid(np.linspace(0, 1, a), np.linspace(-1, 1, c), indexing="ij")
    A = np.linalg.norm(np.cross(mid(dq), mid(du)), axis=-1) * weight(mid(Q), mid(U))
    k = rng.choice(A.size, n, p=A.ravel() / A.sum())
    i, j = np.divmod(k, c - 1)
    f, g = rng.random(n)[:, None], rng.random(n)[:, None]
    get = lambda M: (M[i, j] * (1 - f) + M[i + 1, j] * f) * (1 - g) + (M[i, j + 1] * (1 - f) + M[i + 1, j + 1] * f) * g
    return get(G), geom.normalize(get(dq)), geom.normalize(get(du)), get(Q[..., None])[:, 0], get(U[..., None])[:, 0]


INSIDE = {"bat": .6, "bear": .38, "horse": .34, "pig": .40, "rhino": .45, "mouse": .40, "goat": .24, "deer": .10, "ape": .5}  # how dark the hair inside the ear is


def ear_plan(ch):
    """What the hair of beast ears looks like: name, lengths, colours (pale, own, dark)"""
    from . import paint

    v = ch.values
    name = _named(v["animal_ears.style"])
    bald = not kind(ch) and v["animal_ears.style"] in ("pig", "rhino")  # naked skin, not hair, covers them
    own = linear(v["animal_ears.color"]) if v["animal_ears.color"] else None if kind(ch) else paint.coat(ch)
    if bald:
        from .skin import colours

        own = .5 * np.array(own if v["animal_ears.color"] else colours(ch, "none")[0], float) + .5 * np.array(colours(ch, "none")[0], float)
        three = tuple(own * k for k in ((1.06, 1.0, .98), (.96, .90, .88), (.74, .64, .62)))
    else:
        three = shades(ch, own)
    return name, lengths(ch, name), three


def ear_hairs(ch, scene, budget=1.0):
    from . import parts

    if ch.values["animal_ears.style"] not in KINDS:
        return 0
    name, kd, three = ear_plan(ch)
    k = 1.6 ** float(ch.values["animal_ears.size"]) * parts._scale(ch)
    pieces, total = parts.ears(ch, 1), 0
    furred = kind(ch) is not None
    P_, R_, C_, T_ = [], [], [], []
    rng = ch.rng("fur", "ears")
    for side in range(2):
        out_, in_ = (pieces[2 * side + i][0].reshape(35, 29, 3).astype(np.float64) for i in (0, 1))
        away = geom.normalize((out_ - in_).reshape(-1, 3).mean(0))
        for G, inside in ((out_, False), (in_, True)):
            def put(n, weight, length, lift, lean, shade, um, tip=.15, clump=.5):
                p, up, across, q, u = _sheet(G, int(n * budget * k ** 2), rng, weight)
                nn = geom.normalize(np.cross(up, across))
                nn *= np.sign((nn @ away).mean()) * (-1 if inside else 1)
                a, c = lean(q, u)
                L = np.maximum(length(q, u), .4) * .001 * k * rng.uniform(.65, 1.12, len(q))
                P, R = _hairs(ch, p, nn, up * a[:, None] + across * c[:, None], L, np.full(len(q), float(um)), rng, np.broadcast_to(lift(q, u), len(q)), clump=clump, points=7)
                P_.append(P), R_.append(R)
                d = np.clip(shade(q, u) + .16 * rng.normal(size=len(q)) * .6, 0, 1)
                C_.append(_ramp(d, three)), T_.append(np.full(len(q), tip))
            rim = lambda q, u: step(.55, .95, np.abs(u))
            if not inside:
                d = {"wolf": lambda q, u: .74 + .22 * rim(q, u) + .1 * q, "fox": lambda q, u: .60 + .40 * step(.10, .30, q), "bat": lambda q, u: .75 + 0 * q}.get(name, lambda q, u: .56 + .20 * step(.6, 1, q))
                put(17000, lambda q, u: 1 + .8 * rim(q, u), lambda q, u: kd["brow"] * (1.25 - .45 * q) + (kd["scalp"] * (.85 if furred else 1.9) - kd["brow"]) * step(.34, .0, q), lambda q, u: 22.0 + 0 * q, lambda q, u: (np.ones_like(q), .40 * u), d, kd["um"], .25)
            else:
                pale = INSIDE.get(name, .06)
                put(7000, lambda q, u: .45 + rim(q, u), lambda q, u: 2.8 + 0 * q, lambda q, u: 26.0 + 0 * q, lambda q, u: (np.ones_like(q), .3 * u), lambda q, u: pale + .34 + .2 * rim(q, u), kd["um"] * .7, 0, .2)
                # long pale hairs that stand at the front rim and at the foot and hang across the opening
                put(3600, lambda q, u: step(.70, .94, np.abs(u)) * step(.95, .55, q) * step(.0, .10, q) + 1.1 * step(.24, .04, q) + 1e-5, lambda q, u: (kd["cheek"] * 1.15 + 5) * (1 - .55 * q) * (1 + .30 * step(.25, 0, q)), lambda q, u: 44.0 - 14 * q,
                    lambda q, u: (.85 + 0 * q, -.62 * np.sign(u) * step(.1, .6, np.abs(u))), lambda q, u: pale + .12 * rng.random(len(q)), kd["um"] * 1.05, 0, .82)
                put(5200, lambda q, u: step(.88, .99, np.abs(u)) + 1e-5, lambda q, u: kd["brow"] * .90 + 0 * q, lambda q, u: 30.0 + 0 * q, lambda q, u: (.60 + 0 * q, .80 * np.sign(u)), lambda q, u: .52 + .3 * (name in ("wolf", "fox")) + 0 * q, kd["um"], .3, .4)
            if name == "cat" and furred and ch.values["fur.length"] > .3:
                put(420, lambda q, u: step(.90, .97, q) + 1e-6, lambda q, u: 30.0 + 0 * q, lambda q, u: 8.0 + 0 * q, lambda q, u: (np.ones_like(q), -.25 * u), lambda q, u: 1.0 + 0 * q, 95, 0, .9)
    P, R, C, T = (np.concatenate(a) for a in (P_, R_, C_, T_))
    _add(scene, "fur_ears", P, R, _bone(len(P), "head"), None, C, T, rng)
    return len(P)


WHISKERS = [(1.30 + .30 * c + .10 * (r % 2), 155.55 - .36 * r, 14.4 - .16 * c, .42 + .145 * c, r) for r in range(4) for c in range(5) if not (r == 3 and c > 3)] + [(3.3 + .3 * i, 163.0 + .12 * i, 13.2, .55, 9) for i in range(3)]


def whiskers(ch, scene):
    from ..hair import build as BL
    from ..hair import facial as FC

    kn = kind(ch)
    far = KINDS[kn]["whiskers"] if kn else 0
    if not far:
        return 0
    b, rng = model.base(), ch.rng("fur", "whiskers")
    fs = b.faces_of("head")
    T = np.concatenate([b.F[fs][:, [0, 1, 2]], b.F[fs][:, [0, 2, 3]]])
    mid = b.V[T].mean(1) * 100
    spots, L, row = [], [], []
    for s in (1, -1):
        for x, y, z, l, r in WHISKERS:
            spots.append((s * (x + .05 * rng.normal()), y + .05 * rng.normal(), z)), L.append(l * far * rng.uniform(.8, 1.12)), row.append(r)
    spots, L, row = np.array(spots), np.array(L) * .001 * _size(ch), np.array(row)
    tri = T[cKDTree(mid).query(spots)[1]]
    w = rng.dirichlet((4, 4, 4), len(tri))
    p = np.einsum("nk,nkd->nd", w, ch.shape.V.astype(np.float64)[tri])
    n = geom.normalize(np.einsum("nk,nkd->nd", w, BL.body(ch).N[tri]))
    s = np.sign(spots[:, 0])
    t = np.stack([s * .90, np.where(row > 8, .9, .22 - .20 * row), np.full(len(s), -.30)], 1) + .10 * rng.normal(size=(len(s), 3))
    t = geom.normalize(t - (t * n).sum(1, keepdims=True) * n)
    P = FC.sweep(p - n * .0006, n, t, np.cross(n, t), 0 * L, .10 * rng.normal(size=len(L)), np.radians(40 + 7 * rng.normal(size=len(L))), np.radians(16 + 6 * rng.normal(size=len(L))), L, 14)
    q = np.linspace(0, 1, 14)[None]
    P[..., 1] -= (.16 * L)[:, None] * q ** 2
    R = np.float32((150e-6 if kn == "cat" else 110e-6) * np.interp(q, [0, .3, .8, 1], [1, .85, .32, .10]) * np.ones((len(L), 1)))
    white = kn in ("cat", "rabbit") or shades(ch)[1].mean() < .02
    c = np.full((len(L), 3), (.80, .78, .73) if white else (.020, .016, .014))
    _add(scene, "fur_whiskers", P, R, FC.body_weights(dict(tri=tri, bary=w)), (tri, w), c, np.zeros(len(L)), rng, 1.0)
    return len(L)


def tail_hairs(ch, scene, budget=1.0):
    from . import parts

    v = ch.values
    s = v["tail.style"]
    if s == "none" or parts.TAILS[s]["fur"] <= 0:
        return 0
    _, (P, R, long, style), _ = parts.tail(ch, 1)
    rng = ch.rng("fur", "tail")
    three, dark = tail_plan(ch)
    D = np.linalg.norm(np.diff(P, axis=0), axis=1)
    A = np.r_[0, np.cumsum(D * (R[1:] + R[:-1]) * np.pi)]  # square metres up to every ring
    um = KINDS[_named(s)]["um"] * 1.35
    bushy = long > .02
    n = int(np.clip(A[-1] * (3.4 if bushy else 4.2) / (max(long, .008) * .62 * um * 1e-6), 8000, 90000) * budget)
    x = np.interp(rng.random(n) * A[-1], A, np.arange(len(P)))
    x = np.where(rng.random(n) < .10, len(P) - 1.02 - 3.5 * rng.random(n) ** 2, x)  # a full tip
    i = np.clip(x.astype(int), 0, len(P) - 2)
    f = (x - i)[:, None]
    T, Aa, Bb = parts._frames(P)
    get = lambda M: M[i] * (1 - f) + M[i + 1] * f
    t, a = geom.normalize(get(T)), 2 * np.pi * rng.random(n)
    o = geom.normalize(np.cos(a)[:, None] * get(Aa) + np.sin(a)[:, None] * get(Bb))
    q = x / (len(P) - 1)
    p = get(P) + o * (np.interp(x, np.arange(len(P)), R) * .97)[:, None]
    body = np.sin(np.pi * np.clip(q * .86 + .12, 0, 1)) ** .7 if bushy else np.ones(n)
    L = (long * (.30 + .75 * body) if bushy else np.full(n, max(long, .009))) * rng.uniform(.65, 1.15, n)
    H, R2 = _hairs(ch, p, o, t, L, np.full(n, um), rng, np.full(n, 38.0 if bushy else 20.0), points=9)
    d = dark(q, o[:, 1], noise.fbm(p * 100, .5, 2, seed=5))
    _add(scene, "fur_tail", H, R2, _bone(n, "hips"), None, _ramp(d, three), np.full(n, .30 if s == "wolf" else .12), rng)
    return n


# ---------------------------------------------------------------- tiers 2 to 4: locks on cards
TILES = {1: (8, 12), 2: (8, 12), 3: (6, 10), 4: (4, 8)}  # how many tufts and how many shades lie in the picture


def _lock_picture(cols, S, tier, close=False):
    """Tufts side by side (columns), one row for every shade: colour (S, S, 3) and how solid it is (S, S). A tuft is a handful of thin locks of
    unequal length whose hairs part and end in fine points; roots fade in, so that no edge shows where a card begins."""
    rng, z = np.random.default_rng(3), 3
    SHADES, LOCKS = len(cols), TILES[tier][0]
    w, h = S // LOCKS, S // SHADES
    A, K = np.zeros((h * z, w * LOCKS * z), np.uint8), np.zeros((h * z, w * LOCKS * z), np.uint8)
    locks, hairs, thick = {2: (9, 26, 3.4), 3: (7, 17, 2.6), 4: (5, 9, 2.2)}[tier]
    q = np.linspace(0, 1, 14)
    for c in range(LOCKS):
        sparse = c >= LOCKS // 2  # the second half: loose tufts for the edge of the coat
        x0 = np.linspace(.13, .87, locks) + rng.uniform(-.035, .035, locks)
        for x_ in rng.permutation(x0):
            top = rng.uniform(.62, .97) * (1 - .50 * abs(x_ - .5) ** 1.3 * 2 ** .3)
            to, bow = x_ + .060 * rng.normal() + .10 * (x_ - .5), .045 * rng.normal()
            for _ in range(int(hairs * (.55 if sparse else 1))):
                a = x_ + .055 * rng.normal()
                L = top * rng.uniform(.70, 1.03)
                foot = max(rng.uniform(-.10, .22) + 1.2 * (a - .5) ** 2, 0)
                gather = q ** 1.5 * (.78 + .15 * rng.normal())
                x = a + (to - a) * gather + bow * np.sin(q * 3.0) + .016 * rng.normal() * np.sin(q * 5 + rng.random() * 6) * q
                P = np.stack([(c + np.clip(x, .02, .98)) * w * z, h * z - 1 - (foot + q * max(L - foot, .2)) * h * z], 1)
                tone = int(np.clip(rng.normal(190, 30), 110, 255))
                for j in range(13):
                    i_, k_ = (tuple(int(v * 8) for v in P[j + d]) for d in (0, 1))
                    th = max(int(round((1 - .72 * q[j] ** 1.5) * thick * z * (w / 256 if tier == 2 else 1) ** .5 * .72)), 1)
                    cv2.line(A, i_, k_, 255, th, cv2.LINE_AA, 3), cv2.line(K, i_, k_, tone, th, cv2.LINE_AA, 3)
    A, K = (cv2.resize(a, (w * LOCKS, h), interpolation=cv2.INTER_AREA) for a in (A, K))
    y = np.linspace(1, 0, h)[:, None]
    solid = cv2.GaussianBlur(A.astype(np.float32), (0, 0), 1.2)
    tone = np.where(A > 8, K / np.maximum(A.astype(np.float32), 1), .72)
    tone = np.where(A > 40, tone, cv2.GaussianBlur(np.float32(tone), (0, 0), 2.0))
    shade = (.52 + .56 * tone.clip(0, 1) if close or tier == 2 else .70 + .34 * tone.clip(0, 1)) * np.interp(y, [0, .35, 1], [.80, .97, 1.04]) * (.93 + .07 * solid / 255)
    al1 = np.uint8(A * np.interp(y, [0, .05, .20], [0, .45, 1.0]))
    C, al = np.zeros((S, S, 3), np.uint8), np.zeros((S, S), np.uint8)
    for i in range(SHADES):
        C[S - (i + 1) * h:S - i * h, :w * LOCKS] = np.uint8(np.clip(_to_srgb(np.clip(cols[i][None, None] * shade[..., None], 0, 1)), 0, 1) * 255 + .5)
        al[S - (i + 1) * h:S - i * h, :w * LOCKS] = al1
    return C, al


def cards(ch, scene, tier, close=False):
    """Locks where the coat is long. Returns how many triangles. close: the finest level for engines: twice as many and smaller locks, short ones on muzzle and forehead too"""
    from .. import tiers
    from ..hair import facial as FC

    if kind(ch) == "bird":
        from . import plumage

        return plumage.cards(ch, scene, tier)
    many, rows = (19000, 2) if close else {1: (26000, 3), 2: (8200, 2), 3: (2350, 1), 4: (475, 1)}[tier]
    short = .0062 if close else .0075
    LOCKS, SHADES = TILES[tier]
    b, rng, kd = model.base(), ch.rng("fur cards", tier), lengths(ch)
    got = []
    for part in ("head", "body"):
        per = lambda L, k: (np.clip((L - (3.5 if close else 8)) / (5 if close else 8), 0, 1) * k + .20 * np.clip((L - 16) / 12, 0, 1) * (1 - k)) * (6.5 if close else 3.4)
        got.append(coat(ch, part, per, rng, scene.hidden, soft=1.0))
    q = {k: np.concatenate([g[k] for g in got]) for k in got[0]}
    L = q["L"]
    pick = np.nonzero(L > np.where(q["head"] > .5, short, .014 if tier < 4 else .019))[0]
    if len(pick) < 8:
        return 0
    cloth = [np.asarray(m.V, np.float64) for m in scene.meshes if m.role == "garment"]
    if cloth:  # no lock grows through a shirt: what has cloth lying above its root stays below
        c, V = np.concatenate(cloth), ch.shape.V.astype(np.float64)
        p = np.einsum("nk,nkd->nd", q["w"][pick], V[q["tri"][pick]])
        n = geom.normalize(np.einsum("nk,nkd->nd", q["w"][pick], model.vertex_normals(ch.shape.V, b)[q["tri"][pick]].astype(np.float64)))
        d, i = cKDTree(c).query(p + n * .006, distance_upper_bound={1: .010, 2: .014, 3: .025, 4: .04}[tier], workers=4)
        over = np.isfinite(d)
        over[over] = ((c[i[over]] - p[over]) * n[over]).sum(1) > -.002
        pick = pick[~over]
        if len(pick) < 8:
            return 0
    prob = np.clip(L[pick] / .03, .1, 1) * (.35 + .65 * q["head"][pick])
    if tier == 4:  # few locks: the mane of a lion comes first, it is what makes him one
        prob *= (1 + 9 * mane(ch) * step(.030, .050, L[pick]) * q["head"][pick]) * (1 + 5 * (q["mane"][pick] > .3))
    prob *= (.10 if close else .04) + step(short, .014 if close else .017, L[pick]) + (q["head"][pick] < .5)  # the coat thins out where it gets short: no edge like that of a cap on the forehead
    pick = rng.choice(pick, min(many, len(pick)), replace=False, p=prob / prob.sum())
    q = {k: a[pick] for k, a in q.items()}
    tri, w, n_ = q["tri"], q["w"], len(pick)
    V = ch.shape.V.astype(np.float64)
    p = np.einsum("nk,nkd->nd", w, V[tri])
    n = geom.normalize(np.einsum("nk,nkd->nd", w, model.vertex_normals(ch.shape.V, b)[tri].astype(np.float64)))
    t = q["d"] + .16 * rng.normal(size=(n_, 3))
    t = geom.normalize(t - (t * n).sum(1, keepdims=True) * n)
    if n_ > 40:  # a single lock against the stroke looks like a leaf stuck on the coat: it is combed like those around it
        m = t[cKDTree(p).query(p, 14, workers=2)[1]].mean(1)
        m = geom.normalize(m - (m * n).sum(1, keepdims=True) * n)
        t = np.where(((t * m).sum(1) < .72)[:, None] & (q["mane"][:, None] <= .3), m, t)
    side = np.cross(n, t)
    room = np.sqrt(1.4 / max(n_, 1)) * {1: .6, 2: 1.6, 3: 1.9, 4: 2.4}[tier]  # the wider apart, the wider the lock
    if kd.get("only"):  # long hair at the hooves alone: these few do not have a whole body to cover
        room = min(room, .014)
    L = np.maximum(q["L"] * 1.25, room * .55)
    lion = mane(ch) * step(.036, .055, q["L"])
    if tier == 4:  # few and wide locks: long ones would stand off like the spines of a hedgehog; a mane shall stand off
        most = np.where(q["mane"] > .3, .16, .042 + .075 * lion)  # the hanging mane of a horse is as long as at every other level
        L = most * np.tanh(L / most)
        L = np.maximum(L, lion * (.080 + .034 * rng.random(n_)))
    # a lock lies over hair of another colour: halfway to what it covers, or white cheeks hang over a tawny coat like torn paper
    under = cKDTree(p).query(p + t * (.7 * L)[:, None], workers=2)[1]
    q["rgb"] = np.where((q["mane"] > .3)[:, None], q["rgb"], .5 * q["rgb"] + .5 * q["rgb"][under])
    W = np.clip(L * .62, room * (.30 if close else .45), .06)
    s = np.linspace(0, 1, rows + 1)[None, :, None]
    e = np.radians(kd["lift"] * (.55 if tier < 4 else .42) + (.6 if tier < 4 else .30) * flare(q["X"]) * (q["head"] > .5) + 5 * rng.normal(size=n_) + (24 * lion if tier == 4 else 0))[:, None, None]
    mid = p[:, None] - n[:, None] * .0012 + (t[:, None] * np.cos(e) * s + n[:, None] * (np.sin(e) * s - .22 * s ** 2 * np.sin(e))) * L[:, None, None]
    mid[..., 1] -= (np.clip((L - .012) / .035, 0, 1) * .22 * L)[:, None] * s[..., 0] ** 2
    half = side[:, None] * (W[:, None, None] * .5) * np.interp(s, [0, .5, 1], [.85, 1, .85])
    hang = np.nonzero(q["mane"] > .3)[0]
    if len(hang):
        if kd["mane"] > 0:
            ahead = step(6, 9, q["X"][hang, 2]) * step(166, 169, q["X"][hang, 1])
            long = _fall(p[hang] - n[hang] * .002, n[hang], np.minimum(L[hang], .16), 2 * rows + 1, rng, ahead)[:, ::2]
            mid[hang] = _clear(ch, long, .004 + .006 * rng.random())
            half[hang] = geom.normalize(np.cross(np.gradient(mid[hang], axis=1), n[hang][:, None] + 1e-6)) * (np.minimum(W[hang], .05) * .5)[:, None, None]
        else:  # cards that stand along the neck
            mid[hang] = p[hang][:, None] + n[hang][:, None] * (np.linspace(-.04, 1, rows + 1)[None, :, None] * np.minimum(L[hang], .06)[:, None, None])
            half[hang] = geom.normalize(t[hang] * .2 + np.array([0, -.8, .6]))[:, None] * .016
    X = np.stack([mid - half, mid + half], 2).reshape(-1, 3)
    m = 2 * (rows + 1)
    F = np.concatenate([np.arange(n_)[:, None] * m + [2 * r, 2 * r + 1, 2 * r + 3, 2 * r + 2] for r in range(rows)])
    if close or tier == 2:  # where the coat gets short, the drawn hairs around a lock are darker than it: it takes their tone
        q["rgb"] = q["rgb"] * (.72 + .28 * step(.006, .020, q["L"]))[:, None]
    group, cols = _groups(q["rgb"], None, rng, SHADES)
    if len(cols) < SHADES:
        cols = np.concatenate([cols, np.repeat(cols[-1:], SHADES - len(cols), 0)])
    thin = rng.random(n_) < np.clip(1.15 - (q["L"] - .008) / .014, .10, 1)
    c, pad = rng.integers(0, LOCKS // 2, n_) + LOCKS // 2 * thin, .02
    flip = rng.random(n_) < .5
    x = np.stack([np.where(flip, 1 - pad, pad), np.where(flip, pad, 1 - pad)], 1)  # (n, 2)
    uv = np.stack([np.broadcast_to(((c[:, None] + x) / LOCKS)[:, None], (n_, rows + 1, 2)), np.broadcast_to((group[:, None, None] + pad + (1 - 2 * pad) * np.linspace(0, 1, rows + 1)[None, :, None]) / SHADES, (n_, rows + 1, 2))], -1).reshape(-1, 2)
    S = 4096 if close else {1: 4096, 2: 2048, 3: 1024, 4: 256}[tier]
    uv = uv * [S // LOCKS * LOCKS / S, S // SHADES * SHADES / S]
    C, al = _lock_picture(cols, S, tier, close)
    # tier 4: few wide locks on a coat that is painted: lit like the coat below them, or they look like black shreds on it
    mat = Material("fantasy_coat", "feather", tuple(float(a) for a in q["rgb"].mean(0)), .80 if tier < 4 else .85, params={"alpha_mode": "MASK", "alpha_cutoff": .36, "specular": .2, "sheen": .10, "translucent": .06 if tier < 4 else 0.0})
    mat.maps["base_color"], mat.maps["alpha"] = scene.add_texture("fantasy_coat_color", C), scene.add_texture("fantasy_coat_alpha", al, "data")
    scene.add_material(mat)
    rep = np.repeat(np.arange(n_), m)
    bind = geom.transfer_matrix(np.arange(len(rep)), w[rep], tri[rep], b.nv).astype(np.float32)
    beard = np.clip((q["L"] - .045) / .02, 0, 1) * q["head"] * (q["mane"] < .3) if kd.get("beard") else np.zeros(n_)
    N = geom.normalize(n[:, None] * .9 + t[:, None] * (.30 * s) + beard[:, None, None] * np.array([0, .35, 1.3]))
    N = np.repeat(N, 2, 1).reshape(-1, 3)
    mesh = Mesh("fantasy_coat", "accessory", X.astype(np.float32), F.astype(np.int32), uv.astype(np.float32), F.astype(np.int32), "fantasy_coat", (bind @ b.weights).astype(np.float32).tocsr(), tiers.morph_table(bind), N=N.astype(np.float32), meta={"part": "fantasy", "two_sided": True}, bind=bind)
    scene.add_mesh(mesh)
    return 2 * len(F)


def apply(ch, scene, tier, opts):
    """After clothes and hair, when it is known what they cover"""
    v = ch.values
    if tier == 1:
        k = float(opts.get("fur_budget", 1.0))
        if kind(ch) == "bird":
            scene.meta["fur_triangles"] = int(cards(ch, scene, 1))  # feathers over short down
            k *= .30
        n = strands(ch, scene, k) + whiskers(ch, scene) if kind(ch) else 0
        n += ear_hairs(ch, scene, k) + tail_hairs(ch, scene, k)
        if n:
            scene.meta["fur_hairs"] = int(n)
    elif tier <= 4 and kind(ch):
        scene.meta["fur_triangles"] = int(cards(ch, scene, tier, bool(opts.get("close"))))


def tail_plan(ch):
    """Colours of the tail and how dark it is at places along it (q 0 root .. 1 tip) and round it (o: 1 above .. -1 below)"""
    from . import paint

    v, s = ch.values, ch.values["tail.style"]
    own = linear(v["tail.color"]) if v["tail.color"] else None if kind(ch) else paint.coat(ch)

    def dark(q, o, wobble):
        d = .62 + .26 * o + .22 * wobble
        d = np.where(q > .82 + .06 * wobble, {"fox": 0.0, "wolf": 1.0}.get(s, .8), d)
        if v["fantasy.markings"] in ("tiger", "tabby", "zebra"):
            d = np.maximum(d, step(.1, .5, np.sin(q * 2 * np.pi * 9 + wobble)))
        return np.clip(d, 0, 1)

    return shades(ch, own), dark


def tail_picture(ch, w, h):
    """The skin of a furred tail for tiers 2 to 4: (linear rgb, height in metres), u round it, row 0 is the tip"""
    from . import parts

    d = parts.TAILS[ch.values["tail.style"]]
    three, dark = tail_plan(ch)
    rng = np.random.default_rng(int(ch.rng("fur", "tail picture").integers(1, 9999)))
    S = max(w, h)
    rgb, Z = np.zeros((S, S, 3), np.uint8), np.zeros((S, S), np.float32)
    n = int(26000 * min(w / 256, 1.6))
    q, u = rng.random(n), rng.random(n)
    f = np.float32
    wob = noise.fbm(np.stack([np.cos(u * 6.283) * 2, np.sin(u * 6.283) * 2, q * 30], 1), .5, 2, seed=5)
    c = _ramp(dark(q, np.cos(u * 6.283), wob), three)
    rgb[:h, :w] = np.uint8(_to_srgb(np.clip(c.mean(0) * .4, 0, 1)) * 255)
    L = (9 + 5 * (d["fur"] > 2)) * rng.uniform(.6, 1.1, n) / (d["L"] * 10) * h
    a = .22 * rng.normal(size=n)
    A = np.stack([u * w, (1 - q) * h], 1)
    go = np.stack([a * L, -L], 1)
    z0 = 150 * rng.random(n) + 1
    lim = lambda P: f(np.clip(P, [1, 1], [w - 2, h - 2]))
    _draw(lim(A), lim(A + go * .5), lim(A + go), f(np.full(n, 1.5)), f(z0), f(z0 + 160), f(_to_srgb(np.clip(c * np.exp(.18 * rng.normal(size=n))[:, None], 0, 1)) * 255), rng.random(n) < .12, np.ones(n, np.int32), np.ones((8, 8), np.int32), rgb, Z)
    return geom_linear(cv2.GaussianBlur(rgb[:h, :w], (0, 0), .45).astype(np.float32) / 255), cv2.GaussianBlur(Z[:h, :w], (0, 0), .7) * 1e-6


def ear_pictures(ch, w, h, bare=False):
    """Beast ears for tiers 2 to 4, outside and inside, drawn hair by hair: {cell: (linear rgb, height in metres)}, row 0 is the tip"""
    from . import parts

    name, kd, three = ear_plan(ch)
    S, naked = max(w, h), not kind(ch) and ch.values["animal_ears.style"] in ("pig", "rhino")  # skin with a few pale bristles
    L0 = parts.EARS[name]["L"] * 10  # the height of the ear in millimetres
    rng, out = np.random.default_rng(int(ch.rng("fur", "ear pictures").integers(1, 9999))), {}
    q_, u_ = np.meshgrid(1 - (np.arange(h) + .5) / h, (np.arange(w) + .5) / w * 2 - 1, indexing="ij")
    island = np.ones((8, 8), np.int32)
    for cell in ("ear_out", "ear_in"):
        rgb, Z = np.zeros((S, S, 3), np.uint8), np.zeros((S, S), np.float32)
        if cell == "ear_out":
            d0 = {"wolf": .74 + .22 * step(.55, .95, np.abs(u_)) + .1 * q_, "fox": .60 + .40 * step(.10, .30, q_), "bat": np.full_like(q_, .75)}.get(name, .56 + .20 * step(.6, 1, q_))
            if naked:
                d0 = np.clip(.42 + .30 * noise.fbm(np.stack([u_ * 3, q_ * 4, 0 * q_], -1).astype(np.float32), 1.0, 4, seed=5) + .25 * step(.85, 1, np.abs(u_)), 0, 1)
            rgb[:h, :w] = np.uint8(_to_srgb(np.clip(_ramp(d0.ravel(), three), 0, 1)).reshape(h, w, 3) * 255 * (1 if naked else .55))
            sets = [(int((90 if naked else 14000) * min(w / 256, 1.6)), lambda n: (rng.random(n), rng.uniform(-1, 1, n)), lambda q, u: kd["brow"] * (1.25 - .45 * q) + (kd["scalp"] * .85 - kd["brow"]) * step(.34, .0, q), lambda q, u: .30 * u, lambda q, u: d0[np.clip(((1 - q) * h).astype(int), 0, h - 1), np.clip(((u + 1) * .5 * w).astype(int), 0, w - 1)])]
        else:
            flesh = np.array([.115, .074, .064]) if name not in ("bat", "pig", "rhino", "mouse") else three[1] * .6 if name == "bat" or kind(ch) is None else np.array([.30, .17, .15]) * min(1, .35 + 3 * float(three[1].mean()))
            depth = .16 + .84 * step(.05, .95, q_) * (.35 + .65 * np.abs(u_))  # it is dark down in the ear
            if naked:
                flesh, depth = three[1] * [1.0, .86, .84], .22 + .78 * step(.02, .55, q_)
            rgb[:h, :w] = np.uint8(_to_srgb(np.clip(flesh * depth[..., None], 0, 1)) * 255)
            pale = INSIDE.get(name, .06)
            n = int(5200 * min(w / 256, 1.6))
            sets = [] if bare or naked else [(n // 2, lambda n: (rng.random(n) ** .7, rng.uniform(-1, 1, n)), lambda q, u: 2.6 + 0 * q, lambda q, u: .2 * u, lambda q, u: pale + .62 - .2 * q),
                    (n // 3, lambda n: (rng.beta(1.0, 1.5, n), np.sign(rng.random(n) - .5) * (1 - .20 * rng.random(n) ** 1.6)), lambda q, u: (kd["cheek"] * 1.25 + 3) * (1 - .45 * q), lambda q, u: -.75 * np.sign(u), lambda q, u: pale + .12 * rng.random(len(q))),
                    (n // 7, lambda n: (rng.random(n) ** 3 * .16, rng.uniform(-1, 1, n)), lambda q, u: kd["cheek"] * 1.6 + 3 + 0 * q, lambda q, u: .3 * rng.normal(size=len(q)), lambda q, u: pale + .05 + 0 * q)]
        for k, (n, where, length, lean, shade) in enumerate(sets):
            q, u = where(n)
            L = length(q, u) * rng.uniform(.65, 1.1, n) / L0 * h  # pixels along the ear
            a = lean(q, u) + .16 * rng.normal(size=n)
            A = np.stack([(u + 1) * .5 * w, (1 - q) * h], 1)
            go = np.stack([a * L, -L], 1) * (1 / np.sqrt(1 + a * a))[:, None]
            col = _to_srgb(np.clip(_ramp(np.clip(shade(q, u) + .10 * rng.normal(size=n), 0, 1), three) * np.exp(.20 * rng.normal(size=n))[:, None], 0, 1)) * 255
            z0 = 200.0 * k + 120 * rng.random(n) + 1
            f = np.float32
            keep = lambda P: np.clip(P, [1, 1], [w - 2, h - 2])
            _draw(f(keep(A)), f(keep(A + go * .5 + np.stack([.12 * L * rng.normal(size=n), 0 * L], 1))), f(keep(A + go)), f(np.full(n, max(1.3, .09 / L0 * h))), f(z0), f(z0 + 160), f(col), rng.random(n) < (.25 if k == 0 and cell == "ear_out" else 0), np.ones(n, np.int32), island, rgb, Z)
        c = geom_linear(cv2.GaussianBlur(rgb[:h, :w], (0, 0), .45).astype(np.float32) / 255)
        out[cell] = c, cv2.GaussianBlur(Z[:h, :w], (0, 0), .7) * 1e-6
    return out
