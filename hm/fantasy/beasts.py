"""Heads of wolves, foxes and great cats on two legs: the whole skull is bent, not only the jaws.

A beast has a low flat crown with the ears at its corners, a forehead that runs back, a bridge as broad as the nose, eyes that look a little to the side,
a mouth that reaches back below the eye. The tables hold places on the human head (template centimetres, left side and middle) and where the same skin
lies on the beast. The nose pad itself is creature.beast_nose(); here it only travels, and changes its outline for cats and foxes.
"""
from __future__ import annotations

import functools

import numpy as np

from .. import model
from . import sculpt as S

HOLD = [(0, 160.0, -8.0), (0, 153.0, -6.5), (5.6, 151.0, 3.0), (6.2, 156.0, -1.0), (0, 146.6, 8.0), (5.0, 146.0, 4.0), (0, 143.0, 7.0), (6.0, 143.0, 0.0), (0, 143.0, -6.0), (0, 153.0, 5.0), (0, 157.5, 5.0), (0, 161.0, 6.0), (0, 150.0, 6.0)]  # throat, neck, the inside of the head

WOLF = dict(nose=(0, .85, 5.1), wide=1.0, low=1.0, eyes=dict(turn=11, tilt=-5, shift=(.22, .25, -.35)), pairs=[
    ((0, 171.6, 2.0), (0, 168.9, .2)), ((0, 170.5, 7.0), (0, 168.2, 4.6)), ((0, 168.5, 11.3), (0, 166.7, 8.3)), ((0, 165.5, 13.0), (0, 164.7, 11.2)), ((0, 169.5, -4.0), (0, 168.0, -4.6)), ((3.2, 166.0, 11.9), (3.3, 165.3, 10.0)), ((4.6, 170.0, 2.0), (5.6, 168.5, .6)), ((4.6, 168.6, 7.0), (5.2, 167.3, 5.0)),
    ((7.3, 166.0, 3.0), (7.7, 165.4, 2.6)), ((7.8, 162.0, 3.0), (8.0, 161.8, 2.4)), ((5.5, 163.0, 11.4), (5.6, 162.9, 10.2)), ((7.2, 158.0, 8.0), (7.4, 157.8, 7.4)), ((6.6, 154.0, 8.0), (6.9, 154.0, 7.4)), ((5.8, 156.5, 11.1), (6.0, 156.6, 10.7)),
    ((0, 162.3, 13.87), (0, 162.35, 13.75)), ((1.5, 162.4, 13.84), (1.5, 162.7, 13.75)), ((0, 161.0, 13.74), (0, 161.45, 15.1)), ((0, 159.6, 14.4), (0, 160.55, 17.3)), ((1.1, 159.4, 13.6), (1.4, 160.2, 16.6)), ((0, 158.6, 15.1), (0, 159.75, 19.4)), ((1.3, 158.6, 14.0), (1.6, 159.35, 18.4)), ((2.2, 158.6, 13.0), (2.45, 158.95, 15.7)),
    ((0, 154.8, 14.7), (0, 155.75, 20.85)), ((0, 154.05, 14.84), (0, 154.95, 20.7)), ((0, 153.4, 14.5), (0, 154.6, 20.2)), ((0, 152.75, 14.76), (0, 154.15, 19.75)),
    ((1.0, 155.1, 14.35), (1.45, 155.85, 20.4)), ((1.1, 154.1, 14.6), (1.5, 154.65, 20.0)), ((1.05, 153.4, 14.35), (1.4, 154.3, 19.5)), ((1.1, 152.8, 14.45), (1.25, 153.85, 19.05)),
    ((1.75, 155.4, 13.85), (2.35, 155.95, 18.9)), ((2.0, 154.1, 14.15), (2.5, 154.15, 18.1)), ((1.9, 153.35, 13.9), (2.3, 153.85, 17.6)), ((1.9, 152.7, 13.95), (2.1, 153.35, 17.3)),
    ((2.6, 155.0, 13.5), (3.15, 155.6, 16.6)), ((2.45, 153.35, 13.2), (3.5, 153.75, 14.6)), ((2.6, 152.5, 13.35), (2.95, 152.9, 15.0)), ((3.3, 156.3, 13.35), (3.7, 156.9, 15.0)), ((3.4, 154.2, 13.25), (4.05, 154.6, 14.0)), ((3.5, 152.5, 12.85), (3.8, 152.6, 13.0)),
    ((4.6, 157.3, 12.6), (4.9, 157.6, 12.7)), ((4.4, 159.0, 12.35), (4.5, 159.1, 12.2)), ((0, 151.4, 14.16), (0, 152.9, 18.85)), ((0, 150.2, 14.24), (0, 151.8, 17.9)), ((0, 149.1, 13.5), (0, 150.75, 16.0)),
    ((1.6, 151.4, 13.87), (1.75, 152.45, 17.2)), ((1.7, 149.7, 13.6), (1.75, 151.1, 15.7)), ((0, 148.2, 11.4), (0, 149.4, 12.8)), ((3.0, 150.2, 12.5), (3.1, 150.9, 13.3)), ((3.4, 148.9, 9.6), (3.4, 149.2, 10.0)), ((4.6, 151.2, 11.0), (4.8, 151.4, 11.0))])

CAT = dict(nose=(0, .35, 1.95), wide=.80, low=.62, eyes=dict(turn=7, tilt=6, shift=(.34, .10, -.20)), pairs=[
    ((0, 171.6, 2.0), (0, 169.2, .8)), ((0, 170.5, 7.0), (0, 168.7, 5.0)), ((0, 168.5, 11.3), (0, 167.0, 8.9)), ((0, 165.5, 13.0), (0, 164.9, 11.7)), ((0, 169.5, -4.0), (0, 168.0, -4.4)), ((3.2, 166.0, 11.9), (3.5, 165.5, 10.6)), ((4.6, 170.0, 2.0), (5.9, 168.6, 1.2)), ((4.6, 168.6, 7.0), (5.6, 167.4, 5.6)),
    ((7.3, 166.0, 3.0), (7.9, 165.3, 2.8)), ((7.8, 162.0, 3.0), (8.2, 161.8, 2.8)), ((5.5, 163.0, 11.4), (5.9, 162.8, 10.4)), ((7.2, 158.0, 8.0), (7.8, 157.8, 7.8)), ((6.6, 154.0, 8.0), (7.3, 154.0, 7.8)), ((5.8, 156.5, 11.1), (6.4, 156.5, 10.7)),
    ((0, 162.3, 13.87), (0, 162.2, 13.7)), ((1.5, 162.4, 13.84), (1.7, 162.5, 13.6)), ((0, 161.0, 13.74), (0, 161.1, 14.75)), ((0, 159.6, 14.4), (0, 159.9, 16.0)), ((1.1, 159.4, 13.6), (1.6, 159.7, 15.5)), ((0, 158.6, 15.1), (0, 158.95, 16.95)), ((1.3, 158.6, 14.0), (1.75, 158.75, 16.2)), ((2.2, 158.6, 13.0), (2.65, 158.4, 15.3)),
    ((0, 154.8, 14.7), (0, 155.15, 17.35)), ((0, 154.05, 14.84), (0, 154.35, 17.15)), ((0, 153.4, 14.5), (0, 154.05, 16.6)), ((0, 152.75, 14.76), (0, 153.65, 16.5)),
    ((1.0, 155.1, 14.35), (1.35, 155.45, 17.6)), ((1.1, 154.1, 14.6), (1.45, 154.0, 17.2)), ((1.05, 153.4, 14.35), (1.35, 153.6, 16.45)), ((1.1, 152.8, 14.45), (1.15, 153.2, 16.0)),
    ((1.75, 155.4, 13.85), (2.55, 155.7, 16.95)), ((2.0, 154.1, 14.15), (2.65, 153.75, 16.35)), ((1.9, 153.35, 13.9), (2.45, 153.25, 15.6)), ((1.9, 152.7, 13.95), (2.1, 152.7, 15.2)),
    ((2.6, 155.0, 13.5), (3.45, 155.3, 15.75)), ((2.45, 153.35, 13.2), (3.45, 153.05, 14.2)), ((2.6, 152.5, 13.35), (3.0, 152.2, 14.2)), ((3.3, 156.3, 13.35), (3.75, 156.9, 14.85)), ((3.4, 154.2, 13.25), (4.3, 154.3, 13.9)), ((3.5, 152.5, 12.85), (4.0, 152.4, 12.9)),
    ((4.6, 157.3, 12.6), (5.0, 157.4, 12.75)), ((0, 151.4, 14.16), (0, 152.45, 16.0)), ((0, 150.2, 14.24), (0, 151.3, 15.6)), ((0, 149.1, 13.5), (0, 150.2, 14.5)),
    ((1.6, 151.4, 13.87), (1.8, 152.2, 15.6)), ((1.7, 149.7, 13.6), (1.75, 150.8, 14.5)), ((0, 148.2, 11.4), (0, 149.0, 12.0)), ((3.0, 150.2, 12.5), (3.2, 150.7, 12.9)), ((3.4, 148.9, 9.6), (3.6, 149.1, 9.8)), ((4.6, 151.2, 11.0), (5.1, 151.4, 11.0))])


def _wolf():
    """The table above with more bite: the jaws longer and slimmer, set off from the cheeks, the corner of the mouth far back below the eye, eyes that look out to the sides"""
    own = {(2.45, 153.35, 13.2): (3.1, 153.75, 13.55), (3.4, 154.2, 13.25): (3.75, 154.6, 12.95), (3.3, 156.3, 13.35): (2.95, 156.9, 14.7), (3.5, 152.5, 12.85): (3.25, 152.75, 12.4), (3.0, 150.2, 12.5): (2.35, 151.45, 12.9), (4.6, 151.2, 11.0): (4.1, 151.9, 10.5),
           (4.6, 157.3, 12.6): (4.6, 157.7, 12.35), (3.4, 148.9, 9.6): (3.2, 149.7, 9.6), (0, 148.2, 11.4): (0, 149.9, 12.4), (0, 162.3, 13.87): (0, 162.5, 13.55), (1.5, 162.4, 13.84): (1.6, 162.75, 13.45)}
    own |= {(0, 171.6, 2.0): (0, 168.4, .4), (0, 170.5, 7.0): (0, 167.5, 4.6), (0, 168.5, 11.3): (0, 165.7, 8.0), (0, 165.5, 13.0): (0, 164.2, 10.9), (0, 169.5, -4.0): (0, 167.0, -4.4), (3.2, 166.0, 11.9): (3.4, 164.6, 9.7), (4.6, 170.0, 2.0): (5.7, 166.9, .8), (4.6, 168.6, 7.0): (5.2, 165.8, 5.0),
            (7.2, 158.0, 8.0): (7.9, 157.8, 7.4), (6.6, 154.0, 8.0): (7.2, 154.2, 7.2)}
    out = []
    for a, b in WOLF["pairs"]:
        b = np.array(own.get(a, b), float)
        if a[1] < 162 and a not in own:
            b[0] *= 1 - .24 * S.step(13.4, 16.0, b[2]) * (1 - .55 * S.step(16.5, 20.0, b[2]))  # narrowest behind the pads of the whiskers
            b[2] = 13.0 + max(b[2] - 13.0, 0) * 1.24 if b[2] > 13 else b[2]
        out.append((a, tuple(b)))
    return dict(nose=(0, .80, 7.05), wide=.88, low=.94, eyes=dict(turn=15, tilt=-4, shift=(.42, .28, -.18)), pairs=out)


def _fox():
    """A wolf with a finer, lower and narrower muzzle and a smaller nose"""
    out = []
    for a, b in _wolf()["pairs"]:
        b = np.array(b, float)
        k = S.step(13.2, 17.5, b[2])  # how far out on the muzzle
        if a[1] < 162:
            b[0] *= 1 - .20 * S.step(12.6, 14.5, b[2]) - .10 * k
            b[1] = 155.3 + (b[1] - 155.3) * (1 - .20 * k) - .15 * k
            b[2] -= .55 * k
        elif a[1] > 163:
            b[2] -= .25
        out.append((a, tuple(b)))
    return dict(nose=(0, .10, 6.25), wide=.68, low=.80, eyes=dict(turn=15, tilt=2, shift=(.22, .15, -.15)), pairs=out)


def _cat():
    """Fuller cheeks, a longer muzzle than a house cat (lions and panthers are the model), corners of the mouth that turn up"""
    own = {(2.45, 153.35, 13.2): (3.35, 153.55, 13.9), (1.9, 153.35, 13.9): (2.40, 153.30, 15.5), (0, 171.6, 2.0): (0, 168.9, .8), (0, 170.5, 7.0): (0, 168.1, 5.0), (0, 168.5, 11.3): (0, 166.2, 8.7), (0, 165.5, 13.0): (0, 164.5, 11.5), (0, 169.5, -4.0): (0, 167.2, -4.4), (3.2, 166.0, 11.9): (3.5, 164.9, 10.4),
           (4.6, 170.0, 2.0): (6.0, 167.4, 1.2), (4.6, 168.6, 7.0): (5.7, 166.6, 5.6), (7.2, 158.0, 8.0): (8.3, 157.6, 7.6), (6.6, 154.0, 8.0): (7.7, 154.0, 7.4), (5.8, 156.5, 11.1): (6.5, 156.5, 10.4)}
    out = []
    for a, b in CAT["pairs"]:
        b = np.array(own.get(a, b), float)
        if a[1] < 162 and b[2] > 13.5:
            b[2] = 13.5 + (b[2] - 13.5) * 1.22
        out.append((a, tuple(b)))
    return CAT | dict(nose=(0, .40, 2.62), pairs=out)


def _bull():
    """Bulls and cows: a long deep face that comes down and forward, a broad flat brow, eyes on the sides, a square muzzle as wide as the brow with the nostrils at its corners"""
    top = {(0, 171.6, 2.0): (0, 172.2, 3.0), (0, 170.5, 7.0): (0, 171.0, 7.0), (0, 168.5, 11.3): (0, 168.6, 10.7), (0, 165.5, 13.0): (0, 165.4, 12.9), (0, 169.5, -4.0): (0, 169.8, -4.0), (3.2, 166.0, 11.9): (3.9, 166.1, 11.7), (4.6, 170.0, 2.0): (5.5, 170.4, 2.4),
           (4.6, 168.6, 7.0): (5.5, 168.7, 6.9), (7.3, 166.0, 3.0): (7.8, 166.0, 2.8), (7.8, 162.0, 3.0): (8.1, 161.7, 2.5), (5.5, 163.0, 11.4): (6.5, 163.0, 10.4), (7.2, 158.0, 8.0): (7.2, 157.4, 7.2), (6.6, 154.0, 8.0): (6.4, 153.2, 7.4), (5.8, 156.5, 11.1): (5.7, 156.0, 10.9)}
    out = []
    for a, b in WOLF["pairs"]:
        if a in top:
            out.append((a, top[a]))
            continue
        x, y, z = a
        m = float(np.clip((b[2] - z) / 6.15, 0, 1))  # how far out on the muzzle
        if y < 152.0:
            m = min(1.0, m * 1.45)  # the chin goes along
        elif y < 157.0 and x > 2.3:
            m = min(1.0, m * 1.7 + .10)  # so do the corners of the mouth: it is short
        yy = y - (3.1 * m + (155.0 - y) * .22 * m if y < 157.5 else 2.7 * m)
        broad = x * (1 + (1.05 if y < 157.5 else .85) * m ** .6) + (.35 * m if x else 0)
        out.append((a, (broad, yy, z + 6.3 * m - .30 * (x / 2.5) ** 2 * m)))
    return dict(nose=(0, -2.75, 5.75), wide=2.75, low=2.35, tall=1.30, eyes=dict(turn=19, tilt=-7, shift=(.75, .18, -.35)), pairs=out)


def _table(kind):
    from . import heads

    if kind in heads.HEADS:
        return heads.table(kind, WOLF["pairs"])
    return _bull() if kind == "bull" else _cat() if kind == "cat" else _fox() if kind == "fox" else _wolf()


@functools.lru_cache(maxsize=None)
def bend(kind):
    """(nv, 3) centimetres"""
    from scipy.interpolate import RBFInterpolator
    from scipy.spatial.transform import Rotation

    from .creature import _NOSE

    t, b = _table(kind), model.base()
    X, _, inside, head = S._points()
    mid = np.array([0, 156.95, 15.4])
    pairs = [(tuple(p), tuple(p)) for p in HOLD] + list(t["pairs"])
    front = [(a, q) for a, q in t["pairs"] if 152.4 < a[1] < 154.9 and a[2] > 13.8 and a[0] < 2.1]
    for a, q in front:  # gums and teeth stay behind the lips
        pairs.append(((a[0] * .92, a[1] + (.35 if a[1] > 153.4 else -.35 if a[1] < 153.4 else 0), a[2] - 1.15), (q[0] * .88, q[1] + (.25 if a[1] > 153.4 else -.25 if a[1] < 153.4 else 0), q[2] - (1.75 if kind == "cat" else 2.5))))
    for a, q in _NOSE.values():  # the pad: narrower, and for cats pointed below. beast_nose has moved it from a to q already
        q, a = np.array(q, float), np.array(a, float)
        k = t["low"] + (t["wide"] - t["low"]) * S.step(156.0, 157.9, q[1])
        to = np.array([q[0] * k, mid[1] + (q[1] - mid[1]) * t.get("tall", .5 + .5 * t["wide"]), q[2] + t.get("flat", 0) * (16.25 - q[2])]) + t["nose"]
        pairs.append((tuple(a), tuple(a + to - q)))
    e, eye = t["eyes"], S.EYE
    R = Rotation.from_euler("yz", (e["turn"], e["tilt"]), degrees=True).as_matrix()
    lids = [eye + [np.cos(a) * 1.55, np.sin(a) * 1.35, 1.35 - .12 * np.cos(a)] for a in np.linspace(0, 2 * np.pi, 9)[:-1]] + [eye + [0, 0, -2.0]]
    pairs += [(tuple(p), tuple((p - eye) @ R.T + eye + e["shift"])) for p in lids]
    A, B = (np.array([p[i] for p in pairs], float) for i in (0, 1))
    side, M = np.abs(A[:, 0]) > 1e-6, np.array([-1, 1, 1])
    A, B = np.vstack([A, A[side] * M]), np.vstack([B, B[side] * M])
    near = np.nonzero((X[:, 1] > 140) & (X[:, 1] < 180) & (np.abs(X[:, 0]) < 13))[0]
    D = np.zeros_like(X)
    D[near] = RBFInterpolator(A, B - A, kernel="thin_plate_spline", smoothing=.02, degree=1)(X[near])
    D *= S.step(143.0, 148.0, X[:, 1] + .35 * np.maximum(X[:, 2] - 4, 0))[:, None]
    balls = b.group("left_eye") | b.group("right_eye")
    for s in (1, -1):  # eyeball and lids turn as one piece, so the eye still closes
        q = X * [s, 1, 1] - eye
        w = np.where(balls, 1.0, 1 - S.step(1.5, 2.7 + .035 * max(e["turn"] - 15, 0), np.linalg.norm(q, axis=1)))[:, None]
        to = (q @ R.T + eye + e["shift"]) * [s, 1, 1] - X
        D = np.where((X[:, 0] * s > 0)[:, None], (1 - w) * D + w * to, D)
    # the hollows and folds of a human face are ironed out: beside the nose, over the lids, from the wings of the nose to the mouth
    from . import creature

    q = np.abs(X) * [1, 1, 0] + X * [0, 0, 1]
    e2 = np.minimum(*(np.linalg.norm((X - eye * [s, 1, 1]) * [.92, 1.12, 1], axis=1) for s in (1, -1)))
    free = S.step(1.50, 2.15, e2) * S.step(148.5, 151.5, X[:, 1]) * (1 - S.step(168.0, 171.0, X[:, 1])) * S.step(4.0, 8.0, X[:, 2]) * S.step(.35, .95, creature.seam(X))
    keep = creature.pad(X)
    if t.get("holes"):  # a nose without a pad: only the nostrils stay as they are, wider open
        near = creature.nostril(X)
        keep = np.where(X[:, 1] > 154.9, near * .95, keep)
    if t.get("thin"):  # no human lips: only the line where the mouth closes stays
        free = np.maximum(free, S.step(1.50, 2.15, e2) * S.step(149.5, 152.0, X[:, 1]) * (1 - S.step(156.0, 157.0, X[:, 1])) * S.step(4.0, 8.0, X[:, 2]) * S.step(.10, .42, creature.seam(X)))
    free = free * S.step(1.05, 1.45, keep) * np.where((q[:, 0] < 1.0) & (X[:, 1] < 156) & (t.get("holes") is None), .3, 1)
    Y = creature._iron(X + D, .93 * free, balls | S._points()[1], .012)
    if t.get("dome"):  # the crown runs in one sweep from the brow to the neck: the table pulls it down and would leave a hard corner at the temples
        ears = b.group("ears")
        far = np.linalg.norm((np.abs(X) * [1, 0, 0] + X * [0, 1, 1] - [7.6, 158.0, .3]) / [3.0, 4.6, 3.6], axis=1)
        top = S.step(159.0, 164.0, X[:, 1] + .45 * np.maximum(-X[:, 2], 0)) * S.step(11.8, 8.5, X[:, 2] + .5 * np.maximum(166 - X[:, 1], 0)) * S.step(.9, 1.3, far)
        Y = creature._iron(Y, .985 * top, balls | S._points()[1] | ears, 10 ** -(2.0 + 1.6 * t["dome"]))
    if t.get("holes"):
        M = np.array([-1, 1, 1])
        for s in (1, -1):
            w = (1 - S.step(.85, 1.75, near)) * (X[:, 0] * s > 0) * head
            i = np.nonzero(w > 0)[0]
            c = np.average(Y[i], axis=0, weights=np.maximum(1 - near[i], 1e-3))
            Y[i] += w[i, None] * (Y[i] - c) * (np.array(t["holes"]) - 1) + w[i, None] * np.array([s * t.get("aside", 0), 0, -.5 * t.get("aside", 0)])
    return Y - X
