"""Builds data/fantasy/plates.npz: where the scales (and tufts of fur) of beasts sit on the skin.

A set of points spread evenly over the whole body, small ones around eyes, lips and fingers, large ones on the back, relaxed until they lie like real
scales, each with the direction it grows in. For every spot of the two skin pictures the file also names the twelve plates around it, so painting
them later takes no search. Run: python tools/build_fantasy.py   (about a minute, everything made here, no outside data)
"""
import json
import os
import pathlib
import sys

import numpy as np
from scipy.spatial import cKDTree

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hm import geom, room  # noqa: E402
from hm.fantasy.sculpt import EYE, step  # noqa: E402
from hm.skin.atlas import atlas  # noqa: E402

GRID, NEAR = 512, 12


def radius(P, N, hand):
    """Half the size of a plate in centimetres"""
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
    eye = np.linalg.norm(P * [0, 1, 1] + np.c_[x, 0 * x, 0 * x] - EYE, axis=1)
    lip = np.linalg.norm((P - [0, 153.4, 14.6]) / [2.6, 1.0, 2.0], axis=1)
    nose = np.linalg.norm(P - [0, 157, 15.5], axis=1)
    bump = lambda c, s: np.exp(-(((np.c_[x, y, z] - c) / s) ** 2).sum(1))
    head = .085 + .10 * step(1.2, 5.0, eye) * step(1.0, 3.4, lip) * step(.8, 5.0, nose)  # grains round eyes, lips and nose
    head += .15 * bump([3.0, 165.6, 12.0], [3.6, 1.1, 4]) + .12 * bump([5.9, 158.4, 9.5], [1.6, 1.3, 3]) + .13 * bump([5.6, 150.6, 6.5], [1.8, 1.5, 5]) + .10 * step(166, 171, y) + .09 * step(6, -4, z)  # plates on brow, cheekbone, jaw line and crown
    spine = np.exp(-(x / 4.0) ** 2) * step(.1, -.6, N[:, 2])
    body = .40 + .22 * spine + .12 * step(.2, -.8, N[:, 2]) + .16 * step(.3, .9, N[:, 2]) * (x < 14) * step(138, 126, y) + .12 * bump([17.5, 139.5, 0], [4.5, 4, 6])
    limb = step(17, 26, x) * (y > 85)
    body = body - .06 * limb - .06 * step(60, 20, y)
    body = np.where(hand > 0, np.minimum(body, .42 - .20 * hand), body)
    body -= .16 * step(22, 7, y)
    body -= .14 * bump([19.5, 128, 0], [3.5, 5, 5]) * (body > .3)  # soft skin in the armpit
    k = step(141, 150, y)
    return np.where(y > 141, head * k + (1 - k) * np.maximum(body - .1, .24), body)


def direction(P, N):
    """Where the tips point: back from the nose on the head, down on the body, along the limbs"""
    nose = np.array([0, 156.5, 16.0])
    away = geom.normalize(P - nose) + [0, 0, -.8]
    down = np.tile([0, -1.0, -.12], (len(P), 1)) + np.c_[np.sign(P[:, 0]) * step(15, 24, np.abs(P[:, 0])) * (P[:, 1] > 80), 0 * P[:, 0], 0 * P[:, 0]]
    k = step(143, 150, P[:, 1])[:, None]
    d = k * geom.normalize(away) + (1 - k) * geom.normalize(down)
    d -= N * (d * N).sum(1)[:, None]
    return geom.normalize(d)


def spread(Q, r, rng, rounds=14):
    """Points among Q about 1.7 r apart, relaxed"""
    order = rng.permutation(len(Q))
    tree = cKDTree(Q)
    free = np.ones(len(Q), bool)
    pick = []
    for i in order:
        if free[i]:
            pick.append(i)
            free[tree.query_ball_point(Q[i], r[i] * 1.62)] = False
    pick = np.array(pick)
    for _ in range(rounds):
        c, rc = Q[pick], r[pick]
        d, j = cKDTree(c).query(Q, k=6, workers=4)
        w = j[np.arange(len(Q)), np.argmin(d / rc[j], 1)]
        n = np.maximum(np.bincount(w, minlength=len(c)), 1)[:, None]
        m = np.stack([np.bincount(w, Q[:, a], len(c)) for a in range(3)], 1) / n
        pick = np.unique(tree.query(m, workers=4)[1])
    return pick


def main():
    room.wait(4)
    rng = np.random.default_rng(5)
    texels = {}
    for part in ("head", "body"):
        A = atlas(part, 1024)
        N = A["N"]
        texels[part] = (A["P"].reshape(-1, 3) * 100.0, geom.normalize(N.reshape(-1, 3)), (A["r_hand"] + A["r_foot"] * .6).ravel().clip(0, 1), A.mask.ravel())
    out = {}
    from hm.fantasy.skin import earless_shift

    texels["earless"] = (texels["head"][0] + earless_shift(atlas("head", 1024)).reshape(-1, 3), *texels["head"][1:])
    clouds = {}
    for front in ("head", "earless"):
        pair = [texels[front], texels["body"]]
        P, N, H = (np.concatenate([q[i][q[3]] for q in pair]) for i in range(3))
        keep = np.concatenate([rng.random(int(pair[0][3].sum())) < .5, np.ones(int(pair[1][3].sum()), bool)])
        P, N, H = P[keep], N[keep], H[keep]
        if front == "earless":  # the skin that is drawn flat looks sideways
            e = np.linalg.norm((np.abs(P) - [7.6, 157.4, 3.6]) / [3, 4.2, 3.4], axis=1) < 1
            N[e] = [1, 0, .1] * np.sign(P[e][:, :1]) + [[0, 0, 0]]
            N[e] /= np.linalg.norm(N[e], axis=1)[:, None]
        clouds[front] = P, N, H, radius(P, N, H)
    for name, zoom, front in (("fine", 1.0, "head"), ("large", 1.55, "head"), ("fine_earless", 1.0, "earless"), ("large_earless", 1.55, "earless")):
        P, N, H, r = clouds[front]
        i = spread(P, r * zoom, rng)
        C, R = P[i], r[i] * zoom
        print(name, len(i), "plates")
        out[name + "_P"], out[name + "_r"] = C.astype(np.float32), R.astype(np.float32)
        out[name + "_N"], out[name + "_d"] = N[i].astype(np.float32), direction(C, N[i]).astype(np.float32)
        tree = cKDTree(C)
        for part in ("head", "body") if front == "head" else ("head",):
            Q = texels[front if part == "head" else part][0].reshape(1024, 1024, 3)[1::2, 1::2].reshape(-1, 3)
            d, j = tree.query(Q, k=26, workers=4)
            o = np.argsort(d / R[j], axis=1)[:, :NEAR]
            out[f"{name}_{part}"] = np.take_along_axis(j, o, 1).astype(np.uint16).reshape(GRID, GRID, NEAR)
    d = ROOT / "data" / "fantasy"
    d.mkdir(exist_ok=True)
    tmp = d / "plates.tmp.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, d / "plates.npz")
    (d / "SOURCES.json").write_text(json.dumps([{"files": ["plates.npz"], "title": "Where scales and tufts of fur sit on the skin", "author": "Humanoid Maker", "licence": "self-made", "url": "", "changes": "computed by tools/build_fantasy.py"}], indent=1), encoding="utf8")
    print("plates.npz", (d / "plates.npz").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
