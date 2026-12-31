"""Further eyes on the forehead, as a spider has them: small and black, without lids, whites or iris.

    worn(ch)                          how many of them: 0, 2, 4 or 6
    sockets(ch, p, S, rgb, rough, h)  the skin round each: a dark fold and a low rim, in the picture of the head
    apply(ch, scene, tier, opts)      the domes, mesh and material "fantasy_eyes"; they move with the skin of the forehead
"""
from __future__ import annotations

import functools

import numpy as np

from .. import geom, model
from ..scene import Material

AT = ((1.50, 164.35, .50), (3.95, 164.65, .42), (5.75, 163.0, .32))  # template centimetres on the left side: x, y, radius
MANY = {"none": 0, "two": 2, "four": 4, "six": 6}


def worn(ch):
    return MANY.get(ch.values.get("fantasy.extra_eyes", "none") or "none", 0)


@functools.lru_cache(maxsize=1)
def places():
    """[(point on the template in cm, radius)] for the left side"""
    X = model.base().V.astype(float) * 100
    X = X[(X[:, 2] > 5) & (X[:, 1] > 158)]
    out = []
    for x, y, r in AT:
        w = np.exp(-((X[:, 0] - x) ** 2 + (X[:, 1] - y) ** 2) / .5)
        out.append((np.array([x, y, float((w * X[:, 2]).sum() / w.sum())]), r))
    return out


def sockets(ch, p, S, rgb, rough, h):
    from .skin import K, step, up

    n = worn(ch) // 2
    if not n or p.part != "head":
        return
    d = np.full(p.ax.shape, 9.0, np.float32)
    M = np.stack([p.ax, p.y, p.z], -1)
    for c, r in places()[:n]:
        d = np.minimum(d, np.float32(np.linalg.norm(M - c, axis=-1) / r))
    f = p.fbm(3.0, 61)
    fold = np.float32(np.clip(1.15 * step(1.75, 1.0, d + .22 * f), 0, 1))
    K.stain(np.float32(.50 * np.clip(step(2.9, 1.2, d + .5 * f), 0, 1)), np.array([.070, .050, .056]), rgb)
    K.stain(np.float32(.80 * fold), np.array([.016, .011, .013]), rgb)
    h += up(np.float32(620 * np.exp(-((d - 1.45) / .26) ** 2) - 500 * np.exp(-((d - 1.08) / .13) ** 2) + 90 * f * step(2.6, 1.3, d)), S)
    q = up(fold, S)
    rough[:] = np.uint8(rough * (1 - q) + 92 * q)


def apply(ch, scene, tier, opts):
    from . import parts

    n = worn(ch) // 2
    if not n:
        return
    b, k = model.base(), parts._scale(ch) * .01
    rings, sides = {1: (12, 36), 2: (7, 16), 3: (4, 9), 4: (3, 6)}[tier]
    a = np.radians(np.linspace(104, 9, rings))
    V, N, out = ch.shape.V.astype(float), model.vertex_normals(ch.shape.V, b).astype(float), []
    for c, r in places()[:n]:
        for s in (1, -1):
            T = parts.ground([c * [s, 1, 1]])
            o, d = np.asarray(T @ V)[0], geom.normalize(np.asarray(T @ N))[0]
            r2 = r * k
            up = lambda x: o + d * r2 * (.86 * np.cos(x) - .22)
            P = np.stack([up(x) for x in a])
            piece = list(parts.tube(P, r2 * np.sin(a), sides, "horn"))
            piece[0][-1] = up(0.0)
            out.append((*piece, "skin", T))
    scene.add_material(Material("fantasy_eyes", "horn", (.0055, .0045, .0055), .07, params={"coat": 1.0, "coat_roughness": .03, "specular": .6}))
    scene.add_mesh(parts._mesh(ch, out, "fantasy_eyes", "fantasy_eyes", (1, 1), {"horn": 0}))
