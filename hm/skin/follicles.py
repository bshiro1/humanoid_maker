"""Hair under the skin: the blue-grey shadow of a shaved beard or scalp, and the follicles themselves as fine dots.

The places come from the hair module (its root points and densities), so a dot sits exactly where a hair would grow.
"""
from __future__ import annotations

import functools

import cv2
import numpy as np

from .. import geom, model
from ..noise import fbm
from . import draw, pigment


@functools.lru_cache(maxsize=4)
def _raster(size):
    b = model.base()
    f = b.faces_of("head")
    return geom.UVRaster(b.uv, b.uv_faces[f], size), b.F[f]


@functools.lru_cache(maxsize=2)
def _roots(name):
    """Texture places (y down) of all root points of a region; points next to a seam of the unwrapped face are left out."""
    from ..hair import field

    b = model.base()
    f = b.faces_of("head")
    uv = np.full((b.nv, 2), np.nan)
    uv[b.F[f].ravel()] = b.uv[b.uv_faces[f].ravel()]
    p = field.pool(name)
    q = uv[p.tri]
    ok = np.isfinite(q).all((1, 2)) & (np.ptp(np.nan_to_num(q), axis=1).max(1) < .04)
    s = np.einsum("nk,nkd->nd", p.bary, np.nan_to_num(q))
    s[:, 1] = 1 - s[:, 1]
    return p, s, ok


@functools.lru_cache(maxsize=1)
def _melanin_table():
    m = np.geomspace(.004, .5, 60)
    return m, np.array([pigment.rgb(x, .012) @ [.25, .65, .10] for x in m])


def apply(ch, cv):
    """After the pigments, before `colour`."""
    if cv.part != "head":
        return
    try:
        from .. import hair
        from ..hair import masks, options
    except ImportError:
        return
    soft = hair.skin_masks(ch)
    tone = hair.shade(ch, all=True)
    lum = lambda c: float(np.dot(c, [.25, .65, .10]))
    m, _, _ = _tone(ch)
    skin = lum(pigment.rgb(m, .012))
    R, F = _raster(cv.C)
    so = options.scalp(ch)
    cut = 1.0 if so is None else float(np.clip(1.35 - np.max(so[1].get("len", 9)) / 1.6, .34, 1))  # long hair hides its scalp, but not at the parting: bare and clean it was a bright orange band there
    M, L = _melanin_table()
    px = cv.A["J"].reshape(-1, 4)[cv.A.mask.ravel()][::997]
    px = float(np.median(np.hypot(px[:, 0], px[:, 2]))) / cv.size  # millimetres per pixel
    ls = cv.lip_s if getattr(cv, "lip_s", None) is not None else cv.A["lip_s"]
    bare = 1 - np.clip((ls + .9) / 1.1, 0, 1)
    for zone, k, size, per in (("beard", 1.0, .058, 88.0), ("scalp", cut, .046, 80.0)):
        c = np.asarray(tone[zone], float)
        dark = float(np.clip(1 - lum(c) / max(skin, 1e-4), 0, 1)) ** 2.0  # fair hair on fair skin does not show
        D = R.interpolate(soft[zone].astype(np.float32), F)
        D = np.where(cv.A.mask, D, 0)
        if zone == "beard":  # soft edges, and nothing grows on the red of the lips
            q = 2.4 / (px * cv.size / cv.C)
            D = cv2.GaussianBlur(np.maximum(D, 0), (0, 0), q) * bare
        if D.max() < .02 or dark < .03:
            continue
        # thins out over one or two centimetres and unevenly, as growth does: a shadow with an even tone and an edge looks painted
        P = cv.A["P"] * 1000
        n = fbm(P, 1 / 7, 3, seed=cv.seed % 9973 + 61) / .33 + .7 * fbm(P, 1 / 2.4, 2, seed=cv.seed % 9973 + 62) / .33
        top = max(float(np.percentile(D[D > .02], 90)), .05)  # full strength where the growth is densest, whatever its density
        cv.glaze(np.clip(top * (np.maximum(D, 0) / top) ** 1.9 * (1 + .26 * n) * k * dark, 0, 1), (.685, .722, .785))
        if px > .11:  # single follicles are smaller than a pixel here
            continue
        p, uv, ok = _roots(zone)
        rho = masks.skin_masks(ch, (p.tri, p.bary))[zone]
        i = np.nonzero(ok & (p.rank < rho * k * per / p.per_cm2))[0]
        if not len(i):
            continue
        r = ch.rng("follicles", zone)
        rad = size * np.exp(.22 * r.standard_normal(len(i)))
        seen = np.minimum(1, rad / (.62 * px)) ** 2  # a dot thinner than a pixel becomes a paler pixel
        rad = np.maximum(rad, .62 * px)
        want = float(np.interp(-lum(c) * 1.25, -L, M))
        val = np.stack([6.0 * r.random(len(i)), np.ones(len(i)), np.log(max(want / m, 1.05)) * seen * r.uniform(.45, 1.0, len(i)), np.zeros(len(i)), np.zeros(len(i))], 1)
        draw.spots(cv.h, cv.M, cv.B, cv.A["J"], cv.mask, uv[i], rad, r.uniform(1, 1.3, len(i)), r.uniform(0, 3.14, len(i)), np.full(len(i), .1), np.maximum(rad * .8, .03), r.random((len(i), 4)), val, max(want, m * 1.05))


def _tone(ch):
    from .paint import tone

    return tone(ch)
