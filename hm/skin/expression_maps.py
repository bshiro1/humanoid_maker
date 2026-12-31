"""Folds that come and go with the expression, for game engines.

Pictures made with Blender draw the wrinkles of the expression of the moment. A game changes the face every frame, so the exporter
can ask for two more textures of the head (option `wrinkle_maps`):

    wrinkle_normal   the head's normal map with every expression fold at full depth
    wrinkle_mask     where which folds live: red = raised brows, green = frown and nose, blue = smile and squint, alpha = mouth and chin

A material blends  normal = lerp(normal, wrinkle_normal, saturate(dot(wrinkle_mask, weights)))  with the four weights computed from
the blend shapes in play as DRIVERS says (once with the Left, once with the Right names; the left half of the face has u > 0.5).
"""
from __future__ import annotations

import cv2
import numpy as np

from . import wrinkles
from .canvas import _normals, up
from .draw import Lines, grooves

GROUPS = {"r": ("forehead",), "g": ("frown", "nose"), "b": ("crow", "undereye", "smile", "wing", "cheek", "corner"), "a": ("marionette", "lips", "chin")}
DRIVERS = {  # channel -> {blend shape without Left or Right: share}
    "r": {"browInnerUp": .75, "browOuterUp": .9},
    "g": {"browDown": 1.0, "noseSneer": .8},
    "b": {"mouthSmile": .8, "cheekSquint": .7, "eyeSquint": .7, "mouthDimple": .4, "mouthStretch": .3},
    "a": {"mouthPucker": .9, "mouthFrown": 1.0, "mouthShrugLower": .9, "mouthPress": .4, "mouthFunnel": .3},
}


def _height(ch, cv, size, D):
    """Relief of all lines of the head in micrometres for the strengths D."""
    J, mask = cv.A["J"], cv.mask if size == cv.size else cv.A.mask
    fine, wide = wrinkles.head_lines(ch, {k: v for k, v in D.items() if k != "red"})  # the furrows of the lips are always there
    G, B = np.zeros((size, size), np.float32), np.zeros((size, size), np.float32)
    grooves(G, B, J, mask, *fine.arrays(), 1.2)
    h = .26 * B * (1 - G / (G + B + 1)) - G
    if isinstance(wide, Lines) and len(wide):
        g, b = np.zeros((cv.C, cv.C), np.float32), np.zeros((cv.C, cv.C), np.float32)
        grooves(g, b, J, cv.A.mask, *wide.arrays(), 1.9)
        h += up(cv.A.fill(-g + .45 * b * (1 - g / (g + b + 1))), size)
    return h


def maps(ch, cv, mask_size=1024):
    """(normal map, RGBA mask), both uint8, for a finished Canvas of the head."""
    names = {n for d in wrinkles.DRIVES.values() for n in d}
    still, full, now = wrinkles.strengths(ch, {}), wrinkles.strengths(ch, dict.fromkeys(names, 1.0)), wrinkles.strengths(ch)
    h = cv.h + _height(ch, cv, cv.size, full) - _height(ch, cv, cv.size, now)
    nrm = np.zeros((cv.size, cv.size, 3), np.uint8)
    _normals(h.astype(np.float32), cv.A["J"], cv.mask, nrm)
    nrm[~cv.mask] = (128, 128, 255)
    out = np.zeros((mask_size, mask_size, 4), np.uint8)
    base = _height(ch, cv, cv.C, still)
    for i, c in enumerate("rgba"):
        d = np.abs(_height(ch, cv, cv.C, {k: (full if k in GROUPS[c] else still)[k] for k in still}) - base)
        d = cv2.dilate(np.clip(d / 18, 0, 1).astype(np.float32), np.ones((3, 3), np.uint8), iterations=max(cv.C // 512, 1))
        out[..., i] = (np.clip(up(cv2.GaussianBlur(d, (0, 0), cv.C / 190), mask_size) * 1.5, 0, 1) * 255 + .5).astype(np.uint8)
    return cv.fill(nrm), out


def weights(expression):
    """The four weights per side, to test a shader against: {"r": (left, right), ...}"""
    out = {}
    for c, d in DRIVERS.items():
        out[c] = tuple(float(np.clip(sum(w * max(expression.get(n, 0), expression.get(n + s, 0)) for n, w in d.items()), 0, 1)) for s in ("Left", "Right"))
    return out
