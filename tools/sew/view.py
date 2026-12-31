"""Fast pictures of a garment on the body it was made on, without Blender."""
from __future__ import annotations

import numpy as np

from hm import geom, softrender as sr

VIEW = {"front": (0, 0, 1), "back": (0, 0, -1), "left": (1, 0, 0), "right": (-1, 0, 0), "q": (.65, .12, .8), "qb": (-.6, .15, -.8), "ql": (-.65, .12, .8), "top": (0, 1, .25)}


def shot(who, X, F, view="front", center=None, tall=1.0, size=(430, 560), color=(.42, .47, .55), face_color=None, body=True, two=(.30, .28, .28), rays=24):
    T, src = geom.triangulate(F)
    N = geom.vertex_normals(X, T)
    S = geom.Surface(np.concatenate([X, who.V]), np.concatenate([T, geom.triangulate(who.F)[0] + len(X)]))
    d = np.array(VIEW[view] if isinstance(view, str) else view, float)
    d /= np.linalg.norm(d)
    ao = np.where((N @ d)[:, None] > 0, S.ambient_occlusion(X, N, rays, .12, .002)[:, None], S.ambient_occlusion(X, -N, rays, .12, .002)[:, None])
    base = np.tile(np.asarray(color, float), (len(X), 1))
    if face_color is not None:  # colours of the faces around every point
        c, k = np.zeros((len(X), 3)), np.zeros(len(X))
        for i in range(F.shape[1]):
            np.add.at(c, F[:, i], face_color), np.add.at(k, F[:, i], 1)
        base = c / np.maximum(k, 1)[:, None]
    vc = base * (.25 + .75 * ao)
    V, FF, C = X, np.c_[T, T[:, 2]], vc
    if body:
        BT, _ = geom.triangulate(who.F)
        bao = S.ambient_occlusion(who.V[who.ids], who.N[who.ids], 12, .12, .002)
        bc = np.tile([.47, .30, .235], (len(who.V), 1))
        bc[who.ids] *= (.3 + .7 * bao)[:, None]
        V, FF, C = np.concatenate([X, who.V]), np.concatenate([FF, np.c_[BT, BT[:, 2]] + len(X)]), np.concatenate([vc, bc])
    c = np.array([0, .62 * who.H, 0]) if center is None else np.asarray(center, float)
    NN = geom.vertex_normals(V, FF)
    return sr.render(V, FF, c + d * 5, c, size=size, ortho=tall, vertex_color=C, normals=NN)


def sheet(who, X, F, path, views=("front", "q", "left", "back"), cols=None, **kw):
    import cv2

    ims = []
    for v in views:
        v = v if isinstance(v, dict) else {"view": v}
        k = kw | v
        name = str(k.pop("name", k["view"]))
        ims.append(sr.label(shot(who, X, F, **k), name))
    im = sr.sheet(ims, cols or len(ims))
    cv2.imwrite(str(path), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    return path
