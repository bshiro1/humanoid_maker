"""Fast pictures of garments that were just made, without Blender: region colours, shade, and the seams from the normal map."""
from __future__ import annotations

import cv2
import numpy as np

from .surface import ROOT, geom, library
from hm import softrender as sr
from hm.outfit import fit, paint


def views(it, V, cloth_V, hidden=None, tier=1, size=(330, 560), ortho=None, center=None, dirs=("front", "back", "side"), checks=False, size_tex=1024, lines=False):
    """it: Item, V: skin, cloth_V: garment points on that skin."""
    F, _ = fit.skin()
    if hidden is not None:
        F = F[~hidden[F].all(1)]
    f, uf, rg = it.lod(tier)
    st = {"pattern": "gingham", "pattern_colors": ["#ffffff"]} if checks else {}
    if it.slot in ("gloves", "bracelet"):  # one hand, large, without the trunk behind it
        arm = fit.model.base().V[:, 0] > .33
        F = F[arm[F].all(1)]
        k = cloth_V[f][..., 0].min(1) > 0
        f, uf, rg = f[k], uf[k], rg[k]
        dirs = [{"front": (1, .55, .35), "three_quarter": (1, .55, .35), "back": (-1, -.55, .1), "side": (.25, -.2, 1)}.get(d, d) if isinstance(d, str) else d for d in dirs]
    tex = paint.paint(it, st, size_tex)
    img = tex["base_color"].astype(np.float32) / 255
    n = tex["normal"].astype(np.float32) / 127.5 - 1
    img = np.clip(img * (1 + .9 * n[..., :1] - .5 * n[..., 1:2]), 0, 1)
    img = (img * 255).astype(np.uint8)
    T, _ = geom.triangulate(F)
    a = sr.sheet
    out = []
    lo, hi = cloth_V[np.unique(f)].min(0), cloth_V[np.unique(f)].max(0)
    c = (lo + hi) / 2 if center is None else np.asarray(center, float)
    h = max((hi - lo)[1] * 1.12, (hi - lo)[0] * 1.1 * size[1] / size[0], (hi - lo)[2] * 1.1 * size[1] / size[0]) if ortho is None else ortho
    # one mesh, one texture: skin gets a flat patch of it
    tt, _ = geom.triangulate(f)
    tu, _ = geom.triangulate(uf)
    S = size_tex
    big = np.zeros((S, S + 8, 3), np.uint8)
    big[:, :S] = img
    big[:, S:] = np.array([190, 150, 130], np.uint8)
    uv = it.uv * [S / (S + 8), 1]
    P = np.concatenate([V, cloth_V])
    G = np.concatenate([np.c_[T, T[:, 2]], np.c_[tt, tt[:, 2]] + len(V)])
    U = np.concatenate([uv, [[(S + 4) / (S + 8), .5]]])
    UF = np.concatenate([np.full((len(T), 4), len(uv)), np.c_[tu, tu[:, 2]]])
    for d in dirs:
        w = geom.normalize(np.array(sr.VIEWS[d] if isinstance(d, str) else d, float))
        out.append(sr.render(P, G, c + w * 5, c, size=size, ortho=h, texture=big, uv=U, uv_faces=UF))
    return out


def on_ref(g, **k):
    """Views of a garment on the body it was cut on."""
    it = library.item(g.id) if isinstance(g, object) and hasattr(g, "id") else library.item(g)
    return views(it, it.ref.astype(float), it.V.astype(float), **k)


def save(path, ims, cols):
    s = sr.sheet(ims, cols)
    cv2.imwrite(str(path), s[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    return s.shape
