"""Quick pictures of clothes on several bodies, without Blender. usage: dress.py out.jpg item[+item...] [item...] [--bodies a,b] [--view front]"""
import argparse
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import cv2  # noqa: E402

from hm import geom, model, softrender as sr  # noqa: E402
from hm.character import Character  # noqa: E402
from hm.outfit import fit, library  # noqa: E402

BODIES = {"woman": {"identity.sex": 0, "body.bmi": 21}, "man": {"identity.sex": 1, "body.bmi": 24}, "heavy_woman": {"identity.sex": 0, "body.bmi": 36}, "strong_man": {"identity.sex": 1, "body.bmi": 29, "body.muscle": 1},
          "heavy_man": {"identity.sex": 1, "body.bmi": 38}, "thin_woman": {"identity.sex": 0, "body.bmi": 16.5, "body.height": 182}, "template": None}


def picture(ch, placed, hidden, view="front", size=(300, 600), zoom=None, center=None):
    V = ch.shape.V.astype(float)
    F, _ = fit.skin()
    F = F[~hidden[F].all(1)]
    T, _ = geom.triangulate(F)
    Vs, Fs, cols = [V], [np.c_[T, T[:, 2]]], [np.tile([.47, .30, .235], (len(T), 1))]
    k = len(V)
    for p in placed:
        f, uf, _ = p.item.lod(1)
        if p.hidden is not None:
            keep = ~p.hidden[f].all(1)
            f, uf = f[keep], uf[keep]
        t, _ = geom.triangulate(f)
        tu, _ = geom.triangulate(uf)
        tex = p.item.picture("color")
        c = (p.item.uv[tu].mean(1) if tex is not None else None)
        if tex is not None:
            im = cv2.resize(tex[..., :3], (512, 512), interpolation=cv2.INTER_AREA)
            col = sr.sample(im, c)
        else:
            h = p.item.info.get("colors", ["#888888"])[0]
            col = np.tile([(int(h[i:i + 2], 16) / 255) ** 2.2 for i in (1, 3, 5)], (len(t), 1))
        Vs.append(p.V), Fs.append(np.c_[t, t[:, 2]] + k), cols.append(col)
        k += len(p.V)
    X, G, C = np.concatenate(Vs), np.concatenate(Fs), np.concatenate(cols)
    h = V[:, 1].max()
    c = np.array([0, h / 2, 0]) if center is None else np.array(center, float)
    d = geom.normalize(np.array(sr.VIEWS[view], float))
    return sr.render(X, G, c + d * 5, c, size=size, ortho=zoom or h * 1.08, face_color=C)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out"), a.add_argument("sets", nargs="+")
    a.add_argument("--bodies", default="woman,man,heavy_woman,strong_man"), a.add_argument("--views", default="three_quarter")
    a.add_argument("--zoom", type=float), a.add_argument("--center", type=lambda s: [float(x) for x in s.split(",")]), a.add_argument("--size", default="300x600"), a.add_argument("--fit", type=float, default=0)
    o = a.parse_args()
    chs = {n: Character({"params": BODIES[n] or {}}) for n in o.bodies.split(",")}
    if "template" in chs:
        chs["template"]._cache["shape"] = None
    ims = []
    for s in o.sets:
        for n, ch in chs.items():
            t = time.time()
            placed = fit.dress(ch, [(library.item(i), {"fit": o.fit}) for i in s.split("+")])
            t1 = time.time()
            V = ch.shape.V.astype(np.float64)
            N = geom.vertex_normals(V, fit.skin()[0])
            hidden = fit.hide(placed, V, N)
            S = geom.Surface(V, fit.skin()[0])
            for p in placed:
                sd = S.signed_distance(p.V)[0]
                print(f"{n:12s} {p.item.id:22s} fit {t1 - t:.2f}s hide {time.time() - t1:.2f}s inside skin {int((sd < 0).sum())}/{len(sd)} deepest {sd.min() * 1000:.1f} mm, hidden points {0 if p.hidden is None else int(p.hidden.sum())}")
            for v in o.views.split(","):
                im = picture(ch, placed, hidden, v, tuple(int(x) for x in o.size.split("x")), o.zoom, o.center)
                ims.append(sr.label(im, f"{n} {s}"[:44]))
    out = sr.sheet(ims, len(chs) * len(o.views.split(",")))
    cv2.imwrite(o.out, out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
