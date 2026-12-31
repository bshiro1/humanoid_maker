"""Gives an imported thing whose picture is useless (its pieces are only a few pixels wide) plain regions and a new flat layout: python tools/outfit_flat.py helmet_nasal

Faces are sorted by what the old picture shows (dark = trim; close to the colour of the rest, because the light triangles do not follow its edge) and laid out from the front, the side or above, in true size, so that the fabric on them is as fine as on everything else."""
import json
import os
import pathlib
import sys

import numpy as np
from scipy.spatial import cKDTree

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hm import geom  # noqa: E402
from hm.outfit import library  # noqa: E402

WHAT = {"helmet_nasal": dict(dark=42, regions=[dict(name="main", dye=1, fabric="steel", color="#74777b"), dict(name="trim", dye=1, fabric="steel", color="#686b70")])}
SIZE = 1.0  # metres that the whole picture stands for


def flat(id):
    w = WHAT[id]
    it = library.Item(json.loads((library.ITEMS / id / "item.json").read_text(encoding="utf8")))
    im = it.picture("color")
    if im is None:
        return print(id, "is done already")
    V, m, H, W = it.V.astype(np.float64), dict(it.mesh), im.shape[0], im.shape[1]
    q = it.uv[it.uvF].mean(1)
    grey = im[np.clip(((1 - q[:, 1]) * H).astype(int), 0, H - 1), np.clip((q[:, 0] * W).astype(int), 0, W - 1)].astype(float).mean(1)
    dark = (grey < w["dark"]).astype(float)
    mid = V[it.F].mean(1)
    near = cKDTree(mid).query(mid, k=9)[1]
    for _ in range(3):  # single faces do not differ from all around them
        dark = (dark[near].mean(1) > .5).astype(float)
    tree = cKDTree(mid)
    keys, start = {}, 0
    uv = []
    for t in ("", "2", "3", "4"):
        if f"F{t}" not in m:
            continue
        F = geom.as_quads(m[f"F{t}"].astype(np.int64))
        r = dark.astype(np.int64) if t == "" else dark[tree.query(V[F].mean(1))[1]].astype(np.int64)
        n = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]])
        a = np.abs(n).argmax(1)  # seen from the side, from above, from the front
        lo = V.min(0)
        P = V[F] - lo
        U = np.where((a == 0)[:, None, None], P[..., [2, 1]], np.where((a == 1)[:, None, None], P[..., [0, 2]], P[..., [0, 1]])) / SIZE
        U = U + np.stack([.02 + .5 * (r == 1), .02 + .5 * (a == 1)], 1)[:, None]  # trim in the right half, from above in the upper half
        flat_, inv = np.unique(U.reshape(-1, 2).round(6), axis=0, return_inverse=True)
        uv.append(flat_)
        m[f"uvF{t}"], m[f"region{t}"] = (inv.reshape(F.shape) + start).astype(np.int32), r.astype(np.uint8)
        start += len(flat_)
    m["uv"] = np.concatenate(uv).astype(np.float32)
    assert m["uv"].min() >= 0 and m["uv"].max() <= 1, "does not fit into the picture"
    info = dict(it.info) | {"regions": w["regions"], "metres": SIZE, "maps": {}, "crisp": True, "colors": [r["color"] for r in w["regions"]]}
    for name, write in (("mesh.npz", lambda f: np.savez_compressed(f, **m)), ("item.json", lambda f: f.write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf8"))):
        t = it.folder / ("new_" + name)
        write(t)
        os.replace(t, it.folder / name)
    print(id, "faces of trim", int(dark.sum()), "of", len(dark))


if __name__ == "__main__":
    for i in sys.argv[1:]:
        flat(i)
