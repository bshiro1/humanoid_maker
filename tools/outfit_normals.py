"""Relief pictures of imported garments: takes out what is not relief.

Some free garments came with panels whose whole normal map leans to one side (baked for other tangents), so that one sleeve or one wing was lit as if it faced elsewhere.
`straighten` subtracts the middle slope of every uv panel; slopes above `steep` are pressed together, so that a painted seam cannot turn into a black line.

    outfit_normals.py --list            garments whose panels lean more than 14 degrees, or are steeper than 45 degrees on a tenth of their area
    outfit_normals.py id id ... [--strength .6]
"""
from __future__ import annotations

import os
import pathlib
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hm import geom  # noqa: E402
from hm.outfit import atlas, library  # noqa: E402


def slopes(nm):
    v = np.asarray(nm)[..., :3].astype(np.float32) / 127.5 - 1
    return v[..., :2] / np.maximum(v[..., 2:], .05)


def panels(it, size):
    """Number of the uv panel per pixel, spread into the empty pixels beside it."""
    R = geom.UVRaster(it.uv, it.uvF, size)
    lab = np.where(R.mask, atlas.islands(it.uv, it.uvF)[R.face_of_tri][np.maximum(R.tri, 0)] + 1, 0).astype(np.int32)
    _, near = cv2.distanceTransformWithLabels((lab == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(near.max() + 1, np.int32)
    lut[near[lab > 0]] = lab[lab > 0]
    return lab, lut[near]


def straighten(it, nm, strength=1.0, steep=1.2):
    s = slopes(nm)
    lab, wide = panels(it, s.shape[0])
    o = np.argsort(lab.ravel(), kind="stable")
    start = np.searchsorted(lab.ravel()[o], np.arange(lab.max() + 2))
    lean = np.zeros((lab.max() + 1, 2), np.float32)
    for k in range(1, len(lean)):
        i = o[start[k]:start[k + 1]]
        if len(i) > 8:
            lean[k] = np.median(s.reshape(-1, 2)[i], axis=0)
    s = (s - lean[wide]) * strength
    a = np.linalg.norm(s, axis=2, keepdims=True)
    s *= np.where(a > 1e-6, np.tanh(a / steep) * steep / np.maximum(a, 1e-6), 1)
    s[wide == 0] = 0
    n = np.concatenate([s, np.ones(s.shape[:2] + (1,), np.float32)], 2)
    return np.clip((n / np.linalg.norm(n, axis=2, keepdims=True) + 1) * 127.5 + .5, 0, 255).astype(np.uint8), lean


def judge(it):
    """(share of the garment on panels that lean, share that is steep)"""
    s = slopes(it.picture("normal"))
    lab, _ = panels(it, s.shape[0])
    on, a = lab > 0, np.linalg.norm(s, axis=2)
    n = lab.max() + 1
    c = np.maximum(np.bincount(lab[on], minlength=n), 1)
    m = np.stack([np.bincount(lab[on], s[..., k][on], n) / c for k in (0, 1)], 1)
    return float((np.linalg.norm(m, axis=1) > .25)[lab[on]].mean()), float((a[on] > 1).mean())


if __name__ == "__main__":
    args = sys.argv[1:]
    k = float(args.pop(args.index("--strength") + 1)) if "--strength" in args else 1.0
    ids = [a for a in args if not a.startswith("--")]
    if "--list" in args:
        for i in library.catalogue():
            if library.item(i).info.get("maps", {}).get("normal"):
                lean, steep = judge(library.item(i))
                if lean > .05 or steep > .1:
                    print(f"{i}: leaning {lean:.0%}, steep {steep:.0%}")
    for i in ids:
        it = library.item(i)
        f = it.folder / it.info["maps"]["normal"]
        new, _ = straighten(it, it.picture("normal"), k)
        tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp{f.suffix}")
        cv2.imwrite(str(tmp), new[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        os.replace(tmp, f)
        print("straightened", i)
