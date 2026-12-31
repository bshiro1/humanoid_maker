"""Moulded panels for the sci-fi boots: shin plate, side plates, toe cap, heel cup, ribs where the ankle bends, a rubber sole.

The shape of the boots came without any detail and with a blotchy grey photograph that made them look like felt. Everything here is drawn from the place on the boot, not in the
picture, so it follows the leg and is the same on both feet:  python tools/outfit_panels.py"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hm.outfit import library, paint  # noqa: E402
from tools.outfit_kit import normal_picture, slopes  # noqa: E402

SIZE = 2048
MAIN, DARK, TRIM = "#8b9098", "#1c1e22", "#c9ccd0"
step = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


def box(s, y, cs, cy, w, h, r):
    """Metres inside (+) or outside (-) a rounded box"""
    a, b = np.abs(s - cs) - w + r, np.abs(y - cy) - h + r
    return r - np.hypot(np.maximum(a, 0), np.maximum(b, 0)) - np.minimum(np.maximum(a, b), 0)


def panels(P, N):
    """Place on the boot -> (height in metres, share of dark rubber, share of trim, how much light a groove swallows)"""
    x, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]
    cx, cz = .168 - .04 * np.clip(y - .15, 0, .25), -.050 + .02 * np.clip(y - .15, 0, .25)
    turn = np.arctan2(x - cx, z - cz)
    s, shaft = turn * .055, step(.118, .132, y)
    raised = lambda d, h, bevel=.0024: h * step(-bevel, bevel * .3, d)
    groove = lambda d, w=.0013: np.exp(-(d / w) ** 2)
    H, dark, trim, deep = np.zeros_like(y), np.zeros_like(y), np.zeros_like(y), np.zeros_like(y)

    # the shaft: a long shin plate, a plate on each side, ribs behind
    for cs, cy, w, h, up in ((0, .240, .030, .092, .0016), (.079, .235, .026, .080, .0011), (-.079, .235, .026, .080, .0011)):
        d = box(s, y, cs, cy, w * (1 + .35 * (y - .15)), h, .012)
        H += shaft * raised(d, up)
        deep += shaft * .55 * groove(d + .0022)
    d = box(s, y, 0, .300, .017, .008, .004)  # a small light bar on the shin
    trim = np.maximum(trim, shaft * step(-.0004, .0004, d))
    H -= shaft * raised(d, .0008, .0010)
    behind = shaft * step(2.25, 2.36, np.abs(turn)) * step(.338, .332, y)
    ribs = .5 + .5 * np.cos(2 * np.pi * y / .0085)
    H += behind * .0011 * ribs
    dark = np.maximum(dark, behind)
    deep += behind * .45 * (1 - ribs)
    cuff = step(.3425, .3435, y)
    H += .0012 * step(.3425, .3465, y)
    dark = np.maximum(dark, cuff)

    # the ankle bends: ribs all the way round
    ankle = step(.0855, .0865, y - .16 * np.clip(z + .02, 0, .1)) * step(.1275, .1265, y - .10 * np.clip(z + .02, 0, .1))
    ribs = .5 + .5 * np.cos(2 * np.pi * (y - .13 * np.clip(z + .02, 0, .1)) / .0078)
    H = H * (1 - ankle) + ankle * (.0012 * ribs - .0006)
    dark, trim, deep = np.maximum(dark, ankle), trim * (1 - ankle), deep * (1 - ankle) + ankle * .5 * (1 - ribs)

    # the foot: sole, toe cap, heel cup, a plate on the instep
    foot = 1 - np.maximum(ankle, step(.110, .118, y))
    edge = .0195 + .013 * step(.105, .166, z) + .004 * step(-.07, -.112, z)
    sole = step(edge + .0004, edge - .0004, y)
    toe = z - (.098 - .35 * (y - .02))
    heel = -.052 - .25 * (y - .02) - z
    upper = foot * (1 - sole)
    H += upper * (raised(toe, .0013) + raised(heel, .0013))
    deep += upper * .6 * (groove(toe + .0022) + groove(heel + .0022))
    d = box(x - (.172 + .10 * (z - .03)), z, 0, .040, .023, .034, .010)
    top = upper * step(.35, .6, N[..., 1])
    H += top * raised(d, .0011)
    deep += top * .5 * groove(d + .0022)
    line = upper * step(.0008, 0, np.abs(y - edge - .0052) - .0013)
    trim, H = np.maximum(trim, line), H - .0005 * line
    tread = .5 + .5 * np.cos(2 * np.pi * np.where(np.abs(N[..., 0]) >= .8 * np.abs(N[..., 2]), z, x) / .0105)  # across the toe and the heel, along the sides
    H = H * (1 - sole) + sole * (.0014 + .0012 * step(.35, .65, tread) * step(.012, .009, y))
    dark, trim = np.maximum(dark, sole), trim * (1 - np.maximum(dark, sole))
    deep += sole * .4 * step(.6, .3, tread) * step(.012, .009, y) + .6 * groove(y - edge, .0010) * (1 - sole)
    return H, dark, trim, np.clip(deep, 0, .85)


def main():
    it = library.item("boots_scifi")
    S = paint.Sheet(it, SIZE)
    H, dark, trim, deep = (a.astype(np.float32) for a in panels(S.P.astype(np.float64), S.N.astype(np.float64)))
    f = it.folder
    normal_picture(slopes(H, S.texel, S.mask), S.mask, f / "normal.jpg")
    rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
    main_ = np.clip(1 - dark - trim, 0, 1)
    C = main_[..., None] * rgb(MAIN) + dark[..., None] * rgb(DARK) + trim[..., None] * rgb(TRIM)
    grow = lambda a: a if S.mask.all() else _spread(a, S.mask)
    cv2.imwrite(str(f / "color.jpg"), grow(C)[..., ::-1].clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 93])
    M = grow(np.stack([main_, dark, trim], -1) * 255)
    cv2.imwrite(str(f / "mask.png"), cv2.resize(M, (1024, 1024), interpolation=cv2.INTER_AREA)[..., ::-1].clip(0, 255).astype(np.uint8))
    cv2.imwrite(str(f / "ao.png"), cv2.resize(grow((1 - deep)[..., None] * 255), (1024, 1024), interpolation=cv2.INTER_AREA).clip(0, 255).astype(np.uint8))
    # rubber where most of a face is dark
    z = dict(np.load(f / "mesh.npz"))
    for k, uvF in ((k, z["uv" + k.replace("region", "F")]) for k in ("region", "region2", "region3", "region4")):
        c = z["uv"][uvF].mean(1)
        px = np.clip((c * [1, -1] + [0, 1]) * SIZE, 0, SIZE - 1).astype(int)
        z[k] = (dark[px[:, 1], px[:, 0]] > .5).astype(np.uint8)
    np.savez_compressed(f / "mesh.npz", **z)
    d = json.loads((f / "item.json").read_text(encoding="utf8"))
    d["maps"] = {"color": "color.jpg", "mask": "mask.png", "normal": "normal.jpg", "ao": "ao.png"}
    d["colors"] = [MAIN, DARK, TRIM]
    d["regions"] = [{"name": "main", "fabric": "plastic"}, {"name": "rubber", "fabric": "rubber", "dye": 2}]
    d["changes"] = "refitted to a new body, new uv layout, new levels of detail, split from a larger set, all pictures drawn anew"
    (f / "item.json").write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf8")


def _spread(a, mask, n=12):
    """Colours carried a little over the edge of every piece"""
    from hm import geom

    return geom.dilate(a.astype(np.float32), mask, n)


if __name__ == "__main__":
    main()
