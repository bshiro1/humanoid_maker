"""Takes lettering, badges and maker's marks out of garment pictures. Run it again after an import of one of these garments.

python tools/outfit_clean.py [ids ...]
Places are given as shares of the item's own picture: (left, top, right, bottom, how). how: "fill" from the edge inwards,
("copy", dx, dy) = cloth from another place, ("paint", x, y) = one colour, taken from there, "red" / "dark" = only red / black strokes become white,
"white" = what is white takes the nearest other colour, in the picture and in its mask (a strip of lining, background at a seam).
"""
import os
import pathlib
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

ITEMS = pathlib.Path(__file__).resolve().parents[1] / "data" / "outfit" / "items"
CLEAN = {
    "skirt_tiered": [(0, 0, 1, 1, "white")],
    "tshirt_rock": [(.060, .600, .385, .770, ("copy", 0, .165)), (.665, .560, .865, .680, ("copy", 0, .125))],
    "longsleeve_blue": [(.545, .505, .825, .745, ("copy", -.42, .06))],
    "triathlon_suit": [(.505, .235, .555, .290, "fill")],
    "helmet_timetrial": [(.115, .436, .605, .486, ("paint", .35, .66)), (.115, .820, .605, .864, ("paint", .35, .66))],
    "helmet_riding": [(.485, .462, .545, .520, "fill")],
    "electric_guitar": [(.525, .462, .690, .512, "fill")],
    "sunglasses_sport": [(.40, .33, .53, .44, "dark"), (.61, .44, .74, .55, "dark"), (.415, .735, .550, .780, "fill")],
    "sneakers_canvas_worn": [(.822, .222, .884, .282, "fill"), (.894, .222, .954, .282, "fill")],
    "tennis_racket": [(0, 0, 1, .60, "red"), (.60, 0, 1, 1, "red"), (.095, .755, .200, .925, "fill"), (.235, .785, .310, .885, "fill"), (.518, .755, .622, .925, "fill"), (.655, .785, .728, .885, "fill")],
    "umbrella": [(.465, .32, .525, .46, ("paint", .45, .39)), (.365, .47, .425, .62, ("paint", .34, .54)), (.42, .86, .55, .945, ("paint", .48, .84)), (.81, .865, .945, .945, ("paint", .87, .84))],
    "uniform_jacket": [(.535, .035, .612, .100, "fill"), (.742, .035, .815, .100, "fill")],
}


def save(im, f):
    t = f.with_name(f.stem + ".tmp" + f.suffix)
    Image.fromarray(im).save(t, quality=93, subsampling=0)
    os.replace(t, f)


def clean(i):
    f = ITEMS / i / "color.jpg"
    im = np.asarray(Image.open(f).convert("RGB")).copy()
    n = ITEMS / i / "normal.jpg"
    nm = np.asarray(Image.open(n).convert("RGB")).copy() if n.exists() else None
    h, w = im.shape[:2]
    for x0, y0, x1, y1, how in CLEAN[i]:
        a, b, c, d = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
        q = im[b:d, a:c].astype(np.float32)
        if how == "white":
            m = cv2.dilate((q.min(-1) > 200).astype(np.uint8), np.ones((7, 7))) > 0
            for g in ("mask.png", ""):
                x = np.asarray(Image.open(ITEMS / i / g)) if g and (ITEMS / i / g).exists() else None if g else im
                if x is None:
                    continue
                M = np.zeros((h, w), np.uint8)
                M[b:d, a:c] = m
                M = cv2.resize(M, x.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
                x = x[tuple(distance_transform_edt(M, return_distances=False, return_indices=True))]
                if g:
                    t = ITEMS / i / "mask.tmp.png"
                    Image.fromarray(x).save(t, optimize=True)
                    os.replace(t, ITEMS / i / g)
                else:
                    im = x
            continue
        if how == "dark":
            m = (q.max(-1) < 215) & (q.max(-1) - q.min(-1) < 40)
            q[cv2.dilate(m.astype(np.uint8), np.ones((7, 7))) > 0] = np.percentile(q.reshape(-1, 3), 90, axis=0)
            im[b:d, a:c] = q
            continue
        if how == "red":
            m = (q[..., 0] > 110) & (q[..., 1] < q[..., 0] * .62) & (q[..., 2] < q[..., 0] * .62) & (np.abs(q[..., 1] - q[..., 2]) < 40)
            m = cv2.dilate(m.astype(np.uint8), np.ones((5, 5))) > 0
            q[m] = (252, 252, 240)
            im[b:d, a:c] = q
            continue
        if how == "fill":  # smooth run from the frame of the box, with the grain of its frame
            m = np.zeros((h, w), np.uint8)
            m[b:d, a:c] = 255
            p = max(d - b, c - a) // 2 + 8
            A, B, C, D = max(a - p, 0), max(b - p, 0), min(c + p, w), min(d + p, h)
            s = max(1, (c - a) // 96)
            sm = cv2.inpaint(cv2.resize(im[B:D, A:C], None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA), cv2.resize(m[B:D, A:C], None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_NEAREST), 3, cv2.INPAINT_TELEA)
            sm = cv2.resize(sm, (C - A, D - B), interpolation=cv2.INTER_CUBIC)[b - B:d - B, a - A:c - A].astype(np.float32)
            med = np.median(np.concatenate([im[b - 3 if b > 3 else b:b + 1, a:c].reshape(-1, 3), im[d - 1:d + 3, a:c].reshape(-1, 3)]), 0)
            new = np.where(np.abs(sm - med).max(-1, keepdims=True) < 60, sm, med) + np.random.default_rng(1).normal(0, 1.2, sm.shape[:2] + (1,))
        elif how[0] == "paint":
            u, v = int(how[1] * w), int(how[2] * h)
            new = np.broadcast_to(np.median(im[v - 6:v + 7, u - 6:u + 7].reshape(-1, 3), 0), q.shape).astype(np.float32)
        elif isinstance(how, tuple):
            e, g = int(how[1] * w), int(how[2] * h)
            new = im[b + g:d + g, a + e:c + e].astype(np.float32)
        k = np.minimum.outer(np.minimum(np.arange(d - b), np.arange(d - b)[::-1]), np.full(c - a, 1e9))
        k = np.minimum(k, np.minimum(np.arange(c - a), np.arange(c - a)[::-1])[None])
        k = np.clip(k / max(3, .06 * min(d - b, c - a)), 0, 1)[..., None]
        im[b:d, a:c] = np.clip(q * (1 - k) + new * k, 0, 255)
        if nm is not None and nm.shape[:2] == (h, w):
            z = nm[b:d, a:c].astype(np.float32)
            flat = nm[b + int(how[2] * h):d + int(how[2] * h), a + int(how[1] * w):c + int(how[1] * w)].astype(np.float32) if how[0] == "copy" else np.array([128, 128, 255], np.float32)
            nm[b:d, a:c] = np.clip(z * (1 - k) + flat * k, 0, 255)
    save(im, f)
    if nm is not None:
        save(nm, n)


if __name__ == "__main__":
    for i in sys.argv[1:] or CLEAN:
        if (ITEMS / i / "color.jpg").exists():
            clean(i)
            print(i, "cleaned", flush=True)
