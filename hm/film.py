"""What a real camera does to a picture after the light has passed the lens. A perfect picture is what gives a render away.

    finish(image, "photo")   uint8 (H, W, 3 or 4) -> the same, developed

Order as in a camera: glow around very bright places, the softness of a good lens, darker corners, sensor noise that is
strongest in the mid-tones and slightly soft, then the light sharpening every camera adds. Same picture in, same picture out.
"""
from __future__ import annotations

import pathlib

import numpy as np

# softness px, glow, corner darkening, noise (standard deviation in 8-bit steps), colour noise, sharpening, size of the grain px, colour strength. Pixels count for a picture 1000 high
LOOKS = {
    "none": None,
    "photo": dict(soft=.50, glow=.030, corners=.07, noise=1.05, colour=.45, sharp=.30, grain=.55, vivid=1.12),
    "film": dict(soft=.62, glow=.060, corners=.13, noise=3.1, colour=.55, sharp=.12, grain=.85, vivid=1.06),  # 35 mm cinema stock
    "phone": dict(soft=.25, glow=.015, corners=.02, noise=1.0, colour=.30, sharp=.75, grain=.45, vivid=1.18),
}


def finish(im, look="photo", seed=1):
    import cv2

    q = LOOKS.get(look)
    if q is None:
        return im
    im = np.asarray(im)
    alpha = im[..., 3:] if im.shape[2] == 4 else None
    x = im[..., :3].astype(np.float32) / 255
    H, W = x.shape[:2]
    k = max(H, W) / 1200 if max(H, W) > 1200 else 1.0
    blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), max(s, .05))
    if q["vivid"] != 1:  # every camera does this; it also gives back what the tone curve takes from bright skin
        x = np.maximum((g := (x @ np.array([.25, .65, .10], np.float32))[..., None]) + (x - g) * q["vivid"], 0)
    if q["glow"]:
        lum = x @ np.array([.25, .65, .10], np.float32)
        hot = x * np.clip((lum - .78) / .22, 0, 1)[..., None]
        x = x + q["glow"] * (.6 * blur(hot, 5 * k) + .8 * blur(hot, 22 * k)) * np.array([1.0, .82, .66], np.float32)  # film and sensor glow is warm
    if q["soft"]:
        x = blur(x, q["soft"] * k)
    if q["corners"]:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r2 = ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / (.25 * (W * W + H * H))
        x *= (1 - q["corners"] * r2 ** 1.3)[..., None]
    if q["noise"]:
        r = np.random.default_rng([seed, H, W])
        n = lambda c: blur(r.standard_normal((H, W, c), np.float32).squeeze(), q["grain"] * k)
        g, c = n(1), n(3)
        g, c = g / g.std(), c / c.std()
        lum = np.clip(x.mean(2), 0, 1)
        amount = (.35 + 1.5 * np.sqrt(lum) * (1 - .75 * lum))[..., None]
        x = x + amount * (q["noise"] * g[..., None] + q["noise"] * q["colour"] * c) / 255
    if q["sharp"]:
        x = x + q["sharp"] * (x - blur(x, 1.1 * k))
    out = (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)
    return out if alpha is None else np.concatenate([out, alpha], 2)


def develop(path, look="photo"):
    """The same for a saved picture, in place."""
    from PIL import Image

    if LOOKS.get(look) is None:
        return
    p = pathlib.Path(path)
    with Image.open(p) as i:
        a = np.asarray(i.convert("RGBA" if "A" in i.getbands() else "RGB"))
    Image.fromarray(finish(a, look, sum(map(ord, p.name)))).save(p)
