"""Light for the page: a photographed surrounding with soft boxes in it, and one lamp or sun that throws shadows.

Built from the same rigs as the pictures (hm/quick.py), so a character looks alike in the studio page and in a film picture."""
from __future__ import annotations

import functools
import math

import numpy as np

from .. import registry

HDRI = registry.ROOT / "data" / "hdri"
W, H = 1024, 512
SOFT = .42  # this share of the main lamp comes from the soft box in the surrounding, the rest throws shadows
# photo, its strength, how far it is turned, background, lamps: (x, y, z) from the face in metres, size, watts, colour; the first one is the main lamp
RIGS = {
    "studio": ("brown_photostudio_02", .34, 60, ("#3a3d42", "#17181b"), [(-.95, .75, 1.35, .75, 21, (1, .965, .92)), (1.5, .15, .9, 1.3, 5, (.9, .95, 1)), (1.05, .95, -1.25, .55, 26, (1, .98, .95)), (-1.2, .4, -1.2, .5, 9, (.85, .92, 1))], 1.0),
    "beauty": ("studio_small_09", .35, 0, ("#8d8a88", "#55524f"), [(0.12, .85, 1.45, 1.0, 24, (1, .98, .96)), (0, -.75, 1.0, .9, 7, (1, .97, .95)), (1.2, .5, -.9, .5, 9, (1, 1, 1)), (-1.2, .5, -.9, .5, 9, (1, 1, 1))], .95),
    "dramatic": (None, .02, 0, ("#15161a", "#060607"), [(-1.5, .5, .45, .45, 34, (1, .93, .84)), (1.1, .7, -1.2, .35, 24, (.72, .84, 1)), (1.0, .10, 1.35, 1.3, 4.2, (.80, .88, 1))], 1.0),
    "outdoor": ("spruit_sunrise", 1.0, 120, None, [], .9),
    "overcast": ("overcast_soil", 1.0, 0, None, [], .85),
    "forest": ("forest_slope", 1.2, 40, None, [], 1.0),
    "night_city": ("shanghai_bund", 1.3, 200, None, [(-1.0, .7, 1.2, .6, 7, (1, .8, .62))], 1.25),
    "flat": (None, 1.0, 0, ("#9a9c9f", "#6e7073"), [], .9),
}
# photographs differ a hundredfold in brightness: mean brightness of the surrounding, the sun against it on a surface that faces it, and how
# bright the surrounding itself is seen behind the person
LEVEL = {"outdoor": (.42, 2.6, 1.0), "overcast": (.62, 1.0, .9), "forest": (.46, 2.0, .8), "night_city": (.13, 0, .8)}
LOWEST_SUN = 34  # degrees above the horizon: a lower sun hides half of the face in the shadow of the hair
LABELS = {"studio": "Studio", "beauty": "Beauty", "dramatic": "Dramatic", "outdoor": "Sunny", "overcast": "Overcast", "forest": "Forest", "night_city": "Night", "flat": "Neutral"}


@functools.lru_cache(maxsize=1)
def _directions():
    """World direction of every pixel as three.js reads a panorama: rows from the ground up, columns by atan2(z, x)."""
    e, a = np.meshgrid(((np.arange(H) + .5) / H - .5) * np.pi, ((np.arange(W) + .5) / W - .5) * 2 * np.pi, indexing="ij")
    d = np.stack([np.cos(e) * np.cos(a), np.sin(e), np.cos(e) * np.sin(a)], -1)
    return d, np.cos(e) * (np.pi / H) * (2 * np.pi / W)


def _photo(name, turn):
    import cv2

    f = next((p for p in sorted(HDRI.glob("*.hdr")) if p.name.startswith(name)), None)
    if f is None:
        return None, None
    im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32)
    a = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
    d, dw = _directions()
    bx, by, bz = d[..., 0], -d[..., 2], d[..., 1]  # the photos are turned as in Blender: z up, y to the back
    t = math.radians(turn)
    rx, ry = bx * math.cos(t) - by * math.sin(t), bx * math.sin(t) + by * math.cos(t)
    u, v = ((.5 - np.arctan2(ry, rx) / (2 * np.pi)) % 1) * W - .5, np.arccos(np.clip(bz, -1, 1)) / np.pi * H - .5
    out = cv2.remap(a, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lum = out.mean(-1)
    i = np.unravel_index(cv2.GaussianBlur(lum, (0, 0), 2).argmax(), lum.shape)
    near = (d @ d[i]) > math.cos(math.radians(7))
    hot = near & (lum > 12 * np.average(lum, weights=dw))
    sun = None
    if hot.any():
        ring = np.median(out[near & ~hot], 0) if (near & ~hot).any() else out.mean((0, 1))
        E = ((out[hot] - ring) * dw[hot][:, None]).sum(0)
        if E.mean() > .12 * (lum * dw).sum() / 4:
            q = (d[hot] * (lum[hot] * dw[hot])[:, None]).sum(0)
            sun = q / np.linalg.norm(q), E
            out[hot] = ring
    return out, sun


@functools.lru_cache(maxsize=8)
def rig(name):
    """dict(map (H, W, 4) half floats, key {"dir", "color", "power"} or None, background, exposure)"""
    photo, strength, turn, back, lamps, exposure = RIGS[name]
    d, dw = _directions()
    E, sun = _photo(photo, turn) if photo else (None, None)
    if sun:
        g = (E * dw[..., None]).sum((0, 1))
        E = E * (g.mean() / g) ** .45
    if E is None:
        up = np.clip(d[..., 1:2] * .5 + .5, 0, 1)
        E = (np.array([.62, .62, .63]) + np.array([.55, .55, .55]) * up).astype(np.float32) if name == "flat" else np.full((H, W, 3), 1.0, np.float32) * np.array([.5, .6, .8], np.float32)
    E = E.astype(np.float32) * strength
    key, seen = None, .9
    level = LEVEL.get(name)
    if level and photo:
        E *= level[0] / max(float((E.mean(-1) * dw).sum() / (4 * np.pi)), 1e-6)
        seen = level[2]
    if sun and not lamps and (level is None or level[1]):
        c, n = np.asarray(sun[1], float), np.asarray(sun[0], float)
        c = c / c.mean() * (level[0] * level[1] * np.pi if level else c.mean() * strength)
        if n[1] < math.sin(math.radians(LOWEST_SUN)):
            e, f = math.radians(LOWEST_SUN), math.hypot(n[0], n[2])
            n = np.array([n[0] / f * math.cos(e), math.sin(e), n[2] / f * math.cos(e)])
        key = {"dir": n, "E": .4 * c + .6 * c.mean()}  # the photographs were taken near sunset: more than half way to a neutral sun
    for i, (x, y, z, size, watts, col) in enumerate(lamps):
        p = np.array([x, y, z])
        r = np.linalg.norm(p)
        n = p / r
        area, col = size * size, np.array(col)
        k = 1.0
        if i == 0 and key is None:
            key = {"dir": n, "E": watts / (math.pi * area) * (area / r ** 2) * col * (1 - SOFT)}
            k = SOFT
        # a square soft box facing the person, with slightly darker edges
        side = np.cross([0, 1, 0], n)
        side /= np.linalg.norm(side)
        top = np.cross(n, side)
        c = np.maximum(d @ n, 1e-4)
        a, b = np.abs(d @ side / c * r / (size / 2)), np.abs(d @ top / c * r / (size / 2))
        m = np.clip((1.04 - np.maximum(a, b)) / .10, 0, 1) * (d @ n > 0) * (1 - .25 * np.clip(a * a + b * b, 0, 2) / 2)
        m *= area / r ** 2 / max(float((m * dw).sum()), 1e-6)
        E += (m[..., None] * (watts / (math.pi * area)) * k * col).astype(np.float32)
    if name == "flat":
        key = {"dir": np.array([-.35, .75, .56]) / np.linalg.norm([-.35, .75, .56]), "E": np.array([.9, .9, .9])}
    out = np.ones((H, W, 4), np.float16)
    out[..., :3] = np.minimum(E, 6e4)
    k = None
    if key is not None:
        e = np.asarray(key["E"], float)
        k = {"dir": [float(x) for x in key["dir"]], "color": [float(x) for x in e / max(e.max(), 1e-9)], "power": float(e.max())}
    return {"map": out, "key": k, "background": back, "exposure": exposure, "seen": seen, "label": LABELS[name]}
