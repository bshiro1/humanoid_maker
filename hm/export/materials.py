"""Scene materials and textures -> metallic/roughness materials every engine understands, with small, mip-safe image files.

One texture set per material: base_color (alpha in the fourth channel), orm (occlusion, roughness, metallic), normal (green up), emission,
and where present specular and coat.
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import json

import numpy as np

from .. import bake

CLEAR = ("cornea", "tear", "glass")
WET = ("mouth", "teeth", "gums", "tongue")


@dataclasses.dataclass
class Image:
    name: str
    data: np.ndarray  # uint8 (H, W, 1, 3 or 4)
    slot: str  # base_color normal orm emission specular coat
    file: bytes = b""
    mime: str = ""


@dataclasses.dataclass
class Look:
    """An engine material: plain numbers plus image names."""

    name: str
    kind: str
    base_color: tuple = (1, 1, 1)  # multiplies the image
    alpha: float = 1.0
    alpha_mode: str = "OPAQUE"  # OPAQUE MASK BLEND
    cutoff: float = .5
    roughness: float = .5
    metallic: float = 0.0
    normal_scale: float = 1.0
    two_sided: bool = False
    uv_scale: tuple | None = None
    images: dict = dataclasses.field(default_factory=dict)  # slot -> image name
    extra: dict = dataclasses.field(default_factory=dict)  # clearcoat sheen specular ior transmission emission anisotropy ...
    hints: dict = dataclasses.field(default_factory=dict)  # values for a proper skin, hair or eye shader
    side: dict = dataclasses.field(default_factory=dict)  # pictures beside the model that only such a shader reads, see side.py
    parts: dict = dataclasses.field(default_factory=dict)  # merged materials: old name -> its place in the pictures (uv), see merge.py


def _get(scene, mat, slot):
    n = mat.maps.get(slot)
    t = scene.textures.get(n) if n else None
    return None if t is None else np.asarray(t.data)


def _u8(a):
    a = np.asarray(a)
    if a.ndim == 2:
        a = a[..., None]
    if a.dtype == np.uint8:
        return a
    if a.dtype == np.uint16:
        return (a // 257).astype(np.uint8)
    return (np.clip(a.astype(np.float32), 0, 1) * 255 + .5).astype(np.uint8)


def _srgb(c):
    c = np.clip(np.asarray(c, np.float64), 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def _pot(n):
    return int(2 ** round(np.log2(max(n, 1))))


def _size(a, w, h):
    import cv2

    if a.shape[1] == w and a.shape[0] == h:
        return a
    r = cv2.resize(np.ascontiguousarray(a), (w, h), interpolation=cv2.INTER_AREA if w * h < a.shape[0] * a.shape[1] else cv2.INTER_LINEAR)
    return r[..., None] if r.ndim == 2 else r


def _same(arrays):
    """Bring several maps to the size of the largest, so they fit into one image."""
    have = [a for a in arrays if a is not None]
    h, w = max(a.shape[0] for a in have), max(a.shape[1] for a in have)
    return [None if a is None else _size(_u8(a), w, h) for a in arrays]


HAIR_SHADE = .4  # the picture has the colour of one hair, a head of hair is darker: every hair stands in the shade of others. Measured against path traced hair (hm/quick.py does the same); without it brown hair is pale and red hair orange in every engine


def hair_shade(looks, images, in_picture=False):
    """Darken hair, brows, lashes and beards (not fur: the skin below has its colour) by the colour factor of the material, or in the picture for those who read no factor. The shaders of the engine packages know the number and find the colour of one hair again."""
    done = {}
    for L in looks.values():
        if L.kind != "hair_cards" or L.name.startswith("fantasy"):
            continue
        n = L.images.get("base_color")
        if in_picture and n in images:
            if n not in done:
                a = images[n].data.copy()
                v = np.arange(256) / 255
                v = np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)
                a[..., :3] = (_srgb(v * HAIR_SHADE) * 255 + .5).astype(np.uint8)[a[..., :3]]
                done[n] = f"{n}_shaded"
                images[done[n]] = dataclasses.replace(images[n], name=done[n], data=a)
            L.images = L.images | {"base_color": done[n]}
        else:
            L.base_color = tuple(HAIR_SHADE * float(x) for x in L.base_color)
    for n in done:
        if not any(n in L.images.values() for L in looks.values()):
            images.pop(n)


def convert(scene, geos, tier, max_texture=None, rich=None, hair_alpha="mask", clear="blend", padding=True, warn=None, prefix="", face_texture=None):
    """Returns ({material name: Look}, {image name: Image}). rich: write clear coat, sheen and friends (default: tiers 1-3)."""
    warn = warn if warn is not None else []
    rich = tier <= 3 if rich is None else rich
    looks, images, cover, made = {}, {}, {}, {}
    use = {}
    for g in geos:
        for i, n in enumerate(g.materials):
            if (g.fmat == i).any():
                use.setdefault(n, []).append((g, i))

    limit = [max_texture]

    def put(name, data, slot, key):
        """key: which source arrays went in, so two materials with the same maps share one image."""
        if key in made:
            return made[key]
        a = _u8(data)
        w, h = _pot(a.shape[1]), _pot(a.shape[0])  # engines need powers of two
        if limit[0]:
            w, h = min(w, int(limit[0])), min(h, int(limit[0]))
        a = _size(a, w, h)
        name = prefix + name
        while name in images:
            name += "_b"
        images[name] = Image(name, a, slot)
        made[key] = name
        return name

    for n, users in sorted(use.items(), key=lambda u: -sum(int((g.fmat == i).sum()) for g, i in u[1])):  # the largest user names a shared picture
        mat = scene.materials.get(n)
        if mat is None:
            warn.append(f"material {n} does not exist, grey is used")
            looks[n] = Look(n, "plain", (.6, .6, .6))
            continue
        P, L = mat.params, Look(n, mat.kind)
        L.two_sided = any(g.two_sided for g, _ in users)
        limit[0] = face_texture if face_texture and n.startswith("skin_head") else max_texture
        ref = lambda *slots: tuple(mat.maps.get(s) for s in slots) + (limit[0],)
        tile = P.get("tile")
        if tile:
            L.uv_scale = (float(tile), float(tile)) if np.isscalar(tile) else (float(tile[0]), float(tile[1]))
        # colour and alpha
        col, al = _get(scene, mat, "base_color"), _get(scene, mat, "alpha")
        tint = deep = None
        L.alpha, L.base_color = float(mat.alpha), tuple(float(x) for x in mat.base_color[:3])
        if mat.kind == "visor":  # tinted glass only swallows and mirrors light: a colour of its own lies on it like milk (the lenses of a robot)
            L.base_color = tuple(min(x, .02) for x in L.base_color)
        if al is not None:  # as in the renderer: a map replaces the number
            L.alpha = 1.0
        has_alpha = al is not None or (col is not None and col.ndim == 3 and col.shape[2] == 4)
        if col is not None or al is not None:
            if al is not None:
                c, a = _same([col, al])
                if c is None:  # the colour goes into the picture: FBX knows either a picture or a number, so a white one would give a white film over the eye
                    c = np.broadcast_to((_srgb(L.base_color) * 255 + .5).astype(np.uint8), a.shape[:2] + (3,))
                    tint, L.base_color = L.base_color, (1.0, 1.0, 1.0)
                col = np.concatenate([c[..., :3] if c.shape[2] >= 3 else np.repeat(c[..., :1], 3, 2), a[..., :1]], 2)
            if mat.maps.get("base_color") and not P.get("multiply_color", False):
                L.base_color = (1.0, 1.0, 1.0)
            col = _u8(col)
            if col.shape[2] == 1:
                col = np.repeat(col, 3, 2)
            deep = _get(scene, mat, "occlusion") if mat.kind in WET else None
            if deep is not None:  # no engine shadows the inside of a mouth properly: part of the shade goes into the colour
                col, k = _same([col, deep])
                col = np.concatenate([(col[..., :3] * (.35 + .65 / 255 * k[..., :1].astype(np.float32)) + .5).astype(np.uint8), col[..., 3:]], 2)
            if has_alpha:
                if (col[..., 3] > 250).all():
                    has_alpha, col = False, col[..., :3]
                else:  # invisible pixels take the colour of their neighbours, otherwise hair gets a dark outline in the distance
                    col = np.concatenate([bake.pad(col[..., :3], col[..., 3] > 6, near=4), col[..., 3:]], 2)
            L.images["base_color"] = put(f"{n}_color", col, "base_color", ref("base_color", "alpha") + (mat.maps["occlusion"] if deep is not None else None, tint))
        mode = P.get("alpha_mode")
        if mode:
            L.alpha_mode = str(mode).upper()
        elif has_alpha:
            lash = any(g.role == "lashes" for g, _ in users)
            L.alpha_mode = "BLEND" if lash or (mat.kind != "hair_cards" and not P.get("alpha_cutoff")) or hair_alpha == "blend" else "MASK"
        elif L.alpha < .999 or mat.kind in CLEAR:
            L.alpha_mode = "BLEND"
        L.cutoff = float(P.get("alpha_cutoff", .38 if mat.kind == "hair_cards" else .5))
        # occlusion, roughness, metallic
        L.roughness, L.metallic = float(mat.roughness), float(mat.metallic)
        orm, ro, me, oc = _get(scene, mat, "orm"), _get(scene, mat, "roughness"), _get(scene, mat, "metallic"), _get(scene, mat, "occlusion")
        k = float(P.get("roughness_scale", 1.0))
        if orm is not None or ro is not None or me is not None or oc is not None:
            o, r, m, c = _same([orm, ro, me, oc])
            h, w = next(x for x in (o, r, m, c) if x is not None).shape[:2]
            pack = np.empty((h, w, 3), np.uint8)
            pack[..., 0] = c[..., 0] if c is not None else o[..., 0] if o is not None else 255
            R = r[..., 0] if r is not None else o[..., 1] if o is not None else np.full((h, w), round(L.roughness * 255), np.uint8)
            pack[..., 1] = R if k <= 1 else np.minimum(R * k, 255)
            pack[..., 2] = m[..., 0] if m is not None else o[..., 2] if o is not None and o.shape[2] > 2 else round(L.metallic * 255)
            if deep is not None:  # a part of this shade stands in the colour already, and it was measured behind closed lips: with all of it the teeth of a speaking mouth look rotten. The throat stays dark
                pack[..., 0] = np.minimum(1.6 * 255 * pack[..., 0] / (.35 * 255 + .65 * pack[..., 0]) + .5, 255).astype(np.uint8)
                pack[..., 1] = np.maximum(pack[..., 1], 84)  # wet, but behind the lips: an engine without traced light mirrors the open sky in there, and as smooth as they are the teeth look like steel
            L.roughness, L.metallic = min(k, 1.0), 1.0
            if mat.kind == "hair_cards" and min(h, w) >= 2048:  # no strand needs its own roughness
                pack = _size(pack, w // 2, h // 2)
            L.images["orm"] = put(f"{n}_orm", pack, "orm", ref("orm", "roughness", "metallic", "occlusion") + (k, deep is not None))
        nrm = _get(scene, mat, "normal")
        if nrm is not None:
            L.images["normal"] = put(f"{n}_normal", nrm[..., :3], "normal", ref("normal"))
            L.normal_scale = float(P.get("normal_strength", 1.0))
        # the finer things
        X = L.extra
        if rich:
            s, sm = P.get("specular"), _get(scene, mat, "specular")
            if s is not None and abs(float(s) - .5) > .02:
                X["specular"] = float(s) * 2
            if sm is not None:  # Blender's 0.5 is the physical value; the file format counts from 0 to 1
                a = _u8(sm)[..., :1]
                small = a.shape[0] // 2 if tier <= 2 else min(a.shape[0], 512)  # a subtle map that few engines read: half the size is plenty
                a = _size(a, min(small, a.shape[1]), small) if a.shape[0] == a.shape[1] and small >= 64 else a
                X["specular"] = 1.0
                X["specular_map"] = put(f"{n}_specular", np.concatenate([np.full(a.shape[:2] + (3,), 255, np.uint8), np.minimum(a.astype(np.uint16) * 2, 255).astype(np.uint8)], 2), "specular", ref("specular"))
            if P.get("coat", 0) > .01:
                X["coat"], X["coat_roughness"] = float(P["coat"]) * (.25 if deep is not None else 1), max(float(P.get("coat_roughness", .1)), .3 if deep is not None else 0)
                cm = _get(scene, mat, "coat")
                if cm is not None:
                    X["coat_map"] = put(f"{n}_coat", np.repeat(_u8(cm)[..., :1], 3, 2), "coat", ref("coat"))
                    X["coat"] = 1.0
                elif oc is not None:  # red is the occlusion: nothing shiny where no light gets in
                    X["coat_map"] = L.images["orm"]
            if P.get("sheen", 0) > .01:
                t = P.get("sheen_tint", (1, 1, 1))
                if mat.kind == "cloth" and "sheen_tint" not in P:  # as in the film renderer (blender/mat_outfit.py): dyed fibres shine in a light tone of their own colour, white made velvet look floury
                    c = np.float64(L.base_color) * (1 if col is None else (((_u8(col)[::8, ::8, :3] / 255 + .055) / 1.055) ** 2.4).mean((0, 1)))
                    t = [float(x) for x in .45 + .55 * np.clip(c, 0, 1)]
                X["sheen"], X["sheen_roughness"] = [float(P["sheen"]) * float(x) for x in t[:3]], float(P.get("sheen_roughness", .5))
            if "ior" in P and abs(float(P["ior"]) - 1.5) > .03 and mat.kind not in CLEAR:
                X["ior"] = float(P["ior"])
            an = P.get("anisotropic", .5 if mat.kind == "hair_cards" else 0)
            if an > .01:
                X["anisotropy"], X["anisotropy_rotation"] = float(an), float(P.get("anisotropic_rotation", np.pi / 2 if mat.kind == "hair_cards" else 0.0))
        em, ec = _get(scene, mat, "emission"), P.get("emission_color")
        es = float(P.get("emission_strength", 1.0 if (em is not None or ec is not None) else 0))
        if es > 0 and (em is not None or ec is not None):
            X["emission"], X["emission_strength"] = [float(x) for x in (ec or (1, 1, 1))[:3]], es
            if em is not None:
                L.images["emission"] = put(f"{n}_emission", _u8(em)[..., :3], "emission", ref("emission"))
        tr = float(P.get("transmission", 1.0 if mat.kind in CLEAR else 0))
        if tr > .01:
            X["ior"] = float(P.get("ior", 1.376 if mat.kind == "cornea" else 1.336 if mat.kind == "tear" else 1.5))
            if clear == "transmission":
                X["transmission"] = tr
                L.alpha_mode, L.alpha = "OPAQUE", 1.0
            else:  # works everywhere: a thin film that is nearly invisible apart from its highlight
                L.alpha_mode = "BLEND"
                if "realtime_alpha" in P or (al is None and L.alpha > .99):  # a module that set its own opacity knows best
                    L.alpha = float(P.get("realtime_alpha", {"cornea": .10, "tear": .18}.get(mat.kind, .28)))
                L.roughness = min(L.roughness, .08)
        L.hints = {k_: v for k_, v in P.items() if isinstance(v, (int, float, str, bool)) or (isinstance(v, (tuple, list)) and len(v) <= 4 and all(isinstance(x, (int, float)) for x in v))}
        looks[n] = L
    if padding:
        _pad_all(looks, images, use, warn)
    return looks, images


def _pad_all(looks, images, use, warn):
    """Extend the colours beyond the uv islands, unless the module that made the texture already did."""
    tris = {}
    for n, L in looks.items():
        if L.uv_scale:
            continue
        for slot, im in L.images.items():
            if images[im].data.shape[0] * images[im].data.shape[1] >= 256 ** 2 and images[im].data.shape[2] != 4:
                tris.setdefault(im, []).extend(use[n])
    for im in [i for i in images if any(L.uv_scale and i in L.images.values() for L in looks.values())]:
        tris.pop(im, None)
    masks = {}

    def job(im):
        I = images[im]
        key = (I.data.shape[:2], tuple(sorted((id(g), i) for g, i in tris[im])))
        if key not in masks:
            uv = []
            for g, i in tris[im]:
                f = g.fmat == i
                from .. import geom

                uv.append(g.uv[geom.triangulate(g.uvF[f])[0]])
            uv = np.concatenate(uv)
            if uv.min() < -.001 or uv.max() > 1.001 or I.data.shape[0] != I.data.shape[1]:
                masks[key] = None
            else:
                masks[key] = bake.raster(uv, I.data.shape[0])[0] >= 0
        m = masks[key]
        if m is not None and not m.all() and m.any() and not _padded(I.data, m):
            I.data = bake.pad(I.data, m)

    for im in tris:
        job(im)


def _padded(a, m):
    """Do the pixels just outside the islands already continue the inside?"""
    import cv2

    d, lab = cv2.distanceTransformWithLabels((~m).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero((d > 2.5) & (d < 6))
    if not len(ys):
        return True
    s = np.linspace(0, len(ys) - 1, min(20000, len(ys))).astype(int)
    ys, xs = ys[s], xs[s]
    iy, ix = np.nonzero(m)
    lut = np.zeros(lab.max() + 1, np.int64)
    lut[lab[iy, ix]] = np.arange(len(iy))
    k = lut[lab[ys, xs]]
    e = np.abs(a[ys, xs].astype(int) - a[iy[k], ix[k]].astype(int)).max(1)
    return np.percentile(e, 85) < 26


# ---------------------------------------------------------------- image files
def encode(im: Image, mode="auto", quality=93):
    """Fills im.file. mode: auto (photos as JPEG, exact data as PNG while it is small), png (nothing lost), jpeg, or webp."""
    import cv2

    a = im.data
    bgr = a[..., 0] if a.shape[2] == 1 else a[..., ::-1] if a.shape[2] == 3 else a[..., [2, 1, 0, 3]]
    bgr = np.ascontiguousarray(bgr)
    big = a.shape[0] * a.shape[1] > 2048 * 2048
    if a.shape[2] == 4:
        kind = "webp" if mode == "webp" else "png"
    elif mode == "auto":
        kind = "png" if im.slot == "normal" and not big and max(a.shape[:2]) <= 1024 else "jpeg"
    elif mode == "webp" and im.slot == "normal":  # WebP halves the size of its colour planes, and two of the three directions of a relief live there. Without loss it was two thirds of the whole file (4.4 MB against 1.2)
        kind, quality = "jpeg", int(quality) - 6
    else:
        kind = mode
    if kind == "jpeg":
        q = max(1, min(100, int(quality) + {"normal": 3, "orm": -3, "specular": -3, "coat": -3}.get(im.slot, 0)))  # a wish for small files counts for relief as well
        flags = [cv2.IMWRITE_JPEG_QUALITY, q, cv2.IMWRITE_JPEG_OPTIMIZE, 1]
        flags += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]  # no colour smearing in normals and lips
        ok, buf = cv2.imencode(".jpg", bgr, flags)
        im.mime = "image/jpeg"
    elif kind == "webp":
        ok, buf = cv2.imencode(".webp", bgr, [cv2.IMWRITE_WEBP_QUALITY, int(quality)])
        im.mime = "image/webp"
    else:
        ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 4 if big else 7])
        im.mime = "image/png"
    if not ok:
        raise RuntimeError(f"could not encode {im.name}")
    im.file = buf.tobytes()
    return im


def encode_all(images, mode="auto", quality=93):
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda i: encode(i, mode, quality), images.values()))
    return images


ORDER = {"flesh": 1, "eye_shadow": 2, "tear": 3, "cornea": 4, "glass": 7}  # see-through layers that lie on top of each other, drawn from low to high


def table(looks):
    """Plain description for the info file."""
    out = {}
    for n, L in looks.items():
        d = dataclasses.asdict(L)
        d.pop("name")
        if L.alpha_mode == "BLEND":
            d["draw_order"] = ORDER.get(L.kind, 5)
        out[n] = json.loads(json.dumps({k: v for k, v in d.items() if v not in (None, {}, [])}))
    return out
