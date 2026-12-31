"""Cloth, leather and metal: seamless pictures of known size plus how light behaves on them.

`table()` lists every material. 40 come from CC0 scans, the others are drawn thread by thread (tools/build_fabrics.py). The shaders inside Blender
read this file too, so it needs nothing but numpy until a picture is opened."""
from __future__ import annotations

import functools
import json
import pathlib

import numpy as np

DATA = pathlib.Path(__file__).resolve().parents[2] / "data" / "fabrics"

# How light behaves on each kind.
#   shader          material class for renderers and engines
#   sheen           light caught by loose fibres, with its roughness; specular, coat, coat_roughness as usual; gloss multiplies the scanned roughness
#   thickness       metres
#   fuzz            loose fibres per cm2 in close-ups, fuzz_length (shortest, longest) in metres
#   through         share of the light that shines through one layer
#   crumple         how easily it creases; crease_size in metres
#   anisotropic     highlights drawn out across the thread (satin)
#   lustre          share of the light that comes back in the colour of the cloth (metal in the pictures of tiers 2 to 5): satin without it looks like latex in every engine
#   lint            tiny fibres lying on the surface, seen only in macro shots
#   bulge           the relief is so high that it is built as real shape in close-ups
#   beads           water stays on it in drops
_C = dict(shader="cloth", sheen=.16, sheen_roughness=.5, specular=.28, thickness=.0008, fuzz=70, fuzz_length=(.0004, .0017), through=.10, crumple=.45, crease_size=.022, lint=.5)
KINDS = {
    "cotton": _C, "linen": _C | dict(sheen=.10, specular=.32, thickness=.0009, fuzz=30, through=.16, crumple=1.0, crease_size=.018), "denim": _C | dict(sheen=.12, thickness=.0012, fuzz=28, through=.01, crumple=.55, crease_size=.03, lint=.6),
    "wool": _C | dict(sheen=.32, sheen_roughness=.4, specular=.22, thickness=.0018, fuzz=110, fuzz_length=(.0005, .0026), through=.03, crumple=.12, crease_size=.04, lint=.8), "flannel": _C | dict(sheen=.35, sheen_roughness=.42, specular=.2, thickness=.0012, fuzz=170, fuzz_length=(.0005, .0022), through=.05, crumple=.35, lint=.7),
    "knit": _C | dict(sheen=.28, sheen_roughness=.42, specular=.22, thickness=.0026, fuzz=120, fuzz_length=(.0006, .0032), through=.05, crumple=.10, crease_size=.05, lint=.4), "fleece": _C | dict(sheen=.5, sheen_roughness=.36, specular=.16, thickness=.003, fuzz=190, fuzz_length=(.0006, .0026), through=.03, crumple=.08, crease_size=.05, lint=0),
    "velvet": _C | dict(sheen=.85, sheen_roughness=.28, specular=.16, thickness=.0016, fuzz=60, fuzz_length=(.0003, .0009), through=0, crumple=.18, crease_size=.035, lint=.2), "suede": _C | dict(sheen=.32, sheen_roughness=.4, specular=.18, thickness=.0014, fuzz=60, fuzz_length=(.0002, .0009), through=0, crumple=.25, crease_size=.03, lint=.3),
    "satin": _C | dict(sheen=.06, sheen_roughness=.3, specular=.6, gloss=.80, anisotropic=.62, thickness=.0005, fuzz=0, through=.12, crumple=.35, crease_size=.035, lint=0), "silk": _C | dict(sheen=.10, sheen_roughness=.35, specular=.45, gloss=.85, anisotropic=.3, thickness=.0004, fuzz=6, through=.22, crumple=.35, crease_size=.03, lint=0),
    "nylon": _C | dict(sheen=.04, specular=.5, thickness=.0006, fuzz=0, through=.08, crumple=.6, crease_size=.014, lint=0, beads=1), "lycra": _C | dict(sheen=.08, specular=.42, thickness=.0006, fuzz=0, through=.06, crumple=0, lint=0), "neoprene": _C | dict(sheen=.10, specular=.35, thickness=.003, fuzz=0, through=0, crumple=.12, crease_size=.045, lint=0),
    "mesh": _C | dict(sheen=.08, specular=.42, thickness=.0009, fuzz=0, through=.15, crumple=.2, lint=0), "openwork": _C | dict(sheen=.12, thickness=.0006, fuzz=10, through=.12, crumple=.15, lint=0), "sheer": _C | dict(sheen=.06, specular=.4, thickness=.00025, fuzz=0, through=.45, crumple=.4, crease_size=.02, lint=0),
    "paper": _C | dict(sheen=.05, specular=.25, thickness=.0004, fuzz=4, through=.28, crumple=.9, crease_size=.016, lint=0), "straw": _C | dict(sheen=0, specular=.45, thickness=.002, fuzz=0, through=.04, crumple=0, lint=0), "feather": _C | dict(sheen=.35, sheen_roughness=.35, specular=.3, thickness=.0015, fuzz=30, fuzz_length=(.002, .007), through=.12, crumple=0, lint=0),
    "fur": _C | dict(sheen=.3, sheen_roughness=.35, specular=.35, anisotropic=.35, thickness=.004, fuzz=260, fuzz_length=(.006, .016), through=.02, crumple=0, lint=0),
    "leather": dict(shader="leather", specular=.5, coat=.12, coat_roughness=.35, thickness=.0016, crumple=.35, crease_size=.02, beads=1), "coated": dict(shader="leather", specular=.5, coat=.8, coat_roughness=.08, thickness=.0009, crumple=.30, crease_size=.03, beads=1),
    "latex": dict(shader="leather", specular=.5, coat=.9, coat_roughness=.05, thickness=.0006, through=.03, crumple=.10, crease_size=.05, beads=1), "rubber": dict(shader="plastic", specular=.4, thickness=.003, beads=1), "plastic": dict(shader="plastic", specular=.5, thickness=.002, beads=1),
    "wood": dict(shader="plastic", specular=.4, coat=.08, coat_roughness=.3, thickness=.006), "bone": dict(shader="plastic", specular=.45, through=.06, thickness=.004), "film": dict(shader="cloth", specular=.6, coat=.6, coat_roughness=.06, thickness=.0008, through=.5, beads=1),
    "metal": dict(shader="metal", metallic=1.0, thickness=.0015, beads=1), "sequin": dict(shader="metal", metallic=1.0, thickness=.0012, crumple=.15, crease_size=.05), "foil": dict(shader="metal", metallic=1.0, thickness=.0005, crumple=.7, crease_size=.02), "glass": dict(shader="glass", thickness=.002),
}
PLAIN = {  # needs no picture: (label, kind, roughness, colour)
    "plastic": ("Plastic", "plastic", .42, "#2a2a2c"), "gloss_plastic": ("Glossy plastic", "plastic", .16, "#1c1c1e"), "polished_metal": ("Polished metal", "metal", .16, "#c9ccd1"), "silver": ("Silver", "metal", .20, "#e6e3dc"), "polished_gold": ("Polished gold", "metal", .18, "#f0c060"),
    "brass": ("Brass", "metal", .30, "#c8a050"), "copper": ("Copper", "metal", .28, "#d08a62"), "black_metal": ("Black metal", "metal", .35, "#26282b"), "latex": ("Latex", "latex", .30, "#101012"), "vinyl": ("Vinyl", "coated", .30, "#141416"), "lycra": ("Lycra", "lycra", .48, "#20242c"),
    "nylon": ("Nylon", "nylon", .45, "#2c3440"), "glass": ("Glass", "glass", .03, "#f4f7f8"), "pearl": ("Pearl", "plastic", .22, "#f1e9e0"),
}
ABOUT = {  # what differs from the rest of its kind
    "satin": dict(anisotropic=.75, gloss=1.02, specular=1.0, specular_tint=.55, crumple=.18, crease_size=.035, lustre=.55), "floral_jacquard": dict(anisotropic=.3), "quatrefoil": dict(anisotropic=.3), "twill": dict(fuzz=20, sheen=.12), "poplin": dict(crumple=.7, crease_size=.018, thickness=.0005), "oxford": dict(crumple=.65), "chambray": dict(crumple=.75), "seersucker": dict(crumple=.2),
    "melange": dict(fuzz=95, thickness=.0018, through=.03, crumple=.15, crease_size=.05), "terry": dict(fuzz=60, calm=.8), "teddy": dict(fuzz=150, fuzz_length=(.002, .006)), "burlap": dict(fuzz=50, crumple=.3, fuzz_length=(.001, .005)), "canvas": dict(crumple=.6, crease_size=.03, thickness=.0012), "cordura": dict(crumple=.2, thickness=.0014), "webbing": dict(crumple=0, thickness=.0018),
    "ripstop": dict(crumple=.8, crease_size=.012), "stretch": dict(fuzz=50, crumple=.25), "herringbone": dict(fuzz=80), "tweed": dict(fuzz=150), "felt": dict(fuzz=120, crumple=.04), "corduroy": dict(sheen=.5, crumple=.25), "leather_worn": dict(coat=0, specular=.32, crumple=.6), "nubuck": dict(fuzz=20), "carbon": dict(crumple=0), "snakeskin": dict(coat=.3, crumple=.1), "leather_croc": dict(coat=.35, coat_roughness=.2, crumple=.05), "embossed_leather": dict(crumple=.1, thickness=.0028),
    "puffer": dict(crumple=.12, crease_size=.010, bulge=1, thickness=.002, gloss=1.2, specular=.4), "quilted_diamond": dict(crumple=.25, crease_size=.010, bulge=1, thickness=.002), "quilted_onion": dict(crumple=.25, crease_size=.010, bulge=1, thickness=.002), "padded_leather": dict(crumple=.15, bulge=1, thickness=.003), "quilted_fur": dict(bulge=1), "cable_knit": dict(bulge=1, thickness=.004), "chunky_knit": dict(thickness=.004, calm=.85), "moss_knit": dict(thickness=.003, calm=.85), "coat_wool": dict(calm=.5), "waffle": dict(calm=.8), "rib_knit": dict(thickness=.0022),
    "gauze": dict(through=.35, fuzz=25), "open_knit": dict(thickness=.0018, fuzz=60), "fishnet": dict(thickness=.0006, through=.05), "tulle": dict(crumple=.3), "organza": dict(specular=.55, crumple=.6), "fur_short": dict(fuzz=300, fuzz_length=(.004, .010)), "fur_long": dict(fuzz=200, fuzz_length=(.012, .034), thickness=.006), "surgical": dict(sheen=.08), "bubble": dict(bulge=0),
    "steel": dict(anisotropic=.5), "brushed_gold": dict(anisotropic=.6), "chainmail": dict(thickness=.002), "sequins": dict(thickness=.0015), "rib_fine": dict(thickness=.0016, fuzz=80, fuzz_length=(.0004, .002)), "pique": dict(thickness=.0011),
}
GROUPS = {  # order of the menus
    "Everyday cloth": "jersey jersey_slub melange poplin oxford chambray linen twill canvas denim denim_dark flannel seersucker pique waffle gingham madras corduroy terry", "Wool and warm cloth": "stretch herringbone houndstooth_wool tweed coat_wool boucle felt fleece teddy",
    "Knits": "rib_fine sweater_knit rib_knit rib_wide cable_knit fisherman_knit chunky_knit moss_knit open_knit", "Fine cloth": "satin velvet floral_jacquard quatrefoil georgette chiffon organza tulle lace_floral lace_chantilly lace_geometric sequins fringe lame holo_foil", "Sport and technical": "lycra nylon ripstop cordura webbing neoprene athletic_mesh fishnet puffer quilted_diamond quilted_onion carbon bubble surgical gauze",
    "Leather and skins": "leather leather_grain leather_worn suede nubuck padded_leather embossed_leather leather_croc snakeskin latex vinyl fringe_suede", "Fur and feathers": "fur_short fur_long quilted_fur feathers", "Rough and natural": "burlap straw wood bone",
    "Metal": "steel plate_steel battered_steel rusty chainmail scale_mail polished_metal black_metal silver gold brushed_gold polished_gold brass copper", "Hard and clear": "plastic gloss_plastic rubber pearl glass",
}


@functools.lru_cache(maxsize=1)
def table():
    """id -> {label, kind, group, size (metres of one tile across, None without a picture), color, rough, relief (metres from the lowest to the highest point), alpha (share covered, only if it has holes)}"""
    d = json.loads((DATA / "fabrics.json").read_text(encoding="utf8"))
    for k, (label, kind, rough, col) in PLAIN.items():
        d.setdefault(k, dict(label=label, kind=kind, size=None, color=col, rough=rough))
    out = {}
    for g, ids in GROUPS.items():
        out |= {k: d[k] | {"group": g} for k in ids.split() if k in d}
    return out | {k: v | {"group": "More"} for k, v in d.items() if k not in out}


def get(id):
    t = table()
    if id not in t:
        id = "jersey"
    f = t[id]
    out = KINDS[f["kind"]] | f | ABOUT.get(id, {}) | {"id": id}
    if f.get("alpha"):  # engines: a real cut-out for open work, soft blending for see-through cloth
        out |= dict(see_through=True, alpha_mode="blend") if f["kind"] in ("sheer", "film") else dict(see_through=True, alpha_mode="mask", alpha_cutoff=.35)
    return out


def see_through(id):
    return bool(id) and bool(get(id).get("see_through"))


def to_linear(img):
    x = np.arange(256) / 255.0
    lut = np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4).astype(np.float32)
    return lut[img]


def to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= .0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-8), 1 / 2.4) - .055)


def read(id, name):
    """One picture of a fabric (RGB order), or None."""
    import cv2

    f = DATA / id / (name + ".png")
    f = f if f.exists() else f.with_suffix(".jpg")
    a = cv2.imread(str(f), cv2.IMREAD_UNCHANGED) if f.exists() else None
    if a is None or a.ndim == 3:
        return a if a is None else a[..., ::-1].copy()
    return np.repeat(a[..., None], 3, 2) if name in ("albedo", "normal") else a


def shape_of(id):
    """Width and height of one tile in metres."""
    f = table()[id]
    return f["size"], f.get("tall", f["size"])


def _calm(id, c):
    """Scans of yarn that was dyed in one bright colour: its shades of colour would turn into green and orange specks once the cloth is dyed differently."""
    k = ABOUT.get(id, {}).get("calm", 0)
    if not k:
        return c
    mean = c.mean((0, 1))
    r = c / np.maximum(mean, 1e-3)
    return (r + (r @ np.float32([.3, .5, .2])[:, None] - r) * k) * mean


@functools.lru_cache(maxsize=40)
def tile(id, texel):
    """The fabric reduced to about `texel` metres per pixel, so a sampled texture is never noisy.

    dict: ratio (h, w, 3) colour divided by the mean colour, slope (h, w, 2) surface slope, rough (h, w), metal (h, w) or None, alpha (h, w) or None, size (width, height) in metres."""
    import cv2

    f = table()[id]
    if not f.get("size"):
        return None
    a, n, r = read(id, "albedo"), read(id, "normal").astype(np.float32) / 127.5 - 1, read(id, "rough").astype(np.float32) / 255
    aspect = a.shape[0] / a.shape[1]
    aspect = 1.0 if abs(aspect - 1) < .06 else aspect
    want = int(np.clip(round(f["size"] / max(texel, 1e-6)), 8, 2048))
    tall = max(4, round(want * aspect))
    fit = lambda x: cv2.resize(x, (want, tall), interpolation=cv2.INTER_AREA if want < x.shape[1] else cv2.INTER_LINEAR)
    c = _calm(id, to_linear(a))
    al = read(id, "alpha")
    if al is None:
        c = fit(c / np.maximum(c.mean((0, 1)), 1e-3))
    else:  # only the threads count
        w = al[..., None].astype(np.float32) / 255
        al = fit(w[..., 0])
        c = fit(c * w / np.maximum((c * w).sum((0, 1)) / w.sum(), 1e-3)) / np.maximum(al, 1e-2)[..., None]
        c = np.where(al[..., None] > .02, c, 1)
    z = np.maximum(n[..., 2:], .2)
    s = -n[..., :2] / z
    s -= s.mean((0, 1))
    var = fit((s ** 2).sum(-1))
    s = fit(s)
    r = fit(r)
    lost = np.maximum(var - (s ** 2).sum(-1), 0)  # bumps too small for this texture make the surface rougher instead
    r = np.clip(np.sqrt(np.sqrt(r ** 4 + np.minimum(lost * .5, .18) ** 2 * 1.0)), .03, 1)
    m = read(id, "metal")
    return dict(ratio=c.astype(np.float32), slope=s.astype(np.float32), rough=r.astype(np.float32), metal=None if m is None else fit(m.astype(np.float32) / 255), alpha=al, size=(f["size"], f["size"] * aspect))


@functools.lru_cache(maxsize=12)
def scan(id):
    """The full-size pictures of a fabric for close-ups: slot -> (array, colour space). None for plain materials."""
    if not table()[id].get("size"):
        return None
    if ABOUT.get(id, {}).get("calm"):
        return {s: ((to_srgb(_calm(id, to_linear(a))) * 255 + .5).astype(np.uint8), "srgb") if s == "albedo" else (a, "data") for s in ("albedo", "normal", "rough", "metal", "height", "alpha") if (a := read(id, s)) is not None}
    return {s: (a, "srgb" if s == "albedo" else "data") for s in ("albedo", "normal", "rough", "metal", "height", "alpha") if (a := read(id, s)) is not None}


@functools.lru_cache(maxsize=None)
def mean_color(id):
    a, w = to_linear(read(id, "albedo")), read(id, "alpha")
    if w is None:
        return a.mean((0, 1))
    w = w[..., None].astype(np.float32)
    return (a * w).sum((0, 1)) / w.sum()
