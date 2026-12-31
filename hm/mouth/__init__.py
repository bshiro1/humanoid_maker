"""Teeth, gums, tongue and the lining of the mouth for every tier. Plugged in through `apply` (see docs/ARCHITECTURE.md)."""
from __future__ import annotations

import cv2
import numpy as np
import scipy.sparse as sp

from .. import geom, registry, tiers
from ..eyes.colour import lin_to_lab
from ..eyes.bind import follow
from ..scene import Material, Mesh
from . import atlas, paint, shape

F = np.float32
SIZE = {1: 4096, 2: 2048, 3: 1024, 4: 512, 5: 256}  # width of the tooth picture; gums and tongue get half
METAL = {"gold": ((.95, .62, .24), .16), "silver": ((.86, .85, .83), .15), "rose_gold": ((.90, .55, .42), .16), "steel": ((.60, .60, .62), .22), "black": ((.045, .045, .05), .20), "ceramic": ((.62, .56, .45), .22)}
# medians of teeth measured in the mouth (front L* 75.5, b* 13), three steps lighter and less yellow: a photographer exposes for the skin beside them, and in film pictures the
# measured shade was olive, the canines (L* 52 in the shadow of the lip) brown. Ten steps lighter they look like dentures
SHADE = np.tile(np.array([[78.8, 1.5, 10.2], [78.2, 1.6, 10.6], [77.0, 1.9, 11.8], [76.2, 1.9, 12.0], [75.5, 2.0, 12.6], [73.5, 2.2, 13.6], [72.0, 2.4, 14.4], [71.0, 2.6, 14.8]]), (4, 1))
DEEP = np.array([0, 0, .05, .22, .40, .62, .80, .90])  # how much of the light the cheeks keep from each tooth of an open mouth, for engines that do not trace it


def _lab(v):
    return np.array([float(x) for x in lin_to_lab(np.array(registry.linear(v)))])


# ---------------------------------------------------------------- colours
def tooth_colours(ch, D):
    """(32, 3) Lab tones and (32, 4) decay, plaque, stain, wear."""
    v, r = ch.values, ch.rng("teeth", "tone")
    lab = SHADE + r.normal(0, 1, 3) * [1.4, .30, 1.7] + r.normal(0, 1, (32, 3)) * [1.5, .30, 1.3] * (2 * v["teeth.variation"]) * .8
    y = min(v["teeth.yellowing"] + .42 * min(ch.aging, 1.0), 1.2)
    lab += y * np.array([-7.5, 2.6, 13.5])
    w = v["teeth.whiteness"]
    to, k = (np.array([90.5, -.6, 3.2]), w ** .85 * .97) if w > 0 else (np.array([58.0, 6.5, 26.0]), -w * .85)
    lab = lab + (to - lab) * k
    n = lambda a: np.full(32, a)
    return lab, np.stack([D["decay"], n(v["teeth.plaque"]), n(v["teeth.staining"]) * np.clip(1 + .30 * r.normal(0, 1, 32), .3, 1.6), D["wear"]], 1)


def gum_colours(ch):
    """base, firm, loose and pigment colours (Lab), amount of pigment, redness."""
    v, r = ch.values, ch.rng("gums", "tone")
    dark = float(np.dot(ch.ancestry, [.30, .22, .02, .82]))
    if v["gums.color"]:
        base = _lab(v["gums.color"])
        pale, deep = base + [7, -.12 * base[1], -.05 * base[2]], base * [.76, 1.1, 1.1]
    else:
        base = np.array([60.0, 25.0, 13.0]) + r.normal(0, 1, 3) * [1.5, 1.2, 1.0] - np.array([6.0, 3.0, 0]) * dark
        pale, deep = base + [6.5, -5.0, -1.5], np.array([45.0, 31.0, 16.0])
    p = v["gums.pigment"]
    p = dark * float(np.clip(.62 + .28 * r.normal(), .1, 1.1)) * (1 + min(p, 0)) + max(p, 0)
    return base, pale, deep, np.array([36.0, 12.0, 10.5]), float(np.clip(p, 0, 1)), v["gums.inflamed"]


def tongue_colours(ch):
    v = ch.values
    if v["tongue.color"]:
        base = _lab(v["tongue.color"])
        return base, base * [.92, 1.12, 1.12], base + [16, -.55 * base[1], -.5 * base[2]]
    j = ch.rng("tongue", "tone").normal(0, 1, 3)
    return np.array([56.0, 25.5, 12.0]) + j * [1.5, 1.2, 1.0], np.array([51.5, 32.0, 15.5]) + j, np.array([74.0, 9.5, 7.5])


def lining_colours(ch, tier=1):
    """Near the lips and in the depth. Up to tier 2 real light finds its way in and out of the mouth; below, the darkness is painted."""
    c, painted = ch["mouth.inner_color"], tier > 2
    if c:
        b = _lab(c)
        return b, b * ([.5, .9, .9] if painted else [.85, .95, .95])
    return np.array([46.0, 34.0, 18.0]), np.array([19.0, 23.0, 12.0] if painted else [38.0, 32.0, 17.0])


# ---------------------------------------------------------------- pictures
LEVEL = {1: (2, 0), 2: (0, 0), 3: (0, 3), 4: (0, 4)}  # gums and tongue: subdivision, or stored low topology
TEETH = {**LEVEL, 2: (1.5, 0)}  # a hero's teeth are half a millimetre from flat with the plain mesh: a laugh in a close-up showed their corners


def pictures(ch, D, tier, width):
    """{part: (colour, normal, roughness)}; tier 3 and 4 have them on one sheet under "all"."""
    v = ch.values
    seed = int(ch.rng("mouth", "paint").integers(2 ** 31))
    tone, hurt = tooth_colours(ch, D)
    q = np.tile(DEEP, 4)[:, None]
    if tier > 2:  # the light at the back teeth has bounced off red flesh: without this they stand in a smile like grey stones
        tone = tone * (1 - q * [.42, 0, .20]) + q * [0, 7.5, 0]
    else:  # traced light does that itself, and what shines through the lips is orange: on a yellow tooth in the corner of a laugh it glowed like embers
        tone = tone * (1 - np.minimum(q, .5) * [0, .9, .8])
    gum, ton, lin = gum_colours(ch), tongue_colours(ch), lining_colours(ch, tier)
    k = 1.0 if tier <= 2 else .7
    at = LEVEL[tier]
    jobs = {
        "teeth": (paint.teeth, (width, tone, hurt, seed, v["teeth.translucency"] * (1 - .35 * min(ch.aging, 1)), min(v["teeth.cracks"] + .35 * min(ch.aging, 1.0), 1.0), .8 * v["teeth.texture"], v["teeth.spots"], k, *TEETH[tier])),
        "gums": (paint.gums, (width // 2, seed + 1, *gum[:4], gum[4], gum[5], 1.6 * v["gums.stipple"], k, *at)),
        "tongue": (paint.tongue, (width // 2, seed + 2, *ton, v["tongue.coating"], 1.6 * v["tongue.texture"], v["tongue.cracks"], k, *at)),
        "mouth": (paint.lining, (max(width // 4, 128), seed + 3, *lin, k)),
    }
    return {n: ch.cached(f"mouth.{n}.{width}.{tier > 2}", lambda: f(*a), [np.asarray(x).round(4).tolist() for x in a]) for n, (f, a) in jobs.items()}


def sheet(P, i):
    """Teeth above, gums and tongue below, on one square picture."""
    t, g, u = P["teeth"][i], P["gums"][i], P["tongue"][i]
    n = g.shape[0]
    s = cv2.resize(u[int(n * (1 - .615)):], (n, n), interpolation=cv2.INTER_AREA).reshape(n, n, -1)
    return np.vstack([t, np.hstack([g, s])])


def on_sheet(part, uv):
    if part == "teeth":
        return np.stack([uv[:, 0], .5 + .5 * uv[:, 1]], 1)
    if part == "gums":
        return uv * .5
    return np.stack([.5 + .5 * uv[:, 0], .5 * uv[:, 1] / .615], 1)


# ---------------------------------------------------------------- meshes
def _mesh(name, role, G, X, material, uv=None):
    m = Mesh(name, role, X.astype(F), G["F"].copy(), (G["uv"] if uv is None else uv).astype(F), G["uvF"].copy(), material)
    return follow(m, G["bind"])


def build(ch, scene, tier, opts, D, T, mats):
    V = ch.shape.V.astype(np.float64)
    v = ch.values
    level, lod = LEVEL[tier]
    low = tier >= 3
    morphs = opts.get("morphs", True)
    # teeth
    G = atlas.template("teeth", *TEETH[tier])
    X = shape.close_gaps(G["bind"] @ V, G["tooth"], T, 0.96 + .16 * v["teeth.gap_fill"], max(v["teeth.gap"] - .5 * v["teeth.gap_fill"], 0))
    X = shape.shape_teeth(X, G["tooth"], T, D)
    metal = sorted(set(D["metal"].tolist()) - {""})
    names = [mats["teeth"], *("tooth_" + n for n in metal)]
    whole = (X, G["F"])
    m = _mesh("teeth", "teeth", G, X, names[0] if len(names) == 1 else names, on_sheet("teeth", G["uv"]) if low else None)
    if metal:
        m.fmat = np.array([0 if D["metal"][k] == "" else 1 + metal.index(D["metal"][k]) for k in G["tooth_face"]], np.int32)
    tooth = G["tooth"]
    if D["gone"].any():
        keep = ~D["gone"][G["tooth_face"]]
        if keep.any():
            i, _ = shape.pick(m, keep, G["bind"])
            tooth = tooth[i]
        else:
            m = None
    if m is not None:
        scene.add_mesh(m)
        ids = {"upper": [0, 1, 2, 8, 9, 10], "lower": [16, 17, 18, 24, 25, 26], "fangs": [2, 10]}
        g, br = v["teeth.grill"], v["teeth.braces"]
        if g != "none":
            place = v["teeth.grill_place"]
            q = shape.grill(m, tooth, T, ids["upper"] + ids["lower"] if place == "both" else ids[place], tier)
            if q is not None:
                _grill_material(scene, g, tier)
                scene.add_mesh(q)
        if br != "none":
            kind = v["teeth.braces_kind"]
            q = shape.braces(ch, m, tooth, T, D, tier, ("upper", "lower") if br == "both" else (br,), tier <= 2)
            if q is not None:
                c, rough = METAL[kind]
                scene.add_material(Material("braces_metal", "teeth" if kind == "ceramic" else "metal", c, rough, 0.0 if kind == "ceramic" else 1.0))
                scene.add_material(Material("braces_ties", "plastic", registry.linear(v["teeth.braces_color"]), .32))
                scene.add_mesh(q)
    for n in metal:
        c, rough = METAL[n]
        scene.add_material(Material("tooth_" + n, "metal", c, rough, 1.0))
    # gums
    G = atlas.gum(level, lod)
    X = shape.move_gum(G["bind"] @ V, T, D, min(v["gums.receding"] + .28 * min(ch.aging, 1.0), 1.0), v["gums.inflamed"] - .3 * v["gums.receding"])
    if whole is not None:
        X = shape.hug(X, G, T, D, *whole)
    X = shape.ridge(X, G, T, D)
    m = _mesh("gums", "gums", G, X, mats["gums"], on_sheet("gums", G["uv"]) if low else None)
    keep = (G["fill"] < 0) | D["gone"][G["fill"]]
    shape.pick(m, keep, G["bind"])
    scene.add_mesh(m)
    # tongue
    G = atlas.template("tongue", level, lod)
    X = G["bind"] @ V
    if v["tongue.forked"]:
        X = fork(X)
    m = _mesh("tongue", "tongue", G, X, mats["tongue"], on_sheet("tongue", G["uv"]) if low else None)
    scene.add_mesh(m)
    if v["tongue.piercing"]:
        _stud(scene, m, tier, v["tongue.forked"])
    if not morphs:
        for m in scene.meshes:
            if m.role in ("teeth", "gums", "tongue"):
                m.morphs = {}


def fork(X):
    """Split the front of the tongue into two slim tips."""
    z, tip = X[:, 2], X[:, 2].max()
    root = tip - .023
    x, sg = np.abs(X[:, 0]), np.where(X[:, 0] < 0, -1.0, 1.0)
    band = np.digitize(z, np.linspace(root, tip, 10))
    wide, mid = np.ones(len(X)), X[:, 1].copy()
    for k in np.unique(band):
        i = band == k
        wide[i], mid[i] = max(x[i].max(), .005), (X[i, 1].min() + X[i, 1].max()) / 2
    hold, r = .0032, np.clip(x / .0032, 0, 1)
    out = X.copy()
    front = z > root
    z2 = np.where(front, root + (z - root) * r ** 1.3, z)  # the middle draws back to the bottom of the notch
    s = np.clip((z2 - root) / (tip - root), 0, 1)
    gap = .0052 * s ** .9
    far = np.maximum(wide * (1 - .30 * s), gap + .002)
    x2 = np.where(x < hold, x + (r * gap - x) * np.minimum(s * 6, 1), gap + (x - hold) / np.maximum(wide - hold, .001) * (far - gap))
    out[:, 0] = np.where(front, sg * (x + (x2 - x) * np.minimum(s * 5, 1)), X[:, 0])
    out[:, 1] = mid + (X[:, 1] - mid) * (1 - .35 * s)
    out[:, 2] = z2 + .006 * s ** 2 * r
    return out


def _stud(scene, tongue, tier, forked):
    tip = tongue.V[:, 2].max()
    top = np.abs(tongue.V[:, 0]) < .003
    near = np.abs(tongue.V[:, 2] - (tip - (.033 if forked else .021))) + .004 * (tongue.V[:, 1] < np.median(tongue.V[top, 1])) + 9.0 * ~top
    i = int(np.argmin(near - 1.5 * tongue.V[:, 1]))
    n, m = {1: (24, 16), 2: (14, 9)}.get(tier, (6, 4))
    a, b = np.meshgrid(np.arange(n) / n * 2 * np.pi, np.linspace(0, np.pi, m), indexing="ij")
    P = np.stack([np.sin(b) * np.cos(a), np.cos(b), np.sin(b) * np.sin(a)], -1).reshape(-1, 3) * .0029 + [0, tongue.V[i, 1] + .0017, tongue.V[i, 2]]
    I, J = np.meshgrid(np.arange(n), np.arange(m - 1), indexing="ij")
    q = lambda i, j: ((i % n) * m + j).ravel()
    Fq = np.stack([q(I, J), q(I + 1, J), q(I + 1, J + 1), q(I, J + 1)], 1).astype(np.int32)
    v = P[Fq[n * (m // 2) // 2]]
    if np.cross(v[1] - v[0], v[2] - v[0]) @ (v.mean(0) - P.mean(0)) < 0:
        Fq = Fq[:, ::-1].copy()
    scene.add_material(Material("tongue_stud", "metal", *METAL["steel"], 1.0))
    s = Mesh("tongue_stud", "accessory", P.astype(F), Fq, np.stack([a.ravel() / 6.2832, b.ravel() / 3.1416], 1).astype(F), Fq.copy(), "tongue_stud")
    scene.add_mesh(follow(s, sp.vstack([tongue.bind[i]] * len(P)).tocsr()))


def _grill_material(scene, kind, tier):
    if kind != "diamond":
        c, rough = METAL[kind]
        scene.add_material(Material("grill", "metal", c, rough, 1.0))
        return
    size = {1: 1024, 2: 512}.get(tier, 256)
    col, nrm, rough = stones(size)
    maps = {"base_color": scene.add_texture("grill_color", col), "normal": scene.add_texture("grill_normal", nrm, "data"), "roughness": scene.add_texture("grill_rough", rough, "data")}
    scene.add_material(Material("grill", "metal", (.9, .9, .92), .06, 1.0, maps=maps, params={"tile": True}))


def stones(size, across=7):
    """Small round brilliants set close together (a repeating picture)."""
    y, x = np.mgrid[0:size, 0:size] / size * across
    best, cx, cy = np.full((size, size), 9.0), np.zeros((size, size)), np.zeros((size, size))
    for ox, oy in ((0, 0), (.5, .5)):
        X, Y = np.round(x - ox) + ox, np.round(y - oy) + oy
        d = np.hypot(x - X, y - Y)
        k = d < best
        best, cx, cy = np.where(k, d, best), np.where(k, X, cx), np.where(k, Y, cy)
    r = .335
    dx, dy, d = (x - cx) / r, -(y - cy) / r, best / r
    th = np.arctan2(dy, dx) / (2 * np.pi) * 8
    f = np.round(th) / 8 * 2 * np.pi
    outer = d > .52
    f2 = (np.floor(th) + .5) / 8 * 2 * np.pi
    slope = np.where(outer, .75, .0)
    nx, ny = np.where(outer, slope * np.cos(f), 0), np.where(outer, slope * np.sin(f), 0)
    star = (d > .38) & ~outer
    nx, ny = np.where(star, .35 * np.cos(f2), nx), np.where(star, .35 * np.sin(f2), ny)
    metal = d > 1
    nx, ny = np.where(metal, .3 * np.sin(x * 9), nx), np.where(metal, .3 * np.sin(y * 9), ny)
    n = np.stack([nx, ny, np.ones_like(nx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    h = np.random.default_rng(5).uniform(.80, 1, (across * 2 + 2, across * 2 + 2))[(cy * 2).astype(int) % (across * 2), (cx * 2).astype(int) % (across * 2)]
    c = np.where(metal, .62, h)[..., None] * np.array([.97, .985, 1.0])
    return (c * 255).astype(np.uint8), (n * 127.5 + 128).astype(np.uint8), np.where(metal, 70, 8).astype(np.uint8)[..., None]


# ---------------------------------------------------------------- materials
def materials(ch, scene, tier, P):
    """Adds the materials and returns their names per part."""
    wet = ch["mouth.wetness"]
    coat = {"coat": .25 + .75 * wet, "coat_roughness": .16 - .13 * wet, "coat_ior": 1.33}
    add = lambda n, i, s="srgb": scene.add_texture(n, i, s)

    def make(name, kind, base, rough, pics, **params):
        maps = {"base_color": add(name + "_color", pics[0]), "normal": add(name + "_normal", pics[1], "data"), "roughness": add(name + "_rough", pics[2], "data")}
        scene.add_material(Material(name, kind, base, rough, maps=maps, params={"cinematic": tier == 1, **params}))

    if tier <= 2:
        dry = lambda q, k: np.clip(q[2].astype(np.float32) * (1.25 - .65 * wet if tier > 1 else 1.0) * k, 8, 255).astype(np.uint8)
        make("teeth", "teeth", (.62, .53, .40), .2, (*P["teeth"][:2], dry(P["teeth"], .8 if tier > 1 else 1)), ior=1.55, **coat)
        make("gums", "gums", (.50, .20, .18), .3, (*P["gums"][:2], dry(P["gums"], 1)), ior=1.4, **coat)
        make("tongue", "tongue", (.48, .20, .18), .35, (*P["tongue"][:2], dry(P["tongue"], 1)), ior=1.4, **coat)
        names = {"teeth": "teeth", "gums": "gums", "tongue": "tongue"}
    else:
        r = np.clip(sheet(P, 2).astype(np.float32) * (1.2 - .65 * wet), 20, 255).astype(np.uint8)
        make("teeth", "teeth", (.60, .50, .38), .25, (sheet(P, 0), sheet(P, 1), r), ior=1.5)
        if tier >= 4:
            m = scene.materials["teeth"]
            m.maps.pop("roughness")
            scene.textures.pop("teeth_rough", None)
            m.roughness = float(.36 - .16 * wet)
        names = dict.fromkeys(("teeth", "gums", "tongue"), "teeth")
    make("mouth", "mouth", (.16, .035, .03), .35, P["mouth"], ior=1.4, **coat)
    if tier >= 4:
        for k in ("normal", "roughness"):
            scene.textures.pop(scene.materials["mouth"].maps.pop(k), None)
    return names


def apply(ch, scene, tier, opts):
    t = opts.get("texture_size")
    if tier >= 5:  # one flat colour: the mouth of the low poly tier is hardly ever open
        scene.add_material(Material("mouth", "mouth", (.10, .02, .018), .5))
        return
    width = SIZE[tier] if not t else int(np.clip(t // 2, 256, SIZE[tier] * 2))
    D = shape.plan(ch)
    T = ch.cached("mouth.frames", lambda: shape.frames(ch.shape.V), id(ch.shape))
    P = pictures(ch, D, tier, width)
    build(ch, scene, tier, opts, D, T, materials(ch, scene, tier, P))
