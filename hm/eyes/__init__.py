"""Eyes for every tier: eyeballs, tear film, inner corner, tears. Plugged in through `apply` (see docs/ARCHITECTURE.md).

    from hm.eyes import iris_colour
    left, right = iris_colour(ch)      # linear RGB, for tiers that only need a flat colour
"""
from __future__ import annotations

import cv2
import numpy as np

from ..scene import Material
from . import ball, colour, iris, lids, patterns, realtime, sclera
from .look import MAGNIFY, look, mean_colour, structure_args

F = np.float32
SIZE = {1: 4096, 2: 2048, 3: 1024, 4: 512, 5: 256}  # pixels of the eyeball picture


def iris_colour(ch):
    """Average iris colour of the left and the right eye as linear RGB tuples."""
    return mean_colour(ch, "l"), mean_colour(ch, "r")


def _hash(q):
    return {k: (np.asarray(x).round(5).tolist() if isinstance(x, (np.ndarray, tuple)) else x) for k, x in q.items()}


# ---------------------------------------------------------------- pictures shared by the tiers
def polar(ch, q, size):
    """Iris picture (linear RGB), light it gives off (or None) and its structure, in the polar layout of iris.py."""
    art = q["artificial"]
    if art not in ("none", "glass"):
        def make():
            rgb, light, z = patterns.artificial(art, (size // 4, size), iris.R0, iris.R1, q["artificial_colour"], q["palette"])
            H = size // 4
            return rgb, light, dict(Z=z[::-1, ::-1], shape=(H, size), dr=(iris.R1 - iris.R0) / H)
        return ch.cached(f"eyes.artificial.{size}", make, art, _hash(q)["artificial_colour"])
    a = structure_args(ch, q)
    if art == "glass":
        a |= dict(crypts=.1, furrows=0.0, detail=.3, wavy=.2)
    st = ch.cached(f"eyes.structure.{size}.{a['cover'] > .5}", lambda: iris.structure(size=size, **a), a)
    pal = dict(q["palette"])
    if q["central"] > 0:
        pal["pig"], pal["pig_d"] = tuple(float(x) for x in colour.lin_to_lab(q["central_colour"])), 0.0
    sec = colour.palette(tuple(float(x) for x in colour.lin_to_lab(q["sector_colour"])), (30, 5, 10), abl_d=.6)["cil"]
    k = [pal, q["central"], q["sector"], q["sector_angle"], _hash(q)["sector_colour"], q["freckles"], q["limbal"], a]
    rgb = ch.cached(f"eyes.iris.{size}.{q['side']}", lambda: iris.paint(st, pal, q["central"], q["sector"], q["sector_angle"], sec, q["freckles"], q["limbal"], a["seed"]), k)
    return rgb, None, st


def white_and_edge(ch, q, size, share, encode=False):
    """Colour of the white (linear, or with encode perhaps sRGB bytes already) and opacity of the shell, with everything drawn on the surface."""
    w = q["white"]
    seed = int(ch.rng("eyes", "vessels", q["seed"]).integers(2 ** 31))

    plain = not (q["arcus"] or q["cloud"] or q["contact"] != "none" or q["blood_spot"])

    def base():
        if encode and plain and q["sclera"] is None:
            return sclera.white(seed, size, share, **w, encode=True)
        c = sclera.white(seed, size, share, **w)
        if q["sclera"] is not None:
            grey = c.mean(-1, keepdims=True) / .68
            c = c * .04 + np.asarray(q["sclera"], F) * .96 * (.25 + .75 * grey)
        return c
    c = ch.cached(f"eyes.white.{size}.{share}.{q['seed']}", base, seed, w, q["sclera"], plain, encode)
    a, m = ch.cached(f"eyes.edge.{size}.{share}.{q['seed']}", lambda: sclera.edge(seed, size, share, q["rx"], q["ry"], q["soft"], q["arcus"], q["cloud"]), seed, q["rx"], q["ry"], q["soft"], q["arcus"], q["cloud"])
    if plain:
        return c, a

    def extra():
        n = int(size * min(share * 1.75, 1) / 2) * 2
        o = (size - n) // 2
        cut = (slice(o, o + n), slice(o, o + n))
        rgb, al = c.copy(), a.copy()
        if q["blood_spot"]:
            rgb *= np.exp(-sclera.patch(seed, size, share, q["blood_spot"])[..., None] * np.array([.55, 4.6, 4.8], F))
        x = (np.arange(o, o + n) + .5) / size * 2 - 1
        X, Y = np.meshgrid(x, -x)
        f = np.hypot(X, Y)
        s = np.where(f < share, f * sclera.LIMBUS / share, sclera.LIMBUS + (f - share) / (.955 - share) * (sclera.SEEN - sclera.LIMBUS))
        mk = m[cut][..., None]
        grey = np.array([.60, .62, .62]) if q["cloud"] <= 0 else np.array([.25, .275, .285]) * (1 - q["cloud"]) + np.array([.50, .555, .59]) * q["cloud"]  # a thin haze is darker than the white
        rgb[cut] = rgb[cut] * (1 - mk) + grey * mk
        if q["contact"] != "none":
            cc, ca = patterns.contact(q["contact"], s, np.arctan2(Y, X), q["contact_colour"], q["pupil"])
            al0 = al[cut]
            na = ca + al0 * (1 - ca)
            rgb[cut] = (cc * ca[..., None] + rgb[cut] * (al0 * (1 - ca))[..., None]) / np.maximum(na, 1e-5)[..., None] * (na > 1e-5)[..., None] + rgb[cut] * (na <= 1e-5)[..., None]
            al[cut] = na
        return rgb.astype(F), al.astype(F)
    return ch.cached(f"eyes.surface.{size}.{q['side']}", extra, seed, w, q["sclera"], q["rx"], q["ry"], q["soft"], q["arcus"], q["cloud"], q["contact"], _hash(q)["contact_colour"], q["pupil"], q["blood_spot"])


# ---------------------------------------------------------------- tier 1
def _cinematic(ch, scene, q, opts):
    s, side = q["side"], q["sign"]
    c, r = ch.shape.eye[s]
    size = int(min(opts.get("texture_size", 8192) // 2, 4096))
    share = .25
    rgb, light, st = polar(ch, q, size)
    key = "" if q["shared"] else "_" + s
    if f"iris{key}" not in scene.materials:
        k = _hash({k: x for k, x in q.items() if k not in ("seed", "side", "sign", "pupil", "white", "shape")})
        col = ch.cached(f"eyes.t1.iris.{key}.{size}", lambda: colour.to_srgb8(rgb), k, structure_args(ch, q), size)
        nrm = ch.cached(f"eyes.t1.normal.{key}.{size}", lambda: iris.normal_map(st, 1.0 + .5 * ch["eyes.iris_depth"], bowl=1.0), q["artificial"], structure_args(ch, q), size, ch["eyes.iris_depth"])
        maps = {"base_color": scene.add_texture(f"iris{key}_color", col), "normal": scene.add_texture(f"iris{key}_normal", nrm, "data")}
        P = {"mode": "iris", "tile": 1, "normal_strength": 1.0}
        if light is not None:
            maps["emission"] = scene.add_texture(f"iris{key}_light", colour.to_srgb8(light))
            P |= {"emission_color": (1, 1, 1), "emission_strength": 5.0}
        elif q["glow"] and q["glow_part"] in ("iris", "ring", "all"):
            H, W = rgb.shape[:2]
            rr = (iris.R1 - (np.arange(H) + .5) / H * (iris.R1 - iris.R0))[:, None]
            g = np.exp(-((rr - 5.35) / .28) ** 2) if q["glow_part"] == "ring" else np.clip((rgb.mean(-1) / max(float(rgb.mean()), 1e-3)) ** 1.3, 0, 2.4) * .42 * patterns.smooth(6.0, 5.0, rr)
            maps["emission"] = scene.add_texture(f"iris{key}_light", colour.to_srgb8(g[..., None] * q["glow_colour"] * np.ones((H, W, 1))))
            P |= {"emission_color": (1, 1, 1), "emission_strength": 2.4 * q["glow"]}
        scene.add_material(Material(f"iris{key}", "eye", tuple(mean_colour(ch, s)), .62, maps=maps, params=P))
        dark = np.maximum(q["pupil_colour"], .0006)
        cat = np.array([.46, .43, .36])
        P = {"mode": "lens", "specular": .25 * q["cataract"]}
        if q["glow"] and q["glow_part"] in ("pupil", "all"):
            P |= {"emission_color": tuple(q["glow_colour"]), "emission_strength": 4.0 * q["glow"]}
        scene.add_material(Material(f"lens{key}", "eye", tuple(dark + (cat - dark) * q["cataract"] ** .8), .25, params=P))
    white, al = white_and_edge(ch, q, size, share, encode=True)
    wkey = "_" + s
    k = [_hash({k: x for k, x in q.items() if k in ("white", "sclera", "rx", "ry", "soft", "arcus", "cloud", "contact", "contact_colour", "blood_spot", "pupil", "seed")}), size]
    maps = {"base_color": scene.add_texture(f"eye{wkey}_color", ch.cached(f"eyes.t1.white.{s}", lambda: white if white.dtype == np.uint8 else colour.to_srgb8(white), k)),
            "alpha": scene.add_texture(f"eye{wkey}_alpha", ch.cached(f"eyes.t1.alpha.{s}", lambda: (np.clip(al, 0, 1) * 255 + .5).astype(np.uint8)[..., None], k), "data")}
    P = {"mode": "shell", "ior": 1.376, "wet_roughness": .060 - .025 * q["wet"] + .30 * q["dull"], "bump": 3.4e-5 * (1 - .5 * q["wet"]) + 4e-5 * q["dull"], "specular": .5 - .35 * q["dull"]}
    if q["sclera"] is not None and sum(q["sclera"]) < .1:
        P |= {"sss_weight": 0.0}
    if q["glow"] and q["glow_part"] == "all":
        P |= {"emission_color": tuple(q["glow_colour"]), "emission_strength": 1.1 * q["glow"]}
    scene.add_material(Material(f"eye{wkey}", "eye", (.68, .62, .58), .06, maps=maps, params=P))
    a = np.concatenate([np.linspace(0, .37, 25)[1:], np.linspace(.37, .50, 13)[1:], np.linspace(.50, 1.25, 31)[1:], np.linspace(1.25, 1.69, 9)[1:], np.linspace(1.69, 3.0, 9)[1:]])
    a[np.argmin(np.abs(a - .415))] = sclera.LIMBUS / sclera.BALL
    m, _, _ = ball.shell(f"eye_{s}", f"eye_{s}", c, r, side, f"eye{wkey}", share, a, 176)
    scene.add_mesh(m)
    im = ball.iris_mesh(f"iris_{s}", f"eye_{s}", c, r, side, [f"iris{key}", f"lens{key}"], st, q["shape"], q["pupil"] / MAGNIFY, q["root"], turn=0.0 if s == "l" else .37, relief=(1 + .4 * ch["eyes.iris_depth"]) * (.25 if q["artificial"] == "glass" else 1))
    scene.add_mesh(im)
    _wet(ch, scene, 1, q, opts)


def waterline(ch):
    """Colour of a pencil line on the wet edge of the lids (linear RGB), also when it comes with a complete make-up look."""
    from .. import registry

    c = ch.values.get("eyeliner.waterline", "")
    if not c and ch.values.get("makeup.look", "none") != "none":
        try:
            from ..skin.makeup import chosen
            c = chosen(ch)["waterline"]
        except (ImportError, KeyError):
            c = ""
    return tuple(registry.linear(c)) if c else None


def _wet(ch, scene, tier, q, opts):
    """Tear film and inner corner, attached to the lids."""
    from ..skin import paint

    if q["flesh"] == "none":  # a machine eye has neither tears nor flesh
        return
    beast = np.array([.075, .060, .054], np.float32) if q["flesh"] == "dark" else np.ones(3, np.float32)
    s, side = q["side"], q["sign"]
    L = lids.Lids(ch, s, smooth=tier == 1)
    v = ch.values
    dark = round(paint.darkness(paint.tone(ch)[0]), 2)
    if "tear" not in scene.materials:
        scene.add_material(Material("tear", "tear", (.58, .47, .43), .03, alpha=.26, params={"ior": 1.336, "clear": tier == 1}))
    per, rows = {1: (6, 9), 2: (2, 4), 3: (1, 3)}[tier]
    film = lids.film(L, f"tear_{s}", side, "tear", v["eyes.wetness"] * (1 - q["dull"]), v["eyes.tears"], per, rows)
    scene.add_mesh(lids.settle(ch, film, rows, s, opts.get("posed", True)))
    if v["eyes.tear_tracks"] > .02:
        for m in lids.tracks(ch, f"tear_track_{s}", side, "tear", v["eyes.tear_tracks"], ch.rng("eyes", "tracks", s), across={1: 11, 2: 6, 3: 4}[tier], detail={1: 1.0, 2: .45, 3: .22}[tier]):
            scene.add_mesh(m)
    if tier <= 3 and v["eyes.dull"] < 1:
        rim_red = float(np.clip(v["eyes.corner_redness"] + .6 * v["eyes.redness"] + .5 * v["eyes.tears"], -1, 1.5))
        if "eye_edge" not in scene.materials:
            pen = waterline(ch)
            c, a = ch.cached("eyes.lid_edge", lambda: lids.edge_picture(int(ch.rng("eyes", "corner").integers(2 ** 31)), rim_red, paint=pen, dark=dark), ch.face_seed, rim_red, pen, dark)
            maps = {"base_color": scene.add_texture("eye_edge_color", colour.to_srgb8(c * beast)), "alpha": scene.add_texture("eye_edge_alpha", (a * 255 + .5).astype(np.uint8)[..., None], "data")}
            scene.add_material(Material("eye_edge", "flesh", (.58, .27, .22), .16, maps=maps, params={"cinematic": tier == 1}))
        scene.add_mesh(lids.edge(L, f"eye_edge_{s}", side, "eye_edge", *{1: (6, 7), 2: (2, 4), 3: (1, 3)}[tier]))
    red = float(np.clip(v["eyes.corner_redness"] + .5 * v["eyes.redness"] + .3 * v["eyes.tears"], -1, 1.5))
    if "eye_corner" not in scene.materials:
        c, a = ch.cached("eyes.corner", lambda: lids.corner_picture(int(ch.rng("eyes", "corner").integers(2 ** 31)), red, white=q["sclera"], dark=dark), ch.face_seed, red, q["sclera"], dark)
        maps = {"base_color": scene.add_texture("eye_corner_color", colour.to_srgb8(c * beast)), "alpha": scene.add_texture("eye_corner_alpha", (a * 255 + .5).astype(np.uint8)[..., None], "data")}
        scene.add_material(Material("eye_corner", "flesh", (.62, .27, .22), .10 + .35 * q["dull"], maps=maps, params={"cinematic": tier == 1}))
    scene.add_mesh(lids.corner(L, f"eye_corner_{s}", side, "eye_corner", v["eyes.corner_size"], *((48, 40) if tier == 1 else (15, 12) if tier == 2 else (9, 7)), seed=int(ch.rng("eyes", "corner", s).integers(2 ** 31))))


def eyes(ch):
    """Numbers for both eyes. `shared` is True when one set of iris pictures serves both."""
    out = [look(ch, s) for s in ("l", "r")]
    same = [json_like({k: v for k, v in _hash(q).items() if k not in ("pupil",)}) for q in out]
    for q, (s, sign) in zip(out, ball.SIDES):
        q.update(side=s, sign=sign, seed=s, shared=same[0] == same[1])
    return out


def json_like(x):
    import json

    return json.dumps(x, sort_keys=True, default=str)


def apply(ch, scene, tier, opts):
    qs = eyes(ch)
    if tier == 1:
        for q in qs:
            _cinematic(ch, scene, q, opts)
    elif tier <= 4:
        t = opts.get("texture_size")
        size = SIZE[tier] if not t else int(np.clip(t // 2, 128, SIZE[tier] * 2))
        realtime.build(ch, scene, tier, qs, opts, size, polar, white_and_edge, _wet)
