"""Skin: colour, relief, shine, make-up and marks for head and body."""
from __future__ import annotations

import functools
import hashlib
import types

import numpy as np


def fold_geometry(scene, cv):
    """Press the wide folds into the mesh itself and leave only the rest for the texture, so they cast real shadows."""
    from .. import geom
    from .canvas import _bil, up

    body = next((m for m in scene.meshes if m.role == "body" and not m.meta.get("lod")), None)
    if body is None or not np.abs(cv.fold).max() > 5:
        return
    name = "skin_" + cv.part
    f = body.fmat == body.materials.index(name)
    F, U = body.F[f], body.uvF[f]
    vid, first = np.unique(F.ravel(), return_index=True)
    uv = body.uv[U.ravel()[first]]
    d = np.array([_bil(cv.fold, float(u), 1 - float(v)) for u, v in uv], np.float32)
    keep = np.isin(vid, np.setdiff1d(F, body.F[~f]))  # the border to other parts stays where it is
    d = np.where(keep, d, 0)
    if not np.abs(d).max() > 5:
        return
    N = geom.vertex_normals(body.V, body.F)
    full = np.zeros(len(body.V), np.float32)
    full[vid] = d
    body.V = (body.V + N * full[:, None] * 1e-6).astype(np.float32)
    done = geom.UVRaster(body.uv, U, cv.C).interpolate(full, F)
    if cv.h is not None:
        cv.h -= up(np.where(cv.A.mask, done, 0).astype(np.float32), cv.size)


@functools.lru_cache(maxsize=1)
def _elsewhere():
    """Groups of controls the skin never looks at: a red jacket or another pose needs no new skin."""
    from .. import registry

    P = registry.params()
    worn = {k.split(".")[0] for k in P if k.endswith(".item")} - {"hat", "head", "mask", "glasses", "piercing", "nails", "patch"}
    return worn | {"outfit", "pose", "low_poly", "hair"}


def _key(ch):
    from .. import hair

    e, skip = ch.expression(), _elsewhere()
    return [{k: x for k, x in ch.values.items() if k.split(".")[0] not in skip or k == "eyes.tear_tracks"}, ch.face_seed, ch._heel(), {k: round(float(x), 4) for k, x in e.items()}, _digest(hair.skin_masks(ch)), _digest(hair.shade(ch, all=True))]


def _digest(x):
    h = hashlib.sha1()
    for k, a in sorted(x.items()) if isinstance(x, dict) else enumerate(x if isinstance(x, (list, tuple)) else [x]):
        h.update(str(k).encode())
        h.update(np.ascontiguousarray(a).tobytes() if isinstance(a, np.ndarray) else repr(a).encode())
    return h.hexdigest()


def _maps(ch, scene, part, size, tier, wrinkles):
    """Everything painted for one part: ({map: (picture, kind)}, numbers of the material, what fold_geometry needs)"""
    from . import paint

    cv = paint.paint(ch, part, size, tier)
    if part == "head" and tier <= 2:
        fold_geometry(scene, cv)
    rough, spec, metal = paint.surface_maps(cv)
    maps, params = {"base_color": ("color", cv.base_color(), "srgb"), "roughness": ("roughness", rough, "data"), "specular": ("specular", spec, "data")}, {}
    if metal is not None:
        maps["metallic"] = "metallic", metal, "data"
    if cv.film > 0:
        params.update(coat=.08 + .75 * cv.film, coat_roughness=.30 - .24 * cv.film)
    if tier == 1:
        d, k = cv.displacement()
        maps["displacement"] = "height", d, "data"
        params["displacement_scale"] = k
    else:
        maps["normal"] = "normal", cv.normal(), "data"
    if part == "head" and tier <= 2:
        maps["subsurface"] = "scatter", paint.scatter_map(cv), "data"
    if part == "head" and wrinkles:  # for engines: folds that a shader blends in with the expression
        from . import expression_maps

        folds, where = expression_maps.maps(ch, cv)
        maps["wrinkle_normal"] = "wrinkle_normal", folds, "data"
        maps["wrinkle_mask"] = "wrinkle_mask", where, "data"
        params["wrinkle_drivers"] = expression_maps.DRIVERS
    return maps, params, types.SimpleNamespace(part=cv.part, fold=cv.fold, C=cv.C, A=cv.A, size=cv.size, h=None) if part == "head" and tier <= 2 else None


def apply(ch, scene, tier, opts):
    from .. import tiers
    from ..scene import Material
    from . import paint, pigment

    size = int(opts.get("texture_size", tiers.TEXTURE[tier]))
    m, b, tint = paint.tone(ch)
    key = _key(ch) if tier > 1 else None
    for part in ("head", "body"):
        if part in opts.get("skin_skip", ()):
            continue
        n = min(size, int(opts.get("body_texture", size))) if part == "body" else size  # a picture of the face hardly shows the body
        folds, new = part == "head" and bool(opts.get("wrinkle_maps")), []

        def make():
            new.append(1)
            return _maps(ch, scene, part, n, tier, folds)

        maps, params, light = ch.cached(f"skin.{part}.{tier}.{n}.{folds}", make, key) if tier > 1 and n <= 2048 else make()
        if light is not None and not new:
            fold_geometry(scene, light)
        name = "skin_" + part
        mat = Material(name, "skin", tuple(pigment.rgb(m, b) * tint), .45)
        for k, (end, picture, kind) in maps.items():
            mat.maps[k] = scene.add_texture(f"{name}_{end}", picture.copy(), kind)
        mat.params.update(params, sss_radius=pigment.scatter(m, b))
        scene.add_material(mat)
