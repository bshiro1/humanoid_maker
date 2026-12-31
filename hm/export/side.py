"""Pictures that only a real skin or hair shader reads. They are written next to the model and listed under "textures" and `side` in the
.humanoid.json, a plain glb or fbx material never mentions them.

    wrinkle_normal, wrinkle_mask   folds that come and go with the expression, see hm/skin/expression_maps.py
    scatter     red = how strongly the surface is curved (255 = a radius of 5 mm or less), green = how thick the flesh is (255 = 30 mm or more,
                ears and nostrils are dark), blue = how far light may spread, a share of `sss_radius` (low on the rims of the eyelids)
    hair_data   what the module of the hair cards stores for its own shader
"""
from __future__ import annotations

import numpy as np

from .. import bake, geom, model

SLOTS = {"wrinkle_normal": "normal", "wrinkle_mask": "mask", "scatter": "mask", "hair_data": "mask"}
CURVE, THICK = 200.0, .030  # one over metres that means 255; metres of flesh that mean 255


def curvature(V, F, ids, soft=4):
    """How much the surface bends outward, 1 / metres: the mean over the edges of a vertex, smoothed."""
    N = geom.vertex_normals(V, F)
    e = geom.unique_edges(F)
    e = e[0] if isinstance(e, tuple) else e
    d, n = V[e[:, 1]] - V[e[:, 0]], N[e[:, 1]] - N[e[:, 0]]
    c = (d * n).sum(1) / np.maximum((d * d).sum(1), 1e-12)
    k, w = np.zeros(len(V)), np.zeros(len(V))
    for a in (0, 1):
        np.add.at(k, e[:, a], c), np.add.at(w, e[:, a], 1.0)
    k /= np.maximum(w, 1)
    for _ in range(soft):
        s = np.zeros(len(V))
        np.add.at(s, e[:, 0], k[e[:, 1]]), np.add.at(s, e[:, 1], k[e[:, 0]])
        k = .5 * k + .5 * s / np.maximum(w, 1)
    return k


def scatter(ch, scene, size=1024):
    """Adds maps["scatter"] to the skin materials."""
    b = model.base()
    size = int(size)

    def make():
        V = ch.shape.V.astype(np.float64)
        F = b.F[b.faces_of("head", "body")]
        ids = np.unique(F)
        c, t = np.zeros(b.nv), np.ones(b.nv)
        c[ids] = curvature(V, F, ids)[ids]
        t[ids] = geom.Surface(V, F).thickness(V[ids], geom.vertex_normals(V, F)[ids], 40, THICK, .0004) / THICK
        for e in ("left_eye", "right_eye"):  # eyelids are thin, but the eyeball behind them lets no light through: they must not glow like ears
            t = np.maximum(t, np.clip((.027 - np.linalg.norm(V - ch.shape.J[b.joint_names.index(e)], axis=1)) / .008, 0, 1))
        out = {}
        for part in ("head", "body"):
            f = b.faces_of(part)
            im = [bake.paint(x, b.F[f], b.uv, b.uv_faces[f], size if part == "head" else size // 2) for x in (np.abs(c) / CURVE, t)]
            a = np.stack([i[0] for i in im] + [np.ones_like(im[0][0])], 2).clip(0, 1)
            out[part] = bake.pad(np.round(a * 255).astype(np.uint8), im[0][1])
        return out

    maps = ch.cached("export_scatter", make, (id(ch.shape), size))
    for part in ("head", "body"):
        mat = scene.materials.get(f"skin_{part}")
        if mat is None or not mat.maps.get("base_color"):
            continue
        a = maps[part]
        s = scene.textures.get(mat.maps.get("subsurface") or "")
        if s is not None:
            import cv2

            a = a.copy()
            s = np.asarray(s.data)
            a[..., 2] = cv2.resize(s if s.ndim == 2 else s[..., 0], a.shape[1::-1], interpolation=cv2.INTER_AREA)
        mat.maps["scatter"] = scene.add_texture(f"skin_{part}_scatter_map", a, "data")


def collect(scene, looks, max_texture=None, prefix="", face_texture=None):
    """{name: Image} of the side pictures; the looks remember them in Look.side."""
    from . import materials

    out, seen = {}, {}
    for n, L in looks.items():
        mat = scene.materials.get(n)
        for slot, kind in SLOTS.items() if mat is not None else ():
            a, src = materials._get(scene, mat, slot), (slot, mat.maps.get(slot))
            if a is None:
                continue
            if src in seen:
                L.side[slot] = seen[src]
                continue
            a = materials._u8(a)
            k = min(a.shape[0] // (2 if slot == "hair_data" and a.shape[0] > 1024 else 1), int((face_texture if face_texture and n.startswith("skin_head") else max_texture) or a.shape[0]))
            a = materials._size(a, k, k) if a.shape[0] == a.shape[1] else a
            name = f"{prefix}{n}_{slot}"
            out[name] = materials.Image(name, a, kind)
            L.side[slot] = seen[src] = name
        if mat is not None and L.side and mat.params.get("wrinkle_drivers"):
            L.hints["wrinkle_drivers"] = mat.params["wrinkle_drivers"]
    return out


def write(images, folder, engine=None, mode="auto", quality=93):
    """{image name: path}. Exact data stays PNG, the big normal map of the folds becomes a fine JPEG, as fine as the pictures in the model."""
    import concurrent.futures

    from . import materials

    folder.mkdir(parents=True, exist_ok=True)

    def one(im):
        a = im.data
        if engine == "unreal" and im.slot == "normal":
            a = a.copy()
            a[..., 1] = 255 - a[..., 1]
        f = materials.encode(materials.Image(im.name, a, im.slot), ("webp" if mode == "webp" else "jpeg") if im.slot == "normal" else "png", quality)
        p = folder / f"{im.name}.{'jpg' if f.mime.endswith('jpeg') else 'png'}"
        p.write_bytes(f.file)
        return im.name, str(p)

    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        return dict(ex.map(one, images.values()))
