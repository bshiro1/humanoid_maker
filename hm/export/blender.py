"""The formats that need Blender: FBX, ready-to-render .blend files and Alembic hair."""
from __future__ import annotations

import json
import pathlib
import tempfile
import time

import numpy as np

from . import glb, materials

HERE = pathlib.Path(__file__).resolve().parents[1] / "blender"


def save_geo(folder, levels, rig, many):
    """Everything the Blender side needs, as plain arrays."""
    import dataclasses

    d = pathlib.Path(folder)
    out = []
    for li, lv in enumerate(levels):
        gs = []
        for gi, g in enumerate(lv["geos"]):
            uv, uvF = g.uv.astype(np.float64), g.uvF
            scales = {i: lv["looks"][m].uv_scale for i, m in enumerate(g.materials) if m in lv["looks"] and lv["looks"][m].uv_scale}
            if scales:  # tiling is written into the uvs, so it works in every engine
                cu = uv[uvF]
                for i, k in scales.items():
                    cu[g.fmat == i] *= np.asarray(k)
                uv, uvF = np.unique(cu.reshape(-1, 2), axis=0, return_inverse=True)
                uvF = uvF.reshape(g.uvF.shape)
            names = list(g.morphs)
            z = dict(V=g.V, F=g.F, uv=uv, uvF=uvF, N=g.N, fmat=g.fmat, J=g.joints, W=g.weights, morph_at=np.r_[0, np.cumsum([len(g.morphs[n][0]) for n in names])].astype(np.int64))
            if names:
                z |= dict(morph_i=np.concatenate([g.morphs[n][0] for n in names]), morph_d=np.concatenate([g.morphs[n][1] for n in names]))
            f = f"g{li}_{gi}.npz"
            np.savez(d / f, **z)
            gs.append(dict(file=f, name=g.name, role=g.role, flat=g.flat, two_sided=g.two_sided, materials=g.materials, morphs=names))
        looks = {n: dataclasses.asdict(L) for n, L in lv["looks"].items()}
        for L in looks.values():  # these formats cannot point at a packed picture of roughness and metal, so they get its averages (a factor of 1 would make everybody a metal statue)
            o = lv["images"].get(L["images"].get("orm"))
            if o is not None:
                k = o.data.reshape(-1, o.data.shape[2])[::max(1, o.data.shape[0] * o.data.shape[1] // 65536)].mean(0) / 255
                L["roughness"], L["metallic"] = float(k[1]) * L["roughness"], float(k[2] * L["metallic"]) if k[2] > .4 else 0.0
        out.append(dict(tier=lv["tier"], suffix=f"_LOD{li}" if many else "", geos=gs, looks=looks))
    r = dict(names=rig.names, source=rig.source, kind=rig.kind, parents=rig.parents.tolist(), world=rig.world.tolist(), length=rig.length.tolist(), twist=rig.twist)
    (d / "export.json").write_text(json.dumps(dict(rig=r, levels=out), default=glb._plain), encoding="utf8")


def write_textures(levels, folder, engine=None):
    """Image files next to the model. Returns {image name: path} for the material slots and the list of extra files.
    Unity also gets a mask map (metallic, occlusion, 0, smoothness), Unreal gets normal maps with green flipped (DirectX)."""
    d = pathlib.Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    out, extra = {}, []
    for lv in levels:
        for im in lv["images"].values():
            I = im
            if engine == "unreal" and im.slot == "normal":
                a = im.data[..., :3].copy()
                a[..., 1] = 255 - a[..., 1]
                I = materials.encode(materials.Image(im.name, a, "normal"), "png" if im.mime.endswith("png") else "jpeg")
            p = d / f"{im.name}.{'jpg' if I.mime.endswith('jpeg') else I.mime.split('/')[-1]}"
            if engine != "unity" or im.slot != "orm":  # Unity reads the mask map below instead
                p.write_bytes(I.file)
                out[im.name] = str(p)
            if engine == "unity" and im.slot == "orm":
                a = im.data
                m = materials.encode(materials.Image(im.name, np.dstack([a[..., 2], a[..., 0], np.zeros_like(a[..., 0]), 255 - a[..., 1]]), "mask"), "png")
                q = d / f"{im.name.removesuffix('_orm')}_mask.png"
                q.write_bytes(m.file)
                extra.append(str(q))
    return out, extra


def fbx(path, levels, rig, name, spec, engine=None, clips=()):
    from ..render import worker

    path = pathlib.Path(path).resolve()
    tex, extra = write_textures(levels, path.parent / f"{path.stem}_textures", engine)
    with tempfile.TemporaryDirectory(prefix="hm_fbx_", ignore_cleanup_errors=True) as d:
        save_geo(d, levels, rig, len(levels) > 1)
        takes = []
        for i, (c, turns, place) in enumerate(clips):
            m = c.get("morphs") or {}
            np.savez(pathlib.Path(d) / f"clip{i}.npz", turns=turns, place=place, **{f"m_{k}": np.asarray(x, np.float32) for k, x in m.items()})
            takes.append(dict(name=c["name"], fps=c["fps"], file=f"clip{i}.npz"))
        worker().call({"op": "script", "file": str(HERE / "export_fbx.py"), "args": {"data": d, "out": str(path), "textures": tex, "clips": takes, "hips": rig.names[rig.index("hips")]}})
    return dict(bytes=path.stat().st_size, triangles=[sum(g.triangles() for g in lv["geos"]) for lv in levels], joints=len(rig.names), images=len(tex), textures=sorted(set(tex.values()) | set(extra)))


def other(path, level, rig, name, spec, clips=()):
    """.usdz (with the first clip) and .obj (still): Blender makes them from a plain .glb of one level"""
    from ..render import worker
    from . import glb

    path = pathlib.Path(path).resolve()
    with tempfile.TemporaryDirectory(prefix="hm_other_", ignore_cleanup_errors=True) as d:
        g = pathlib.Path(d) / f"{path.stem}.glb"
        glb.write(g, [level], rig, name, spec, "files", False, clips=clips[:1] if path.suffix == ".usdz" else ())
        r = worker().call({"op": "script", "file": str(HERE / "export_other.py"), "args": {"file": str(g), "out": str(path)}})
    if not path.exists():
        raise RuntimeError(f"Blender did not write {path.name}")
    return dict(bytes=path.stat().st_size, triangles=[sum(g.triangles() for g in level["geos"])], joints=len(rig.names), **r)


def _attach_uv(uv, part):
    """Head, body and mouth share the same uv square. Hair roots need an address that is unique, so each part moves to its own quarter."""
    from .. import model

    b = model.base()
    off = np.zeros((len(b.part_names), 2))
    for i, n in enumerate(("head", "body", "mouth")):
        off[b.part_names.index(n)] = [(0, 0), (.5, 0), (0, .5)][i]
    return uv * .4999 + off[part][..., None, :] if uv.ndim == 3 else uv * .4999 + off[part]


def root_address(surface):
    """uv in the attach layout for hair roots given as (base triangles, barycentric)."""
    from .. import geom, model

    b = model.base()
    tri, bary = np.asarray(surface[0], np.int64), np.asarray(surface[1], np.float64)
    f = b.faces_of("head", "body", "mouth")
    F, U = b.F[f], b.uv_faces[f]
    T = np.concatenate([F[:, c] for c in ([0, 1, 2], [0, 2, 3], [0, 1, 3], [1, 2, 3])]).astype(np.int64)
    TU = np.concatenate([U[:, c] for c in ([0, 1, 2], [0, 2, 3], [0, 1, 3], [1, 2, 3])])
    part = np.tile(b.part[f], 4)
    n = b.nv
    o = np.argsort(T, 1)
    key = np.take_along_axis(T, o, 1)
    TU = np.take_along_axis(TU, o, 1)
    key = (key[:, 0] * n + key[:, 1]) * n + key[:, 2]
    s = np.argsort(key, kind="stable")
    q = np.argsort(tri, 1)
    k = np.take_along_axis(tri, q, 1)
    k = (k[:, 0] * n + k[:, 1]) * n + k[:, 2]
    at = np.minimum(np.searchsorted(key[s], k), len(s) - 1)
    hit = key[s][at] == k
    j = s[at]
    uv = np.einsum("nk,nkd->nd", np.take_along_axis(bary, q, 1), _attach_uv(b.uv[TU[j]], part[j]))
    return uv, hit


def studio(ch, folder, name, fmt, tiers, o, warn):
    """.blend (everything) or .abc (hair strands). Always tier 1 unless only other tiers were asked for."""
    from .. import geom, model, tiers as tiers_
    from ..render import worker
    from . import bones, export_scene

    t0 = time.perf_counter()
    b = model.base()
    tier = 1 if 1 in tiers or fmt == "abc" else min(tiers)
    sc = export_scene(ch, tier, o)
    if tier == 5:  # the low-poly figure has its own joints
        from ..stylized import little

        ch = little(ch)
    if fmt == "abc" and not sc.strands:
        warn.append("there is no strand hair to write as Alembic")
        return []
    up = np.array([0, float(sc.meta.get("lift", 0.0)), 0])  # shoes raise the points of a scene: the joints go up with them
    rig = bones.build(ch.shape.J + up, o["naming"], "a", True, o["fingertips"], o["root_bone"])
    out = (pathlib.Path(folder) / f"{name}.{fmt}").resolve()
    with tempfile.TemporaryDirectory(prefix="hm_blend_") as tmp:
        d = pathlib.Path(tmp)
        js = dict(weights={}, roots={}, rig=dict(names=rig.names, kind=rig.kind, parents=rig.parents.tolist(), world=rig.world.tolist(), length=rig.length.tolist(),
                                                 twist=[dict(t, bone_name=rig.names[rig.index(t["bone"])], source_name=rig.names[rig.index(t["source"])]) for t in rig.twist]))
        if fmt == "blend":
            for i, m in enumerate(sc.meshes):
                if m.W is not None:
                    J, W = tiers_.top_weights((m.W @ rig.to).tocsr(), o["influences"] or 8)
                    np.save(d / f"wj{i}.npy", J), np.save(d / f"ww{i}.npy", W)
                    js["weights"][m.name] = [f"wj{i}.npy", f"ww{i}.npy"]
            body = next(m for m in sc.meshes if m.role == "body")
            part = np.array([b.part_names.index({"skin_head": "head", "skin_body": "body"}.get(n, "mouth")) for n in body.materials])[body.fmat]
            keep = np.ones(body.F.shape, bool)
            keep[body.F[:, 2] == body.F[:, 3], 3] = False
            if tier < 5:  # where strand hair stands on the skin; the low-poly figure has neither strands nor the uvs of the person
                np.save(d / "attach.npy", _attach_uv(np.asarray(body.uv, np.float64)[body.uvF], part)[keep])
                js["attach"] = "attach.npy"
            surf = None
            for i, s in enumerate(sc.strands):
                at = s.surface
                if at is None:  # hair that does not say where it grows: the nearest skin will do
                    surf = surf or geom.Surface(ch.shape.V + up, b.F[b.faces_of("head", "body")])
                    tri, bary, _, _ = surf.closest(np.asarray(s.P)[:, 0].astype(np.float64))
                    at = (surf.T[tri], bary)
                uv, hit = root_address(at)
                if not hit.all():
                    warn.append(f"{s.name}: {int((~hit).sum())} hair roots are not on the skin")
                np.save(d / f"root{i}.npy", uv)
                js["roots"][s.name] = f"root{i}.npy"
            if sc.pose is not None:  # our matrices belong to 88 bones, the file has more: twist bones are driven, the rest is one to one
                M = np.tile(np.eye(4), (len(rig.names), 1, 1))
                G = model.pose_transforms(ch.shape.J, __import__("hm.poses", fromlist=["pose"]).pose(ch.values, ch.shape.J))[0]
                for i, (n, k) in enumerate(zip(rig.source, rig.kind)):
                    if n in b.joint_names:
                        j = b.joint_names.index(n)
                        M[i] = G[j] @ np.block([[np.eye(3), -(ch.shape.J[j] + up)[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
                        M[i][:3, 3] += up
                np.save(d / "pose.npy", M)
                js["pose"] = "pose.npy"
            js["clips"] = []
            if o["animations"] or o.get("says"):
                from . import motion

                for k, c in enumerate((motion.sample(ch, o["animations"], warn) if o["animations"] else []) + (motion.spoken(ch, o["says"]) if o.get("says") else [])):
                    np.save(d / f"clip{k}.npy", motion.moved(rig, *motion.local(ch.shape.J, rig, o | {"scale": 1.0}, c)).astype(np.float32))
                    js["clips"].append({"name": c["name"], "fps": c["fps"], "loop": bool(c["loop"]), "turns": f"clip{k}.npy", "shapes": {n: np.asarray(v, float).round(4).tolist() for n, v in (c["morphs"] or {}).items() if np.max(v) > .001}})
        sc.save(d)
        (d / "rig.json").write_text(json.dumps(js, default=glb._plain), encoding="utf8")
        r = worker().call({"op": "script", "file": str(HERE / "export_blend.py"), "args": {"scene": str(d), "out": str(out), "format": fmt, "pack": o["pack"], "lossless": o["texture_format"] == "png", "render": o.get("render"), "scale": o["scale"]}})
    if fmt == "abc":
        return [dict(f, format="abc", tiers=[tier], lift=up[1], seconds=round(time.perf_counter() - t0, 2)) for f in r["files"]]
    tex = sorted(str(p) for p in (out.parent / f"{out.stem}_textures").glob("*")) if not o["pack"] else []
    return [dict(file=str(out), format="blend", tiers=[tier], lift=up[1], bytes=out.stat().st_size, textures=tex, joints=len(rig.names), seconds=round(time.perf_counter() - t0, 2), **r)]
