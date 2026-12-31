"""Writes a character to files a game engine can use.

    from hm.export import export
    report = export(ch, "C:/game/Assets/Mara", tiers=(2, 3, 4), formats=("glb", "fbx"), engine="unity")

Formats: glb (no Blender needed), vrm (glb with VRM 1.0 data), fbx, blend (tier 1: hair strands, all shaders, ready to render), abc (hair strands
for Unreal grooms). Every call also writes <name>.humanoid.json with the spec, bone and expression maps, materials and spring chains.
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import re
import time

import numpy as np

from .. import credits
from .. import tiers as tiers_
from ..outfit import sleeves
from ..scene import Scene
from . import bones, glb, materials, merge, motion, physics, prep, side

FORMATS = ("glb", "vrm", "fbx", "blend", "abc", "usdz", "obj")
OTHER = ("usdz", "obj")  # Blender makes them from the finest level; they read no colour factor
ENGINES = {  # what each engine likes best; every value can be overridden
    None: {}, "unity": dict(naming="unity", rest_pose="t", lods="nodes"), "unreal": dict(naming="unreal", rest_pose="a"), "godot": dict(naming="godot", rest_pose="t", lods="nodes", leave_out=("specular", "hair_data")), "vrm": dict(naming="vrm", rest_pose="t"),
    "three": dict(naming="mixamo", rest_pose="t", leave_out=("hair_data",), texture_format="webp", compact=True, lods="nodes"), "babylon": dict(naming="mixamo", rest_pose="t", leave_out=("hair_data",), texture_format="webp", compact=True), "roblox": dict(naming="unity", rest_pose="a", twist=False), "blender": {},
}
DEFAULTS = dict(naming="ours", rest_pose="a", twist=None, fingertips=True, root_bone=True, scale=1.0, lods="files", influences=None, morphs=True, morph_normals=None, sparse=True, split_head=True, thickness=None,
                texture_format="auto", quality=93, shade_in_picture=None, max_texture=None, face_texture=None, rich_materials=None, hair_alpha="mask", clear="blend", padding=True, occlusion=True, validate=True, pack=False, chains=True, vrm_meta=None, features=None, scene_options=None, wrinkle_maps=None, leave_out=(), merge="auto", compact=False, animations=(), says="")
HELP = {
    "naming": "bone names: ours, unity, unreal, godot, vrm, mixamo", "rest_pose": "a (arms 45 degrees down) or t", "twist": "forearm, upper arm, thigh and calf helper bones (default: tiers 1-3)", "fingertips": "end joints of the fingers (hand tracking)",
    "root_bone": "a root joint on the floor", "scale": "1 = metres", "lods": "several tiers: files (one file each), nodes (one file, meshes named _LOD0 ...), msft (one file, MSFT_lod)", "influences": "bones per vertex, default 8 for tier 1 and 4 below",
    "morphs": "true, false or a list of expression names", "morph_normals": "store normals with every expression (default: tiers 1-3)", "sparse": "compact blend shapes; turn off for importers that cannot read them", "split_head": "body skin without blend shapes as its own mesh",
    "thickness": "cloth: full, hem, rim or none", "texture_format": "auto, png (lossless), jpeg, webp", "quality": "JPEG quality, 93 when nothing is said; with texture_format jpeg a value of 85 makes files about half as large", "max_texture": "largest texture side in pixels", "face_texture": "another limit for the skin of the head, for example 4096 beside max_texture 1024: a camera near a face needs it, nothing else does", "rich_materials": "clear coat, sheen, specular, anisotropy (default: tiers 1-3)",
    "hair_alpha": "mask (sorts correctly everywhere) or blend (softer)", "clear": "cornea and glass: blend (works everywhere) or transmission", "padding": "bleed colours beyond the uv islands", "occlusion": "shade in eye sockets, ears and folds for the ambient light of the engine", "validate": "re-read and check every file", "pack": "put the textures inside the .blend instead of a folder next to it", "features": "modules to run",
    "chains": "extra joints for hair and cloth that swings: true, false or the largest number of joints", "vrm_meta": "licence fields of a VRM file, for example {\"authors\": [\"Studio\"], \"avatarPermission\": \"everyone\"}",
    "wrinkle_maps": "pictures for skin shaders beside the model: folds that follow the expression, curvature, thickness (default: tiers 1-3 when an engine other than vrm and roblox is named)",
    "shade_in_picture": "hair is darkened by the colour factor of its material, because in a head of hair every hair stands in the shade of others; true = in the picture, for programs that read no factor (default: true for roblox and for an fbx without a named engine)",
    "leave_out": "pictures that the engine would not read: specular, hair_data, scatter ... (default: specular and hair_data for godot, hair_data for three and babylon)",
    "merge": "fewer draw calls: auto (tiers 1 and 2: pieces with the same material become one mesh; tiers 3 and 4: about 7 and 3 surfaces, clothes share one picture), none (every garment stays a mesh of its own, for games that take a hat off), same, atlas",
    "animations": "motion clips to put into the file, for example idle walk; all of them with \"all\"",
    "says": "English words that become clips say_1, say_2 ... with lips, eyes and hands, for Unreal, Blender and others that cannot read words themselves; | between two clips",
    "compact": "glb: directions, blend shapes and clips in half the room (KHR_mesh_quantization; the default for three and babylon, which read it)",
    "scene_options": "extra options for Character.scene, for example texture_size",
}


def file_name(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(name)).strip("_") or "Humanoid"


def options(engine=None, **over):
    if engine not in ENGINES:
        raise ValueError(f"unknown engine '{engine}'. Choose one of: {', '.join(k for k in ENGINES if k)}")
    bad = set(over) - set(DEFAULTS)
    if bad:
        raise ValueError(f"unknown export option {', '.join(sorted(bad))}. Options: {', '.join(DEFAULTS)}")
    return DEFAULTS | ENGINES[engine] | over


def rest_scene(ch, tier, o, strands=False, warn=None) -> Scene:
    """The scene in its rest pose, ready for a game file."""
    from ..character import FEATURES

    kw = dict(o["scene_options"] or {})
    if o["wrinkle_maps"] and tier <= 3:
        kw["wrinkle_maps"] = True
    feats = tuple(o["features"]) if o["features"] is not None else FEATURES
    if tier == 1 and not strands:
        sc = _hero(ch, feats, kw)
        if warn is not None:
            warn.append("tier 1 in a game file: the finest body with the real-time hair, eyes and skin relief of tier 2. Strands, displacement and the cinematic eye only exist in 'blend' and 'abc'.")
    else:
        sc = ch.scene(tier, feats, posed=False, **kw)
    sleeves.rest(ch, sc)
    if o["occlusion"]:
        tiers_.occlusion(ch, sc, min(1024, int(kw.get("texture_size") or tiers_.TEXTURE[tier])))
    if o["wrinkle_maps"] and tier <= 3:
        side.scatter(ch, sc, min(1024, int(kw.get("texture_size") or tiers_.TEXTURE[tier]) // 2))
    return sc


def _hero(ch, feats, kw):
    """Tier 1 for engines. Displacement maps, hair strands and eyes made of lenses mean nothing to them, so every module but the body runs as tier 2."""
    import importlib

    from ..scene import Material

    kw = dict(kw, posed=False)
    sc = Scene(ch.name, 1, ch.skeleton(), meta={"spec": ch.spec(), "height_cm": round(ch.height_cm, 1), "real_time": True})
    tiers_.add_body(ch, sc, 1, kw)
    for f in feats:
        if f == "fantasy" and not ch.beyond_human:
            continue
        try:
            mod = importlib.import_module(f"hm.{f}")
        except ModuleNotFoundError as e:
            if e.name != f"hm.{f}":
                raise
            continue
        mod.apply(ch, sc, 2, dict(kw, close=True) if f == "hair" else kw)  # finer locks than level 2
    if "fantasy" in feats and ch.beyond_human:  # fur, and what a beak or bare bones take away
        importlib.import_module("hm.fantasy").finish(ch, sc, 2, dict(kw, close=True))
    tiers_.finish(ch, sc, 1, kw)
    for m in sc.meshes:
        for n in m.materials:
            if n not in sc.materials:
                skin = n.startswith("skin")
                sc.add_material(Material(n, "skin" if skin else "plain", (.45, .29, .22) if skin else (.6, .6, .6)))
    sc.anchors = ch.anchors(sc.pose)
    ch._stand(sc)  # the soles on the ground, as at every other level
    return sc


def export_scene(ch, tier, o) -> Scene:
    """The scene for a .blend: points in the rest pose, pose and expression kept beside them."""
    from ..character import FEATURES

    sc = ch.scene(tier, tuple(o["features"]) if o["features"] is not None else FEATURES, **dict(o["scene_options"] or {}))
    sleeves.rest(ch, sc)
    # eyelid contact goes into the shapes themselves, `_fix` keeps only what the stored expression needs on top: the look stays the same
    w = {k: v for k, v in sc.expression.items() if k != "_fix"}
    raw = [{n: m.morphs[n] for n in w if n in m.morphs} for m in sc.meshes]
    tiers_.fit_lids(ch, sc)
    for m, old in zip(sc.meshes, raw):
        d = np.zeros((len(m.V), 3))
        for n, (i, v) in old.items():
            np.add.at(d, i, w[n] * v)
            i, v = m.morphs[n]
            np.add.at(d, i, -w[n] * v)
        if np.abs(d).max(initial=0) > 1e-7:
            if "_fix" in m.morphs:
                np.add.at(d, m.morphs["_fix"][0], sc.expression.get("_fix", 1.0) * m.morphs["_fix"][1])
            i = np.nonzero(np.abs(d).max(1) > 2e-6)[0]
            m.morphs["_fix"], sc.expression["_fix"] = (i.astype(np.int32), d[i].astype(np.float32)), 1.0
    return sc


def prepare(scene, rig, o, tier=None, prefix="", warn=None):
    """Engine geometry plus materials for one scene: dict(tier, geos, looks, images)."""
    warn = warn if warn is not None else []
    tier = tier or scene.tier
    mn = o["morph_normals"] if o["morph_normals"] is not None else tier <= 3
    geos = prep.geometry(scene, rig, tier, o["influences"], o["thickness"], o["morphs"], mn, o["split_head"], o["scale"], warn)
    for g in geos:
        prep.face_out(g)
    if scene.strands:
        warn.append(f"{len(scene.strands)} strand sets ({sum(len(s.P) for s in scene.strands)} hairs) are left out of real-time files")
    looks, images = materials.convert(scene, geos, tier, o["max_texture"], o["rich_materials"], o["hair_alpha"], o["clear"], o["padding"], warn, prefix, o["face_texture"])
    _solid(geos, looks, images)
    extra = side.collect(scene, looks, o["max_texture"], prefix, o["face_texture"]) if o["wrinkle_maps"] else {}
    _leave_out(looks, images, extra, o["leave_out"])
    pieces = geos
    geos, looks, images, extra = merge.merge(geos, looks, images, extra, tier, o["merge"], o["max_texture"], prefix, o["scale"], not o["split_head"], {n.lower() for n in rig.names})
    _leave_out(looks, images, extra, o["leave_out"])
    materials.hair_shade(looks, images, bool(o["shade_in_picture"]))
    return dict(tier=tier, geos=geos, looks=looks, images=images, side=extra, pieces=pieces)


def _leave_out(looks, images, extra, slots):
    """Pictures that nobody in the engine reads only make the files heavy. A value for the whole material takes the place of the picture."""
    for s in (slots,) if isinstance(slots, str) else slots or ():
        gone = set()
        for L in looks.values():
            gone.add(L.side.pop(s, None))
            n = L.extra.pop(s + "_map", None)
            if n in images:
                L.extra[s] = round(float(L.extra.get(s, 1.0)) * float(images[n].data[..., -1].mean()) / 255, 3)
                gone.add(n)
        for n in gone - {None}:
            images.pop(n, None)
            extra.pop(n, None)


def _solid(geos, looks, images):
    """Glasses: one see-through material for lens and frame is sorted as a whole, so the frame shows its own back side. The parts without
    any transparency become a solid material with the old name, the rest is called <name>_clear."""
    from .. import geom

    for n, L in list(looks.items()):
        im = images.get(L.images.get("base_color"))
        if L.alpha_mode != "BLEND" or L.alpha < .999 or im is None or im.data.shape[2] != 4 or L.kind in materials.CLEAR + ("hair_cards", "flesh", "eye_shadow"):
            continue
        A, k, found = im.data[..., 3], np.asarray(L.uv_scale or (1, 1), float), []
        for g in geos:
            if n not in g.materials:
                continue
            f = np.nonzero(g.fmat == g.materials.index(n))[0]
            c = g.uv[g.uvF[f]].astype(float) * k
            c = np.concatenate([c, c.mean(1, keepdims=True), (c + np.roll(c, 1, 1)) / 2], 1) % 1.0
            y, x = ((1 - c[..., 1]) * A.shape[0]).astype(int), (c[..., 0] * A.shape[1]).astype(int)
            found.append((g, f, A[y.clip(0, A.shape[0] - 1), x.clip(0, A.shape[1] - 1)].min(1) > 247))
        full = sum(int(s.sum()) for _, _, s in found)
        if not full:
            continue
        if full < sum(len(s) for _, _, s in found):
            looks[n + "_clear"] = dataclasses.replace(L, name=n + "_clear")
            for g, f, s in found:
                if not s.all():
                    g.materials, g.fmat = [*g.materials, n + "_clear"], g.fmat.copy()
                    g.fmat[f[~s]] = len(g.materials) - 1
        looks[n] = dataclasses.replace(L, alpha_mode="OPAQUE")


def make_rig(ch_or_joints, scenes, o, tiers=(2,)):
    J = ch_or_joints.shape.J if hasattr(ch_or_joints, "shape") and hasattr(ch_or_joints.shape, "J") else ch_or_joints
    up = [0, float(next((s.meta["lift"] for s in scenes or () if s.meta.get("lift")), 0.0)), 0]  # shoes raise the points of a scene: the joints go up with them
    twist = o["twist"] if o["twist"] is not None else min(tiers) <= 3
    chains = []
    for s in scenes if o["chains"] else ():  # all levels share the chains of the most detailed one that has any
        chains = chains or bones.read_chains(s.meshes)
    if chains and hasattr(ch_or_joints, "shape"):
        chains = bones.trim_chains(chains, ch_or_joints.shape.V, min(tiers), most=None if o["chains"] is True else int(o["chains"]))
    chains = [dict(c, points=np.asarray(c["points"], float) + up) for c in chains]
    rig = bones.build(np.asarray(J, float) + up, o["naming"], o["rest_pose"], twist, o["fingertips"], o["root_bone"], o["scale"], chains)
    rig.lift = up[1]
    if chains and hasattr(ch_or_joints, "shape"):
        rig.skull = bones.skull_points(ch_or_joints.shape.V + up)[0]
    return rig


def _who(ch, tier):
    """Whose joints, colliders and steps belong to a tier: the low-poly figure has other proportions than the person."""
    if tier != 5:
        return ch
    from ..stylized import little

    return little(ch)


def export(ch, folder, tiers=(2,), formats=("glb",), engine=None, name=None, progress=None, **over):
    """Returns {files: [...], tiers: {...}, seconds, warnings, ok}. See HELP for the options. progress(share, text) hears how far it is."""
    t0, say = time.perf_counter(), progress or (lambda share, text: None)
    o = options(engine, **over)
    if isinstance(o["animations"], str) and o["animations"] != "all":
        o["animations"] = tuple(o["animations"].replace(",", " ").split())
    if o["wrinkle_maps"] is None:
        o["wrinkle_maps"] = engine not in (None, "vrm", "roblox", "blender")
    if o["shade_in_picture"] is None:
        o["shade_in_picture"] = engine == "roblox" or engine in (None, "blender") and any(f in formats for f in ("fbx", *OTHER))
    tiers = tuple(sorted({int(t) for t in ((tiers,) if isinstance(tiers, int) else tiers)}))
    formats = tuple(dict.fromkeys(f.lower().lstrip(".") for f in ((formats,) if isinstance(formats, str) else formats)))
    bad = [f for f in formats if f not in FORMATS]
    if bad or not tiers or min(tiers) < 1 or max(tiers) > 5:
        raise ValueError(f"formats are {', '.join(FORMATS)}; tiers are 1 to 5")
    out = pathlib.Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    n = file_name(name or ch.name)
    warn, files, info = [], [], {}
    tall = lambda who: round(ch.height_cm if who is ch else 100 * float(np.ptp(who.shape.V[:, 1])), 1)
    game = [f for f in formats if f in ("glb", "vrm", "fbx", *OTHER)]
    if game:
        scenes, levels, groups, bodies = {}, {}, [], []
        for t in tiers:
            say(.05 + .55 * len(scenes) / len(tiers), f"building tier {t}")
            scenes[t] = rest_scene(ch, t, o, warn=warn)
        for ts in ([t for t in tiers if t < 5], [t for t in tiers if t == 5]):
            if ts:
                who = _who(ch, ts[0])
                rig = make_rig(who, [scenes[t] for t in ts], o, ts)
                clips = [(motion.raised(c, rig), *motion.local(who.shape.J, rig, o, c)) for c in (motion.sample(who, o["animations"], warn) if o["animations"] else []) + (motion.spoken(who, o["says"]) if o["says"] else [])]
                bodies.append((who, rig, physics.body(who, rig), clips, ts))
                together = o["lods"] in ("nodes", "msft") and len(ts) > 1
                for t in ts:
                    say(.6 + .3 * len(levels) / len(tiers), f"materials and pictures of tier {t}")
                    levels[t] = prepare(scenes[t], rig, o, t, f"t{t}_" if together else "", warn)
                    materials.encode_all(levels[t]["images"], o["texture_format"], o["quality"])
                for g in [ts] if together else [[t] for t in ts]:
                    groups.append((n if together or len(tiers) == 1 else f"{n}_{tiers_.NAMES[g[0]].replace(' ', '_').replace('-', '_')}", g, bodies[-1]))
        if len(bodies) > 1 and o["lods"] in ("nodes", "msft"):
            warn.append("tier 5 has its own proportions and its own skeleton, so it is a file of its own and no level of the others; for great distances take tier 4")
        for stem, ts, (who, rig, shapes, clips, _) in groups:
            lv = [levels[t] for t in ts]
            for x in lv:
                x["files"] = {k: f"{stem}_textures/{pathlib.Path(v).name}" for k, v in side.write(x["side"], out / f"{stem}_textures", engine, o["texture_format"], o["quality"]).items()} if x["side"] else {}
            for f in game:
                say(.9, f"writing {stem}.{f}")
                t1 = time.perf_counter()
                p = out / f"{stem}.{f}"
                if f == "fbx":
                    from . import blender

                    r = blender.fbx(p, lv, rig, n, ch.spec(), engine, clips)
                    for x in lv:
                        x["files"] |= {pathlib.Path(q).stem: f"{stem}_textures/{pathlib.Path(q).name}" for q in r["textures"] if pathlib.Path(q).stem in x["images"] or pathlib.Path(q).stem.removesuffix("_mask") + "_orm" in x["images"]}
                elif f in OTHER:
                    from . import blender

                    r = blender.other(p, lv[0], rig, n, ch.spec(), clips)
                else:
                    v = dict(name=ch.name, physics=shapes, meta=o["vrm_meta"]) if f == "vrm" else None
                    r = glb.write(p, lv, rig, n, ch.spec(), o["lods"], o["sparse"], clips=clips, compact=o["compact"] and v is None, extras=dict(height_cm=tall(who)), vrm=v)
                e = dict(file=str(p), format=f, tiers=ts, seconds=round(time.perf_counter() - t1, 2), **r)
                if o["validate"] and f not in ("fbx", *OTHER):
                    from . import validate

                    c = validate.check_glb(p, budgets=ts, scale=o["scale"])
                    e["checks"] = c["summary"]
                    warn += [f"{p.name}: {x}" for x in c["problems"] + c["notes"]]
                files.append(e)
        for t, lv in levels.items():
            info[t] = dict(name=tiers_.NAMES[t], triangles={g.name: g.triangles() for g in lv["pieces"]}, surfaces=sum(len(np.unique(g.fmat)) for g in lv["geos"]), total=sum(g.triangles() for g in lv["geos"]), vertices=sum(len(g.V) for g in lv["geos"]),
                           blend_shapes=max([len(g.morphs) for g in lv["geos"]] or [0]), textures={i.name: dict(size=list(i.data.shape[1::-1]), kb=round(len(i.file) / 1024), type=i.mime.split("/")[-1]) for i in lv["images"].values()})
        who, rig, shapes, clips, _ = bodies[0]
        info["bones"] = len(rig.names)
    for f in [x for x in formats if x in ("blend", "abc")]:
        from . import blender

        files += blender.studio(ch, out, n, f, tiers, o, warn)
    lift = max([float(f.pop("lift", 0.0)) for f in files], default=0.0)  # the soles of a .blend or .abc, which have no rig of their own here
    js = out / f"{n}.humanoid.json"
    from . import info as info_

    clips = clips if game else []

    if not game:
        who, bodies = _who(ch, min(tiers)), []
        rig, levels = bones.build(who.shape.J + [0, lift, 0], o["naming"], "a", True, o["fingertips"], o["root_bone"]), {}
        rig.lift = lift
        shapes, info["bones"] = physics.body(who, rig), len(rig.names)
    about = info_.describe(who, rig, levels, files, o, engine, shapes, clips) | {"height_cm": tall(who)}
    if len(bodies) > 1:  # the levels of the person end with its last file, otherwise an engine would hide everybody at the distance where the figure should begin
        about["lods"] = [x for x in about["lods"] if x["tier"] != 5]
        who, rig, shapes, extra, ts = bodies[1]
        low = info_.describe(who, rig, {t: levels[t] for t in ts}, files, o, engine, shapes, extra)
        about["low_poly"] = {"how": "Tier 5 has its own proportions. For its file these parts count, not those above.", "height_cm": tall(who), **{k: low[k] for k in ("lods", "skeleton", "twist_bones", "spring_chains", "body_shapes", "sockets", "animations")}}
    js.write_text(json.dumps(about, indent=1, default=glb._plain), encoding="utf8")
    files.append(dict(file=str(js), format="json"))
    (out / f"{n}.CREDITS.txt").write_text(credits.text(credits.for_character(ch, animations=motion.lent(clips))), encoding="utf8")
    files.append(dict(file=str(out / f"{n}.CREDITS.txt"), format="txt"))
    warn = list(dict.fromkeys(warn))
    return dict(name=n, files=files, tiers={k: v for k, v in info.items() if k != "bones"}, bones=info.get("bones"), engine=engine, options={k: v for k, v in o.items() if v != DEFAULTS[k]}, warnings=warn,
                ok=all((f.get("checks") or {}).get("ok", True) for f in files), seconds=round(time.perf_counter() - t0, 2))
