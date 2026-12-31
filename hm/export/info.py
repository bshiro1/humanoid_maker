"""<name>.humanoid.json: everything a game script (or an AI writing one) needs to know about an exported character."""
from __future__ import annotations

import functools
import json
import pathlib

from .. import credits, model
from .. import tiers as tiers_
from . import bones, materials, motion, sockets


@functools.lru_cache(maxsize=1)
def face_map():
    return json.loads((model.DATA / "export" / "face_map.json").read_text("utf8"))


def expression_map(names):
    """The blend shapes in the file and how to build other sets from them."""
    f, have = face_map(), set(names)
    ok = lambda r: all(k in have for k in r)
    lips = lambda r: {k: w for k, w in r.items() if k in have or not k.startswith("tongue")}  # a file without a tongue can still speak
    return {"arkit": [n for n in f["arkit"] if n in have], "extra": [n for n in names if n not in f["arkit"]], "visemes": {"viseme_" + k: lips(r) for k, r in f["visemes"].items() if ok(lips(r))}, "vrm": {k: r for k, r in f["vrm"].items() if ok(r)},
            "roblox_facs": {k: r for k, r in f["roblox"].items() if k in have}}


def mood_map(names):
    """{mood: {blend shape: weight}} for the moods of the maker, so a game can use them by name."""
    from .. import poses

    out = {}
    for m in poses.moods():
        m = m if isinstance(m, str) else m[0]
        w = {k: round(float(v), 3) for k, v in poses.mood(m).items() if k in names and abs(float(v)) > .004}
        if w:
            out[m] = w
    return out


def describe(ch, rig, levels, files, o, engine, shapes=(), clips=()):
    names = list(dict.fromkeys(n for lv in levels.values() for g in lv["geos"] for n in g.morphs)) if levels else list(model.base().expr_names)
    J = {n: [round(float(x), 5) for x in rig.world[i][:3, 3]] for i, n in enumerate(rig.names)}
    lod = []
    ts = sorted(levels)
    for i, t in enumerate(ts):
        lod.append({"tier": t, "name": tiers_.NAMES[t], "triangles": sum(g.triangles() for g in levels[t]["geos"]), "screen_height": 1.0 if i == 0 else round(.55 * .45 ** (i - 1), 3)})
    return {
        "humanoid_maker": 1, "name": ch.name, "spec": ch.spec(), "engine": engine, "units": "metres" if o["scale"] == 1 else f"metres x {o['scale']}", "axes": "Y up, faces +Z, left is +X", "height_cm": round(ch.height_cm, 1),
        "files": [{"file": pathlib.Path(f["file"]).name, "format": f["format"], "tiers": f.get("tiers")} for f in files],
        "skeleton": {"rest_pose": rig.pose, "naming": rig.style, "bone_direction": "+Y points along every bone toward its child", "joints": [{"name": n, "ours": s, "kind": k, "parent": None if p < 0 else rig.names[p], "position": J[n]} for n, s, k, p in zip(rig.names, rig.source, rig.kind, rig.parents)],
                     "map": bones.bone_map(rig)},
        "twist_bones": {"how": "Every frame: turn of `source` since the rest pose, about = own: q = inverse(rest) * local, about = parent: q = local * inverse(rest) (the axes of the limb above: a foot rolls about the shin, not about itself); roll = 2 atan2(q.y, q.w); set the local rotation of `bone` to its rest * rotation about Y by share * roll. Without a script they simply follow their limb.",
                        "bones": [{"bone": rig.names[rig.index(t["bone"])], "source": rig.names[rig.index(t["source"])], "share": t["share"], "about": t["about"]} for t in rig.twist]},
        "spring_chains": [{"name": c["name"], "joints": [rig.names[j] for j in c["joints"]], "parent": rig.names[rig.parents[c["joints"][0]]], **{k: c[k] for k in ("stiffness", "drag", "gravity", "radius")}} for c in rig.chains],
        "body_shapes": {"how": "Capsules in the local space of `bone` (metres, +Y along the bone) for hit boxes, ragdolls (mass in kg, limits = degrees about the local axes, relative to `parent`) and as colliders for hair and cloth.", "shapes": list(shapes)},
        "sockets": {"how": "Named places to hang things on, in the local space of `bone` (metres, rotation as x y z w quaternion). Held things: +Y along the handle toward the thumb, +Z where they point. On the body: +Z away from it, +Y up.",
                    "points": sockets.attachments(ch, rig, levels[ts[0]].get("pieces", levels[ts[0]]["geos"]) if ts else ())},
        "animations": {"how": "Clips stay in place unless `travel` is given (metres, x left, y up, z forward: the way of the hips is in the clip). speed = metres a second at which a loop does not slide. events = seconds. moves = a single action that ends in another place (a lunge, a roll, a fall): metres x left, z forward. Let the character go along with the hips, or set it there when the next clip begins, otherwise it slips back. seat = the chair that fits this person: height of its top, middle (x, z) and size, metres from the character's own place.", "clips": motion.table(clips)},
        "credits": credits.for_character(ch, animations=motion.lent(clips)),
        "expressions": expression_map(names) | {"moods": mood_map(set(names))}, "materials": {t: materials.table(lv["looks"]) for t, lv in levels.items()}, "meshes": {t: [{"name": g.name, "role": g.role, "triangles": g.triangles(), "blend_shapes": len(g.morphs), "materials": [m for i, m in enumerate(g.materials) if (g.fmat == i).any()]} for g in lv["geos"]] for t, lv in levels.items()},
        "lods": lod, "textures": {t: dict(sorted(lv.get("files", {}).items())) for t, lv in levels.items()},
    }
