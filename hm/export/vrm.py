"""VRM 1.0 (avatars for VRChat-like apps, UniVRM, three-vrm, Godot): puts the extensions into a glTF document."""
from __future__ import annotations

import numpy as np

from . import bones, info

FINGERS = tuple(f"{a}{f}{p}" for a in ("left", "right") for f, ps in (("Thumb", ("Metacarpal", "Proximal", "Distal")), ("Index", ("Proximal", "Intermediate", "Distal")), ("Middle", ("Proximal", "Intermediate", "Distal")),
                                                                      ("Ring", ("Proximal", "Intermediate", "Distal")), ("Little", ("Proximal", "Intermediate", "Distal"))) for p in ps)
HUMAN = ("hips", "spine", "chest", "upperChest", "neck", "head", "leftEye", "rightEye") + tuple(s + n for s in ("left", "right") for n in ("UpperLeg", "LowerLeg", "Foot", "Toes", "Shoulder", "UpperArm", "LowerArm", "Hand")) + FINGERS
# the strictest answers of the standard: whoever owns the character opens it up with vrm_meta={...}
META = {"version": "1", "authors": ["Humanoid Maker"], "licenseUrl": "https://vrm.dev/licenses/1.0/", "avatarPermission": "onlyAuthor", "allowExcessivelyViolentUsage": False, "allowExcessivelySexualUsage": False, "commercialUsage": "personalNonProfit",
        "allowPoliticalOrReligiousUsage": False, "allowAntisocialOrHateUsage": False, "creditNotation": "required", "allowRedistribution": False, "modification": "prohibited"}


def extend(G, ext, rig, v):
    """G: the glTF document with meshes and nodes in place. v: dict(name, meta, physics=[...] from physics.body)."""
    nodes = G["nodes"]
    human = {}
    for i, (src, k) in enumerate(zip(rig.source, rig.kind)):
        n = bones.engine_names(src).get("vrm") if k == "main" else None
        if n in HUMAN:
            human[n] = {"node": i}
    # expressions
    faces = [(i, G["meshes"][nd["mesh"]]["extras"]["targetNames"]) for i, nd in enumerate(nodes) if "mesh" in nd and G["meshes"][nd["mesh"]].get("extras")]
    have = {n for _, t in faces for n in t}

    def expression(recipe, **more):
        bind = [{"node": i, "index": t.index(k), "weight": float(w)} for i, t in faces for k, w in recipe.items() if k in t]
        return {"isBinary": False, "overrideBlink": "none", "overrideLookAt": "none", "overrideMouth": "none", **more, **({"morphTargetBinds": bind} if bind else {})}

    mix = info.expression_map(sorted(have))
    preset = {k: expression(r, **({"overrideBlink": "blend"} if k in ("happy", "relaxed") else {})) for k, r in mix["vrm"].items()}
    custom = {k: expression({k: 1.0}) for k in mix["arkit"] + mix["extra"] if k not in preset}
    # where the eyes are, seen from the head
    h = rig.world[rig.index("head")]
    eyes = np.mean([rig.world[rig.index(e)][:3, 3] for e in ("left_eye", "right_eye")], 0)
    span = lambda a, s: {"inputMaxValue": a, "outputScale": s}
    G.setdefault("extensions", {})["VRMC_vrm"] = {
        "specVersion": "1.0",
        "meta": META | {"name": v.get("name") or "Humanoid"} | (v.get("meta") or {}),
        "humanoid": {"humanBones": human}, "firstPerson": {"meshAnnotations": [{"node": i, "type": "auto"} for i, nd in enumerate(nodes) if "mesh" in nd]},
        "lookAt": {"offsetFromHeadBone": [float(x) for x in h[:3, :3].T @ (eyes - h[:3, 3])], "type": "bone", "rangeMapHorizontalInner": span(60, 32), "rangeMapHorizontalOuter": span(60, 38), "rangeMapVerticalDown": span(45, 25), "rangeMapVerticalUp": span(45, 20)},
        "expressions": {"preset": preset, "custom": custom},
    }
    ext.add("VRMC_vrm")
    # hair that swings, and the body it must not enter
    if rig.chains:
        want = {rig.source.index(n) for n in ("head", "neck", "spine_3", "left_arm", "right_arm")}
        hit = [(rig.names.index(c["bone"]), c) for c in v.get("physics") or () if rig.names.index(c["bone"]) in want]
        G["extensions"]["VRMC_springBone"] = sb = {"specVersion": "1.0"}
        if hit:
            sb["colliders"] = [{"node": i, "shape": {"capsule": {"offset": c["offset"], "radius": c["radius"], "tail": c["tail"]}}} for i, c in hit]
            sb["colliderGroups"] = [{"name": "body", "colliders": list(range(len(hit)))}]
        sb["springs"] = [{"name": c["name"], "joints": [{"node": int(j), "hitRadius": float(c["radius"]), "stiffness": float(c["stiffness"]) * 2, "gravityPower": float(c["gravity"]), "gravityDir": [0, -1, 0], "dragForce": float(np.clip(c["drag"], 0, 1))} for j in c["joints"]],
                          **({"colliderGroups": [0]} if hit else {})} for c in rig.chains]
        ext.add("VRMC_springBone")
    # forearms and calves pass the roll of the hand and foot on along the limb. The counter roll of upper arms and thighs has no equivalent.
    for t in rig.twist:
        if t["share"] > 0:
            nodes[rig.index(t["bone"])].setdefault("extensions", {})["VRMC_node_constraint"] = {"specVersion": "1.0", "constraint": {"roll": {"source": rig.index(t["source"]), "rollAxis": "Y", "weight": t["share"]}}}
            ext.add("VRMC_node_constraint")
