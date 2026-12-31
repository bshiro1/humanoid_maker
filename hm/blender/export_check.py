"""Runs inside Blender: imports an exported file, turns some joints, sets blend shapes and returns the resulting points (Y up, metres)."""
import pathlib
import time

import bpy
import numpy as np
from export_common import empty, restore
from mathutils import Matrix

C = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))


def main(args):
    empty()
    f = args["file"]
    t = time.perf_counter()
    if args.get("play"):
        bpy.context.scene.render.fps = 30
    if f.lower().endswith(".fbx"):
        bpy.ops.import_scene.fbx(filepath=f, use_custom_normals=True)
    elif f.lower().endswith(".blend"):
        bpy.ops.wm.open_mainfile(filepath=f)
    elif f.lower().endswith(".abc"):
        bpy.ops.wm.alembic_import(filepath=f, as_background_job=False)
    else:
        bpy.ops.import_scene.gltf(filepath=f)
    seconds = time.perf_counter() - t
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    info = {"seconds": round(seconds, 2), "objects": {}, "bones": {}, "scale": {}}
    turns, world = args.get("turns") or {}, args.get("world") or {}
    for a in arms:
        a.data.pose_position = "POSE"
        info["scale"][a.name] = [round(x, 6) for x in a.matrix_world.to_scale()]
        for pb in a.pose.bones:
            B = a.matrix_world @ pb.bone.matrix_local
            H = C.inverted() @ B
            info["bones"][pb.name] = [round(x, 6) for x in H.translation]
            if pb.name in turns:
                W = Matrix(world[pb.name])
                K = (C @ W).to_3x3().normalized().inverted() @ B.to_3x3().normalized()
                R = K.inverted() @ Matrix(turns[pb.name]) @ K
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = R.to_quaternion()
    for o in bpy.data.objects:
        k = getattr(o.data, "shape_keys", None) if o.data else None
        if k:
            for n, v in (args.get("weights") or {}).items():
                if n in k.key_blocks:
                    k.key_blocks[n].value = v
    info["actions"] = sorted(a.name for a in bpy.data.actions)
    if args.get("play"):  # (name of a clip, frame): the file's own animation instead of given turns
        take, frame = args["play"]
        for o in list(bpy.data.objects):
            for x in (o, getattr(o.data, "shape_keys", None) if o.data else None):
                ad = x and x.animation_data
                if not ad:
                    continue
                ad.use_nla = False
                mine = [a for a in bpy.data.actions if take in a.name.replace(":", "|").split("|") or a.name.startswith(take)]
                for a in mine:
                    s = next((s for s in a.slots if s.target_id_type == ("KEY" if x is not o else "OBJECT")), None)
                    if s and (x is o or any(a.name.startswith(k + "|") for k in (o.name, o.data.name, x.name)) or len(mine) == 1):
                        ad.action, ad.action_slot = a, s
        bpy.context.scene.frame_set(int(frame) + (1 if f.lower().endswith(".fbx") else 0))
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    out = pathlib.Path(args["out"])
    meshes = {}
    for i, o in enumerate(bpy.data.objects):
        if o.type != "MESH" or not o.find_armature() and arms:
            if o.type != "MESH":
                continue
        e = o.evaluated_get(dg)
        m = e.data
        P = np.empty(len(m.vertices) * 3, np.float32)
        m.vertices.foreach_get("co", P)
        P = P.reshape(-1, 3)
        M = np.array(C.inverted() @ e.matrix_world)
        np.save(out / f"m{i}.npy", (P @ M[:3, :3].T + M[:3, 3]).astype(np.float32))
        meshes[o.name] = f"m{i}.npy"
        k = getattr(o.data, "shape_keys", None)
        info["objects"][o.name] = {"vertices": len(m.vertices), "polygons": len(o.data.polygons), "keys": len(k.key_blocks) - 1 if k else 0, "groups": len(o.vertex_groups), "materials": [s.name if s else None for s in o.data.materials],
                                   "scale": [round(x, 6) for x in o.matrix_world.to_scale()], "custom_normals": bool(o.data.has_custom_normals)}
    for i, o in enumerate(bpy.data.objects):
        if o.type == "CURVES":
            e = o.evaluated_get(dg)
            h = e.data
            P = np.empty(len(h.points) * 3, np.float32)
            h.position_data.foreach_get("vector", P)
            M = np.array(C.inverted() @ e.matrix_world)
            np.save(out / f"c{i}.npy", (P.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]).astype(np.float32))
            meshes[o.name] = f"c{i}.npy"
            r = h.attributes.get("radius")
            info.setdefault("radius", {})[o.name] = float(r.data[0].value) if r else None
    info["images"] = {im.name: list(im.size) for im in bpy.data.images if im.type == "IMAGE"}
    info["curves"] = {o.name: len(o.data.curves) for o in bpy.data.objects if o.type == "CURVES"}
    empty()
    restore()
    return dict(info, meshes=meshes)
