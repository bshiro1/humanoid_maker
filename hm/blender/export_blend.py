"""Runs inside Blender: a finished .blend for close-ups (rig, blend shapes, hair strands that stick to the skin, every shader, lights,
camera) and Alembic hair. Uses the same shaders as the pictures (builder.py and mat_*.py)."""
import json
import math
import pathlib
import shutil
import tempfile

import bpy
import builder as B
import numpy as np
from export_common import armature, empty, keys, restore, weights
from mathutils import Matrix


def save_image(folder, lossless):
    """Replacement for builder.image: writes a lasting file next to the .blend instead of a temporary one."""
    import cv2

    folder.mkdir(parents=True, exist_ok=True)

    def image(name, tex):
        a = np.asarray(tex.data)
        a = a[..., None] if a.ndim == 2 else a
        if a.shape[2] == 2:
            a = np.concatenate([a, np.zeros_like(a[..., :1])], -1)
        b = np.ascontiguousarray(a[..., 0] if a.shape[2] == 1 else a[..., ::-1] if a.shape[2] == 3 else a[..., [2, 1, 0, 3]])
        if a.dtype in (np.float32, np.float64, np.float16):
            p = folder / f"{name}.exr"
            import OpenImageIO as oiio

            sp = oiio.ImageSpec(a.shape[1], a.shape[0], a.shape[2], "half")
            sp.attribute("compression", "zip")
            o = oiio.ImageOutput.create(str(p))
            o.open(str(p), sp)
            o.write_image(np.ascontiguousarray(a, np.float32))
            o.close()
        elif a.dtype == np.uint16 or a.shape[2] == 4 or lossless or max(a.shape[:2]) <= 1024:
            p = folder / f"{name}.png"
            p.write_bytes(cv2.imencode(".png", b, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tobytes())
        else:
            p = folder / f"{name}.jpg"
            p.write_bytes(cv2.imencode(".jpg", b, [cv2.IMWRITE_JPEG_QUALITY, 96, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])[1].tobytes())
        im = bpy.data.images.load(str(p))
        im.name = name
        im.colorspace_settings.name = "sRGB" if tex.space == "srgb" else "Non-Color"
        return im

    return image


def twist_drivers(arm, rig):
    """Forearms, upper arms, thighs and calves share out their roll by themselves."""
    for t in rig["twist"]:
        pb = arm.pose.bones[t["bone_name"]]
        pb.rotation_mode = "XYZ"
        d = pb.driver_add("rotation_euler", 1).driver
        d.type = "SCRIPTED"
        v = d.variables.new()
        v.name, v.type = "roll", "TRANSFORMS"
        x = v.targets[0]
        x.id, x.bone_target, x.transform_type, x.transform_space, x.rotation_mode = arm, t["source_name"], "ROT_Y", "LOCAL_SPACE", "SWING_TWIST_Y"
        d.expression = f"roll * {t['share']}"
        for i in range(3):
            pb.lock_rotation[i] = True


def set_pose(arm, rig, D):
    """D: {bone: 4x4 matrix that moves its rest-pose skin into the pose}, Blender axes."""
    rest = {b.name: np.array(b.matrix_local) for b in arm.data.bones}
    for n, p, k in zip(rig["names"], rig["parents"], rig["kind"]):
        if n not in D or k == "twist":
            continue
        P = D[n] @ rest[n]
        if p >= 0:
            q = rig["names"][p]
            base = np.linalg.inv(rest[q]) @ rest[n]
            now = np.linalg.inv(D.get(q, np.eye(4)) @ rest[q]) @ P
        else:
            base, now = rest[n], P
        M = Matrix(np.linalg.inv(base) @ now)
        pb = arm.pose.bones[n]
        pb.rotation_mode = "QUATERNION"
        pb.location, pb.rotation_quaternion = M.to_translation(), M.to_quaternion()


def add_clips(arm, rig, clips, d):
    """One action for every clip: turns of the bones, places of the hips, blend shapes. All stay in the file, the first one plays."""
    C, Ci, sc = B.C, np.linalg.inv(B.C), bpy.context.scene
    rest = {b.name: np.array(b.matrix_local) for b in arm.data.bones}
    faces = list({o.data.shape_keys.name: o.data.shape_keys for o in bpy.data.objects if o.type == "MESH" and o.data.shape_keys}.values())
    at = {n: i for i, n in enumerate(rig["names"])}
    for k, c in enumerate(clips):
        D = C @ np.load(d / c["turns"]).astype(float) @ Ci
        T, act = len(D), bpy.data.actions.new(c["name"])
        act.use_fake_user = True
        strip, when = act.layers.new("Layer").strips.new(type="KEYFRAME"), 1.0 + np.arange(T)

        def curve(bag, path, i, y):
            f = bag.fcurves.new(path, index=i)
            f.keyframe_points.add(T)
            f.keyframe_points.foreach_set("co", np.stack([when, y], 1).astype(np.float32).ravel())
            f.keyframe_points.foreach_set("interpolation", [1] * T)  # straight from frame to frame
            f.update()

        slot = act.slots.new("OBJECT", arm.name)
        bag = strip.channelbag(slot, ensure=True)
        for n, p, kind in zip(rig["names"], rig["parents"], rig["kind"]):
            if kind == "twist":  # they have drivers
                continue
            P, q = D[:, at[n]] @ rest[n], rig["names"][p] if p >= 0 else None
            M = P if q is None else np.linalg.inv(D[:, at[q]] @ rest[q]) @ P
            M = np.linalg.inv(rest[n] if q is None else np.linalg.inv(rest[q]) @ rest[n]) @ M
            r = np.array([Matrix(m).to_quaternion() for m in M])
            r[1:] *= np.cumprod(np.where((r[1:] * r[:-1]).sum(1) < 0, -1, 1))[:, None]
            arm.pose.bones[n].rotation_mode = "QUATERNION"
            for i in range(4):
                curve(bag, f'pose.bones["{n}"].rotation_quaternion', i, r[:, i])
            if kind == "main" and np.abs(M[:, :3, 3]).max() > 1e-5:
                for i in range(3):
                    curve(bag, f'pose.bones["{n}"].location', i, M[:, i, 3])
        slots = {}
        for key in faces:
            mine = [n for n in c["shapes"] if n in key.key_blocks]
            if mine:
                slots[key.name] = act.slots.new("KEY", key.name)
                b = strip.channelbag(slots[key.name], ensure=True)
                for n in mine:
                    curve(b, f'key_blocks["{n}"].value', 0, c["shapes"][n])
        if k == 0:
            for x, s in [(arm, slot)] + [(key, slots[key.name]) for key in faces if key.name in slots]:
                a = x.animation_data_create()
                a.action, a.action_slot = act, s
            sc.render.fps, sc.frame_start, sc.frame_end = int(round(c["fps"])), 1, T - 1 if c["loop"] else T


def stick_hair(ob, surface_ob, uv):
    """Roots follow the skin, expressions included: Blender's own 'Deform Curves on Surface'."""
    hc = ob.data
    hc.surface, hc.surface_uv_map = surface_ob, "attach"
    a = hc.attributes.get("surface_uv_coordinate") or hc.attributes.new("surface_uv_coordinate", "FLOAT2", "CURVE")
    a.data.foreach_set("vector", np.ascontiguousarray(uv, np.float32).ravel())
    g = bpy.data.node_groups.get("Follow the skin")
    if g is None:
        g = bpy.data.node_groups.new("Follow the skin", "GeometryNodeTree")
        g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        i, d, o = g.nodes.new("NodeGroupInput"), g.nodes.new("GeometryNodeDeformCurvesOnSurface"), g.nodes.new("NodeGroupOutput")
        i.location, o.location = (-250, 0), (250, 0)
        g.links.new(i.outputs[0], d.inputs[0])
        g.links.new(d.outputs[0], o.inputs[0])
    m = ob.modifiers.new("Follow the skin", "NODES")
    m.node_group = g


def at_home(folder, name, pack):
    """All pictures lie beside the .blend or in it, and nothing in it tells where it was made: such paths carry the name of the user.
    Blender writes a whole field of 1024 letters, the rest of a longer old path too, so every field is filled before it gets its new path."""
    for im in bpy.data.images:
        if im.source == "FILE" and im.filepath and im.users:
            src = pathlib.Path(bpy.path.abspath(im.filepath)).resolve()  # a way with many .. in it is soon longer than the 260 letters Windows allows
            if pack:
                im.filepath_raw = str(src)
                im.pack()
            elif src.parent != folder.resolve():  # light, lint and smudges come from the program's own folder
                shutil.copyfile(src, folder / src.name)
            for x, k in [(im, "filepath_raw")] + [(p, "filepath") for p in im.packed_files]:
                setattr(x, k, "-" * 1000)
                setattr(x, k, f"//{name}/{src.name}")
    for screen in bpy.data.screens:
        for area in screen.areas:
            for s in area.spaces:
                if s.type == "FILE_BROWSER" and s.params:  # Blender itself puts the Documents folder of the user here
                    s.params.directory = b"-" * 1000
                    s.params.directory = b"//"


def main(args):
    d = pathlib.Path(args["scene"])
    js = json.loads((d / "rig.json").read_text("utf8"))
    rig = js["rig"]
    empty()
    for n in (bpy.data.lights, bpy.data.cameras):
        for x in list(n):
            n.remove(x)
    sc = B.Scene.load(d)
    out = pathlib.Path(args["out"])
    if args["format"] == "abc":
        files = hair_abc(sc, out, args.get("scale", 1.0))
        empty()
        restore()
        return files
    pack, name = args.get("pack"), f"{out.stem}_textures"
    tex = pathlib.Path(tempfile.mkdtemp(prefix="hm_blend_")) if pack else out.parent / name
    was, B.image = B.image, save_image(tex, args.get("lossless", False))
    try:
        build(sc, d, js, rig, args)
        scene = bpy.context.scene
        posed = B.Scene.load(d)
        posed.anchors = {k: np.asarray(v) for k, v in sc.anchors.items()}
        shot = {"view": "portrait", "azimuth": 25, "size": (1600, 2000), "samples": 256, "fstop": 4.0} | (args.get("shot") or {})
        cam, target, h = B.camera(posed, shot)
        B.lights(args.get("light", "studio"), target, 1.0 if h < 1.2 else 1.9)
        cam.name = cam.data.name = "Portrait camera"
        B.render_settings(shot)
        B.choose_device()
        scene.render.filepath = f"//{out.stem}.png"
        scene["humanoid"] = json.dumps(sc.meta.get("spec", {}))
        t = bpy.data.texts.new("Read me")
        t.write(NOTE.format(name=sc.name))
        files = bpy.context.preferences.filepaths
        copies, files.save_version = files.save_version, 0  # no .blend1 beside it
        try:
            bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)  # paths can only be relative once the file has a place
            at_home(tex, name, pack)
            bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)
        finally:
            files.save_version = copies
        info = {"objects": len(bpy.data.objects), "images": len(bpy.data.images), "hairs": sum(len(h.curves) for h in bpy.data.hair_curves)}
        if args.get("render"):
            scene.render.filepath = args["render"]
            bpy.ops.render.render(write_still=True)
    finally:
        B.image = was
        if pack:
            shutil.rmtree(tex, ignore_errors=True)
    empty()
    restore()
    return info


NOTE = """{name}, made with Humanoid Maker

Press F12: camera, lights and Cycles settings are ready.
Pose: select 'Armature', go to Pose Mode. Twist bones move by themselves.
Face: select 'body', Object Data > Shape Keys. The names are the 52 ARKit blend shapes. 'lid_contact' belongs to the stored expression: set it to 0 when you change the eyes.
Hair: curve objects that follow the skin through a geometry node.
Motion clips, if any were asked for: Dope Sheet > Action Editor, choose one for 'Armature' (body) and for the shape keys (face). The first one plays with the space bar; without an action the stored pose stands.
"""


def build(sc, d, js, rig, args):
    conv = Matrix(B.C.tolist())
    arm = armature(rig, 1.0, np.array(conv))
    arm.show_in_front = True
    mk = B.Maker(sc)
    J, W = {}, {}
    body = None
    for m in sc.meshes:
        shapes = {("lid_contact" if k == "_fix" else k): (np.asarray(i), B.to_blender(np.asarray(v))) for k, (i, v) in m.morphs.items()}
        ob = B.make_mesh(m, [mk.material(n) for n in m.materials])
        keys(ob, B.to_blender(np.asarray(m.V)).astype(np.float32), shapes)
        if ob.data.shape_keys:
            for k, v in sc.expression.items():
                kb = ob.data.shape_keys.key_blocks.get("lid_contact" if k == "_fix" else k)
                if kb:
                    kb.slider_max = max(1.0, v)
                    kb.value = v
        z = js["weights"].get(m.name)
        if z:
            weights(ob, rig["names"], np.load(d / z[0]), np.load(d / z[1]))
            a = ob.modifiers.new("Armature", "ARMATURE")
            a.object = arm
            ob.modifiers.move(len(ob.modifiers) - 1, 0)
        ob.parent = arm
        if m.role == "body" and body is None:
            body = ob
            ob.add_rest_position_attribute = True
            if "attach" in js:  # not for the low-poly figure
                l = ob.data.uv_layers.new(name="attach", do_init=False)
                l.uv.foreach_set("vector", np.load(d / js["attach"]).astype(np.float32).ravel())
            if len(ob.data.uv_layers):
                ob.data.uv_layers.active_index = 0
                ob.data.uv_layers[0].active_render = True
    for s in sc.strands:
        ob = B.make_strands(s, mk.material(s.material))
        ob.parent = arm
        uv = js["roots"].get(s.name)
        if uv and body is not None:
            stick_hair(ob, body, np.load(d / uv))
    twist_drivers(arm, rig)
    if js.get("pose"):
        P, C = np.load(d / js["pose"]), B.C
        set_pose(arm, rig, {n: C @ M @ np.linalg.inv(C) for n, M in zip(rig["names"], P)})
    if js.get("clips"):
        add_clips(arm, rig, js["clips"], d)


def hair_abc(sc, out, scale=1.0):
    """One Alembic file per kind of hair, rest pose, for Unreal's groom importer and other film tools."""
    files = []
    for s in sc.strands:
        empty()
        P = np.asarray(s.P)
        S, K = P.shape[:2]
        hc = bpy.data.hair_curves.new(s.name)
        hc.add_curves([K] * S)
        hc.set_types(type="POLY")
        hc.position_data.foreach_set("vector", np.ascontiguousarray(B.to_blender(P), np.float32).ravel())
        a = hc.attributes.get("radius") or hc.attributes.new("radius", "FLOAT", "POINT")
        a.data.foreach_set("value", np.ascontiguousarray(s.radius, np.float32).ravel())
        ob = bpy.data.objects.new(s.name, hc)
        bpy.context.scene.collection.objects.link(ob)
        hc.update_tag()
        f = out.parent / f"{out.stem}_{s.name}.abc"
        bpy.ops.wm.alembic_export(filepath=str(f), start=1, end=1, as_background_job=False, export_hair=True, export_particles=False, global_scale=scale)
        files.append({"file": str(f), "hairs": S, "points": K, "bytes": f.stat().st_size})
    return {"files": files}
