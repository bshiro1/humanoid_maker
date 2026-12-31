"""Runs inside Blender: writes prepared geometry as an FBX that Unity and Unreal import without any correction.

The file is in centimetres with Y up, every node has scale 1 and no rotation, exactly what Maya would write. To get there the points are
handed to Blender as they are (Blender thinks they are Z up) and the exporter is told to label them Y up.
"""
import json
import pathlib

import bpy
import numpy as np
from export_common import armature, empty, mesh, restore, weights


def material(name, L, tex):
    """Simple Principled material: only so that the file points at its textures. Engines read colour, normal and opacity from it."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    I = b.inputs
    I["Base Color"].default_value = (*L["base_color"], 1)
    I["Roughness"].default_value, I["Metallic"].default_value, I["Alpha"].default_value = L["roughness"], L["metallic"], L["alpha"]

    def image(slot, colour):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(tex[L["images"][slot]], check_existing=True)
        n.image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        return n

    if "base_color" in L["images"]:
        t = image("base_color", True)
        nt.links.new(t.outputs[0], I["Base Color"])
        if L["alpha_mode"] != "OPAQUE":
            nt.links.new(t.outputs[1], I["Alpha"])
    if "normal" in L["images"]:
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(image("normal", False).outputs[0], nm.inputs["Color"])
        nt.links.new(nm.outputs[0], I["Normal"])
    if "emission" in L["images"]:
        nt.links.new(image("emission", True).outputs[0], I["Emission Color"])
    elif L["extra"].get("emission"):
        I["Emission Color"].default_value = (*L["extra"]["emission"], 1)
        I["Emission Strength"].default_value = L["extra"]["emission_strength"]
    return m


def load(folder):
    d = pathlib.Path(folder)
    js = json.loads((d / "export.json").read_text("utf8"))
    return d, js


def takes(X, d, clips, names, hips, k):
    """Stands in for the exporter's own baking: the clips are known as numbers, so nothing has to be played back.
    One take per clip: turns of every bone, places of the hips, blend shapes."""
    from mathutils import Quaternion

    def animations(scd):
        out, animated, longest = [], set(), 0.0
        bones = {o.bdata.name: o for o in scd.objects if o.is_bone}
        rest = {n: o.fbx_object_tx(scd)[:3] for n, o in bones.items()}
        for c in clips:
            with np.load(d / c["file"]) as f:
                z = {n: f[n] for n in f.files}
            turns, place = z["turns"], z["place"] * k
            ref = bpy.data.actions.new(c["name"])  # lends its name and key
            when = (np.arange(len(turns)) / c["fps"] * X.FBX_KTIME).astype(np.int64)
            curves = []

            def curve(key, kind, default, values, also=None):
                still = len(when) < 3 or np.abs(values - values[:, :1]).max() < 1e-4
                a = X.AnimationCurveNodeWrapper(key, kind, True, True, tuple(float(x) for x in default))
                if also:
                    a.add_group(*also)
                a.set_keyframes(when[[0, -1]] if still else when, values[:, [0, -1]] if still else values)
                curves.append(a)

            for i, n in enumerate(names):
                if n not in bones:
                    continue
                loc, rot, size = rest[n]
                e, was = np.empty((3, len(turns))), rot
                for t, (x, y, zz, w) in enumerate(turns[:, i]):
                    was = Quaternion((w, x, y, zz)).to_euler("XYZ", was)
                    e[:, t] = was
                curve(bones[n].key, "LCL_ROTATION", tuple(np.degrees(rot)), np.degrees(e))
                if n == hips:
                    curve(bones[n].key, "LCL_TRANSLATION", tuple(loc), place.T.copy())
            for me, (me_key, _, shapes) in scd.data_deformers_shape.items():
                for shape, (channel, *_) in shapes.items():
                    if f"m_{shape.name}" in z:
                        curve(channel, "SHAPE_KEY", (0.0,), z[f"m_{shape.name}"][None].astype(float) * 100, (me_key, shape.name, shape.name, (shape.name,)))
            table = {}
            for a in curves:
                for key, group, content, fbx_group, name in a.get_final_data(scd.scene, ref, True):
                    table.setdefault(key, ("", {}))[1][fbx_group] = (group, content, name)
                    animated.add((key, fbx_group))
            last = (len(turns) - 1) / c["fps"] * bpy.context.scene.render.fps
            longest = max(longest, last)
            out.append((X.get_blender_anim_stack_key(scd.scene, ref), table, X.get_blender_anim_layer_key(scd.scene, ref), c["name"].encode(), 0.0, last))
        return out, animated, 0.0, longest

    return animations


def main(args):
    d, js = load(args["data"])
    empty()
    sc = bpy.context.scene
    sc.unit_settings.system, sc.unit_settings.scale_length = "METRIC", .01
    k = 100.0
    rig = js["rig"]
    arm = armature(rig, k)
    n = 0
    for lv in js["levels"]:
        mats = {m: material(m + lv["suffix"], L, args["textures"]) for m, L in lv["looks"].items()}
        for g in lv["geos"]:
            with np.load(d / g["file"]) as f:
                z = {n: f[n] for n in f.files}
            ob = mesh(g["name"] + lv["suffix"], z, g, [mats[m] for m in g["materials"]], k)
            weights(ob, rig["names"], z["J"], z["W"])
            ob.parent = arm
            ob.modifiers.new("Armature", "ARMATURE").object = arm
            n += len(ob.data.polygons)
    import sys

    X = next(sys.modules[m] for m in sys.modules if m.endswith("io_scene_fbx.export_fbx_bin")) if any(m.endswith("io_scene_fbx.export_fbx_bin") for m in sys.modules) else __import__("io_scene_fbx.export_fbx_bin", fromlist=["x"])
    axes, was, vid, bake = X.RIGHT_HAND_AXES, X.RIGHT_HAND_AXES[("Z", "Y")], X._gen_vid_path, X.fbx_animations
    clips = args.get("clips") or []
    if clips:
        sc.render.fps, sc.render.fps_base = 30, 1.0
        X.fbx_animations = takes(X, d, clips, rig["names"], args["hips"], k)
    axes[("Z", "Y")] = ((1, 1), (2, 1), (0, 1))  # up = Y, front = Z, right = X: the standard Y up file
    X._gen_vid_path = lambda img, data: (vid(img, data)[1],) * 2  # no folder names of this computer in the file
    try:
        bpy.ops.export_scene.fbx(filepath=args["out"], axis_forward="Y", axis_up="Z", apply_unit_scale=True, apply_scale_options="FBX_SCALE_NONE", global_scale=1.0, bake_space_transform=False, object_types={"ARMATURE", "MESH"}, use_mesh_modifiers=False,
                                 mesh_smooth_type="FACE", use_tspace=bool(args.get("tangents", True)), use_triangles=False, use_custom_props=False, add_leaf_bones=False, primary_bone_axis="Y", secondary_bone_axis="X", use_armature_deform_only=False, armature_nodetype="NULL",
                                 bake_anim=bool(clips), path_mode="RELATIVE", embed_textures=False)
    finally:
        axes[("Z", "Y")], X._gen_vid_path, X.fbx_animations = was, vid, bake
        empty()
        restore()
    return {"polygons": n}
