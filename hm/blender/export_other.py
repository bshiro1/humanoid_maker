"""Runs inside Blender: a plain .glb becomes .usdz (Quick Look on Apple devices, Reality Composer, Omniverse, film programs) or .obj (a still figure for every program that reads meshes, 3D printing)."""
import os
import pathlib

import bpy
from export_common import empty, restore


def call(op, **k):
    """Names of settings differ between versions of Blender: only those that this one knows"""
    known = set(op.get_rna_type().properties.keys())
    return op(**{a: b for a, b in k.items() if a in known})


def main(args):
    empty()
    s = bpy.context.scene
    s.render.fps = 30
    bpy.ops.import_scene.gltf(filepath=args["file"])
    out = pathlib.Path(args["out"])
    for o in [o for o in bpy.data.objects if o.type == "MESH" and not o.find_armature() and o.name.startswith("Icosphere")]:  # what the importer draws bones with
        bpy.data.objects.remove(o)
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    ends = [t.strips[-1].frame_end for a in arms if a.animation_data for t in a.animation_data.nla_tracks if t.strips] + [a.animation_data.action.frame_range[1] for a in arms if a.animation_data and a.animation_data.action]
    if out.suffix == ".obj":
        for a in arms:
            a.data.pose_position = "REST"
        d = out.parent / f"{out.stem}_textures"
        for i in [i for i in bpy.data.images if i.packed_file]:  # an .obj names picture files, those of a .glb are inside of it
            d.mkdir(exist_ok=True)
            p = d / (i.name.rsplit(".", 1)[0] + (".jpg" if i.packed_file.data[:2] == b"\xff\xd8" else ".png"))
            p.write_bytes(i.packed_file.data)
            i.filepath = str(p)
            i.unpack(method="REMOVE")
        call(bpy.ops.wm.obj_export, filepath=str(out), export_materials=True, export_pbr_extensions=True, path_mode="RELATIVE", export_uv=True, export_normals=True, export_triangulated_mesh=True, forward_axis="Z", up_axis="Y", apply_modifiers=True)
    else:
        s.frame_start, s.frame_end = 1, max(1, round(max(ends, default=1)))
        call(bpy.ops.wm.usd_export, filepath=str(out), export_animation=bool(ends), export_armatures=True, export_shapekeys=True, export_materials=True, generate_preview_surface=True, export_textures=True, export_textures_mode="NEW", overwrite_textures=True,
             convert_orientation=True, export_global_forward_selection="Z", export_global_up_selection="Y", root_prim_path="/person", export_uvmaps=True, export_normals=True, only_deform_bones=False, triangulate_meshes=False)
    n = dict(objects=len([o for o in bpy.data.objects if o.type == "MESH"]), frames=s.frame_end if ends else 0)
    restore()
    return n
