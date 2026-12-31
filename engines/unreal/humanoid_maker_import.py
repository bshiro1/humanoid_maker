"""Imports a character of Humanoid Maker into Unreal Engine 5.4 or newer. NOT TESTED in a running editor: there was no Unreal on the computer it was written on.

Export first:   python -m hm export Mara --engine unreal --tiers 2 3 4 --formats fbx -o C:/characters/Mara        (add 'abc' to the formats for strand hair)
Then, in the Python console of the editor (plugins: Python Editor Script Plugin, Editor Scripting Utilities):
    import sys; sys.path.append(r"C:/humanoid-maker/engines/unreal")
    import humanoid_maker_import as hm
    hm.run(r"C:/characters/Mara", "/Game/Characters/Mara")
Makes textures, a subsurface profile, five master materials in /Game/HumanoidMaker, one instance per material, the skeletal mesh with its levels of detail.
"""
import json
import os

import unreal

MASTERS = "/Game/HumanoidMaker"
LIB, EAL = unreal.MaterialEditingLibrary, unreal.EditorAssetLibrary
P = unreal.MaterialProperty


def tools():
    return unreal.AssetToolsHelpers.get_asset_tools()


def info_of(folder):
    f = next(x for x in sorted(os.listdir(folder)) if x.endswith(".humanoid.json"))
    with open(os.path.join(folder, f), encoding="utf8") as h:
        return json.load(h)


def import_files(files, target, options=None):
    tasks = []
    for f in files:
        t = unreal.AssetImportTask()
        for k, v in dict(filename=f, destination_path=target, automated=True, replace_existing=True, save=True).items():
            t.set_editor_property(k, v)
        if options:
            t.set_editor_property("options", options)
        tasks.append(t)
    tools().import_asset_tasks(tasks)
    return [p for t in tasks for p in t.get_editor_property("imported_object_paths")]


def textures(folder, info, tier, target):
    out = {}
    for name, rel in info["textures"][tier].items():
        got = import_files([os.path.join(folder, rel)], target)
        if not got:
            unreal.log_warning(f"Humanoid Maker: {rel} was not imported")
            continue
        t = unreal.load_asset(got[0])
        normal, colour = name.endswith("_normal"), name.endswith(("_color", "_emission"))
        t.set_editor_property("srgb", colour)
        kind = unreal.TextureCompressionSettings
        t.set_editor_property("compression_settings", kind.TC_NORMALMAP if normal else kind.TC_DEFAULT if colour else kind.TC_MASKS)
        t.set_editor_property("flip_green_channel", False)  # the exporter already wrote DirectX normals for Unreal
        EAL.save_loaded_asset(t)
        out[name] = t
    return out


# ---------------------------------------------------------------- master materials
def master(name, model, blend="BLEND_OPAQUE", two_sided=False):
    path = f"{MASTERS}/{name}"
    if EAL.does_asset_exist(path):
        return unreal.load_asset(path)
    m = tools().create_asset(name, MASTERS, unreal.Material, unreal.MaterialFactoryNew())
    m.set_editor_property("shading_model", getattr(unreal.MaterialShadingModel, model))
    m.set_editor_property("blend_mode", getattr(unreal.BlendMode, blend))
    m.set_editor_property("two_sided", two_sided)
    m.set_editor_property("used_with_skeletal_mesh", True)
    m.set_editor_property("used_with_morph_targets", True)
    y = [0]

    def tex(param, kind, default):
        e = LIB.create_material_expression(m, unreal.MaterialExpressionTextureSampleParameter2D, -800, y[0])
        y[0] += 260
        e.set_editor_property("parameter_name", param)
        e.set_editor_property("sampler_type", getattr(unreal.MaterialSamplerType, kind))
        e.set_editor_property("texture", unreal.load_asset(default))
        return e

    def number(param, value):
        e = LIB.create_material_expression(m, unreal.MaterialExpressionScalarParameter, -500, y[0])
        y[0] += 120
        e.set_editor_property("parameter_name", param)
        e.set_editor_property("default_value", value)
        return e

    def times(a, ao, b, bo=""):
        e = LIB.create_material_expression(m, unreal.MaterialExpressionMultiply, -250, y[0])
        LIB.connect_material_expressions(a, ao, e, "A")
        LIB.connect_material_expressions(b, bo, e, "B")
        return e

    tint = LIB.create_material_expression(m, unreal.MaterialExpressionVectorParameter, -500, -200)
    tint.set_editor_property("parameter_name", "Tint")
    tint.set_editor_property("default_value", unreal.LinearColor(1, 1, 1, 1))
    c = tex("Colour", "SAMPLERTYPE_COLOR", "/Engine/EngineResources/WhiteSquareTexture")
    LIB.connect_material_property(times(c, "RGB", tint), "", P.MP_BASE_COLOR)
    n = tex("Normal", "SAMPLERTYPE_NORMAL", "/Engine/EngineMaterials/BaseFlattenNormalMap")
    LIB.connect_material_property(n, "RGB", P.MP_NORMAL)
    o = tex("ORM", "SAMPLERTYPE_MASKS", "/Engine/EngineResources/WhiteSquareTexture")
    LIB.connect_material_property(times(o, "G", number("Roughness", 1.0)), "", P.MP_ROUGHNESS)
    LIB.connect_material_property(o, "R", P.MP_AMBIENT_OCCLUSION)
    LIB.connect_material_property(number("Specular", .5), "", P.MP_SPECULAR)
    if model == "MSM_DEFAULT_LIT":
        LIB.connect_material_property(times(o, "B", number("Metallic", 0.0)), "", P.MP_METALLIC)
    if model == "MSM_SUBSURFACE_PROFILE":  # opacity = how much light goes under the skin
        s = tex("Scatter", "SAMPLERTYPE_MASKS", "/Engine/EngineResources/WhiteSquareTexture")
        LIB.connect_material_property(times(s, "B", number("ScatterAmount", 1.0)), "", P.MP_OPACITY)
    if model == "MSM_HAIR":  # the hair shading model takes the direction of the hairs in the normal slot; cards run along V
        t = LIB.create_material_expression(m, unreal.MaterialExpressionConstant3Vector, -500, y[0])
        t.set_editor_property("constant", unreal.LinearColor(0, -1, 0, 1))
        LIB.connect_material_property(t, "", P.MP_NORMAL)
    if blend != "BLEND_OPAQUE":
        a = times(c, "A", number("Alpha", 1.0))
        LIB.connect_material_property(a, "", P.MP_OPACITY_MASK if blend == "BLEND_MASKED" else P.MP_OPACITY)
    LIB.recompile_material(m)
    EAL.save_loaded_asset(m)
    return m


def profile(info, tier, target):
    path = f"{target}/SSP_Skin"
    p = unreal.load_asset(path) if EAL.does_asset_exist(path) else tools().create_asset("SSP_Skin", target, unreal.SubsurfaceProfile, unreal.SubsurfaceProfileFactory())
    r = info["materials"][tier].get("skin_head", {}).get("hints", {}).get("sss_radius", [2.3, .9, .5])
    s = p.get_editor_property("settings")
    s.set_editor_property("enable_burley", True)
    s.set_editor_property("mean_free_path_color", unreal.LinearColor(1, r[1] / r[0], r[2] / r[0], 1))
    s.set_editor_property("mean_free_path_distance", r[0] / 10)  # centimetres
    p.set_editor_property("settings", s)
    EAL.save_loaded_asset(p)
    return p


def choose(look):
    kind, mode = look["kind"], look["alpha_mode"]
    if kind == "skin":
        return master("M_HM_Skin", "MSM_SUBSURFACE_PROFILE")
    if kind == "hair_cards":
        return master("M_HM_Hair", "MSM_HAIR", "BLEND_MASKED", True)
    if mode == "BLEND":
        return master("M_HM_Clear", "MSM_DEFAULT_LIT", "BLEND_TRANSLUCENT")
    if mode == "MASK":
        return master("M_HM_Cut", "MSM_DEFAULT_LIT", "BLEND_MASKED", True)
    return master("M_HM_Cloth", "MSM_DEFAULT_LIT", two_sided=True)


def instances(info, tier, tex, target, skin):
    out = {}
    for name, look in info["materials"][tier].items():
        n = f"MI_{name}_T{tier}"
        path = f"{target}/{n}"
        mi = unreal.load_asset(path) if EAL.does_asset_exist(path) else tools().create_asset(n, target, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
        LIB.set_material_instance_parent(mi, choose(look))
        images, side = look.get("images", {}), look.get("side", {})
        for param, image in dict(Colour=images.get("base_color"), Normal=images.get("normal"), ORM=images.get("orm"), Scatter=side.get("scatter")).items():
            if image in tex:
                LIB.set_material_instance_texture_parameter_value(mi, param, tex[image])
        c = look.get("base_color", [1, 1, 1])
        LIB.set_material_instance_vector_parameter_value(mi, "Tint", unreal.LinearColor(c[0], c[1], c[2], 1))
        for param, v in dict(Roughness=look.get("roughness", .5), Metallic=look.get("metallic", 0), Alpha=look.get("alpha", 1), Specular=.35 if look["kind"] in ("skin", "hair_cards") else .5).items():
            LIB.set_material_instance_scalar_parameter_value(mi, param, float(v))
        if look["kind"] == "skin":
            mi.set_editor_property("override_subsurface_profile", True)
            mi.set_editor_property("subsurface_profile", skin)
        EAL.save_loaded_asset(mi)
        out[name] = mi
    return out


def options():
    o = unreal.FbxImportUI()
    for k, v in dict(import_mesh=True, import_as_skeletal=True, import_materials=False, import_textures=False, import_animations=False, create_physics_asset=True, mesh_type_to_import=unreal.FBXImportType.FBXIT_SKELETAL_MESH).items():
        o.set_editor_property(k, v)
    d = o.get_editor_property("skeletal_mesh_import_data")
    d.set_editor_property("import_morph_targets", True)
    d.set_editor_property("normal_import_method", unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS)
    d.set_editor_property("use_t0_as_ref_pose", False)
    return o


def run(folder, target):
    info = info_of(folder)
    models = [f for f in info["files"] if f["format"] == "fbx"]
    if not models:
        raise RuntimeError("no .fbx here: export with --engine unreal --formats fbx")
    mesh, subsystem = None, unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem)
    for level, f in enumerate(models):
        tier = str(f["tiers"][0])
        tex = textures(folder, info, tier, f"{target}/Textures")
        mats = instances(info, tier, tex, f"{target}/Materials", profile(info, tier, f"{target}/Materials"))
        path = os.path.join(folder, f["file"])
        if mesh is None:
            got = import_files([path], target, options())
            mesh = next(a for a in map(unreal.load_asset, got) if isinstance(a, unreal.SkeletalMesh))
        elif subsystem.import_lod(mesh, level, path) < 0:
            unreal.log_warning(f"Humanoid Maker: level {level} was not imported, add {f['file']} by hand in the skeletal mesh editor (LOD Import)")
        slots = list(mesh.get_editor_property("materials"))
        for s in slots:
            n = str(s.get_editor_property("material_slot_name"))
            if n in mats and (level == 0 or s.get_editor_property("material_interface") is None):
                s.set_editor_property("material_interface", mats[n])
        mesh.set_editor_property("materials", slots)
    EAL.save_loaded_asset(mesh)
    unreal.log(f"Humanoid Maker: {info['name']} is ready: {mesh.get_path_name()}")
    return mesh
