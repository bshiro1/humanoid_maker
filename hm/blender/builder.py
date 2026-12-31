"""Runs inside Blender 5.1: turns a saved hm.scene.Scene into Blender objects, materials, lights and cameras."""
import atexit
import ctypes
import importlib.util
import math
import os
import pathlib
import shutil
import sys
import tempfile

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = pathlib.Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
# Blender's Python needs the same packages as the program: those of whoever started it (HM_SITE), else the ones in .venv
for _site in (os.environ.get("HM_SITE"), ROOT / ".venv" / "Lib" / "site-packages", *ROOT.glob(".venv/lib/python3*/site-packages")):
    if _site and os.path.isdir(_site) and str(_site) not in sys.path:
        sys.path.append(str(_site))
from hm.scene import Scene  # noqa: E402

HDRI = ROOT / "data" / "hdri"


def to_blender(P):
    """Y up, facing +Z  ->  Z up, facing -Y"""
    P = np.asarray(P)
    return np.stack([P[..., 0], -P[..., 2], P[..., 1]], -1)


C = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])


# ---------------------------------------------------------------- process set-up
def low_priority():
    """Never get in the way of what the person at the computer is doing."""
    try:
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        h = k.GetCurrentProcess()
        k.SetPriorityClass(h, 0x4000)
        g = ctypes.WinDLL("gdi32")
        g.D3DKMTSetProcessSchedulingPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_int]
        g.D3DKMTSetProcessSchedulingPriorityClass(h, 1)
    except Exception as e:  # not Windows
        try:
            os.nice(5)
        except Exception:
            print("priority unchanged:", e)


def choose_device():
    """OptiX, then CUDA, HIP, Metal, oneAPI, then CPU. Integrated AMD GPUs next to an NVIDIA card stay off."""
    pr = bpy.context.preferences.addons["cycles"].preferences
    sc = bpy.context.scene
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            pr.compute_device_type = kind
            pr.get_devices_for_type(kind)
        except Exception:
            continue
        n = 0
        for d in pr.devices:
            d.use = d.type == kind
            n += d.use
        if n:
            sc.cycles.device = "GPU"
            return kind
    sc.cycles.device = "CPU"
    return "CPU"


def wipe():
    global _tmp
    if _tmp:
        shutil.rmtree(_tmp, ignore_errors=True)
        _tmp = None
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.hair_curves, bpy.data.materials, bpy.data.images, bpy.data.lights, bpy.data.cameras, bpy.data.armatures, bpy.data.worlds):
        for x in list(coll):
            coll.remove(x)


# ---------------------------------------------------------------- images
_tmp = None
atexit.register(lambda: _tmp and shutil.rmtree(_tmp, ignore_errors=True))


def image(name, tex):
    """Through an uncompressed TIFF: the fastest route that keeps 8 and 16 bit precision."""
    global _tmp
    import OpenImageIO as oiio

    if _tmp is None:
        _tmp = tempfile.mkdtemp(prefix=f"hm_tex_{os.getpid()}_")
    a = np.asarray(tex.data)
    if a.ndim == 2:
        a = a[..., None]
    if a.dtype == np.float64:
        a = a.astype(np.float32)
    if a.shape[2] == 2:
        a = np.concatenate([a, np.zeros_like(a[..., :1])], -1)
    a = np.ascontiguousarray(a)
    ext = "exr" if a.dtype == np.float32 else "tif"
    p = os.path.join(_tmp, f"{abs(hash((name, id(tex))))}.{ext}")
    sp = oiio.ImageSpec(a.shape[1], a.shape[0], a.shape[2], {"uint8": "uint8", "uint16": "uint16", "float32": "half"}[a.dtype.name])
    sp.attribute("compression", "none")
    o = oiio.ImageOutput.create(p)
    o.open(p, sp)
    o.write_image(a)
    o.close()
    im = bpy.data.images.load(p)
    im.name = name
    im.colorspace_settings.name = "sRGB" if tex.space == "srgb" else "Non-Color"
    return im


# ---------------------------------------------------------------- materials
class Graph:
    def __init__(self, m):
        self.m = m
        m.use_nodes = True
        self.nt = m.node_tree
        self.nt.nodes.clear()
        self.out = self.node("ShaderNodeOutputMaterial")

    def node(self, kind, **k):
        n = self.nt.nodes.new(kind)
        for a, v in k.items():
            setattr(n, a, v)
        return n

    def link(self, a, b):
        self.nt.links.new(a, b)

    def math(self, op, a, b=0.0, c=0.0, clamp=False):
        n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)):
            if hasattr(v, "is_output") or isinstance(v, bpy.types.NodeSocket):
                self.link(v, n.inputs[i])
            elif i < len(n.inputs):
                n.inputs[i].default_value = v
        return n.outputs[0]

    def mix_rgb(self, fac, a, b, blend="MIX"):
        n = self.node("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        for i, v in ((0, fac), (6, a), (7, b)):
            if isinstance(v, bpy.types.NodeSocket):
                self.link(v, n.inputs[i])
            else:
                n.inputs[i].default_value = v if i == 0 else (*v[:3], 1)
        return n.outputs[2]


class Maker:
    """Builds Blender materials from hm materials."""

    def __init__(self, scene):
        self.scene, self.images, self.done = scene, {}, {}

    def tex(self, g, mat, slot, interp="Cubic"):
        n = mat.maps.get(slot)
        if not n:
            return None
        if n not in self.images:
            self.images[n] = image(n, self.scene.textures[n])
        t = g.node("ShaderNodeTexImage", image=self.images[n], interpolation=interp)
        t.extension = "REPEAT" if mat.params.get("tile") else "EXTEND"
        if mat.params.get("tile"):
            uv, mp = g.node("ShaderNodeUVMap"), g.node("ShaderNodeMapping")
            r = mat.params["tile"]
            mp.inputs["Scale"].default_value = (r, r, 1) if np.isscalar(r) else (r[0], r[1], 1)
            g.link(uv.outputs[0], mp.inputs[0])
            g.link(mp.outputs[0], t.inputs[0])
        return t

    def material(self, name):
        if name in self.done:
            return self.done[name]
        mat = self.scene.materials[name]
        m = bpy.data.materials.new(name)
        g = Graph(m)
        getattr(self, "k_" + mat.kind, self.k_plain)(g, mat)
        self.done[name] = m
        return m

    # ---- shared pieces
    def principled(self, g, mat, surface=True):
        b = g.node("ShaderNodeBsdfPrincipled")
        I, P = b.inputs, mat.params
        I["Base Color"].default_value = (*mat.base_color, 1)
        I["Roughness"].default_value = mat.roughness
        I["Metallic"].default_value = mat.metallic
        I["IOR"].default_value = P.get("ior", 1.45)
        I["Alpha"].default_value = mat.alpha
        t = self.tex(g, mat, "base_color")
        if t:
            col = t.outputs[0]
            if P.get("multiply_color", False):
                col = g.mix_rgb(1.0, col, mat.base_color, "MULTIPLY")
            g.link(col, I["Base Color"])
        orm = self.tex(g, mat, "orm", "Linear")
        if orm:
            s = g.node("ShaderNodeSeparateColor")
            g.link(orm.outputs[0], s.inputs[0])
            g.link(s.outputs[1], I["Roughness"])
            g.link(s.outputs[2], I["Metallic"])
        for slot, sock in (("roughness", "Roughness"), ("metallic", "Metallic"), ("alpha", "Alpha"), ("specular", "Specular IOR Level"), ("coat", "Coat Weight")):
            t = self.tex(g, mat, slot, "Linear")
            if t:
                g.link(t.outputs[0], I[sock])
        if "roughness_scale" in P and I["Roughness"].is_linked:
            src = I["Roughness"].links[0].from_socket
            g.link(g.math("MULTIPLY", src, P["roughness_scale"], clamp=True), I["Roughness"])
        for k, sock in (("specular", "Specular IOR Level"), ("coat", "Coat Weight"), ("coat_roughness", "Coat Roughness"), ("coat_ior", "Coat IOR"), ("sheen", "Sheen Weight"), ("sheen_roughness", "Sheen Roughness"),
                        ("transmission", "Transmission Weight"), ("anisotropic", "Anisotropic"), ("emission_strength", "Emission Strength")):
            if k in P and not I[sock].is_linked:
                I[sock].default_value = P[k]
        if "sheen_tint" in P:
            I["Sheen Tint"].default_value = (*P["sheen_tint"], 1)
        if "emission_color" in P:
            I["Emission Color"].default_value = (*P["emission_color"], 1)
            t = self.tex(g, mat, "emission")
            if t:
                g.link(t.outputs[0], I["Emission Color"])
        if P.get("sss_radius"):
            b.subsurface_method = P.get("sss_method", "RANDOM_WALK")
            I["Subsurface Weight"].default_value = P.get("sss_weight", 1.0)
            I["Subsurface Radius"].default_value = P["sss_radius"]  # millimetres per channel
            I["Subsurface Scale"].default_value = 0.001 * P.get("sss_scale", 1.0)
            if "Subsurface Anisotropy" in I and b.subsurface_method != "BURLEY":
                I["Subsurface Anisotropy"].default_value = P.get("sss_anisotropy", 0.8)
            if "Subsurface IOR" in I and b.subsurface_method == "RANDOM_WALK_SKIN":
                I["Subsurface IOR"].default_value = P.get("sss_ior", 1.4)
            t = self.tex(g, mat, "subsurface", "Linear")
            if t:
                g.link(g.math("MULTIPLY", t.outputs[0], 0.001 * P.get("sss_scale", 1.0)), I["Subsurface Scale"])
        n = self.bump(g, mat)
        if n is not None:
            g.link(n, I["Normal"])
            if P.get("coat_smooth", 0) > 0:  # an oily or wet film partly fills the pores
                n2 = self.bump(g, mat, 1 - P["coat_smooth"])
                g.link(n2, I["Coat Normal"])
        if surface:
            g.link(b.outputs[0], g.out.inputs["Surface"])
        return b

    def bump(self, g, mat, k=1.0):
        P, n = mat.params, None
        t = self.tex(g, mat, "normal")
        if t:
            nm = g.node("ShaderNodeNormalMap")
            nm.inputs["Strength"].default_value = P.get("normal_strength", 1.0) * k
            g.link(t.outputs[0], nm.inputs["Color"])
            n = nm.outputs[0]
        t = self.tex(g, mat, "displacement")
        if t and not P.get("true_displacement"):
            bm = g.node("ShaderNodeBump")
            bm.inputs["Strength"].default_value = 1.0
            bm.inputs["Distance"].default_value = P.get("displacement_scale", 1.0) * P.get("displacement_strength", 1.0) * k
            if "Filter Width" in bm.inputs:
                bm.inputs["Filter Width"].default_value = P.get("bump_filter", 0.1)
            g.link(t.outputs[0], bm.inputs["Height"])
            if n is not None:
                g.link(n, bm.inputs["Normal"])
            n = bm.outputs[0]
        return n

    def shadowless(self, g, shader, tint=(1, 1, 1), amount=1.0):
        """Clear parts let light through instead of throwing a black shadow on what is behind them."""
        lp, tr, mx = g.node("ShaderNodeLightPath"), g.node("ShaderNodeBsdfTransparent"), g.node("ShaderNodeMixShader")
        tr.inputs[0].default_value = (*tint, 1)
        f = g.math("MULTIPLY", g.math("MAXIMUM", lp.outputs["Is Shadow Ray"], lp.outputs["Is Diffuse Ray"]), amount)
        g.link(f, mx.inputs[0])
        g.link(shader, mx.inputs[1])
        g.link(tr.outputs[0], mx.inputs[2])
        g.link(mx.outputs[0], g.out.inputs["Surface"])

    # ---- one function per kind
    def k_plain(self, g, mat):
        self.principled(g, mat)

    k_cloth = k_leather = k_metal = k_plastic = k_plain

    def k_skin(self, g, mat):
        P = {"ior": 1.4, "sss_radius": (2.2, .88, .5), "sss_method": "RANDOM_WALK_SKIN", "specular": .5, "coat": .08, "coat_roughness": .30, "coat_ior": 1.45, "coat_smooth": .35}
        mat.params = P | mat.params
        self.principled(g, mat)

    def k_mouth(self, g, mat):
        mat.params = {"ior": 1.4, "sss_radius": (1.6, .5, .35), "coat": .8, "coat_roughness": .08, "coat_ior": 1.34, "coat_smooth": .6} | mat.params
        self.principled(g, mat)

    k_gums = k_tongue = k_mouth

    def k_teeth(self, g, mat):
        mat.params = {"ior": 1.62, "sss_radius": (1.1, .9, .7), "sss_method": "RANDOM_WALK", "coat": .7, "coat_roughness": .06, "coat_ior": 1.34} | mat.params
        self.principled(g, mat)

    def k_eye(self, g, mat):
        mat.params = {"ior": 1.38, "sss_radius": (.9, .5, .35), "sss_method": "RANDOM_WALK", "sss_weight": .7, "specular": .3} | mat.params
        self.principled(g, mat)

    def k_cornea(self, g, mat):
        b = g.node("ShaderNodeBsdfPrincipled")
        I = b.inputs
        I["Base Color"].default_value = (1, 1, 1, 1)
        I["Transmission Weight"].default_value = 1
        I["Roughness"].default_value = mat.params.get("roughness", 0.0)
        I["IOR"].default_value = mat.params.get("ior", 1.376)
        n = self.bump(g, mat)
        if n is not None:
            g.link(n, I["Normal"])
        self.shadowless(g, b.outputs[0])

    def k_tear(self, g, mat):
        mat.params = {"ior": 1.336} | mat.params
        self.k_cornea(g, mat)

    def k_glass(self, g, mat):
        b = self.principled(g, mat, surface=False)
        b.inputs["Transmission Weight"].default_value = mat.params.get("transmission", 1.0)
        self.shadowless(g, b.outputs[0], mat.base_color)

    def hair_bsdf(self, g, mat):
        P = mat.params
        h = g.node("ShaderNodeBsdfHairPrincipled")
        h.model = P.get("model", "HUANG")
        mel = P.get("melanin")
        h.parametrization = "COLOR" if mel is None else "MELANIN"
        I = h.inputs
        vals = {"Roughness": P.get("hair_roughness", .24), "Radial Roughness": P.get("radial_roughness", .3), "IOR": 1.55, "Offset": math.radians(P.get("offset_deg", 2.0)), "Random Roughness": P.get("random_roughness", .12),
                "Aspect Ratio": P.get("aspect", .85), "Coat": P.get("coat", 0.0), "Random Color": P.get("random_color", .12)}
        if mel is None:
            I["Color"].default_value = (*mat.base_color, 1)
        else:
            vals |= {"Melanin": mel, "Melanin Redness": P.get("redness", .3)}
            I["Tint"].default_value = (*P.get("tint", (1, 1, 1)), 1)
        for k, v in vals.items():
            if k in I:
                I[k].default_value = v
        hi = g.node("ShaderNodeHairInfo")
        rnd = g.node("ShaderNodeAttribute", attribute_name="tint")
        if "Random" in I:
            g.link(hi.outputs["Random"], I["Random"])
        if mel is None:
            col = mat.base_color
            if P.get("tip_color"):  # dyed ends: blend from root colour to tip colour along the strand
                r = g.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
                r.inputs["From Min"].default_value, r.inputs["From Max"].default_value = P.get("tip_start", .4), P.get("tip_end", .8)
                g.link(hi.outputs["Intercept"], r.inputs["Value"])
                col = g.mix_rgb(r.outputs[0], mat.base_color, P["tip_color"])
            if P.get("streak_color") and P.get("streaks", 0) > 0:
                col = g.mix_rgb(g.math("LESS_THAN", rnd.outputs["Fac"], P["streaks"]), col, P["streak_color"])
            if isinstance(col, bpy.types.NodeSocket):
                g.link(col, I["Color"])
        elif P.get("grey", 0) > 0 or P.get("melanin_tip") is not None:
            v = mel
            if P.get("melanin_tip") is not None:
                r = g.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
                for k_, x in (("From Min", P.get("tip_start", .3)), ("From Max", P.get("tip_end", .95)), ("To Min", mel), ("To Max", P["melanin_tip"])):
                    r.inputs[k_].default_value = x
                g.link(hi.outputs["Intercept"], r.inputs["Value"])
                v = r.outputs[0]
            if P.get("grey", 0) > 0:
                is_grey = g.math("LESS_THAN", rnd.outputs["Fac"], P["grey"])
                v = g.math("MULTIPLY", v, g.math("SUBTRACT", 1.0, g.math("MULTIPLY", is_grey, .97)))
            g.link(v, I["Melanin"])
        return h

    def k_hair(self, g, mat):
        g.link(self.hair_bsdf(g, mat).outputs[0], g.out.inputs["Surface"])

    def k_hair_cards(self, g, mat):
        mat.params = {"specular": .5, "sheen": 0.0} | mat.params
        b = self.principled(g, mat, surface=False)
        b.inputs["Anisotropic"].default_value = mat.params.get("anisotropic", .6)
        g.link(b.outputs[0], g.out.inputs["Surface"])


def _plug_in():
    """hm/blender/mat_*.py add or replace shaders: every function k_<kind>(maker, graph, material) becomes a Maker method."""
    for p in sorted(HERE.parent.glob("mat_*.py")):
        spec = importlib.util.spec_from_file_location("hm_" + p.stem, p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for n in dir(mod):
            if n.startswith("k_"):
                setattr(Maker, n, getattr(mod, n))


_plug_in()


# ---------------------------------------------------------------- geometry
def folds(m):
    """Lower levels double the points along a sharp fold. A thick cloth would tear open there, because both copies move their own way: (the points
    that stay, the new number of every point), or None when nothing is doubled or two whole sheets lie on top of each other."""
    V, F = np.asarray(m.V), np.asarray(m.F)
    same = np.unique(np.round(V, 6), axis=0, return_inverse=True)[1].ravel()
    if same.max() + 1 == len(V):
        return None
    twin, count = np.unique(np.sort(same[F], 1), axis=0, return_inverse=True, return_counts=True)[1:]
    if (count[twin.ravel()] > 1).mean() >= .3:
        return None
    S, tri = same[F], F[:, 2] == F[:, 3]
    flat = (S[:, 0] == S[:, 1]) | (S[:, 1] == S[:, 2]) | (S[:, 0] == S[:, 2]) | (S[:, 0] == S[:, 3]) | (S[:, 1] == S[:, 3]) | (S[:, 2] == S[:, 3]) & ~tri
    alone = np.unique(F[flat])  # a face must not lose a corner
    same[alone] = len(V) + np.arange(len(alone))
    _, first, same = np.unique(same, return_index=True, return_inverse=True)
    return first, same.ravel()


def make_mesh(m, mats, whole=False):
    """whole: points doubled along folds become one (pictures); a file with bones and expressions needs every point where it was."""
    F, uvF = np.asarray(m.F), np.asarray(m.uvF)
    tri = F[:, 2] == F[:, 3]
    keep = np.ones(F.shape, bool)
    keep[tri, 3] = False
    loops, luv = F[keep].astype(np.int32), uvF[keep]
    sizes = np.where(tri, 3, 4)
    starts = (np.cumsum(sizes) - sizes).astype(np.int32)  # a garment whose faces are all hidden has none
    one = folds(m) if whole and m.meta.get("thickness") and not m.meta.get("render_subdiv") else None
    V, corners = np.asarray(m.V), loops
    if one:
        V, loops = V[one[0]], one[1][loops].astype(np.int32)
    me = bpy.data.meshes.new(m.name)
    me.vertices.add(len(V))
    me.loops.add(len(loops))
    me.polygons.add(len(F))
    me.attributes["position"].data.foreach_set("vector", to_blender(V).astype(np.float32).ravel())
    me.loops.foreach_set("vertex_index", loops)
    me.polygons.foreach_set("loop_start", starts)
    l = me.uv_layers.new(name="UVMap", do_init=False)
    l.uv.foreach_set("vector", np.asarray(m.uv, np.float32)[luv].ravel())
    (me.shade_flat if m.meta.get("flat") else me.shade_smooth)()
    for x in mats:
        me.materials.append(x)
    if m.fmat is not None:
        a = me.attributes.get("material_index") or me.attributes.new("material_index", "INT", "FACE")
        a.data.foreach_set("value", np.asarray(m.fmat, np.int32))
    me.update(calc_edges=True)
    if m.N is not None and one:
        me.normals_split_custom_set(to_blender(m.N)[corners].astype(np.float32))
    elif m.N is not None:
        me.normals_split_custom_set_from_vertices(to_blender(m.N).astype(np.float32))
    ob = bpy.data.objects.new(m.name, me)
    bpy.context.scene.collection.objects.link(ob)
    if m.meta.get("render_subdiv"):
        s = ob.modifiers.new("Subdivision", "SUBSURF")
        s.levels = s.render_levels = int(m.meta["render_subdiv"])
    if m.meta.get("thickness"):
        s = ob.modifiers.new("Thickness", "SOLIDIFY")
        s.thickness, s.offset = m.meta["thickness"], m.meta.get("thickness_offset", 1.0)
        s.use_rim = True
    return ob


def make_strands(s, mat):
    P = np.asarray(s.P)
    S, K = P.shape[:2]
    hc = bpy.data.hair_curves.new(s.name)
    hc.add_curves([K] * S)
    hc.set_types(type="CATMULL_ROM")
    hc.position_data.foreach_set("vector", np.ascontiguousarray(to_blender(P), np.float32).ravel())

    def put(n, a, dom):
        at = hc.attributes.get(n) or hc.attributes.new(n, "FLOAT", dom)
        at.data.foreach_set("value", np.ascontiguousarray(a, np.float32).ravel())

    put("radius", s.radius, "POINT")
    if s.tint is not None:
        put("tint", s.tint, "CURVE")
    hc.materials.append(mat)
    ob = bpy.data.objects.new(s.name, hc)
    bpy.context.scene.collection.objects.link(ob)
    hc.update_tag()
    return ob


def build(sc: Scene, posed=True):
    """Objects for a scene. Returns {name: object}."""
    if posed:
        sc = sc.posed()
    mk = Maker(sc)
    out = {}
    for m in sc.meshes:
        if len(m.F):  # everything hidden or cut away: Blender cannot make a mesh without faces
            out[m.name] = make_mesh(m, [mk.material(n) for n in m.materials], whole=True)
    for s in sc.strands:
        if len(s.P):
            out[s.name] = make_strands(s, mk.material(s.material))
    return out


# ---------------------------------------------------------------- lights
def look_at(ob, target):
    ob.rotation_euler = (Vector(target) - ob.location).to_track_quat("-Z", "Y").to_euler()


def area(loc, target, size, power, color=(1, 1, 1), size_y=None, spread=None):
    l = bpy.data.lights.new("area", "AREA")
    l.energy, l.color = power, color
    l.size = size
    if size_y:
        l.shape, l.size_y = "RECTANGLE", size_y
    if spread:
        l.spread = math.radians(spread)
    o = bpy.data.objects.new("light", l)
    bpy.context.scene.collection.objects.link(o)
    o.location = loc
    look_at(o, target)
    return o


def world(hdri=None, strength=1.0, rotate=0.0, color=(.5, .5, .5), visible=True, backdrop=(.13, .135, .145), balance=None):
    w = bpy.data.worlds.new("world")
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out, bg = nt.nodes.new("ShaderNodeOutputWorld"), nt.nodes.new("ShaderNodeBackground")
    bg.inputs[1].default_value = strength
    if hdri:
        p = HDRI / hdri
        e, mp, tc = nt.nodes.new("ShaderNodeTexEnvironment"), nt.nodes.new("ShaderNodeMapping"), nt.nodes.new("ShaderNodeTexCoord")
        e.image = bpy.data.images.load(str(p))
        mp.inputs["Rotation"].default_value = (0, 0, math.radians(rotate))
        nt.links.new(tc.outputs["Generated"], mp.inputs[0])
        nt.links.new(mp.outputs[0], e.inputs[0])
        if balance:  # white balance, as every camera has one
            vm = nt.nodes.new("ShaderNodeVectorMath")
            vm.operation = "MULTIPLY"
            vm.inputs[1].default_value = balance
            nt.links.new(e.outputs[0], vm.inputs[0])
            nt.links.new(vm.outputs[0], bg.inputs[0])
        else:
            nt.links.new(e.outputs[0], bg.inputs[0])
    else:
        bg.inputs[0].default_value = (*color, 1)
    if visible:
        nt.links.new(bg.outputs[0], out.inputs[0])
    else:  # light from the photo, plain backdrop for the camera
        lp, mx, b2 = nt.nodes.new("ShaderNodeLightPath"), nt.nodes.new("ShaderNodeMixShader"), nt.nodes.new("ShaderNodeBackground")
        b2.inputs[0].default_value = (*backdrop, 1)
        nt.links.new(lp.outputs["Is Camera Ray"], mx.inputs[0])
        nt.links.new(bg.outputs[0], mx.inputs[1])
        nt.links.new(b2.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], out.inputs[0])


def _find_hdri(*names):
    for n in names:
        for p in sorted(HDRI.glob("*")):
            if p.name.startswith(n):
                return p.name
    return None


def lights(name, focus, scale=1.0):
    """Lighting set-ups around a focus point (Blender space). `scale` grows the set for full-body shots."""
    f = Vector(focus)
    k = scale
    at = lambda x, y, z: f + Vector((x * k, y * k, z * k))
    e = k * k
    if name == "studio":
        # measured: medium skin facing the key light comes out at L* 70, as in portrait photos (its own colour is L* 53)
        world(_find_hdri("brown_photostudio_02", "studio_small_09"), .50, 60, visible=False, backdrop=(.15, .156, .168))
        area(at(-.95, -1.35, .75), f, .95 * k, 38 * e, (1, .972, .935))
        area(at(1.5, -.9, .15), f, 1.5 * k, 12.5 * e, (.93, .965, 1))
        area(at(1.05, 1.25, .95), f, .55 * k, 20 * e, (1, .98, .95))
        area(at(-1.2, 1.2, .4), f, .5 * k, 7 * e, (.88, .94, 1))
        area(at(-.20, -1.70, -.22), f, .30 * k, 1.5 * e, (1, .985, .96))  # the small reflector under the camera every portrait photographer uses: a glint in eyes that heavy lids shade. One part in thirty of the light
    elif name == "beauty":
        world(_find_hdri("studio_small_09", "brown_photostudio_02"), .45, 0, visible=False, backdrop=(.42, .42, .43))
        area(at(0, -1.45, .85), f, 1.0 * k, 31 * e, (1, .98, .96))
        area(at(0, -1.0, -.75), f, .9 * k, 9 * e, (1, .97, .95))
        area(at(1.2, .9, .5), f, .5 * k, 9 * e)
        area(at(-1.2, .9, .5), f, .5 * k, 9 * e)
    elif name == "dramatic":
        world(None, .02, color=(.5, .6, .8), visible=False, backdrop=(.012, .013, .016))
        area(at(-1.5, -.45, .5), f, .45 * k, 34 * e, (1, .93, .84))
        area(at(1.1, 1.2, .7), f, .35 * k, 24 * e, (.72, .84, 1))
        area(at(1.0, -1.35, .10), f, 1.3 * k, 4.2 * e, (.80, .88, 1))  # a tenth of the key as fill: the dark half of a face is dark, not cut away
    elif name == "outdoor":
        world(_find_hdri("spruit_sunrise"), .92, 120, balance=(.88, 1.0, 1.55))  # the low sun: more burns fair faces out. Without the balance its light is orange, and dark skin looks like a statue of bronze
    elif name == "overcast":
        world(_find_hdri("overcast_soil"), 1.5, 0)
    elif name == "forest":
        world(_find_hdri("forest_slope"), 1.75, 40, balance=(1.12, 1.0, .82))
    elif name == "night_city":
        world(_find_hdri("shanghai_bund"), .70, 200)
        area(at(-1.0, -1.2, .7), f, .6 * k, 7 * e, (1, .8, .62))
    elif name == "flat":
        world(None, 1.55, color=(.78, .78, .78), visible=False, backdrop=(.2, .2, .21))
    else:
        raise ValueError(f"unknown light set '{name}'")


LIGHTS = ("studio", "beauty", "dramatic", "outdoor", "overcast", "forest", "night_city", "flat")

# view: (anchor, offset up in metres, visible height in metres, lens mm)
VIEWS = {
    "full": ("body", 0, None, 70), "upper_body": ("eyes", -.30, .95, 80), "portrait": ("eyes", -.075, .52, 90), "head": ("eyes", -.022, .335, 90), "face": ("eyes", -.038, .215, 100), "closeup": ("eyes", -.030, .135, 110),
    "eyes": ("eyes", 0, .075, 120), "eye": ("eye_l", 0, .036, 150), "mouth": ("mouth", .002, .075, 120), "nose": ("nose", .004, .075, 120), "cheek": ("eye_l", -.033, .055, 135), "ear": ("ear_l", 0, .11, 110), "hair": ("eyes", .035, .36, 90),
    "hands": ("left_hand", -.06, .30, 90), "feet": ("left_foot", -.01, .42, 80), "legs": ("body_low", 0, 1.05, 70),
}

FSTOP = {"upper_body": 5.6, "portrait": 5.6, "head": 8, "face": 9, "closeup": 11, "eyes": 20, "eye": 40, "mouth": 16, "nose": 16, "cheek": 16, "ear": 11}  # what a portrait photographer would set; "fstop": 0 makes everything sharp


def camera(sc: Scene, shot):
    """Place the camera for a shot dict. azimuth: degrees to the character's left, elevation: degrees up."""
    A = {k: np.asarray(v, float) for k, v in sc.anchors.items()}
    view = shot.get("view", "portrait")
    if view not in VIEWS:
        raise ValueError(f"unknown view '{view}'. Views: {', '.join(VIEWS)}")
    anchor, up, height, lens = VIEWS[view]
    if anchor in ("eyes", "eye_l", "mouth", "nose", "ear_l") and "height_m" not in shot:  # tier 5 has a large head: the picture grows with it
        big = (A["head_top"][1] - A["eyes"][1]) / .118
        if big > 1.25:
            tall = height * (big if view != "upper_body" else 1 + .4 * (big - 1))
            up, height = (up * big if view != "upper_body" else up + .5 * (height - tall) + .118 * (big - 1)), tall  # the same air above the head
    top = A["head_top"][1] + .02
    if anchor == "body":
        mid = .5 * (A["left_foot"] + A["right_foot"])
        t = np.array([A["hips"][0] * .5 + mid[0] * .5, top / 2, A["hips"][2]])
        height = (top + .02) * 1.06
    elif anchor == "body_low":
        t = np.array([A["hips"][0], .48, A["hips"][2]])
    else:
        t = A.get("ear_r" if view == "ear" and shot.get("azimuth", 90) < 0 else anchor, A["eyes"]) + [0, up, 0]
        if view in ("portrait", "head", "face", "hair"):
            t = t + [0, 0, -.045]
    if "target" in shot:
        t = np.asarray(shot["target"], float)
    t = t + np.asarray(shot.get("shift", (0, 0, 0)), float)
    height = shot.get("height_m", height) / shot.get("zoom", 1.0)
    lens = shot.get("lens", lens)
    W, H = shot.get("size", (900, 1100))
    if view == "ear" and "azimuth" not in shot:
        shot["azimuth"] = 90
    az, el = math.radians(shot.get("azimuth", 0)), math.radians(shot.get("elevation", 0))
    d = np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
    cd = bpy.data.cameras.new("camera")
    cd.sensor_fit, cd.sensor_height, cd.sensor_width, cd.lens = "VERTICAL", 24, 36, lens
    dist = height * lens / 24
    if view == "full" and W / H < .36 * height / 1.0 / max(height, 1e-6) + .30:
        dist *= max(1.0, (.62 * height / 1.8) / (height * W / H))
    if view == "full" and "low" in A and not {"target", "height_m"} & shot.keys():  # somebody sits or lies: all of them, whatever side the camera is on
        r, c, s = np.array([math.cos(az), 0, -math.sin(az)]), .5 * (A["high"] + A["low"]), .5 * (A["high"] - A["low"])
        J = np.array([v for k, v in A.items() if k.endswith(("_hand", "_foot", "_knee", "_elbow", "head_top", "hips"))])
        ends = [(max((J @ a).min() - .19, c @ a - np.abs(a) @ s), min((J @ a).max() + .19, c @ a + np.abs(a) @ s)) for a in (r, np.cross(d, r), d)]
        t = sum(.5 * (p + q) * a for (p, q), a in zip(ends, (r, np.cross(d, r), d))) + np.asarray(shot.get("shift", (0, 0, 0)), float)
        w, h, deep = (q - p for p, q in ends)
        height = max(h, w * H / W) * 1.06 / shot.get("zoom", 1.0)
        dist = height * lens / 24 + .5 * deep
    p = t + d * dist
    cd.clip_start, cd.clip_end = .005, 100
    ob = bpy.data.objects.new("camera", cd)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = Vector(to_blender(p))
    look_at(ob, to_blender(t))
    roll = shot.get("roll", 0)
    if roll:
        ob.rotation_euler.rotate_axis("Z", math.radians(roll))
    fstop = shot.get("fstop", FSTOP.get(view, 0))
    if fstop:  # a lens is never sharp everywhere: from close, ears and hair of a real photo are soft
        cd.dof.use_dof = True
        cd.dof.aperture_fstop = fstop
        name = shot.get("focus") or {"mouth": "mouth", "nose": "nose"}.get(view)
        if name is None and view in ("upper_body", "portrait", "head", "face", "closeup", "eyes", "eye"):
            name = max(("eye_l", "eye_r"), key=lambda e: A[e] @ d) if "eye_r" in A else "eye_l"  # photographers focus on the nearer eye
        cd.dof.focus_distance = float((p - A.get(name, t)) @ d) - (.010 if str(name).startswith("eye") else .004)
        cd.dof.aperture_blades = 9
    bpy.context.scene.camera = ob
    return ob, to_blender(t), height


def render_settings(shot):
    s = bpy.context.scene
    r, c = s.render, s.cycles
    r.engine = "CYCLES"
    W, H = shot.get("size", (900, 1100))
    r.resolution_x, r.resolution_y, r.resolution_percentage = int(W), int(H), 100
    r.use_persistent_data = True
    c.samples = int(shot.get("samples", 128))
    c.use_adaptive_sampling, c.adaptive_threshold = True, shot.get("noise", .012)
    c.use_denoising = shot.get("denoise", True)
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_input_passes, c.denoising_prefilter = "RGB_ALBEDO_NORMAL", shot.get("prefilter", "ACCURATE")
    try:
        c.denoising_use_gpu = c.device == "GPU"
    except Exception:
        pass
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces, c.transparent_max_bounces = 12, 3, 5, 10, 24
    c.sample_clamp_indirect = 6
    c.caustics_reflective = c.caustics_refractive = False
    s.cycles_curves.shape = shot.get("hair_shape", "RIBBONS")
    s.cycles_curves.subdivisions = 2
    r.film_transparent = bool(shot.get("transparent", False))
    r.filter_size = 1.3
    v = s.view_settings
    v.view_transform, v.look = shot.get("view_transform", "AgX"), shot.get("look", "AgX - Medium High Contrast" if shot.get("view_transform", "AgX") == "AgX" else "None")
    v.exposure = shot.get("exposure", 0.0)
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGBA" if r.film_transparent else "RGB"
    r.image_settings.compression = 30
    r.dither_intensity = 1.0
