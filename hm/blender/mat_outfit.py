"""Close-up shaders for clothes: the garment's own colour and folds, with the weave tiled on top at its true size.

What makes cloth look like cloth at arm's length and closer: relief you can look into (the view ray is followed into the height picture), fibres that scatter light
at grazing angles (sheen) and through the cloth, highlights drawn out across satin threads, tiny loose fibres on the surface. Leather gets polish and
creases, metal and plastic get finger marks and rubbed edges. How each material behaves is written in hm/outfit/fabric.py."""
import importlib.util
import pathlib

import bpy

HERE = pathlib.Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("hm_fabric_table", HERE.parent / "outfit" / "fabric.py")
_fabric = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_fabric)


# ---------------------------------------------------------------- node helpers
def _put(g, x, sock):
    g.link(x, sock) if isinstance(x, bpy.types.NodeSocket) else setattr(sock, "default_value", x)


def _v(g, op, a, b=None, scale=None):
    n = g.node("ShaderNodeVectorMath", operation=op)
    _put(g, a, n.inputs[0])
    if b is not None:
        _put(g, b, n.inputs[1])
    if scale is not None:
        _put(g, scale, n.inputs["Scale"])
    return n.outputs["Value"] if op in ("DOT_PRODUCT", "LENGTH") else n.outputs[0]


def _mix(g, f, a, b):
    n = g.node("ShaderNodeMix", data_type="VECTOR")
    _put(g, f, n.inputs[0]), _put(g, a, n.inputs[4]), _put(g, b, n.inputs[5])
    return n.outputs[1]


def _xyz(g, x, y, z=0.0):
    n = g.node("ShaderNodeCombineXYZ")
    for i, v in enumerate((x, y, z)):
        _put(g, v, n.inputs[i])
    return n.outputs[0]


def _ramp(g, x, a, b, lo=0.0, hi=1.0):
    r = g.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    for k, v in (("From Min", a), ("From Max", b), ("To Min", lo), ("To Max", hi)):
        r.inputs[k].default_value = v
    g.link(x, r.inputs["Value"])
    return r.outputs[0]


def _noise(g, vec, scale, detail=3.0, rough=.5):
    n = g.node("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
    g.link(vec, n.inputs["Vector"])
    return n.outputs[0]


def _picture(mk, g, name, vec, interp="Cubic"):
    from builder import image

    if name not in mk.images:
        mk.images[name] = image(name, mk.scene.textures[name])
    t = g.node("ShaderNodeTexImage", image=mk.images[name], interpolation=interp)
    t.extension = "REPEAT"
    g.link(vec, t.inputs[0])
    return t.outputs[0]


def _shared(mk, g, file, vec):
    """A picture that belongs to all fabrics (data/fabrics/<file>)."""
    k = "shared_" + file
    if k not in mk.images:
        mk.images[k] = bpy.data.images.load(str(_fabric.DATA / file), check_existing=True)
        mk.images[k].colorspace_settings.name = "Non-Color"
    t = g.node("ShaderNodeTexImage", image=mk.images[k], interpolation="Linear")
    g.link(vec, t.inputs[0])
    return t.outputs[0]


def _scaled_uv(g, x, y):
    uv, mp = g.node("ShaderNodeUVMap"), g.node("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (x, y, 1)
    g.link(uv.outputs[0], mp.inputs[0])
    return mp.outputs[0]


def _axis(g, color):
    n = g.node("ShaderNodeNormalMap")
    n.inputs["Color"].default_value = (*color, 1)
    return n.outputs[0]


def _look_into(mk, g, name, vec, relief, size, steps=7, top=.72):
    """Where the view ray meets the relief: the picture coordinates moved accordingly. Height 0..1 is `relief` metres, `top` lies on the mesh surface."""
    geo = g.node("ShaderNodeNewGeometry")
    I = geo.outputs["Incoming"]
    vz = g.math("MAXIMUM", _v(g, "DOT_PRODUCT", I, geo.outputs["Normal"]), .28)
    dx = g.math("DIVIDE", g.math("MULTIPLY", _v(g, "DOT_PRODUCT", I, _axis(g, (1, .5, .5))), relief / size[0]), vz)
    dy = g.math("DIVIDE", g.math("MULTIPLY", _v(g, "DOT_PRODUCT", I, _axis(g, (.5, 1, .5))), relief / size[1]), vz)
    d = _xyz(g, dx, dy)
    at = lambda l: _v(g, "ADD", vec, _v(g, "SCALE", d, scale=g.math("SUBTRACT", l, top)))
    best = None
    for i in range(1, steps + 1):  # the highest layer that the relief reaches is what the eye sees
        l = i / (steps + 1)
        hit = g.math("MULTIPLY", g.math("GREATER_THAN", _picture(mk, g, name, at(l), "Linear"), l), l)
        best = hit if best is None else g.math("MAXIMUM", best, hit)
    q = .5 / (steps + 1)
    for _ in range(2):
        l = g.math("ADD", best, q)
        best = g.math("ADD", best, g.math("MULTIPLY", g.math("GREATER_THAN", _picture(mk, g, name, at(l), "Linear"), l), q))
        q *= .5
    return at(best)


# ---------------------------------------------------------------- the cloth
def fabric(mk, g, mat, surface=True):
    P = mat.params
    b = mk.principled(g, mat, surface=False)
    I = b.inputs
    C = _fabric.get(P["fabric"]) if P.get("fabric") else {}
    hard = mat.kind in ("metal", "plastic")
    rep = P.get("tile_repeat")
    color = I["Base Color"].links[0].from_socket if I["Base Color"].is_linked else None
    rough = I["Roughness"].links[0].from_socket if I["Roughness"].is_linked else None
    size = _fabric.shape_of(C["id"]) if rep else None
    metres = rep[0] * size[0] if rep else P.get("metres", 1.0)
    cover = mk.tex(g, mat, "cover", "Linear")
    bare = g.math("SUBTRACT", 1.0, cover.outputs[0]) if cover else 1.0
    alpha = None
    normals = [I["Normal"].links[0].from_socket] if I["Normal"].is_linked else []
    if rep:
        vec = _scaled_uv(g, rep[0], rep[1])
        relief = C.get("relief", 0) or 0
        name = P.get("tile_height")
        if name and C.get("bulge"):  # big padding is built as real shape
            dn = g.node("ShaderNodeDisplacement")
            dn.inputs["Midlevel"].default_value, dn.inputs["Scale"].default_value = .15, relief
            g.link(_picture(mk, g, name, vec, "Cubic"), dn.inputs["Height"])
            g.link(dn.outputs[0], g.out.inputs["Displacement"])
            g.m.displacement_method = "DISPLACEMENT"
        elif name and .00022 < relief:
            vec = _look_into(mk, g, name, vec, min(relief, .0045), size, 9 if relief > .001 else 6)
        a = _picture(mk, g, P["tile_albedo"], vec) if P.get("tile_albedo") else None
        if a is not None and color is not None:
            ratio = g.node("ShaderNodeVectorMath", operation="DIVIDE")
            g.link(a, ratio.inputs[0])
            ratio.inputs[1].default_value = [max(x, 1e-3) for x in P["tile_mean"]]
            k = P.get("tile_amount", 1.0)
            color = _v(g, "MULTIPLY", color, _mix(g, g.math("MULTIPLY", bare, k) if cover else k, (1, 1, 1), ratio.outputs[0]))
        if P.get("tile_rough") and rough is not None:
            r = g.math("DIVIDE", _picture(mk, g, P["tile_rough"], vec), max(C.get("rough", .8), .05))
            rough = g.math("MULTIPLY", rough, g.math("ADD", g.math("MULTIPLY", g.math("SUBTRACT", r, 1.0), bare), 1.0), clamp=True)
        if P.get("tile_metal") and I["Metallic"].is_linked:
            g.link(g.math("MULTIPLY", I["Metallic"].links[0].from_socket, _picture(mk, g, P["tile_metal"], vec), clamp=True), I["Metallic"])
        if P.get("tile_alpha"):
            alpha = _picture(mk, g, P["tile_alpha"], vec)
            if P.get("lined") and color is not None:  # lace on a lining, see hm/outfit/paint.py lining()
                k = g.math("DIVIDE", g.math("SUBTRACT", _v(g, "DOT_PRODUCT", color, (.2126, .7152, .0722)), .012), .03, clamp=True)
                under = _mix(g, k, _v(g, "ADD", color, (.030, .030, .030)), _v(g, "SCALE", color, scale=.50))
                color, alpha = _mix(g, alpha, under, color), None
        if P.get("tile_normal"):
            nm = g.node("ShaderNodeNormalMap")
            k = P.get("tile_strength", 1.0)
            _put(g, g.math("MULTIPLY", bare, k) if cover else k, nm.inputs["Strength"])
            g.link(_picture(mk, g, P["tile_normal"], vec, "Linear"), nm.inputs["Color"])
            normals.append(nm.outputs[0])
    if C.get("lint") and color is not None:  # tiny fibres on top, 16 mm of them on one picture
        l = g.node("ShaderNodeSeparateColor")
        g.link(_shared(mk, g, "lint.jpg", _scaled_uv(g, metres / .016, metres / .016)), l.inputs[0])
        k = g.math("MULTIPLY", l.outputs[2], g.math("MULTIPLY", bare, .55 * C["lint"]))
        pale = _v(g, "ADD", _v(g, "SCALE", color, scale=1.30), (.035, .035, .035))
        color = _mix(g, k, color, pale)
        nm = g.node("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = .55 * C["lint"]
        g.link(_xyz(g, l.outputs[0], l.outputs[1], 1.0), nm.inputs["Color"])
        normals.append(nm.outputs[0])
    if hard or mat.kind == "leather":
        color, rough = _handled(mk, g, mat, C, metres, color, rough)
    if color is not None:
        g.link(color, I["Base Color"])
    if rough is not None:
        g.link(rough, I["Roughness"])
    if normals:
        n = normals[0]
        if len(normals) > 1:  # folds + weave + fibres - plain surface
            geo = g.node("ShaderNodeNewGeometry")
            for x in normals[1:]:
                n = _v(g, "SUBTRACT", _v(g, "ADD", n, x), geo.outputs["Normal"])
            n = _v(g, "NORMALIZE", n)
        g.link(n, I["Normal"])
    if alpha is not None:
        g.link(g.math("MULTIPLY", I["Alpha"].links[0].from_socket, alpha) if I["Alpha"].is_linked else alpha, I["Alpha"])
    if mat.kind == "cloth":
        I["Diffuse Roughness"].default_value = 1.0
        if color is not None and C.get("sheen"):
            g.link(_mix(g, .55, (1, 1, 1), color), I["Sheen Tint"])
        if color is not None and C.get("specular_tint"):  # light that went through dyed filaments takes their colour
            g.link(_mix(g, C["specular_tint"], (1, 1, 1), _v(g, "SCALE", color, scale=1.6)), I["Specular Tint"])
        k = C.get("anisotropic", 0)
        if k:
            I["Anisotropic"].default_value = k
            g.link(g.node("ShaderNodeTangent", direction_type="UV_MAP").outputs[0], I["Tangent"])
    elif C.get("anisotropic"):  # brushed metal: the brush ran across, highlights stretch the other way
        I["Anisotropic"].default_value, I["Anisotropic Rotation"].default_value = C["anisotropic"], .25
        g.link(g.node("ShaderNodeTangent", direction_type="UV_MAP").outputs[0], I["Tangent"])
    out = b.outputs[0]
    t = C.get("through", 0)
    if t and color is not None:
        tr = g.node("ShaderNodeBsdfTranslucent")
        g.link(_v(g, "MULTIPLY", color, _mix(g, .35, color, (1, 1, 1))), tr.inputs["Color"])
        if I["Normal"].is_linked:
            g.link(I["Normal"].links[0].from_socket, tr.inputs["Normal"])
        mx = g.node("ShaderNodeMixShader")
        _put(g, g.math("MULTIPLY", bare, t) if cover else t, mx.inputs[0])
        g.link(b.outputs[0], mx.inputs[1]), g.link(tr.outputs[0], mx.inputs[2])
        out = mx.outputs[0]
        if I["Alpha"].is_linked:  # gaps stay gaps for the light that shines through, too
            hole, mx = g.node("ShaderNodeBsdfTransparent"), g.node("ShaderNodeMixShader")
            a = I["Alpha"].links[0].from_socket
            g.nt.links.remove(I["Alpha"].links[0])
            I["Alpha"].default_value = 1.0
            g.link(a, mx.inputs[0]), g.link(hole.outputs[0], mx.inputs[1]), g.link(out, mx.inputs[2])
            out = mx.outputs[0]
    if surface:
        g.link(out, g.out.inputs["Surface"])
    return b


def _handled(mk, g, mat, C, metres, color, rough):
    """Finger marks, wiping streaks and rubbed edges of leather, metal and plastic."""
    if rough is None:
        return color, rough
    uv = _scaled_uv(g, metres, metres)  # metres
    clean = C.get("kind") in ("latex", "coated", "plastic", "metal", "foil")
    s = g.node("ShaderNodeSeparateColor")
    g.link(_shared(mk, g, "smudge.jpg", _v(g, "SCALE", uv, scale=1 / .16)), s.inputs[0])
    n = g.math("SUBTRACT", _noise(g, uv, 22, 5, .62), .5)
    k = .10 if clean else .045
    rough = g.math("ADD", rough, g.math("ADD", g.math("MULTIPLY", s.outputs[0], k), g.math("MULTIPLY", n, .16 if not clean else .10)), clamp=True)
    if mat.kind == "leather" and color is not None:  # handled spots are darker and shinier
        w = _ramp(g, _noise(g, uv, 9, 4, .6), .42, .70)
        rough = g.math("SUBTRACT", rough, g.math("MULTIPLY", w, .07), clamp=True)
        color = _v(g, "SCALE", color, scale=g.math("SUBTRACT", 1.06, g.math("MULTIPLY", w, .16)))
    if mat.kind == "metal" and color is not None:
        p = _ramp(g, g.node("ShaderNodeNewGeometry").outputs["Pointiness"], .515, .58)
        edge = g.math("MULTIPLY", p, _ramp(g, _noise(g, uv, 60, 4, .7), .35, .6))
        if C.get("id") in ("black_metal", "rusty", "battered_steel", "scale_mail"):
            color = _mix(g, g.math("MULTIPLY", edge, .8), color, (.62, .60, .57))
        rough = g.math("SUBTRACT", rough, g.math("MULTIPLY", edge, .10), clamp=True)
    return color, rough


def k_cloth(mk, g, mat):
    fabric(mk, g, mat)


def k_leather(mk, g, mat):
    fabric(mk, g, mat)


def k_metal(mk, g, mat):
    fabric(mk, g, mat)


def k_plastic(mk, g, mat):
    fabric(mk, g, mat)


def k_glass(mk, g, mat):
    """Lenses and visors: thin glass that does not bend the picture behind it, with a faint coloured reflection and finger marks."""
    if mat.name.startswith(("cornea", "eye")):
        b = mk.principled(g, mat, surface=False)
        b.inputs["Transmission Weight"].default_value = mat.params.get("transmission", 1.0)
        return mk.shadowless(g, b.outputs[0], mat.base_color)
    col = mk.tex(g, mat, "base_color")
    tint = col.outputs[0] if col else (*mat.base_color, 1)
    clear, gloss, mx = g.node("ShaderNodeBsdfTransparent"), g.node("ShaderNodeBsdfAnisotropic"), g.node("ShaderNodeMixShader")
    _put(g, tint, clear.inputs[0])
    gloss.inputs["Color"].default_value = (.86, .93, 1.0, 1)
    uv = _scaled_uv(g, 1, 1)
    s = g.node("ShaderNodeSeparateColor")
    g.link(_shared(mk, g, "smudge.jpg", _v(g, "SCALE", uv, scale=6)), s.inputs[0])
    g.link(g.math("ADD", .02, g.math("MULTIPLY", s.outputs[0], .10)), gloss.inputs["Roughness"])
    f = g.node("ShaderNodeFresnel")
    f.inputs[0].default_value = 1.42
    g.link(g.math("ADD", f.outputs[0], g.math("MULTIPLY", s.outputs[0], .02)), mx.inputs[0])
    g.link(clear.outputs[0], mx.inputs[1]), g.link(gloss.outputs[0], mx.inputs[2])
    g.link(mx.outputs[0], g.out.inputs["Surface"])


def k_fuzz(mk, g, mat):
    """Loose fibres: clear little cylinders, bright against the light."""
    h = g.node("ShaderNodeBsdfHairPrincipled", model="CHIANG", parametrization="COLOR")
    c = [min(.96, x * .80 + .13 + .10 * max(mat.base_color)) for x in mat.base_color]
    h.inputs["Color"].default_value = (*c, 1)
    for k, v in (("Roughness", .45), ("Radial Roughness", .75), ("Random Roughness", .3), ("Random Color", .12)):
        if k in h.inputs and h.inputs[k].enabled:
            h.inputs[k].default_value = v
    g.link(g.node("ShaderNodeHairInfo").outputs["Random"], h.inputs["Random"])
    g.link(h.outputs[0], g.out.inputs["Surface"])
