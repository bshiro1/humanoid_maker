"""Shaders for hair strands and hair cards. Loaded by builder.py, which turns every k_<kind> here into a method of its Maker."""
import math

import bpy


@bpy.app.handlers.persistent
def _more_light(scene, *_):
    """Light has to pass many hairs before fair or white hair looks bright. Raises the bounce limits only while such hair is in the scene."""
    need = max((m.get("hm_light_hair", 0) for m in bpy.data.materials if m.users), default=0)
    if need:
        c = scene.cycles
        c.diffuse_bounces = max(c.diffuse_bounces, int(3 + 5 * need))
        c.max_bounces, c.glossy_bounces, c.transmission_bounces = max(c.max_bounces, int(12 + 16 * need)), max(c.glossy_bounces, int(6 + 14 * need)), max(c.transmission_bounces, int(12 + 14 * need))


if not any(getattr(f, "__name__", "") == "_more_light" for f in bpy.app.handlers.render_init):
    bpy.app.handlers.render_init.append(_more_light)


def _vec(g, v):
    n = g.node("ShaderNodeCombineXYZ")
    for i in range(3):
        n.inputs[i].default_value = float(v[i])
    return n.outputs[0]


def _vmath(g, op, a, b=None, scale=None):
    n = g.node("ShaderNodeVectorMath", operation=op)
    for i, x in ((0, a), (1, b)):
        if x is None:
            continue
        if isinstance(x, bpy.types.NodeSocket):
            g.link(x, n.inputs[i])
        else:
            n.inputs[i].default_value = x
    if scale is not None:
        if isinstance(scale, bpy.types.NodeSocket):
            g.link(scale, n.inputs["Scale"])
        else:
            n.inputs["Scale"].default_value = scale
    return n.outputs[0]


def _ramp(g, x, a, b):
    r = g.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    r.inputs["From Min"].default_value, r.inputs["From Max"].default_value = a, max(b, a + 1e-5)
    g.link(x, r.inputs["Value"])
    return r.outputs[0]


def _mixv(g, f, a, b):
    n = g.node("ShaderNodeMix", data_type="VECTOR")
    g.link(f, n.inputs[0]) if isinstance(f, bpy.types.NodeSocket) else setattr(n.inputs[0], "default_value", f)
    for i, v in ((4, a), (5, b)):
        g.link(v, n.inputs[i]) if isinstance(v, bpy.types.NodeSocket) else setattr(n.inputs[i], "default_value", v)
    return n.outputs[1]


def k_hair(self, g, mat):
    """Real strands. params: sigma (absorption per channel), sigma_root + root_mm, sigma_tip + tip_from (share of the length) + tip_soft, var, grey,
    sigma_grey, hair_roughness, radial_roughness, offset_deg, coat, aspect."""
    P = mat.params
    lo = min(sum(P.get("sigma", (1, 1, 1))), sum(P.get("sigma_tip") or (9, 9, 9)), 9 if P.get("grey", 0) < .05 else .1)
    g.m["hm_light_hair"] = float(max(0.0, min(1.0, 1.25 - lo / 2.2)))  # 1 = white or blond, 0 = dark
    h = g.node("ShaderNodeBsdfHairPrincipled")
    h.model = P.get("model", "HUANG")
    h.parametrization = "ABSORPTION"
    I = h.inputs
    for k, v in {"Roughness": P.get("hair_roughness", .26), "Radial Roughness": P.get("radial_roughness", .34), "IOR": P.get("ior", 1.55), "Offset": math.radians(P.get("offset_deg", 2.4)), "Random Roughness": P.get("random_roughness", .22),
                 "Aspect Ratio": P.get("aspect", .80), "Coat": P.get("coat", 0.0)}.items():
        if k in I:
            I[k].default_value = v
    hi = g.node("ShaderNodeHairInfo")
    if "Random" in I:
        g.link(hi.outputs["Random"], I["Random"])
    at = g.node("ShaderNodeAttribute", attribute_name="tint")
    tint = at.outputs["Fac"]
    along = hi.outputs["Intercept"]
    mm = g.math("MULTIPLY", g.math("MULTIPLY", along, hi.outputs["Length"]), 1000.0)
    s = _vec(g, P.get("sigma", (.8, 1.3, 2.6)))
    if P.get("sigma_tip"):
        a = P.get("tip_from", .4)
        w = .5 * P.get("tip_soft", .5) + .01
        s = _mixv(g, _ramp(g, along, a - w, a + w), s, _vec(g, P["sigma_tip"]))
    if P.get("sigma_root"):
        r = P.get("root_mm", 4.0)
        wob = g.math("ADD", mm, g.math("MULTIPLY", g.math("SUBTRACT", tint, .5), r * .35))
        s = _mixv(g, _ramp(g, wob, r * .7, r * 1.25), _vec(g, P["sigma_root"]), s)
    # every hair a little lighter or darker, a few much lighter
    v = P.get("var", .3)
    u = g.math("FRACT", g.math("MULTIPLY", tint, 91.7))
    k = g.math("POWER", 2.718, g.math("MULTIPLY", g.math("SUBTRACT", u, .5), 1.9 * v))
    s = _vmath(g, "SCALE", s, scale=k)
    if P.get("grey", 0) > 0:
        w = _vmath(g, "SCALE", _vec(g, P.get("sigma_grey", (.0066, .0086, .0130))), scale=g.math("POWER", 2.718, g.math("MULTIPLY", g.math("SUBTRACT", u, .42), 2.4)))  # from snow white to light grey. Light crosses twenty hairs before it comes back: twice as much absorption made a white head as grey as concrete
        s = _mixv(g, g.math("LESS_THAN", tint, P["grey"]), s, w)
    g.link(s, I["Absorption Coefficient"])
    sh = h.outputs[0]
    if P.get("grey", 0) > 0:  # the core of a white hair is full of air and throws the light back; clear threads alone made a white head as grey as concrete
        df, mx = g.node("ShaderNodeBsdfDiffuse"), g.node("ShaderNodeMixShader")
        df.inputs["Color"].default_value = (.96, .945, .91, 1)
        g.link(g.math("MULTIPLY", g.math("LESS_THAN", tint, P["grey"]), .64), mx.inputs[0])
        g.link(sh, mx.inputs[1])
        g.link(df.outputs[0], mx.inputs[2])
        sh = mx.outputs[0]
    if P.get("wet", 0) > 0 and "Coat" not in I:
        pass
    if P.get("alpha_tip"):  # hairs thinner than any pixel: let the tip fade out
        tr, mx = g.node("ShaderNodeBsdfTransparent"), g.node("ShaderNodeMixShader")
        g.link(g.math("MULTIPLY", _ramp(g, along, .5, 1.0), P["alpha_tip"]), mx.inputs[0])
        g.link(sh, mx.inputs[1])
        g.link(tr.outputs[0], mx.inputs[2])
        sh = mx.outputs[0]
    g.link(sh, g.out.inputs["Surface"])


def k_hair_cards(self, g, mat):
    """Game cards: the same maps an engine sees, with a little light through the hair."""
    mat.params = {"specular": .45, "ior": 1.55} | mat.params
    b = self.principled(g, mat, surface=False)
    b.inputs["Anisotropic"].default_value = mat.params.get("anisotropic", .55)
    tan = g.node("ShaderNodeTangent", direction_type="UV_MAP")
    g.link(tan.outputs[0], b.inputs["Tangent"])
    b.inputs["Anisotropic Rotation"].default_value = .25
    tl, mx = g.node("ShaderNodeBsdfTranslucent"), g.node("ShaderNodeMixShader")
    if b.inputs["Base Color"].is_linked:
        gm = g.node("ShaderNodeGamma")  # light that went through hair is brighter and more saturated than light it throws back
        gm.inputs[1].default_value = .80
        g.link(b.inputs["Base Color"].links[0].from_socket, gm.inputs[0])
        g.link(gm.outputs[0], tl.inputs[0])
    else:
        tl.inputs[0].default_value = (*mat.base_color, 1)
    mx.inputs[0].default_value = mat.params.get("through", .22)
    g.link(b.outputs[0], mx.inputs[1])
    g.link(tl.outputs[0], mx.inputs[2])
    a = b.inputs["Alpha"]
    if a.is_linked:
        tr, m2 = g.node("ShaderNodeBsdfTransparent"), g.node("ShaderNodeMixShader")
        src = a.links[0].from_socket
        g.link(src, m2.inputs[0])
        g.m.node_tree.links.remove(a.links[0])
        a.default_value = 1.0
        g.link(tr.outputs[0], m2.inputs[1])
        g.link(mx.outputs[0], m2.inputs[2])
        g.link(m2.outputs[0], g.out.inputs["Surface"])
    else:
        g.link(mx.outputs[0], g.out.inputs["Surface"])
