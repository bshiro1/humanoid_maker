"""Shaders of the parts no human has.
horn: horns, ears, fins and metal parts, one picture for all, a little light goes into horn and fins, a thin polish on top. feather: light comes through the vanes. membrane: the film of insect wings."""


def _surface(g, b, new):
    """Whatever was fed by b's surface is fed by `new`"""
    out = b.outputs[0]
    for l in list(out.links):
        if l.to_node != new.node:
            to = l.to_socket
            g.link(new, to)


def k_feather(mk, g, mat):
    """A sheet of barbs: silky along the vane, and the long feathers (upper half of the picture) let the light through, warmer than it came"""
    mat.params = {"specular": .42, "sheen": .22, "sheen_roughness": .32} | mat.params
    b = mk.principled(g, mat)
    col = mk.tex(g, mat, "base_color")
    al = mk.tex(g, mat, "alpha", "Linear")
    tr, mix, clear, cut = g.node("ShaderNodeBsdfTranslucent"), g.node("ShaderNodeMixShader"), g.node("ShaderNodeBsdfTransparent"), g.node("ShaderNodeMixShader")
    b.inputs["Anisotropic"].default_value = .65
    g.link(g.node("ShaderNodeTangent", direction_type="UV_MAP").outputs[0], b.inputs["Tangent"])
    warm = g.node("ShaderNodeGamma")
    warm.inputs[1].default_value = 1.35
    g.link(col.outputs[0], warm.inputs[0]), g.link(warm.outputs[0], tr.inputs[0])
    uv = g.node("ShaderNodeSeparateXYZ")
    g.link(g.node("ShaderNodeTexCoord").outputs["UV"], uv.inputs[0])
    k = mat.params.get("translucent", .22)
    g.link(g.math("MULTIPLY_ADD", g.math("GREATER_THAN", uv.outputs[1], .5), k * .95, k), mix.inputs[0])
    for l in list(b.inputs["Alpha"].links):
        g.t.links.remove(l) if hasattr(g, "t") else b.id_data.links.remove(l)
    b.inputs["Alpha"].default_value = 1
    _surface(g, b, cut.outputs[0])
    g.link(b.outputs[0], mix.inputs[1]), g.link(tr.outputs[0], mix.inputs[2])
    g.link(al.outputs[0], cut.inputs[0]), g.link(clear.outputs[0], cut.inputs[1]), g.link(mix.outputs[0], cut.inputs[2])


def k_membrane(mk, g, mat):
    """Clear film between veins: seen through from the front, a mirror with the colours of a soap bubble at a grazing angle"""
    b = mk.principled(g, mat)
    al = mk.tex(g, mat, "alpha", "Linear")
    clear, cut, gloss, top, there = g.node("ShaderNodeBsdfTransparent"), g.node("ShaderNodeMixShader"), g.node("ShaderNodeBsdfGlossy"), g.node("ShaderNodeMixShader"), g.node("ShaderNodeMath")
    for l in list(b.inputs["Alpha"].links):
        b.id_data.links.remove(l)
    b.inputs["Alpha"].default_value = 1
    _surface(g, b, top.outputs[0])
    lw, geo, noise, add, ramp, fr, ex = g.node("ShaderNodeLayerWeight"), g.node("ShaderNodeNewGeometry"), g.node("ShaderNodeTexNoise"), g.node("ShaderNodeMath"), g.node("ShaderNodeHueSaturation"), g.node("ShaderNodeMath"), g.node("ShaderNodeMath")
    noise.inputs["Scale"].default_value = 9.0
    g.link(geo.outputs["Position"], noise.inputs["Vector"])
    add.operation = "MULTIPLY_ADD"  # the thickness of the film changes from place to place, and the way through it with the angle
    g.link(noise.outputs[0], add.inputs[0]), g.link(lw.outputs["Facing"], add.inputs[2])
    add.inputs[1].default_value = 1.1
    ramp.inputs["Color"].default_value = (.50, .80, .62, 1)
    ramp.inputs["Saturation"].default_value = 1.0
    g.link(add.outputs[0], ramp.inputs["Hue"])
    gloss.inputs["Roughness"].default_value = .16
    g.link(ramp.outputs[0], gloss.inputs[0])
    ex.operation, fr.operation, there.operation = "POWER", "MULTIPLY_ADD", "MULTIPLY"
    g.link(lw.outputs["Facing"], ex.inputs[0])
    ex.inputs[1].default_value = 2.6
    g.link(ex.outputs[0], fr.inputs[0])
    fr.inputs[1].default_value, fr.inputs[2].default_value = .30, .035
    solid = g.node("ShaderNodeMath")  # nothing shines where the wing is torn away
    solid.operation = "GREATER_THAN"
    solid.inputs[1].default_value = .03
    g.link(al.outputs[0], solid.inputs[0]), g.link(fr.outputs[0], there.inputs[0]), g.link(solid.outputs[0], there.inputs[1])
    g.link(al.outputs[0], cut.inputs[0]), g.link(clear.outputs[0], cut.inputs[1]), g.link(b.outputs[0], cut.inputs[2])
    g.link(there.outputs[0], top.inputs[0]), g.link(cut.outputs[0], top.inputs[1]), g.link(gloss.outputs[0], top.inputs[2])


def k_horn(mk, g, mat):
    P = {"ior": 1.54, "specular": .5, "coat": .18, "coat_roughness": .22, "sss_radius": (1.4, .7, .4), "sss_method": "RANDOM_WALK", "sss_weight": .22, "sss_anisotropy": .5}
    mat.params = P | mat.params
    b = mk.principled(g, mat)
    metal = b.inputs["Metallic"]
    if metal.is_linked:
        w = g.math("MULTIPLY", g.math("SUBTRACT", 1.0, metal.links[0].from_socket), mat.params["sss_weight"])
        g.link(w, b.inputs["Subsurface Weight"])


def k_machine(mk, g, mat):
    """Painted or bare metal: dust and old grease gather where parts meet"""
    b = mk.principled(g, mat)
    I = b.inputs
    ao = g.node("ShaderNodeAmbientOcclusion", samples=6, only_local=True)
    ao.inputs["Distance"].default_value = .011
    n = g.node("ShaderNodeTexNoise")
    co = g.node("ShaderNodeTexCoord")
    g.link(co.outputs["Object"], n.inputs["Vector"])
    n.inputs["Scale"].default_value = 85
    n.inputs["Detail"].default_value = 6
    k = g.math("SUBTRACT", 1.0, ao.outputs["AO"])
    k = g.math("MULTIPLY", g.math("MULTIPLY_ADD", n.outputs[0], 1.5, -.25, clamp=True), g.math("MULTIPLY", k, mat.params.get("grime", 1.25)), clamp=True)
    for s, v in (("Base Color", (.030, .024, .018)), ("Roughness", .8), ("Metallic", 0.0)):
        if not I[s].is_linked:
            continue
        src = I[s].links[0].from_socket
        if s == "Base Color":
            g.link(g.mix_rgb(k, src, v), I[s])
        else:
            g.link(g.math("ADD", g.math("MULTIPLY", src, g.math("SUBTRACT", 1.0, k)), g.math("MULTIPLY", k, v)), I[s])


def k_visor(mk, g, mat):
    """Tinted glass as a thin sheet: a mirror at the rim, clear in the middle, nothing is bent and nothing makes noise"""
    P = mat.params
    fr = g.node("ShaderNodeFresnel")
    fr.inputs[0].default_value = P.get("ior", 1.6)
    gl, tr, mx = g.node("ShaderNodeBsdfAnisotropic"), g.node("ShaderNodeBsdfTransparent"), g.node("ShaderNodeMixShader")
    gl.inputs["Roughness"].default_value = mat.roughness
    gl.inputs["Color"].default_value = (*P.get("shine", (1, 1, 1)), 1)
    tr.inputs[0].default_value = (*P.get("tint", (.8, .8, .8)), 1)
    g.link(fr.outputs[0], mx.inputs[0])
    g.link(tr.outputs[0], mx.inputs[1])
    g.link(gl.outputs[0], mx.inputs[2])
    g.link(mx.outputs[0], g.out.inputs["Surface"])
