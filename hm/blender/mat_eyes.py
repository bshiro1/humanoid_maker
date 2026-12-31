"""Shaders for eyes and mouth. Tier 1 uses real refraction and scattering; tiers 2 to 5 stay plain so renders match game engines."""
import bpy


def _noise(g, scale, detail=2.0, rough=.5, vec=None):
    n = g.node("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
    if vec is not None:
        g.link(vec, n.inputs["Vector"])
    return n.outputs[0]


def _bump(g, height, distance, normal=None, strength=1.0):
    b = g.node("ShaderNodeBump")
    b.inputs["Strength"].default_value = strength
    b.inputs["Distance"].default_value = distance
    if "Filter Width" in b.inputs:
        b.inputs["Filter Width"].default_value = .4
    g.link(height, b.inputs["Height"])
    if normal is not None:
        g.link(normal, b.inputs["Normal"])
    return b.outputs[0]


def _mix(g, fac, a, b):
    m = g.node("ShaderNodeMixShader")
    if isinstance(fac, bpy.types.NodeSocket):
        g.link(fac, m.inputs[0])
    else:
        m.inputs[0].default_value = fac
    g.link(a, m.inputs[1])
    g.link(b, m.inputs[2])
    return m.outputs[0]


def _clear(g, ior, rough=0.0, normal=None, tint=(1, 1, 1), shadow=(.97, .97, .97)):
    """Clear wet tissue: refracts what the camera sees, but lets lamp light through in a straight line, because path tracing
    cannot find lamps through a lens. (The iris normal map adds back the way a cornea gathers light.)"""
    b = g.node("ShaderNodeBsdfGlass")
    b.inputs["Color"].default_value = (*tint, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["IOR"].default_value = ior
    if normal is not None:
        g.link(normal, b.inputs["Normal"])
    lp, tr = g.node("ShaderNodeLightPath"), g.node("ShaderNodeBsdfTransparent")
    tr.inputs[0].default_value = (*shadow, 1)
    f = g.math("MAXIMUM", lp.outputs["Is Shadow Ray"], lp.outputs["Is Diffuse Ray"])
    return _mix(g, f, b.outputs[0], tr.outputs[0])


def k_eye(mk, g, mat):
    mode = mat.params.get("mode", "ball")
    {"shell": _shell, "iris": _iris, "lens": _lens}.get(mode, _ball)(mk, g, mat)


def _shell(mk, g, mat):
    """Sclera and cornea as one wet surface. The alpha picture says how white it is."""
    P = mat.params
    col, op = mk.tex(g, mat, "base_color"), mk.tex(g, mat, "alpha", "Linear")
    uv = g.node("ShaderNodeUVMap").outputs[0]
    h = g.math("ADD", _noise(g, 26, 3, .55, uv), g.math("MULTIPLY", _noise(g, 110, 2, .5, uv), .35))
    h = g.math("MULTIPLY", h, op.outputs[0])
    nrm = _bump(g, h, P.get("bump", 3.2e-5))
    b = g.node("ShaderNodeBsdfPrincipled")
    I = b.inputs
    g.link(col.outputs[0], I["Base Color"])
    I["Roughness"].default_value = P.get("wet_roughness", .055)
    I["IOR"].default_value = 1.376
    I["Specular IOR Level"].default_value = P.get("specular", .5)
    b.subsurface_method = "RANDOM_WALK"
    I["Subsurface Weight"].default_value = P.get("sss_weight", .85)
    I["Subsurface Radius"].default_value = P.get("sss_radius", (1.25, .62, .42))
    I["Subsurface Scale"].default_value = .001 * P.get("sss_scale", 1.0)
    I["Subsurface Anisotropy"].default_value = .6
    g.link(nrm, I["Normal"])
    if P.get("emission_strength"):
        I["Emission Color"].default_value = (*P["emission_color"], 1)
        I["Emission Strength"].default_value = P["emission_strength"]
    clear = _clear(g, P.get("ior", 1.376), 0.0, None)
    g.link(_mix(g, op.outputs[0], clear, b.outputs[0]), g.out.inputs["Surface"])


def _iris(mk, g, mat):
    P = mat.params
    b = g.node("ShaderNodeBsdfPrincipled")
    I = b.inputs
    t = mk.tex(g, mat, "base_color")
    g.link(t.outputs[0], I["Base Color"])
    I["Roughness"].default_value, I["Specular IOR Level"].default_value = mat.roughness, .12
    n = mk.bump(g, mat)
    if n is not None:
        g.link(n, I["Normal"])
    if P.get("emission_strength"):
        e = mk.tex(g, mat, "emission")
        if e:
            g.link(e.outputs[0], I["Emission Color"])
        else:
            I["Emission Color"].default_value = (*P["emission_color"], 1)
        I["Emission Strength"].default_value = P["emission_strength"]
    g.link(b.outputs[0], g.out.inputs["Surface"])


def _lens(mk, g, mat):
    b = mk.principled(g, mat, surface=False)
    b.inputs["Specular IOR Level"].default_value = mat.params.get("specular", 0.0)
    g.link(b.outputs[0], g.out.inputs["Surface"])


def _ball(mk, g, mat):
    mat.params = {"ior": 1.45} | mat.params
    mk.principled(g, mat)


def k_tear(mk, g, mat):
    if mat.params.get("clear"):
        g.link(_clear(g, mat.params.get("ior", 1.336), 0.0, None, shadow=(.985, .985, .985)), g.out.inputs["Surface"])
    else:
        mk.principled(g, mat)


def k_cornea(mk, g, mat):
    """Real-time highlight shell: plain PBR with alpha."""
    mk.principled(g, mat)


def k_flesh(mk, g, mat):
    """Wet pink tissue: inner corner of the eye."""
    P = mat.params
    if P.get("cinematic"):
        mat.params = {"ior": 1.38, "sss_radius": (1.5, .45, .28), "sss_weight": .8, "coat": .6, "coat_roughness": .04, "coat_ior": 1.336} | P
    b = mk.principled(g, mat, surface=False)
    if P.get("cinematic"):
        uv = g.node("ShaderNodeUVMap").outputs[0]
        h = g.math("ADD", _noise(g, 9, 3, .55, uv), g.math("MULTIPLY", _noise(g, 34, 2, .5, uv), .3))
        g.link(_bump(g, h, 1.1e-4), b.inputs["Normal"])
        g.link(_bump(g, h, 5e-5), b.inputs["Coat Normal"])
    g.link(b.outputs[0], g.out.inputs["Surface"])


def k_eye_shadow(mk, g, mat):
    b = mk.principled(g, mat, surface=False)
    b.inputs["Specular IOR Level"].default_value = 0.0
    g.link(b.outputs[0], g.out.inputs["Surface"])


# ---------------------------------------------------------------- mouth
def _wet_flesh(mk, g, mat, close, extra):
    """Principled with scattering and a film of saliva. `extra`: what the cinematic tier adds to the plain material."""
    if mat.params.get("cinematic"):
        mat.params = extra | mat.params
    b = mk.principled(g, mat, surface=False)
    if mat.params.get("cinematic"):  # the film is smoother than the tissue under it, but not a mirror
        geo = g.node("ShaderNodeNewGeometry").outputs["Position"]
        h = g.math("ADD", _noise(g, 420 * close, 3, .55, geo), g.math("MULTIPLY", _noise(g, 1900 * close, 2, .5, geo), .30))
        g.link(_bump(g, h, 9e-5 / close), b.inputs["Coat Normal"])
    g.link(b.outputs[0], g.out.inputs["Surface"])
    return b


def k_teeth(mk, g, mat):
    _wet_flesh(mk, g, mat, 1.6, {"sss_radius": (.95, .75, .55), "sss_weight": .55, "sss_scale": 1.0, "sss_method": "RANDOM_WALK", "sss_anisotropy": .4})


def k_gums(mk, g, mat):
    _wet_flesh(mk, g, mat, 1.0, {"sss_radius": (1.3, .38, .26), "sss_weight": .75})


def k_tongue(mk, g, mat):
    _wet_flesh(mk, g, mat, .9, {"sss_radius": (1.5, .45, .30), "sss_weight": .7})


def k_mouth(mk, g, mat):
    """Lining of cheeks and lips: little scattering, so that light from outside does not make it glow."""
    b = _wet_flesh(mk, g, mat, .8, {"sss_radius": (.7, .2, .14), "sss_weight": .35})
    b.inputs["Emission Color"].default_value, b.inputs["Emission Strength"].default_value = (.36, .075, .05, 1), .11  # daylight that comes through the cheeks: without it the corners of a smile are holes
