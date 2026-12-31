"""Close-up nail shader: a thin horn plate that lets some light into the pink bed, under a clear film."""


def k_nail(mk, g, mat):
    P = {"ior": 1.50, "specular": .5, "coat_ior": 1.5, "sss_radius": (.9, .38, .24), "sss_method": "RANDOM_WALK", "sss_weight": .55, "sss_anisotropy": .6}
    mat.params = P | mat.params
    b = mk.principled(g, mat)
    metal = b.inputs["Metallic"]
    if metal.is_linked:  # lacquer with metal pigment does not scatter
        w = g.math("MULTIPLY", g.math("SUBTRACT", 1.0, metal.links[0].from_socket), P["sss_weight"])
        g.link(w, b.inputs["Subsurface Weight"])


def k_nail_gem(mk, g, mat):
    """Cut stones with a mirrored back: every facet throws back another part of the room."""
    mat.params = {"ior": 1.6, "coat": 1.0, "coat_roughness": .02} | mat.params
    mk.principled(g, mat)
