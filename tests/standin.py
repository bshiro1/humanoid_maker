"""Stand-in clothes, hair and materials for the export tests, so they do not depend on the other modules."""
import numpy as np

from hm import geom, model, tiers
from hm.scene import Material, Mesh, Strands


def noise(size, ch, seed, lo=0, hi=255):
    import cv2

    r = np.random.default_rng(seed).random((16, 16, ch)).astype(np.float32)
    a = cv2.resize(r, (size, size), interpolation=cv2.INTER_CUBIC).reshape(size, size, ch)
    return (np.clip(a, 0, 1) * (hi - lo) + lo).astype(np.uint8)


def dress(ch, sc, size=512):
    """Adds a shirt with thickness, a two-material rigid ornament, a pony tail of cards with a chain, strands and a clear cornea."""
    b, V = model.base(), ch.shape.V
    N = geom.vertex_normals(V, b.F[b.faces_of("head", "body", "mouth")])
    for part in ("head", "body"):
        sc.add_texture(f"skin_{part}_color", noise(size, 3, 1, 120, 220))
        sc.add_texture(f"skin_{part}_orm", np.dstack([np.full((size, size), 255, np.uint8), noise(size, 1, 2, 90, 160)[..., 0], np.zeros((size, size), np.uint8)]), "data")
        n = noise(size, 3, 3, 118, 138)
        n[..., 2] = 254
        sc.add_texture(f"skin_{part}_n", n, "data")
        sc.add_material(Material(f"skin_{part}", "skin", (.45, .29, .22), .5, maps={"base_color": f"skin_{part}_color", "orm": f"skin_{part}_orm", "normal": f"skin_{part}_n"}, params={"coat": .1, "coat_roughness": .3, "sss_radius": (2.2, .9, .5), "ior": 1.4}))
    # shirt: the skin of the torso, 8 mm out
    F = b.F[b.faces_of("body")]
    U = b.uv_faces[b.faces_of("body")]
    c = b.V[F].mean(1)
    k = (c[:, 1] > .93) & (c[:, 1] < 1.40) & (np.abs(c[:, 0]) < .27)
    v, f, uv, uvf, ids = tiers.compact_mesh(V + N * .008, F[k], b.uv, U[k])
    shirt = Mesh("shirt", "garment", v.astype(np.float32), f, uv, uvf, "cotton", meta={"thickness": .0016, "layer": 1})
    tiers.follow(shirt, tiers.stick(v, V))
    sc.add_mesh(shirt)
    sc.add_texture("weave", noise(256, 3, 5, 60, 200))
    sc.add_material(Material("cotton", "cloth", (.1, .2, .5), .9, maps={"base_color": "weave"}, params={"sheen": .4, "sheen_tint": (1, .9, .8), "tile": 6.5, "multiply_color": True}))
    cover = np.zeros(b.nv, bool)
    inner = (c[:, 1] > .97) & (c[:, 1] < 1.36) & (np.abs(c[:, 0]) < .22)
    cover[np.unique(F[inner])] = True
    sc.hidden = cover if sc.hidden is None else sc.hidden | cover
    # ornament: a little box on the chest, gold and glowing glass, fixed to one bone
    p = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * .02 + b.landmarks(V)[8] + [0, -.16, .06]
    q = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    box = Mesh("badge", "accessory", p.astype(np.float32), q, np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]], np.float32), np.tile([0, 1, 2, 3], (6, 1)), ["gold", "lamp"], fmat=np.array([0, 0, 0, 0, 0, 1]), meta={"flat": True})
    import scipy.sparse as sp

    W = np.zeros((8, len(b.deform_names)))
    W[:, b.deform_names.index("spine_3")] = 1
    box.W = sp.csr_matrix(W)
    sc.add_mesh(box)
    sc.add_material(Material("gold", "metal", (1, .77, .34), .25, 1.0))
    sc.add_material(Material("lamp", "plastic", (.1, .1, .1), .3, params={"emission_color": (.1, .9, .4), "emission_strength": 4.0, "coat": 1.0, "coat_roughness": .02}))
    # pony tail
    J, col = ch.shape.J, b.deform_names.index("head")
    root = J[b.joint_names.index("head")] + [0, .10, -.10]
    spine = root + np.array([[0, .01, 0], [0, -.03, -.05], [0, -.10, -.07], [0, -.18, -.07], [0, -.27, -.06]])
    P, FF, UV = [], [], []
    for a in np.linspace(0, np.pi, 5)[:-1]:
        d = np.array([np.cos(a), 0, np.sin(a)]) * .022
        s = len(P)
        for i, c_ in enumerate(spine):
            P += [c_ - d, c_ + d]
            UV += [[0, 1 - i / 4], [1, 1 - i / 4]]
        FF += [[s + 2 * i, s + 2 * i + 2, s + 2 * i + 3, s + 2 * i + 1] for i in range(4)]
    P = np.array(P, np.float32)
    tail = Mesh("hair_tail", "hair_cards", P, np.array(FF), np.array(UV, np.float32), np.array(FF), "hair", W=sp.csr_matrix((np.ones(len(P)), (np.arange(len(P)), np.full(len(P), col))), shape=(len(P), len(b.deform_names))),
                meta={"chains": [{"name": "tail", "points": spine.tolist(), "parent": "head", "stiffness": .3}]})
    sc.add_mesh(tail)
    h = noise(256, 3, 7, 40, 90)
    al = np.zeros((256, 256), np.uint8)
    al[:, 20:236] = np.where(np.arange(216) % 9 < 6, 255, 0)
    sc.add_texture("hair_color", h)
    sc.add_texture("hair_alpha", al, "data")
    sc.add_material(Material("hair", "hair_cards", (.05, .03, .02), .45, maps={"base_color": "hair_color", "alpha": "hair_alpha"}))
    # a few strands, which real-time files leave out
    tri = b.F[b.faces_of("head")][:200, :3]
    r = V[tri].mean(1)
    sc.add_strands(Strands("fuzz", "vellus", (r[:, None] + N[tri[:, 0]][:, None] * np.linspace(0, .004, 4)[None, :, None]).astype(np.float32), np.full((200, 4), 2e-5, np.float32), "fuzz", np.random.default_rng(0).random(200).astype(np.float32),
                           b.weights[tri[:, 0]].tocsr(), (tri, np.full((200, 3), 1 / 3))))
    sc.add_material(Material("fuzz", "hair", (.6, .45, .3), .4))
    # cornea dome over the left eye
    e, rad = ch.shape.eye["l"]
    t, a = np.meshgrid(np.linspace(0, .42, 6), np.linspace(0, 2 * np.pi, 17), indexing="ij")
    D = np.stack([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)], -1)
    X = e + D * model.eye_radius(D[..., 2:], rad + .0002)
    g = np.arange(6 * 17).reshape(6, 17)
    Q = np.stack([g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]], -1).reshape(-1, 4)
    dome = Mesh("cornea", "cornea_l", X.reshape(-1, 3).astype(np.float32), Q, np.stack([a / 6.3, t], -1).reshape(-1, 2).astype(np.float32), Q, "cornea", W=sp.csr_matrix((np.ones(102), (np.arange(102), np.full(102, b.deform_names.index("left_eye")))), shape=(102, len(b.deform_names))))
    sc.add_mesh(dome)
    sc.add_material(Material("cornea", "cornea", (1, 1, 1), .02, params={"ior": 1.376}))
    return sc


def install(ch, size=512):
    """A module-like object for hm.<feature>: Character.scene runs it before tiers.finish, exactly like the real modules."""
    import sys
    import types

    m = types.ModuleType("hm.standin")
    m.apply = lambda c, scene, tier, opts: dress(c, scene, size)
    sys.modules["hm.standin"] = m
    return ("standin",)
