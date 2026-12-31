"""Scene container, skin following, posing, saving, plain-word values, simplifier. Runs without Blender in a few seconds."""
import pathlib
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from hm import geom, lod, model, registry, tiers  # noqa: E402
from hm.character import Character  # noqa: E402
from hm.scene import Material, Mesh, Scene, Strands  # noqa: E402

b = model.base()


def test_scene_round_trip():
    ch = Character({"seed": 3, "params": {"sex": "male", "mood": "happy", "look_y": -.8, "expression.eyeBlinkLeft": .5}})
    sc = ch.scene(2, features=())
    # a patch of skin lifted by 1 mm must follow blink, smile and pose; hair roots must land on the same skin
    ids = np.nonzero(b.group("left_orbital_region") & b.group("skin_exterior"))[0][::7]
    N = model.vertex_normals(ch.shape.V, b)
    P = ch.shape.V[ids] + .001 * N[ids]
    T = tiers.stick(P, ch.shape.V)
    assert abs(T.sum(1) - 1).max() < 1e-5
    f = np.stack([np.arange(len(P) - 2), np.arange(1, len(P) - 1), np.arange(2, len(P)), np.arange(2, len(P))], 1)
    sc = Scene(sc.name, 2, sc.skeleton)
    tiers.add_body(ch, sc, 2, {})
    m = sc.add_mesh(tiers.follow(Mesh("patch", "accessory", P.astype(np.float32), f, np.zeros((len(P), 2), np.float32), f, "plain"), T))
    face_of = {}
    for q in b.F[b.faces_of("head")]:
        for k in range(4):
            face_of.setdefault(int(q[k]), (int(q[k]), int(q[(k + 1) % 4]), int(q[(k + 3) % 4])))
    tri = np.array([face_of[int(i)] for i in ids])
    bary = np.tile([1.0, 0, 0], (len(ids), 1))
    K = 5
    S = np.repeat(ch.shape.V[ids][:, None], K, 1) + N[ids][:, None] * np.linspace(0, .004, K)[None, :, None]
    sc.add_strands(Strands("h", "lash", S.astype(np.float32), np.full((len(ids), K), 3e-5, np.float32), "plain", W=b.weights[ids].tocsr(), surface=(tri, bary)))
    sc.add_material(Material("plain"))
    sc.pose, sc.expression = ch.skinning(), ch.expression()
    ch._follow_expression(sc)
    d = tempfile.mkdtemp()
    sc.save(d)
    s2 = Scene.load(d)
    a, c = sc.posed(), s2.posed()
    for x, y in zip(a.meshes, c.meshes):
        assert np.allclose(x.V, y.V, atol=1e-6), x.name
    assert np.allclose(a.strands[0].P, c.strands[0].P, atol=1e-6)
    body = a.meshes[0]
    keep = np.asarray(sc.meshes[0].bind.argmax(1)).ravel()
    pos = np.zeros((b.nv, 3))
    pos[keep] = body.V
    # not measured to the vertex below: a point lifted out of the crease of the lid lies nearer to the other wall of that fold and is tied to it
    Q = np.asarray(a.meshes[1].V, float)
    lift, before = np.linalg.norm(Q - T @ pos, axis=1), np.linalg.norm(P - T @ ch.shape.V.astype(float), axis=1)
    assert abs(lift - before).max() < .0002, abs(lift - before).max()
    skin = geom.Surface(pos, b.F[b.faces_of("head")]).closest(Q)[2]
    assert skin.max() < .0012 and (skin > .0001).mean() > .88, (skin.max(), (skin > .0001).mean())  # only between the walls of a closing fold (crease of the half closed lid, corners of the lower lid in a laugh) there is no room; looked at up close
    root = np.linalg.norm(a.strands[0].P[:, 0] - pos[ids], axis=1)
    assert root.max() < 1e-4, root.max()
    length = np.linalg.norm(a.strands[0].P[:, -1] - a.strands[0].P[:, 0], axis=1)
    assert np.allclose(length, .004, atol=2e-4)
    print("  lift mm", (lift * 1000).round(2)[[0, -1]], "root error mm", round(root.max() * 1000, 4))


def test_lids_never_cut_the_eye():
    worst = 0
    for y in (-1, -.5, 0, .6):
        for bl in (0, .35, .7, 1):
            ch = Character({"seed": 5, "params": {"look_y": y, "look_x": .4, "expression.eyeBlinkLeft": bl, "expression.eyeBlinkRight": bl}})
            sc = ch.scene(2, features=(), posed=True)
            sc.pose = None
            V = sc.posed().meshes[0].V
            keep = np.asarray(sc.meshes[0].bind.argmax(1)).ravel()
            for s in "lr":
                idx = model._lid_zone(b)[s][0]
                at = np.full(b.nv, -1)
                at[keep] = np.arange(len(keep))
                c, r = ch.shape.eye[s]
                idx = idx[np.linalg.norm(ch.shape.V[idx] - c, axis=1) > r * .99]  # lids, not the lining deep in the socket
                at = at[idx]
                q = V[at[at >= 0]] - c
                d = np.linalg.norm(q, axis=1)
                need = model.eye_radius(q @ ch.gaze()[s] / d, r)
                worst = max(worst, (need - d).max())
    print("  deepest lid point inside the eyeball, mm:", round(worst * 1000, 4))
    assert worst < 2e-5


def test_words():
    v, n = registry.resolve({"sex": "male", "age": "elderly", "nose": {"width": "slightly wide"}, "height": "6'1\"", "muscle": "athletic", "nose.size": "big"})
    assert not n and v["identity.sex"] == 1 and v["identity.age"] == 80 and abs(v["nose.width"] - .3) < 1e-6 and abs(v["body.height"] - 185.42) < .01 and v["nose.size"] == .7, (v["nose.width"], n)


def test_weight_stays_when_muscle_changes():
    for sex, bmi in ((0, 22), (1, 25)):
        w = [Character({"params": {"identity.sex": sex, "body.bmi": bmi, "body.muscle": m}}).measure()["weight"] for m in (-1, 0, 1)]
        print("  sex", sex, "kg at muscle -1 0 1:", np.round(w, 1))
        assert max(w) - min(w) < 3.0


def test_simplify():
    F = b.F[b.faces_of("head", "body")]
    UF = b.uv_faces[b.faces_of("head", "body")]
    t = time.perf_counter()
    L = lod.simplify(b.V, F, b.uv, UF, 9000, mirror=b.mirror)
    k = np.zeros(b.nv, bool)
    k[L.vertices] = True
    assert abs(len(L.F) - 9000) < 60 and not np.any(k != k[b.mirror])
    d = geom.Surface(b.V, F).closest(b.V[L.vertices][L.F[:, :3]].mean(1))[2]
    print("  9000 triangles,", round(time.perf_counter() - t, 1), "s, mean gap mm", round(d.mean() * 1000, 2), "max", round(d.max() * 1000, 2))
    assert d.mean() < .0015


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            t = time.perf_counter()
            f()
            print("ok", n, round(time.perf_counter() - t, 1), "s")
