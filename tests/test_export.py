"""Exported files, read back by an independent reader. Without Blender: python tests/test_export.py. With it (FBX, .blend, Alembic, re-import): add --blender."""
import json
import pathlib
import sys
import tempfile
import time

sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1]), str(pathlib.Path(__file__).resolve().parent)]
import numpy as np  # noqa: E402
import standin  # noqa: E402

from hm import export, model, poses, tiers  # noqa: E402
from hm.character import Character  # noqa: E402
from hm.export import bones, physics, prep, validate  # noqa: E402

b = model.base()
SPEC = {"name": "Testa Eins", "seed": 9, "params": {"identity.sex": 0, "identity.asian": .6, "shoes.item": "none"}}  # barefoot: the stand-in wears no shoes, and chance may choose high heels
OUT = pathlib.Path(tempfile.mkdtemp(prefix="hm_export_test_"))
ch = Character(SPEC)
F = standin.install(ch, 256)


def turns_for(rig, rot):
    """Our pose (joint -> axis-angle in world axes) as local turns of the exported joints, twist helpers by the rule in the .humanoid.json."""
    out = {}
    for i, (n, src, k) in enumerate(zip(rig.names, rig.source, rig.kind)):
        if k == "main" and src in rot:
            R0, R = rig.world[i][:3, :3], np.asarray(rot[src], float)
            out[n] = R0.T @ (R if R.ndim == 2 else model.axis_angle(R[None])[0]) @ R0
    for t in rig.twist:
        s, i = rig.index(t["source"]), rig.index(t["bone"])
        if rig.names[s] in out:
            out[rig.names[i]] = model.axis_angle(np.array([[0, t["share"] * _roll(_seen(rig, s, out[rig.names[s]], t["about"])), 0]]))[0]
    return out


def _seen(rig, s, R, about):
    """The turn of a joint in its own axes, or in those of the limb above it."""
    if about == "own":
        return R
    L = rig.local()[s][:3, :3]
    return L @ R @ L.T


def _roll(R):
    """Turn about +Y contained in a rotation (swing-twist)."""
    w = np.sqrt(max(0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    y = (R[0, 2] - R[2, 0]) / max(4 * w, 1e-12)
    return 2 * np.arctan2(y, w)


def test_rigs():
    J = ch.shape.J
    for style in bones.STYLES:
        for pose in "at":
            for twist in (True, False):
                r = bones.build(J, style, pose, twist)
                assert len(set(r.names)) == len(r.names) and (r.parents < np.arange(len(r.names))).all()
                assert abs(np.asarray(r.to.sum(1)).ravel() - 1).max() < 1e-12
                W, L = r.world, r.local()
                G = np.array(L)
                for i, p in enumerate(r.parents):
                    G[i] = G[p] @ L[i] if p >= 0 else L[i]
                assert abs(G - W).max() < 1e-9
                assert abs(np.linalg.det(W[:, :3, :3]) - 1).max() < 1e-9
                for a, c in (("left_arm", "left_elbow"), ("right_knee", "right_foot"), ("spine_2", "spine_3"), ("left_hand_index_1", "left_hand_index_2")):
                    d = W[r.index(c)][:3, 3] - W[r.index(a)][:3, 3]
                    assert W[r.index(a)][:3, 1] @ d / np.linalg.norm(d) > .9999  # +Y looks at the child
                if pose == "t":
                    y = [W[r.index(f"left_{n}")][1, 3] for n in ("arm", "elbow", "hand", "hand_middle_1")]
                    assert np.ptp(y) < 1e-6
                assert sum(k == "twist" for k in r.kind) == (28 if twist else 0)


def test_files_of_every_tier():
    for t in (1, 2, 3, 4, 5):
        r = export.export(ch, OUT / f"t{t}", tiers=t, features=F, name="a", merge="none" if t >= 3 else "auto")
        f = r["files"][0]
        assert r["ok"] and f["checks"]["ok"], r["warnings"]
        total = r["tiers"][t]["total"]
        assert {1: 60000, 2: 25000, 3: 22000, 4: 8000, 5: 300}[t] < total < {1: 900000, 2: 80000, 3: 34000, 4: 17000, 5: 17000}[t], (t, total)
        tall = ch.scene(5, F).meta["low_poly"]["body_height"] * 100 if t == 5 else ch.height_cm  # tier 5: hair is part of its one mesh
        assert -1.5 < f["checks"]["height_m"] * 100 - tall < (15 if t == 5 else 1.5), (t, f["checks"]["height_m"], tall)
        g = validate.Glb(f["file"]).js
        if t == 5:  # the low-poly module draws one mesh with one picture
            assert len(g["materials"]) == 1 and len(g["images"]) <= 2
            continue
        k = 8 if t == 1 else 4
        assert all(("JOINTS_1" in p["attributes"]) <= (k == 8) for m in g["meshes"] for p in m["primitives"])
        assert {n["name"] for n in g["nodes"] if "mesh" in n} >= {"shirt", "badge", "hair_tail"}
        assert "tail_1" in {n["name"] for n in g["nodes"]}
        hair = next(m for m in g["materials"] if m["name"] == "hair")
        assert hair["alphaMode"] == "MASK" and hair["doubleSided"]
        skin = next(m for m in g["materials"] if m["name"] == "skin_head")
        assert "normalTexture" in skin and "occlusionTexture" in skin and skin["pbrMetallicRoughness"].get("metallicFactor", 1) in (0, 1)
        if t < 4:
            assert {"KHR_materials_sheen", "KHR_materials_clearcoat", "KHR_materials_emissive_strength"} <= set(g["extensionsUsed"])


def _shot(lv):
    """Middle of every triangle, its colour, and which way the relief leans there."""
    from hm.export import prep

    P, C, N = [], [], []
    for g in lv["geos"]:
        T, face = prep.triangulate(g.V, g.F)
        U = prep._same_split(g.F, g.uvF, T, face)
        for i, n in enumerate(g.materials):
            f, L = g.fmat[face] == i, lv["looks"][n]
            uv = g.uv[U[f]].mean(1) * np.asarray(L.uv_scale or (1, 1))
            P.append(np.c_[g.V[T[f]].mean(1), g.fmat[face][f] * 0 + (L.alpha_mode == "BLEND")])
            for out, slot, none in ((C, "base_color", None), (N, "normal", (128, 128, 255))):
                im = lv["images"].get(L.images.get(slot))
                if im is None:
                    out.append(np.tile(np.asarray(none, float) if none else 255 * np.clip(L.base_color, 0, 1) ** (1 / 2.2), (int(f.sum()), 1)))
                    continue
                a = im.data
                y, x = (((1 - uv[:, 1]) % 1) * a.shape[0]).astype(int) % a.shape[0], ((uv[:, 0] % 1) * a.shape[1]).astype(int) % a.shape[1]
                c = a[y, x, :3].astype(float)
                out.append(255 * ((c / 255) ** 2.2 * np.asarray(L.base_color)) ** (1 / 2.2) if out is C else c)  # the tint of the material counts
    return np.concatenate(P), np.concatenate(C), np.concatenate(N)


def test_cards_face_out():
    """Cards wound against their normals are lit from behind in every engine: grey hair."""
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.0]])
    F = np.array([[0, 1, 2, 3], [3, 2, 1, 0], [0, 2, 1, 1], [0, 1, 2, 2]])
    make = lambda two: prep.Geo("c", "hair_cards", V, F.copy(), V[:, :2].copy(), F.copy(), np.tile([0, 0, 1.0], (4, 1)), None, None, ["m"], np.zeros(4, int), {}, two_sided=two)
    up = lambda g: np.cross(V[g.F[:, 1]] - V[g.F[:, 0]], V[g.F[:, 2]] - V[g.F[:, 0]])[:, 2] > 0
    g, one = make(True), make(False)
    prep.face_out(g), prep.face_out(one)
    assert up(g).all() and (g.uvF == g.F).all() and [sorted(set(f)) for f in g.F] == [sorted(set(f)) for f in F], g.F
    assert (one.F == F).all()


def test_few_surfaces():
    """Merged people have a handful of surfaces, and every triangle keeps its place, its colour, its relief and its blend shapes."""
    from scipy.spatial import cKDTree

    for t, most in ((2, 14), (3, 8), (4, 4)):  # the stand-in has a cornea at every tier, real people of tier 4 have 3 surfaces
        o = [export.options(None, merge=m, features=F) for m in ("none", "auto")]
        sc = export.rest_scene(ch, t, o[0])
        rig = export.make_rig(ch, [sc], o[0], (t,))
        a, b_ = (export.prepare(sc, rig, x, t) for x in o)
        count = lambda lv: sum(len(np.unique(g.fmat)) for g in lv["geos"])
        assert count(b_) <= min(most, count(a)), (t, count(a), count(b_))
        assert sum(g.triangles() for g in a["geos"]) == sum(g.triangles() for g in b_["geos"])
        assert {n for g in a["geos"] for n in g.morphs} == {n for g in b_["geos"] for n in g.morphs}
        W = []  # the bones that move every point
        for lv in (a, b_):
            X, w = np.concatenate([g.V for g in lv["geos"]]), np.zeros((sum(len(g.V) for g in lv["geos"]), len(rig.names)))
            at = 0
            for g in lv["geos"]:
                for k in range(g.joints.shape[1]):
                    np.add.at(w, (at + np.arange(len(g.V)), g.joints[:, k]), g.weights[:, k])
                at += len(g.V)
            W.append((X, w))
        near, i = cKDTree(W[0][0]).query(W[1][0], 2)
        alone = near[:, 1] > 1e-7
        assert alone.mean() > .5 and np.abs(W[0][1][i[alone, 0]] - W[1][1][alone]).max() < 1e-6
        assert all(max(i.data.shape[:2]) <= 4096 for i in b_["images"].values()) and {i for L in b_["looks"].values() for i in L.images.values()} <= set(b_["images"])
        (P, C, N), (Q, D, M) = _shot(a), _shot(b_)
        d, i = cKDTree(P[:, :3]).query(Q[:, :3], 2)
        assert d[:, 0].max() < 1e-5
        one, i = d[:, 1] > d[:, 0] + 1e-7, i[:, 0]  # sheets on top of each other cannot be told apart
        assert one.mean() > .9
        off = np.abs(C[i] - D)[one].mean(1)
        assert np.median(off) < 6 and np.percentile(off, 90) < 40, (t, np.median(off), np.percentile(off, 90))
        off = np.abs(N[i] - M)[one].mean(1)
        assert np.median(off) < 6, (t, np.median(off))
        head = next(g for g in b_["geos"] if "eyeBlinkLeft" in g.morphs)
        assert head.morphs["eyeBlinkLeft"][0].max() < len(head.V)
    r = export.export(ch, OUT / "merged", tiers=(3, 4), features=F, name="a", engine="godot", formats=("glb",))
    assert r["ok"] and r["tiers"][3]["surfaces"] <= 8 and r["tiers"][4]["surfaces"] <= 4, (r["warnings"], r["tiers"][3]["surfaces"], r["tiers"][4]["surfaces"])
    js = json.loads(pathlib.Path(next(f["file"] for f in r["files"] if f["file"].endswith(".humanoid.json"))).read_text("utf8"))
    assert {"skin_head", "clothes"} <= set(js["materials"]["3"]) and "skin_head" in js["materials"]["4"]["person"]["parts"]


def test_poses_like_our_own():
    """The file, posed by a game with plain skinning and blend shapes, against our own pose code."""
    face = {"mouthSmileLeft": .7, "jawOpen": .5, "browInnerUp": .8}
    for t, pose, twist in ((2, "walk", True), (3, "fists", True), (4, "sit", True), (3, "relaxed", False)):
        o = export.options(None, features=F, twist=twist, split_head=False, thickness="none", sparse=t != 3)
        sc = export.rest_scene(ch, t, o)
        rig = export.make_rig(ch, [sc], o, (t,))
        lv = export.prepare(sc, rig, o, t)
        from hm.export import glb, materials

        materials.encode_all(lv["images"])
        p = OUT / f"pose{t}{twist}.glb"
        glb.write(p, [lv], rig, sparse=o["sparse"])
        rot = poses.pose({"pose.name": pose}, ch.shape.J)
        D = model.pose_transforms(ch.shape.J, rot)[1]
        g = validate.Glb(p)
        ids = {n["name"]: i for i, n in enumerate(g.js["nodes"])}
        turns = {ids[k]: v for k, v in turns_for(rig, rot).items()}
        m = next(x for x in sc.meshes if x.role == "body")
        me = g.js["meshes"][g.js["nodes"][ids["body"]]["mesh"]]
        w = [face.get(k, 0) for k in me["extras"]["targetNames"]]
        P = np.concatenate([v for v, _, _ in g.skinned(ids["body"], turns, w)])
        X = np.asarray(m.V, float).copy()
        for n, k in face.items():
            i, d = m.morphs[n]
            X[i] += k * d
        A = (m.W @ D.reshape(len(D), 16)).reshape(-1, 4, 4)
        Q = np.einsum("nij,nj->ni", A[:, :3, :3], X) + A[:, :3, 3]
        from scipy.spatial import cKDTree

        used = np.unique(m.F)
        far = cKDTree(P).query(Q[used])[0] * 1000
        print(f"  tier {t} {pose}, twist {twist}: 95% of the points within {np.percentile(far, 95):.2f} mm, all within {far.max():.2f} mm")
        limit = {True: (.1, .5), False: (7, 22)}[twist]  # without helpers the wrists and ankles twist like candy: that is what "off" means
        assert np.percentile(far, 95) < limit[0] and far.max() < limit[1], (t, pose, twist, np.percentile(far, [50, 95, 100]))


def test_options():
    r = export.export(ch, OUT / "opt", tiers=4, name="cm", engine="unreal", scale=100.0, twist=False, fingertips=False, root_bone=False, split_head=False, sparse=False, morphs=["jawOpen", "eyeBlinkLeft"], texture_format="png", max_texture=128, rich_materials=True, chains=False, occlusion=False, features=F)
    assert r["ok"], r["warnings"]
    js = validate.Glb(r["files"][0]["file"]).js
    names = [n["name"] for n in js["nodes"]]
    assert {"pelvis", "upperarm_l", "hand_r", "ball_l"} <= set(names) and "root" not in names and not [n for n in names if "twist" in n or n.startswith("tail")]
    assert abs(r["files"][0]["checks"]["height_m"] * 100 - ch.height_cm) < 1.5 and max(max(a["max"]) for a in js["accessors"] if "max" in a) > 100  # centimetres in the file
    assert all(i["mimeType"] == "image/png" for i in js["images"])
    assert {t for m in js["meshes"] for t in (m.get("extras") or {}).get("targetNames", ())} == {"jawOpen", "eyeBlinkLeft"}
    assert all(max(t["size"]) <= 128 for t in r["tiers"][4]["textures"].values())
    for bad in (dict(engine="cryengine"), dict(formats=("stl",)), dict(tiers=(0,)), dict(colour=1)):
        try:
            export.export(ch, OUT / "bad", **bad)
        except ValueError as e:
            assert len(str(e)) > 15
        else:
            raise AssertionError(bad)


def test_lods_in_one_file():
    for mode in ("nodes", "msft"):
        r = export.export(ch, OUT / mode, tiers=(2, 3, 4), features=F, lods=mode, name="l")
        assert r["ok"] and len([f for f in r["files"] if f["format"] == "glb"]) == 1, r["warnings"]
        js = validate.Glb(r["files"][0]["file"]).js
        assert len(js["skins"]) == 1 and ("MSFT_lod" in js.get("extensionsUsed", ())) == (mode == "msft")
        assert {"body_LOD0", "body_LOD1", "body_LOD2"} <= {n["name"] for n in js["nodes"]}
        t = r["files"][0]["triangles"]
        assert t[0] > t[1] > t[2]
    r = export.export(ch, OUT / "files", tiers=(3, 4), features=F, name="l")
    assert len([f for f in r["files"] if f["format"] == "glb"]) == 2


def test_compact_files():
    """The web gets the same figure in half the room: whole numbers instead of fractions, the place of every point to a tenth of a millimetre"""
    got = {}
    for compact in (True, False):
        r = export.export(ch, OUT / f"three{compact}", tiers=(3, 4), features=F, engine="three", compact=compact, texture_format="auto", name="w")
        glb = [f["file"] for f in r["files"] if f["format"] == "glb"]
        assert r["ok"] and len(glb) == 1, r["warnings"]
        g = validate.Glb(glb[0])
        assert ("KHR_mesh_quantization" in g.js.get("extensionsRequired", ())) == compact
        assert {"_LOD0", "_LOD1"} <= {n["name"][-5:] for n in g.js["nodes"] if "mesh" in n}
        got[compact] = sum(a["count"] for a in g.js["accessors"]), sum(b["byteLength"] for b in g.js["bufferViews"] if b.get("target"))
    assert got[True][1] < .8 * got[False][1], got


def test_folds_stay_closed():
    """A garment has two points where it is folded sharply. Thickness has to move both the same way, and no rim belongs there."""
    from hm.export import prep
    from hm.scene import Mesh

    a, z = np.linspace(0, .3, 7), np.linspace(0, .4, 9)
    X, Z = np.meshgrid(a, z, indexing="ij")
    f = np.array([[i * 9 + j, i * 9 + j + 1, i * 9 + j + 10, i * 9 + j + 9] for i in range(6) for j in range(8)])
    up, down = np.stack([X.ravel(), .2 * X.ravel(), Z.ravel()], 1), np.stack([X.ravel(), -.2 * X.ravel(), Z.ravel()], 1)  # they meet at x = 0
    m = Mesh("top_test", "garment", np.concatenate([up, down]).astype(np.float32), np.concatenate([f, f[:, ::-1] + 63]).astype(np.int32), np.zeros((126, 2), np.float32), np.concatenate([f, f[:, ::-1] + 63]).astype(np.int32), "cloth", meta={"thickness": .003})
    for mode, rims in (("none", 0), ("rim", 2 * 6 * 2 + 8 * 2), ("full", 2 * 6 * 2 + 8 * 2)):
        o, _ = prep.thicken(m, mode)
        assert np.abs(o.V[:9] - o.V[63:72]).max() < 1e-7, mode  # no gap along the fold
        assert len(o.F) - (2 if mode == "full" else 1) * len(m.F) == rims, (mode, len(o.F))


def test_materials_for_everybody():
    """What FBX and simple engines read: no white film over the eye, no person made of metal, lens and frame of glasses apart."""
    from hm.export import blender, glb, materials
    from hm.export.prep import Geo
    from hm.scene import Material, Scene

    sc = Scene("m", 2, ch.skeleton())
    alpha = np.zeros((64, 64), np.uint8)
    alpha[:, 32:] = 90
    sc.add_texture("film", alpha, "data")
    sc.add_material(Material("cornea", "cornea", (.004, .004, .004), .05, maps={"alpha": "film"}))
    sc.add_texture("skin", np.full((64, 64, 3), 160, np.uint8), "srgb")
    sc.add_texture("skin_r", np.full((64, 64), 120, np.uint8), "data")
    sc.add_material(Material("skin_head", "skin", maps={"base_color": "skin", "roughness": "skin_r"}))
    glasses = np.full((64, 64, 4), 255, np.uint8)
    glasses[:, 32:, 3] = 40
    sc.add_texture("frame", glasses, "srgb")
    sc.add_material(Material("glasses", "metal", maps={"base_color": "frame"}))
    V, F = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]], float), np.array([[0, 1, 2, 3], [1, 4, 5, 2]])
    uv = np.array([[.1, .1], [.4, .1], [.4, .9], [.1, .9], [.6, .1], [.9, .1], [.9, .9], [.6, .9]], np.float32)
    geo = lambda n: Geo(n, "accessory", V, F, uv, np.array([[0, 1, 2, 3], [4, 5, 6, 7]]), np.tile([0, 0, 1.0], (6, 1)), np.zeros((6, 1), int), np.ones((6, 1)), [n], np.zeros(2, int), {})
    geos = [geo("cornea"), geo("skin_head"), geo("glasses")]
    looks, images = materials.convert(sc, geos, 2)
    export._solid(geos, looks, images)
    c = images[looks["cornea"].images["base_color"]].data
    assert c[..., :3].max() < 20 and c[..., 3].max() == 90 and tuple(looks["cornea"].base_color) == (1, 1, 1)
    assert looks["glasses"].alpha_mode == "OPAQUE" and looks["glasses_clear"].alpha_mode == "BLEND" and geos[2].fmat.tolist() == [0, 1] and geos[2].materials == ["glasses", "glasses_clear"]
    d = OUT / "looks"
    d.mkdir(parents=True, exist_ok=True)
    rig = bones.build(ch.shape.J)
    blender.save_geo(d, [dict(tier=2, geos=geos, looks=looks, images=images)], rig, False)
    L = json.loads((d / "export.json").read_text("utf8"))["levels"][0]["looks"]["skin_head"]
    assert L["metallic"] == 0 and abs(L["roughness"] - 120 / 255) < .02 and looks["skin_head"].metallic == 1  # the .glb keeps its factors


def test_levels_end_with_the_person():
    """Tier 5 is a file of its own: were it listed among the levels, an engine would hide everybody at that distance."""
    r = export.export(ch, OUT / "five", tiers=(4, 5), features=F, engine="godot")
    d = json.loads(pathlib.Path(next(f["file"] for f in r["files"] if f["format"] == "json")).read_text("utf8"))
    assert [x["tier"] for x in d["lods"]] == [4] and [x["tier"] for x in d["low_poly"]["lods"]] == [5]
    assert abs(d["height_cm"] - ch.height_cm) < .1 and d["low_poly"]["height_cm"] != d["height_cm"]


def test_finest_level_is_complete():
    """Level 1 has a scene of its own for engines. It once forgot the coats of animal people and left boots three centimetres in the floor."""
    from hm import api

    o = export.options("godot", scene_options={"texture_size": 256, "morphs": False}, occlusion=False, features=("skin", "nails", "fantasy", "outfit"))
    for who, must in (("a wolf warrior in leather armour, barefoot", "fantasy_coat"), ("a woman in jeans and combat boots", "shoes")):
        c = api.create(who)
        have, low = {}, {}
        for t in (1, 2):
            sc = export.rest_scene(c, t, o)
            have[t] = {m.name for m in sc.meshes}
            low[t] = min(float(np.asarray(m.V)[:, 1].min()) for m in sc.meshes if m.meta.get("slot") == "shoes" or m.name == "body")
        assert any(must in n for n in have[1]), (who, sorted(have[1]))
        assert have[2] <= have[1], (who, sorted(have[2] - have[1]))
        assert abs(low[1] - low[2]) < .003 and low[1] > -.008, (who, low)


def test_info_file():
    r = export.export(ch, OUT / "info", tiers=(3, 4), features=F, engine="unity")
    p = pathlib.Path(next(f["file"] for f in r["files"] if f["format"] == "json"))
    text = p.read_text("utf8")
    d = json.loads(text)
    assert p.name == "Testa_Eins.humanoid.json" and str(pathlib.Path.home()) not in text and pathlib.Path.home().name not in text  # nothing private inside
    names = {j["name"] for j in d["skeleton"]["joints"]}
    for e, m in d["skeleton"]["map"].items():
        assert set(m.values()) <= names and len(m) > 40, e
    assert Character(d["spec"]).shape.V.tobytes() == ch.shape.V.tobytes()
    assert len(d["expressions"]["arkit"]) >= 51 and len(d["expressions"]["visemes"]) == 15 and len(d["lods"]) == 2
    assert d["spring_chains"][0]["name"] == "tail" and set(d["spring_chains"][0]["joints"]) <= names
    assert {s["bone"] for s in d["body_shapes"]["shapes"]} <= names
    for k in ("materials", "meshes", "twist_bones"):
        assert d[k]


def test_body_shapes():
    from hm import measure

    kg = measure.weight_kg(ch.shape.V)
    for pose in "at":
        rig = bones.build(ch.shape.J, "ours", pose)
        s = physics.body(ch, rig)
        assert len(s) == 18 and abs(sum(c["mass"] for c in s) - kg) < .03 * kg
        V = ch.shape.V.astype(float)
        if rig.repose is not None:
            A = (b.weights @ rig.repose.reshape(len(rig.repose), 16)).reshape(-1, 4, 4)
            V = np.einsum("nij,nj->ni", A[:, :3, :3], V) + A[:, :3, 3]
        d = physics.inside(s, rig, V[np.unique(b.F[b.faces_of("head", "body")])])
        assert np.percentile(d, 1) > -.06 and np.percentile(d, 99) < .055 and abs(np.median(d)) < .012
        m = {c["bone"]: c for c in s}
        assert m["left_arm"]["limits"]["z"][0] == -m["right_arm"]["limits"]["z"][1]


def test_chains():
    V = ch.shape.V.astype(float)
    top = V[np.argmax(V[:, 1])]
    hair = []
    for a in np.linspace(-1.2, 1.2, 30):  # over the skull and down the back to the waist
        t = np.linspace(0, 1, 40)[:, None]
        way = np.array([[0, 0, 0], [.05 * np.sin(a), -.02, -.09], [.10 * np.sin(a), -.16, -.13], [.11 * np.sin(a), -.60, -.16]])
        hair.append(top + [0, .002, -.05] + np.concatenate([np.interp(t, [0, .2, .45, 1], way[:, k]) for k in range(3)], 1))
    fake = [type("M", (), {"name": "hair", "meta": {"chains": hair + [np.array([[0, 1.0, 0], [0, 1.001, 0]]), np.full((3, 3), np.nan)]}})]
    c = bones.read_chains(fake)
    for tier in (1, 2, 3, 4):
        k = bones.trim_chains(c, V, tier)
        n = sum(len(x["points"]) for x in k)
        assert 2 <= n <= bones.JOINTS[tier] and len(k) >= 2, (tier, n)
        side = [x["points"][-1][0] for x in k]
        assert min(side) < -.03 and max(side) > .03  # spread over the whole width
        for x in k:
            seg = np.linalg.norm(np.diff(x["points"], axis=0), axis=1)
            assert seg.min() > .03 and np.ptp(seg) < .03 and x["points"][-1][1] < 1.2, (tier, seg, x["points"][-1])
    rig = bones.build(ch.shape.J, chains=bones.trim_chains(c, V, 2))
    X = np.concatenate(hair)
    import scipy.sparse as sp

    W = np.zeros((len(X), len(rig.names)))
    W[:, rig.index("head")] = 1
    W = bones.chain_weights(X, sp.csr_matrix(W), rig, "hair").toarray()
    assert abs(W.sum(1) - 1).max() < 1e-9 and W.min() >= 0
    crown, ends = X[:, 1] > top[1] - .02, X[:, 1] < top[1] - .45
    h = W[:, rig.index("head")]
    assert h[crown].mean() > .9 and h[ends].max() < .01, (h[crown].mean(), h[ends].max(), [len(c["points"]) for c in rig.chains])


def test_vrm():
    r = export.export(ch, OUT / "vrm", tiers=3, formats="vrm", engine="vrm", features=F, vrm_meta={"authors": ["Studio"]})
    assert r["ok"], r["warnings"]
    js = validate.Glb(r["files"][0]["file"]).js
    v = js["extensions"]["VRMC_vrm"]
    need = ["hips", "spine", "head"] + [s + n for s in ("left", "right") for n in ("UpperLeg", "LowerLeg", "Foot", "UpperArm", "LowerArm", "Hand")]
    assert set(need) <= set(v["humanoid"]["humanBones"]) and len(v["humanoid"]["humanBones"]) >= 50 and v["meta"]["authors"] == ["Studio"]
    assert {"blink", "aa", "happy", "neutral", "lookUp"} <= set(v["expressions"]["preset"])
    for e in v["expressions"]["preset"].values():
        for m in e.get("morphTargetBinds", ()):
            assert m["index"] < len(js["meshes"][js["nodes"][m["node"]]["mesh"]]["extras"]["targetNames"]) and 0 <= m["weight"] <= 1
    assert js["extensions"]["VRMC_springBone"]["springs"][0]["joints"] and sum("VRMC_node_constraint" in n.get("extensions", {}) for n in js["nodes"]) == 12


def blender_files():
    """Slow, needs Blender: posed re-import of glb and fbx, and the .blend and Alembic files."""
    for t, engine in ((3, "unity"), (4, "unreal")):
        r = export.export(ch, OUT / f"b{t}", tiers=t, formats=("glb", "fbx"), engine=engine, features=F, name="a")
        g, f = (next(x["file"] for x in r["files"] if x["format"] == k) for k in ("glb", "fbx"))
        rig = export.make_rig(ch, [export.rest_scene(ch, t, export.options(engine, features=F))], export.options(engine), (t,))
        turn = validate.pose_turns({s: n for s, n, k in zip(rig.source, rig.names, rig.kind) if k == "main"})
        w = {"jawOpen": .6, "eyeBlinkLeft": 1.0, "mouthSmileRight": .5}
        far, _ = validate.compare_glb(g, turn, w)
        assert all(isinstance(x, float) and x < .05 for x in far.values()), far
        P, i = validate.roundtrip(f, turn, {n: rig.world[rig.names.index(n)] for n in turn}, w)
        Q, j = validate.roundtrip(g, turn, {n: rig.world[rig.names.index(n)] for n in turn}, w)
        from scipy.spatial import cKDTree

        for n in P:
            k = next((q for q in Q if q == n or q.startswith(n)), None)
            assert k is not None and cKDTree(P[n]).query(Q[k])[0].max() < 5e-5, n
        print(f"  tier {t}: glb and fbx posed in Blender, largest difference {max(far.values()):.4f} mm")
    r = export.export(ch, OUT / "studio", tiers=1, formats=("blend", "abc"), features=F, name="a")
    assert r["ok"] and {pathlib.Path(x["file"]).suffix for x in r["files"]} >= {".blend", ".abc"}
    assert all(pathlib.Path(x["file"]).stat().st_size > 1000 for x in r["files"])


if __name__ == "__main__":
    import shutil

    t0 = time.perf_counter()
    pick = [a for a in sys.argv[1:] if not a.startswith("--")]
    todo = [f for k, f in list(globals().items()) if k.startswith("test_") and (not pick or any(p in k for p in pick))]
    try:
        for f in todo + ([blender_files] if "--blender" in sys.argv else []):
            t = time.perf_counter()
            f()
            print(f"ok {f.__name__} {time.perf_counter() - t:.1f} s")
    finally:
        shutil.rmtree(OUT, ignore_errors=True)
    print(f"all good in {time.perf_counter() - t0:.1f} s")
