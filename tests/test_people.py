"""Poses, moods, random people, families, crowds and presets. No Blender, under a minute. Run: python tests/test_people.py"""
import importlib.util
import itertools
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hm import model, people, poses, registry  # noqa: E402
from hm import people_tables as T  # noqa: E402
from hm.character import Character  # noqa: E402
from hm.scene import skin_points  # noqa: E402

BODIES = {"slim": {"body.bmi": 17.5}, "heavy": {"body.bmi": 37, "identity.sex": 1}, "strong": {"identity.sex": 1, "body.muscle": 1.3, "body.bmi": 30}}
TOUCHING = {"arms_crossed", "hands_in_pockets", "facepalm", "hug_knees", "prayer", "hands_clasped"}  # arms lie on the body or in clothes on purpose


def test_poses():
    """Every pose on three bodies: joints within human limits, feet or seat on the ground, arms outside the body"""
    from scipy.spatial import cKDTree

    b = model.base()
    assert len(poses.POSES) >= 45, len(poses.POSES)
    names = list(b.deform_names)
    main = np.asarray(b.weights.argmax(1)).ravel()
    skin = np.unique(b.F[b.faces_of("body")])
    arm = np.array([any(w in n for w in ("elbow", "hand", "thumb", "index", "middle", "ring", "little", "pinky", "forearm")) for n in names])
    trunk = np.array([n in ("hips", "spine_1", "spine_2", "spine_3") for n in names])
    A, B = skin[arm[main[skin]]], skin[trunk[main[skin]]]
    bad = []
    for body, params in BODIES.items():
        base = Character({"params": params})
        for n in poses.POSES:
            rot = poses.pose(base.values | {"pose.name": n}, base.shape.J, base.shape.V)
            P = skin_points(base.shape.V.astype(float), b.weights, model.pose_transforms(base.shape.J, rot, root=rot.root)[1])
            for j, r in rot.items():
                k = next((k for k in sorted(poses.LIMITS, key=len, reverse=True) if j.replace("left_", "").replace("right_", "").startswith(k)), None)
                if k and float(np.linalg.norm(r)) > poses.LIMITS[k] + 1:
                    bad.append(f"{body} {n}: {j} {float(np.linalg.norm(r)):.0f} degrees")
            low = P[skin, 1].min()
            free = poses.POSES[n].get("group") == "moving"  # a jump, a run: in the air
            if not (-.03 < low < (.6 if free else .03)):
                bad.append(f"{body} {n}: lowest point {100 * low:.1f} cm")
            if n in TOUCHING or poses.POSES[n].get("group") in ("ground", "sitting"):
                continue
            N = model.vertex_normals(P.astype(np.float32), b)
            d, i = cKDTree(P[B]).query(P[A])
            depth = ((P[A] - P[B][i]) * N[B][i]).sum(1)
            deep = float(-depth[d < .06].min()) if (d < .06).any() else 0
            if deep > .03:
                bad.append(f"{body} {n}: arm {100 * deep:.1f} cm inside the body")
    assert len(bad) <= 3, "; ".join(bad[:12])
    return len(poses.POSES) * len(BODIES)


def test_moods():
    assert len(poses.MOODS) - 14 >= 30 and len(poses.VISEMES) == 15
    for n, m in poses.MOODS.items():
        assert all(0 <= x <= 1 for x in m.values()), n
    seen = {}
    for n, m in poses.MOODS.items():
        key = tuple(sorted(m.items()))
        assert key not in seen, (n, seen[key])
        seen[key] = n


def test_random():
    a = people.randomize(5)
    assert a == people.randomize(5) and a["params"] != people.randomize(6)["params"]
    S = [people.randomize(i) for i in range(1000, 1200)]
    age = [s["params"].get("identity.age", 28) for s in S]
    sex = np.array([s["params"].get("identity.sex", 0) for s in S])
    assert min(age) >= 18 and max(age) > 65 and 20 < np.median(age) < 55 and .3 < (sex > .5).mean() < .7
    cm = np.array([Character(s).height_cm for s in S[:60]])
    assert cm[sex[:60] > .5].mean() - cm[sex[:60] < .5].mean() > 6, "men are taller"
    for s in S:
        errors = [n["message"] for n in registry.resolve(s)[1] if n["level"] != "info"]
        assert not errors, (s["seed"], errors[0])
        p = s["params"]
        if p.get("identity.sex", 0) < .3:
            assert p.get("beard.style", "none") in ("none", "auto"), s["seed"]
    return len(S)


def test_wishes():
    for i in range(12):
        p = people.randomize(i, sex="female", age=(30, 45), theme="winter", ancestry="asian")["params"]
        assert p.get("identity.sex", 0) < .5 and 30 <= p["identity.age"] <= 45 and p.get("identity.asian", 0) == 1
    a = people.randomize(3)
    b = people.randomize(4, like=a, keep=("hair", "body"))
    for k in people._in("hair") + people._in("body") if isinstance(people._in("hair"), list) else set(people._in("hair")) | set(people._in("body")):
        assert a["params"].get(k) == b["params"].get(k), k
    assert people.randomize(1, age=3)["params"]["identity.age"] == 18, "never younger than 18"
    for wrong in (dict(theme="no such place"), dict(keep="nonsense")):
        try:
            people.randomize(1, **wrong)
        except ValueError:
            continue
        raise AssertionError(wrong)


def test_themes():
    """Everything the tables name exists"""
    kind, slots = people._wardrobe()
    _, _, C = people._controls()
    bad = set()
    for n, th in T.THEMES.items():
        for q in th["roles"]:
            for line in itertools.chain.from_iterable(q[4].values()):
                for part in line.split():
                    pre, _, rest = part.partition("=")
                    for o in rest.partition("?")[0].split(","):
                        i = o.partition(":")[0]
                        if pre not in slots or i not in kind or kind[i][1] != slots[pre]:
                            bad.add(f"{n}: {pre}={i}")
            for k, c in (("hair_f", "hair.style"), ("hair_m", "hair.style"), ("beard", "beard.style"), ("pose", "pose.name"), ("mood", "expression.mood")):
                bad |= {f"{n}: {c} {x}" for x in q[5].get(k) or () if x not in C[c]}
    assert not bad, sorted(bad)[:12]
    return len(T.THEMES)


def test_crowd():
    n = 0
    for t in T.THEMES:
        S = people.crowd(10, t, 3)
        near = min(people._apart(a, b) for a, b in itertools.combinations(S, 2))
        assert near > .85, (t, round(near, 2))
        assert all(s["params"].get("identity.age", 28) >= 18 for s in S)
        n += len(S)
    S = people.crowd(9, "beach", 3, share=1)
    assert any("shares" in s.get("facts", {}) for s in S)
    return n


def test_crowd_in_a_sentence():
    """A crowd as an AI asks for it: how many, who they are, what they wear"""
    from hm import api

    def made(text):
        return [api.create(s).values for s in api.crowd(text)]

    assert len(api.crowd("6 punks at a concert")) == 6
    assert sum(v["identity.sex"] < .5 for v in made("4 mercenaries in blackened steel armour, one woman")) == 1
    V = made("3 women and 2 men in a bar")
    assert len(V) == 5 and sum(v["identity.sex"] < .5 for v in V) == 3
    assert all(v["fantasy.race"] == "zombie" for v in made("4 zombies in office clothes"))
    names = [s["name"] for s in api.crowd("a wedding: bride, groom, two bridesmaids in green velvet dresses, a priest")]
    assert names == ["Bride", "Groom", "Bridesmaid 1", "Bridesmaid 2", "Priest"], names
    return 5


def test_scenes():
    """Every place in every time: adults only, outfits that exist, nobody in jeans before there were any, both orders of the arguments, and a place nobody knows says so"""
    import re

    from hm import api, scenes
    from hm.outfit import looks

    L, n, wrong = looks.table(), 0, []
    late = re.compile(r"denim|jeans|hoodie|sneaker|tracksuit|tee_|puffer|cargo|headphones|jersey_|parka|backpack_(?:city|school)")  # leggings are the hose of a knight, a plain shirt the tunic of a legionary
    future = {"space station", "laboratory", "polar station"}  # what stands in the name of the place wins over the time
    for place in scenes.PLACES:
        for when, old in (("", 0), ("in ancient Rome", 1), ("medieval", 1), ("viking", 1), ("1700", 1), ("1890", 1), ("1925", 1), ("1944", 0), ("1975", 0), ("in 2300", 0), ("cyberpunk", 0)):
            for s in people.crowd(4, f"{place} {when}".strip(), 5):
                n += 1
                assert s["params"].get("identity.age", 28) >= 18, (place, when)
                k = s["params"].get("outfit.look")
                assert k is None or k in L, (place, when, k)
                if old and place not in future and k != "clown":
                    items = [str(v.get("item")) for v in L.get(k, {}).get("wear", {}).values()] + [str(v) for q, v in s["params"].items() if q.endswith(".item")]
                    wrong += [(place, when, k, i) for i in items if late.search(i)]
    assert not wrong, sorted({w[2:] + w[1:2] for w in wrong})[:20]
    a, b = api.crowd(3, "harbour 1700", seed=4), api.crowd("harbour 1700", 3, seed=4)
    assert a == b and len(a) == 3
    try:
        api.crowd(3, "qwertyuiop")
    except api.HumanoidError as e:
        assert "street" in str(e) or "Themes" in str(e), str(e)
    else:
        raise AssertionError("a place nobody knows must say so")
    return n


def test_family():
    a, b = people.randomize(3, sex="female", age=52), people.randomize(4, sex="male", age=55)
    k = people.child(a, b, 1)
    assert k == people.child(a, b, 1) and k["params"]["identity.age"] >= 18
    for w in T.WORLD:
        x = [s["params"].get("identity." + w, 0) for s in (a, b, k)]
        assert min(x[:2]) - .02 <= x[2] <= max(x[:2]) + .02, w
    m = people.mix(a, b, .5)["params"]
    assert abs(m["body.height"] - (a["params"]["body.height"] + b["params"]["body.height"]) / 2) < 1
    assert people.older(a, 20)["params"]["identity.age"] == 72 and people.older(a, -60)["params"]["identity.age"] == 18
    assert people.sibling(k, 2)["params"]["identity.age"] >= 18 and people.parent(k, 2)["params"]["identity.age"] >= 36


def test_presets():
    q = importlib.util.spec_from_file_location("build_presets", pathlib.Path(__file__).resolve().parents[1] / "tools" / "build_presets.py")
    B = importlib.util.module_from_spec(q)
    q.loader.exec_module(B)
    all_ = B.read()
    bad = B.check(all_)
    assert not bad, bad[:8]
    assert len(all_) >= 90 and set(all_) <= set(registry.presets())
    return len(all_)


if __name__ == "__main__":
    failed = []
    for k, f in list(globals().items()):
        if k.startswith("test_") and (len(sys.argv) < 2 or k[5:] in sys.argv[1:]):
            import time

            t = time.perf_counter()
            try:
                r = f()
                print("ok  ", k, r if r is not None else "", f"{time.perf_counter() - t:.1f}s", flush=True)
            except AssertionError as e:
                failed.append(k)
                print("FAIL", k, str(e)[:900], f"{time.perf_counter() - t:.1f}s", flush=True)
    sys.exit(bool(failed))
