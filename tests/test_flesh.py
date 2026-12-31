"""Bending bodies, mouths that move, cloth that falls: hm/flesh.py, hm/drape.py, the cushion in hm/sculpt.py. python tests/test_flesh.py"""
import dataclasses
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from hm import api, drape, flesh, geom, model, poses, sculpt, tiers  # noqa: E402
from hm.scene import skin_points  # noqa: E402


def person(seed=5, sex="female", **v):
    return api.create({"seed": seed, "params": {"sex": sex} | v})


def width(P, V, J, side="left"):
    """Volume of the deltoid and the upper arm close to the shoulder, as the mean distance of the skin from its own middle line"""
    b = model.base()
    a, e = J[b.joint_names.index(side + "_arm")], J[b.joint_names.index(side + "_elbow")]
    t = (V - a) @ (e - a) / ((e - a) @ (e - a))
    W = np.asarray(b.weights[:, [i for i, n in enumerate(b.deform_names) if n.startswith((side + "_arm", side + "_shoulder"))]].sum(1)).ravel()
    out = []
    for lo in (.05, .15, .25):
        k = (W > .6) & (t > lo) & (t < lo + .1)
        out.append(np.linalg.norm(P[k] - P[k].mean(0), axis=1).mean())
    return np.array(out)


def test_bending():
    b = model.base()
    for sex, bmi in (("female", 20), ("male", 34)):
        ch = person(3, sex, **{"body.bmi": bmi})
        V, sk = ch.shape.V.astype(float), ch.skeleton()
        still = np.tile(np.eye(4), (len(b.deform_names), 1, 1))
        assert np.abs(flesh.place(V, b.weights, still, sk) - V).max() < 1e-6
        j, w = tiers.top_weights(b.weights, 8)
        ch.values["pose.name"] = "cheer"
        D = ch.skinning()
        P, L = flesh.place(V, b.weights, D, sk), skin_points(V, b.weights, D)
        assert np.abs(flesh.quick(V, j, w, flesh.Bend(D, sk)) - P).max() < 2e-4
        r, p, l = (width(X, V, ch.shape.J) for X in (V, P, L))
        print(f"  raised shoulder keeps {100 * (p / r).min():.0f} % of its girth, plain skinning {100 * (l / r).min():.0f} %")
        assert (p >= l - 1e-4).all() and (p / r).min() > .85
        ch.values["pose.name"] = "crouch"
        assert np.isfinite(flesh.place(V, b.weights, ch.skinning(), sk)).all()


def test_mouth():
    b = model.base()
    i, red, *_ = sculpt._cushion()
    worst = 0
    for seed, sex in ((3, "female"), (7, "female"), (1, "male"), (21, "male")):
        ch = person(seed, sex)
        for e in ({"mouthSmileLeft": 1, "mouthSmileRight": 1}, {"mouthSmileLeft": .85, "mouthSmileRight": .85, "jawOpen": .34}, {"jawForward": 1}):
            Y = sculpt.face_points(ch, e)[1]
            worst = max(worst, float(np.linalg.norm(sculpt.cushion(Y.copy(), ch.shape.V) - Y, axis=1).max()))
        fix = tiers.lid_shapes(ch)
        assert all(np.abs(d).max() < .015 for d in fix.values())
    print(f"  after a wide smile {worst * 1000:.1f} mm of flesh are missing over the gums")
    assert worst < .0025
    t = b.group("tongue")
    for n, axis, far in (("tongueLeft", 0, .018), ("tongueRight", 0, .018), ("tongueUp", 1, .018), ("tongueDown", 1, .018)):
        d = b.expr[:, b.expr_names.index(n)].toarray().reshape(-1, 3)
        assert np.abs(d[t][:, axis]).max() < far, n
    ch = person(3)
    ch.values["expression.mouthClose"] = 1.0
    assert ch.expression()["mouthClose"] < .2


def test_poses():
    """No thigh and no ankle is wrung like a towel, and whoever kneels, sits on the floor or lies touches it: every pose on four bodies"""
    b = model.base()
    skin = np.unique(b.F[b.faces_of("head", "body")])
    wrong = []
    for seed, sex, v in ((14, "female", {}), (5, "female", {"body.bmi": 32}), (1, "male", {}), (8, "male", {"body.bmi": 19})):
        ch = person(seed, sex, **v)
        J, V, sk = ch.shape.J, ch.shape.V.astype(float), ch.skeleton()
        low = V[skin, 1].min()
        for n, p in poses.POSES.items():
            r = poses.pose(dict(ch.values) | {"pose.name": n}, J, V)
            for side in ("left", "right"):
                for a, c, most in (("leg", "knee", 135), ("knee", "foot", 60), ("foot", "toe_base", 75)):
                    i, k = b.joint_names.index(f"{side}_{a}"), b.joint_names.index(f"{side}_{c}")
                    t = np.degrees(poses._twist(np.asarray(r.get(f"{side}_{a}", np.eye(3))), (J[k] - J[i]) / np.linalg.norm(J[k] - J[i])))
                    if abs((t + 180) % 360 - 180) > most:
                        wrong.append((n, seed, side, a, round(float(t))))
            if p["group"] == "ground":
                P = flesh.place(V[skin], b.weights[skin], model.pose_transforms(J, r, root=r.root)[1], sk)[:, 1].min() - low
                if not -.03 < P < .02:
                    wrong.append((n, seed, "floor", round(float(P), 3)))
    assert not wrong, wrong


def test_falling():
    for item, seed in (("skirt_pleated", 14), ("dress_halter_long", 12)):
        ch = person(seed, **{"dress.item": item, "pose.name": "sit", "jacket.item": "none"})
        sc = ch.scene(3, ("skin", "outfit"), texture_size=256)
        ms = [m for m in drape.wanted(ch, sc) if m.shift is not None]
        assert ms, item
        assert all(np.linalg.norm(m.shift, axis=1).max() < .045 for m in sc.meshes if m.shift is not None and m not in ms), "skin and trousers below give way a little, no more"
        q = {m.name: m for m in sc.posed().meshes}
        for m in ms:
            P, V = q[m.name].V.astype(float), np.asarray(m.V, float)
            E = geom.unique_edges(geom.as_quads(np.asarray(m.F)))[0]
            l0, l1 = (np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1) for X in (V, P))
            st = ch.posing(sc.thick).seat
            (cx, cz), (w, d), top = st["centre"], st["size"], st["top"] + sc.meta.get("lift", 0)
            under = (np.abs(P[:, 0] - cx) < w / 2) & (np.abs(P[:, 2] - cz) < d / 2) & (np.abs(P[:, 1] - top) < .012)
            seen = ~under[E].all(1)  # the hem that somebody sits on is crumpled between them and the seat (all threads that grow by centimetres lie there): no eye gets there
            k = seen & (l0 > .006)  # shorter ones are the insides of pressed pleats: they may open, nobody sees 3 mm become 6
            grown, far = float(np.percentile(l1[k] / l0[k], 99)), float(np.percentile((l1 - l0)[seen], 99.5))
            print(f"  {item}, {m.name}: lowest {P[:, 1].min():.3f} m, 99 % of the threads grow less than {100 * grown - 100:.0f} %, 99.5 % less than {1000 * far:.0f} mm")
            assert P[:, 1].min() > -.01 and grown < 1.6 and far < .02 and np.isfinite(P).all()
        other = dataclasses.replace(sc, pose=np.tile(np.eye(4), (len(sc.pose), 1, 1)), expression={})
        m = ms[0]
        assert np.abs({x.name: x for x in other.posed().meshes}[m.name].V - m.V).max() < 1e-5, "a shift belongs to one pose only"
    ch = person(14, **{"dress.item": "skirt_pleated"})
    sc = ch.scene(4, ("outfit",), texture_size=128)
    assert drape.wanted(ch, sc) == [] and all(m.shift is None for m in sc.meshes)


def test_falling_in_films():
    from hm.motion import show

    ch = person(14, **{"dress.item": "skirt_pleated", "jacket.item": "none"})
    sc = ch.scene(4, ("skin", "outfit"), texture_size=128, posed=False)
    assert show.play(ch, sc, "walk").cloth is None, "somebody who walks: the skirt bones do it"
    assert "seat" not in {m.name for m in sc.meshes}
    p = show.play(ch, sc, "sit_idle")
    a, b = p.cloth.frames[0], p.cloth.frames[-1]
    assert len(p.cloth.frames) == len(p.D) and a and all(np.abs(a[k] - b[k]).max() < 1e-6 for k in a), "a loop ends as it begins"
    sc.pose = p.D[5]
    p.cloth.dress(sc, 5)
    q = {m.name: m.V.astype(float) for m in sc.posed().meshes}
    S, B = q["seat"], q["body"]
    in_ = lambda X: ((X[:, [0, 2]] > S[:, [0, 2]].min(0) + .03) & (X[:, [0, 2]] < S[:, [0, 2]].max(0) - .03)).all(1)
    top = S[:, 1].max()
    low = {k: float(q[k][in_(q[k]), 1].min()) - top for k in a}
    skin = float(B[in_(B) & (B[:, 1] > top - .1), 1].min()) - top
    print(f"  sitting on the block: skin {1000 * skin:.0f} mm, cloth {', '.join(f'{1000 * v:.0f}' for v in low.values())} mm above it; block from {S[:, 1].min():.3f} to {top:.3f} m")
    assert abs(S[:, 1].min()) < 1e-4 and min(low.values()) > -.01
    assert -.07 < skin < .03, "a seat of flesh sinks in where the block hides it: 2 to 6 cm at its lowest point, in clips as in the still pose"
    p.cloth.dress(sc, None)
    assert all(m.shift is None for m in sc.meshes)


if __name__ == "__main__":
    bad = 0
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            t = time.time()
            try:
                f()
                print("ok", n, round(time.time() - t, 1), "s", flush=True)
            except AssertionError as e:
                bad += 1
                print("FAIL", n, e, flush=True)
    sys.exit(bad)
