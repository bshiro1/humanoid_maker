"""Attachment points and credits that go into every export. Fast: no textures are made."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from hm import credits, geom, model  # noqa: E402
from hm.character import Character  # noqa: E402
from hm.export import bones, sockets  # noqa: E402


def world(rig, s):
    m = rig.world[rig.names.index(s["bone"])]
    R = m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0)
    return m[:3, :3] @ np.array(s["position"]) + m[:3, 3], R @ Rotation.from_quat(s["rotation"]).as_matrix()


def test_sockets_sit_right():
    b = model.base()
    for name, p in {"woman": {"identity.sex": 0}, "big man": {"identity.sex": 1, "body.bmi": 34, "body.height": 200}, "small woman": {"identity.sex": 0, "body.height": 148, "body.bmi": 18}}.items():
        ch = Character({"seed": 2, "params": p})
        for style, pose, scale in (("ours", "a", 1.0), ("unity", "t", 1.0), ("unreal", "a", 100.0)):
            try:
                rig = bones.build(ch.shape.J, style, pose, True, True, True, scale)
            except (KeyError, ValueError):
                rig = bones.build(ch.shape.J, "ours", pose, True, True, True, scale)
            pts = {s["name"]: s for s in sockets.attachments(ch, rig)}
            assert len(pts) == 32, len(pts)
            P = {k: world(rig, s) for k, s in pts.items()}
            for k, (x, R) in P.items():
                assert abs(np.linalg.det(R) - 1) < 1e-3, k
                x = x / scale
                assert np.isfinite(x).all() and abs(x[0]) < 1.1 and -.02 < x[1] < 2.3, (name, k, x)
                if k.endswith("_left") and k[:-5] + "_right" in P:  # both sides mirror each other
                    y = P[k[:-5] + "_right"][0] / scale
                    assert np.abs(x * [-1, 1, 1] - y).max() < .03, (name, k, x, y)
            for s in ("left", "right"):
                x, R = P[f"grip_{s}"]
                j = lambda n: rig.world[rig.index(f"{s}_{n}"), :3, 3]
                assert R[:, 1] @ (j("hand_index_1") - j("hand_pinky_1")) > 0 and R[:, 2] @ (j("hand_middle_1") - j("hand")) > 0, (name, s)
                assert .01 < np.linalg.norm(x - .5 * (j("hand") + j("hand_middle_1"))) / scale < .09, (name, s)
            for k, d in (("back", [0, 0, -1]), ("chest", [0, 0, 1]), ("hip_left", [1, 0, 0]), ("face", [0, 0, 1]), ("head_top", [0, 0, 1])):
                assert P[k][1][:, 2] @ d > .9, (name, k)
            assert P["head_top"][0][1] > P["eyes"][0][1] > P["mouth"][0][1] > P["chest"][0][1] > P["hip_left"][0][1] > P["sole_left"][0][1] - 1e-6
    S = geom.Surface(ch.shape.V.astype(float), b.F[b.faces_of("head", "body")])
    rig = bones.build(ch.shape.J, "ours", "a", True, True, True, 1.0)
    for s in sockets.attachments(ch, rig):
        if not s["name"].startswith(("grip", "sole")):
            d = S.closest(world(rig, s)[0][None])[2][0]
            assert d < .02, (s["name"], d)


def test_credits():
    assert not credits.problems(), credits.problems()[:5]
    E = credits.for_character(Character({"seed": 4}))
    assert any(e["title"].startswith("GNM") for e in E)
    assert "Apache" in credits.text(E)


if __name__ == "__main__":
    test_sockets_sit_right()
    print("ok sockets")
    test_credits()
    print("ok credits")
