"""Moss, lichen, frost, slime and mud on beings, the half skull, the grey alien, single stray locks"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hm import api  # noqa: E402

BARE = {"features": ("skin", "eyes", "mouth", "fantasy"), "texture_size": 1024}


def _made(seed, **params):
    return api.create({"params": {k.replace("__", "."): v for k, v in params.items()}, "seed": seed})


def _skin(ch, tier=3):
    sc = ch.scene(tier, **BARE)
    return sc, {n: sc.textures[sc.materials[n].maps["base_color"]].data[..., :3].astype(np.float32) for n in ("skin_head", "skin_body")}


def test_growth():
    _, plain = _skin(_made(4, fantasy__race="none", fantasy__skin="stone"))
    assert plain
    for kind in ("moss", "lichen", "frost", "slime", "mud"):
        _, on = _skin(_made(4, fantasy__race="none", fantasy__skin="stone", fantasy__growth=kind, fantasy__growth_amount=.8))
        far = max(float(np.abs(on[n] - plain[n]).mean()) for n in plain)
        assert far > 1.5, (kind, far)
        _, off = _skin(_made(4, fantasy__race="none", fantasy__skin="stone", fantasy__growth=kind, fantasy__growth_amount=0))
        assert max(float(np.abs(off[n] - plain[n]).max()) for n in plain) == 0, kind


def test_half_skull():
    for side in ("left", "right"):
        for tier in (2, 4):
            sc = _made(7, fantasy__skull_side=side).scene(tier, **BARE)
            m = [m for m in sc.meshes if m.name == "half_skull"]
            assert len(m) == 1, (side, tier, [m.name for m in sc.meshes])
            x = float(np.asarray(m[0].V)[:, 0].mean())
            assert (x > .01) == (side == "left"), (side, x)
            q = "l" if side == "left" else "r"
            assert not any(n.name.lower() in (f"eye_{q}", f"cornea_{q}") for n in sc.meshes), side
            assert all(np.isfinite(n.V).all() for n in sc.meshes)


def test_words():
    v = api.create("a stone golem overgrown with moss").values
    assert v["fantasy.growth"] == "moss" and v["fantasy.skin"] == "stone"
    assert api.create("a cursed pirate, half of his face a skull").values["fantasy.skull_side"] in ("left", "right")
    for t in ("a grey alien", "a gray alien woman"):
        v = api.create(t).values
        assert v["fantasy.race"] == "alien" and v["fantasy.big_eyes"] >= 1 and v["fantasy.newt_face"] == 0 and v["fantasy.shell_face"] == 0, t


if __name__ == "__main__":
    import time

    only = sys.argv[1:]
    for n, f in [(n, f) for n, f in globals().copy().items() if n.startswith("test_") and (not only or n[5:] in only)]:
        t = time.time()
        f()
        print("ok", n, f"{time.time() - t:.1f}s", flush=True)
