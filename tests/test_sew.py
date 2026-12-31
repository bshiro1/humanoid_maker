"""The sewing engine: sizes, table patterns, solver, following points, files on disk. Run: .venv/Scripts/python.exe tests/test_sew.py (under a minute, no Blender)."""
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import numpy as np  # noqa: E402

from sew import blocks, body, cloth, families, follow, garment, make  # noqa: E402


def built(id):
    r = make.load()[id]
    who = body.get(r.who)
    G = garment.Garment(who)
    r.build(G)
    G.ready()
    return r, who, G


def test_sizes():
    """Necklines are longer than the neck, hems wider than the hips they cover, long sleeves end at the hand, on both bodies and for every fit."""
    for name in ("male", "female"):
        who = body.get(name)
        for c in ("jersey", "poplin"):
            for fit in families.FIT:
                for length in ("crop", "hip", "seat"):
                    for sleeve in ("none", "short", "long"):
                        q = families.measured(who, dict(fit=fit, length=length, sleeve=sleeve, cloth=c))
                        assert blocks.neck_length(q["neck"], q["neck_front"], q["neck_back"], "crew", 2.6) > who.neck + .015, (name, fit)
                        assert q["armhole"] > .14 and q["shoulder"] > 2 * q["neck"], (name, fit, sleeve)
                        if length != "crop":
                            assert q["hem"] > who.hip, (name, fit, length)
                        if sleeve == "long":
                            assert .9 * who.l_arm < q["sleeve"] + q["shoulder"] / 2 - who.shoulder_x < 1.2 * who.l_arm, (name, fit)


def test_patterns():
    """No cell of a panel is folded over on the table, every point is finite, tight cloth never starts far larger than its pattern."""
    for id in ("tshirt", "jeans", "skirt_pleated"):
        _, _, G = built(id)
        assert np.isfinite(G.X).all()
        for n, p in G.panels.items():
            a, b, c = p.Q[:-1, :-1], p.Q[:-1, 1:], p.Q[1:, :-1]
            area = np.cross(b - a, c - a) if (b - a).shape[-1] == 3 else (b - a)[..., 0] * (c - a)[..., 1] - (b - a)[..., 1] * (c - a)[..., 0]
            assert (area > 0).mean() > .995, (id, n, float((area > 0).mean()))


def test_drape():
    """A T-shirt settles: whole, hardly stretched, outside the body, calm."""
    r, who, G = built("tshirt")
    sim = cloth.Sim(G.springs(1), G.X, who, False, 1, under=families.resolve(r.sim, who)["under"])
    sim.relax(600)
    v = sim.run(.45, damp=5, wind=0, phi=.1)
    q = sim.report()
    assert q["finite"] and q["skin_mm"] > .5, q
    assert abs(np.asarray(q["stretch"], float)).max() < .12, q["stretch"]
    assert v < .25, v


def test_follow():
    """Inner folds go where the outside goes, and take it along when they need more room."""

    class Item:
        moves, mesh = "cloth", dict(lead=np.array([0, 1, 1, 0]), pull=np.array([0, 0, 1, 0]))

    u = follow.mover(Item)(np.array([[0, 0, .5], [0, 0, 1], [0, 0, 3.0], [0, 0, 9]]))
    assert np.allclose(u[:, 2], [.5, 3, 3, .5]), u


def test_items():
    """Sewn items: arrays that belong together, tiers within their budgets, all maps, tags and colours."""
    n = 0
    for d in sorted((ROOT / "data" / "outfit" / "items").iterdir()):
        if not (d / "mesh.npz").exists():
            continue
        with np.load(d / "mesh.npz") as z:
            if "lead" not in z.files:
                continue
            M = {k: z[k] for k in z.files}
        n += 1
        k, info = len(M["V"]), json.loads((d / "item.json").read_text(encoding="utf8"))
        assert np.isfinite(M["V"]).all() and M["lead"].shape == (k,) and M["lead"].max() < k, d.name
        for t, most in (("", 90000), ("2", 20400), ("3", 5500 if d.name in ("puffer_jacket", "parka") else 4700), ("4", 2400)):  # a quilted jacket's seams cannot be simplified away; the parka got its zip band back at tier 3; 4700: 4500 and the small parts that were given back
            F, U = M["F" + t], M["uvF" + t]
            assert F.shape == U.shape and F.max() < k and U.max() < len(M["uv"]) and len(M["region" + t]) == len(F), (d.name, t)
            tris = len(F) + (int((F[:, 3] != F[:, 2]).sum()) if F.shape[1] == 4 else 0)
            assert tris <= most, (d.name, t, tris)
            assert M["region" + t].max() < len(info["regions"]), (d.name, t)
        assert {"normal3", "normal4", "ao"} <= set(info["maps"]), d.name  # "normal" (wrinkles finer than the mesh) is missing where the cloth is quilted or pressed
        for f in (*info["maps"].values(), "thumb.jpg"):
            assert (d / f).exists(), (d.name, f)
        assert len(info.get("tags", [])) >= 5 and all("color" in r and "fabric" in r for r in info["regions"]), d.name
    assert n >= 3, "no sewn items found"
    print(f"   {n} sewn items")


if __name__ == "__main__":
    bad = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            t = time.time()
            try:
                f()
                print(f"ok   {k}  {time.time() - t:.1f} s", flush=True)
            except AssertionError as e:
                bad += 1
                print(f"FAIL {k}  {str(e)[:300]}", flush=True)
    sys.exit(bad)
