"""Garments that are cut out of the body surface (tools/tight): complete, light enough, even cloth, close to the skin, panels where they belong.

python tests/test_tight.py
"""
import importlib
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)), sys.path.insert(0, str(ROOT / "tools")), sys.path.insert(0, str(ROOT / "tests"))
import numpy as np  # noqa: E402
import test_outfit as T  # noqa: E402

from hm import geom  # noqa: E402
from hm.outfit import library  # noqa: E402
from tight import make  # noqa: E402

for f in sorted((ROOT / "tools" / "tight").glob("recipes_*.py")):
    importlib.import_module("tight." + f.stem)
SUITS = [i for i in make.RECIPES if i.startswith(("hero_suit", "scifi_suit"))]
OWN = [i for i in make.RECIPES if i in library.catalogue() and library.item(i).info.get("title") == "own work"]


def area(it, t=1):
    """Square metres of every region."""
    F, _, r = it.lod(t)
    a = geom.face_areas(it.V, F)
    return np.bincount(r, a, len(it.regions))


def test_all_there():
    C = library.catalogue()
    missing = [i for i in make.RECIPES if i not in C]
    assert not missing, missing
    assert len(SUITS) == 8 and len(OWN) > 50, (SUITS, len(OWN))


def test_light_and_even():
    for i in OWN:
        it = library.item(i)
        n = [len(geom.triangulate(it.lod(t)[0])[0]) for t in (1, 2, 3, 4)]
        assert n[0] <= 60000 and n[1] <= 20500 and n[2] <= 6500 and n[3] <= (3700 if i in ("racing_suit", "hero_suit_armored") else 2000) and n == sorted(n, reverse=True), (i, n)
        bad, med = T.layout_error(it)
        assert .85 < med < 1.18 and bad < (.35 if it.slot != "head" else .60), (i, "cloth is stretched", round(bad, 2), round(med, 2))


def test_panels():
    """A panel whose outline is not closed runs out over the whole garment."""
    for i in OWN:
        it = library.item(i)
        a = area(it)
        names = [r["name"] for r in it.regions]
        assert np.isfinite(a).all() and a.sum() > .003, i
        if i in SUITS:
            assert a[0] > .30 * a.sum(), (i, dict(zip(names, a.round(3))))
        for r, x in zip(it.regions, a):
            if r.get("glow"):
                assert .0008 < x < .08, (i, r["name"], x)


def test_close_to_the_skin():
    rnd = np.random.default_rng(int(time.time()) // 86400)
    pick = ["trunks", "briefs", "leggings", "hero_suit_armored", "gloves_leather", *rnd.choice(OWN, 5, replace=False)]
    for i in dict.fromkeys(pick):
        it = library.item(i)
        for who in ("woman", "man", "heavy woman", "strong man"):
            p = T.put_on(who, [i])[0]
            h = T.depth(who, p.V[np.unique(it.F)])
            assert (h < -.0005).mean() < .004, (i, who, "cuts into the skin", float((h < -.0005).mean()))
            if it.slot in ("one_piece", "legwear", "underwear_bottom", "gloves"):
                assert np.percentile(h, 90) < .022, (i, who, "stands off", float(np.percentile(h, 90)))


if __name__ == "__main__":
    t0 = time.time()
    for name, f in [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]:
        t = time.time()
        f()
        print(f"{name} ok ({time.time() - t:.1f} s)", flush=True)
    print(f"all good ({time.time() - t0:.0f} s)")
