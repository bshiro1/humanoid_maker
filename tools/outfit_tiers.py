"""Makes the light versions (tiers 2 to 4) of garments again, for those whose light version is still too heavy.

python tools/outfit_tiers.py [ids ...] [--check] [--all]
--check only lists them, --all does it for every garment whose numbers are too high (also those of other tools).
--small gives the small things of SMALL their own numbers: a tie is not worth the triangles of a coat.
--suits makes tier 4 of the suits in SUITS (run tools/outfit_relief.py on them afterwards).
"""
import json
import os
import sys

import outfit_things as things
from outfit_kit import LOD, kind_of, levels, library, np, pathlib, tris

from hm import lod  # noqa: E402

LIMIT = {3: 9000, 4: 3000}
SMALL = {  # tier: triangles
    "tie_silk": {2: 4000, 3: 1500, 4: 480}, "tie_red": {2: 4000, 3: 1500, 4: 480}, "bow_tie_silk": {2: 3500, 3: 1200, 4: 400}, "stethoscope": {3: 1800, 4: 700}, "scarf_wool": {2: 14000}, "necklace_heart": {2: 6000},
    "earrings_punk": {2: 5000}, "sandals_gladiator": {2: 16000}, "gloves_gauntlet": {2: 14000}, "glasses_monocle": {2: 4000}, "braces": {2: 6000, 3: 1800, 4: 700}, "necklace_infinity": {2: 6000}, "medal_ribbon": {2: 4000},
    "necklace_goth": {3: 3200, 4: 2000}, "blouse_laceup": {4: 2900}}  # lighter than that the necklace fell to pieces and the collar got holes
for _f in ("outfit_jewellery", "outfit_headwear", "outfit_gear", "outfit_armour"):
    __import__(_f)  # they register what they make


FINER = ("necklace_goth", "blouse_laceup")  # these were too light: SMALL gives them more


def heavy(it):
    n = {t: tris(it.lod(t)[0]) for t in (2, 3, 4)}
    want = LOD[kind_of(it.info)]
    return n, n[3] > min(LIMIT[3], want[3] * 1.7) or n[4] > min(LIMIT[4], want[4] * 1.7)


def redo(it):
    m = dict(it.mesh)
    keep = {k: v for k, v in m.items() if k not in {f"{a}{t}" for a in ("F", "uvF", "region") for t in LIMIT}}
    new = levels(it.V.astype(np.float64), it.F, it.uv.astype(np.float64), it.uvF, it.region, kind_of(it.info))
    keep |= {k: v for k, v in new.items() if k[-1] in "34" or k not in keep}
    f = it.folder / "mesh.npz"
    t = f.with_name("mesh.tmp.npz")
    np.savez_compressed(t, **keep)
    it.mesh_file = None
    os.replace(t, f)


def lighter(it, most=85000):
    """Tier 1 itself is too heavy: reduce it, the lower tiers stay."""
    m = dict(it.mesh)
    ids, inv = np.unique(it.F, return_inverse=True)
    uids, uinv = np.unique(it.uvF, return_inverse=True)
    L = lod.simplify(it.V[ids].astype(np.float64), inv.reshape(-1, 4), it.uv[uids].astype(np.float64), uinv.reshape(-1, 4), target=most, fmat=it.region, normal_limit=.2)
    m |= {"F": ids[L.vertices[L.F]].astype(np.int32), "uvF": uids[L.uvs[L.uvF]].astype(np.int32), "region": it.region[L.face_source]}
    f = it.folder / "mesh.npz"
    t = f.with_name("mesh.tmp.npz")
    np.savez_compressed(t, **m)
    os.replace(t, f)


def small(it):
    """The numbers of SMALL, made from the full mesh; what is lighter already stays."""
    from outfit_kit import lighter as less

    m, note = dict(it.mesh), []
    for t, want in SMALL[it.id].items():
        n = tris(it.mesh[f"F{t}"] if it.id in FINER else it.lod(t)[0])
        if n > want * 1.25 or n < want * .7 and it.id in FINER:
            F, uvF, r = less(it.V.astype(np.float64), it.F, it.uv.astype(np.float64), it.uvF, it.region, want)
            if tris(F) < n or it.id in FINER:
                m |= {f"F{t}": F.astype(np.int32), f"uvF{t}": uvF.astype(np.int32), f"region{t}": r.astype(np.uint8)}
                note.append(f"tier {t}: {n} -> {tris(F)}")
    if note:
        f = it.folder / "mesh.npz"
        t = f.with_name("mesh.tmp.npz")
        np.savez_compressed(t, **m)
        os.replace(t, f)
    print(it.id, ", ".join(note) or "fits", flush=True)


SUITS = ("suit_navy", "suit_black", "suit_bow_tie", "suit_double_breasted", "tuxedo_white", "suit_women_colour", "suit_women_pinstripe", "suit_skirt")


def suits(it, want=3000):
    """Tier 4 of jacket, trousers, shirt and tie in one: more triangles than for a single garment, and most of them where one sees them, at lapels, collar, shirt front and cuffs."""
    m, V, F, uvF = dict(it.mesh), it.V.astype(np.float64), it.F, it.uvF
    seam = np.zeros(len(V), bool)  # points with more than one place in the picture, or on an open edge
    e = np.unique(np.stack([F.ravel(), uvF.ravel()], 1), axis=0)
    seam[np.nonzero(np.bincount(e[:, 0], minlength=len(V)) > 1)[0]] = True
    seam |= it.border
    chest, side = V[:, 1] > .62 * V[:, 1].max(), np.abs(V[:, 0])
    front = chest & (V[:, 2] > np.median(V[chest, 2])) & (side < .17)
    imp = np.where(front, np.where(seam, 14.0, 3.0), np.where(side > side.max() - .05, 5.0, np.where(chest, 1.0, .5)))
    L = lod.simplify(V, F, it.uv.astype(np.float64), uvF, target=want, importance=imp, fmat=it.region)
    a, b, r = L.vertices[L.F], L.uvs[L.uvF], it.region[L.face_source]
    n = tris(it.lod(4)[0])
    m |= {"F4": a.astype(np.int32), "uvF4": b.astype(np.int32), "region4": r.astype(np.uint8)}
    f = it.folder / "mesh.npz"
    t = f.with_name("mesh.tmp.npz")
    np.savez_compressed(t, **m)
    os.replace(t, f)
    print(it.id, "tier 4:", n, "->", tris(a), flush=True)


def main(a):
    if "--suits" in a:
        for i in SUITS:
            suits(library.Item(json.loads((library.ITEMS / i / "item.json").read_text(encoding="utf8"))))
        return
    if "--small" in a:
        for i in [x for x in a if x in SMALL] or [i for i in SMALL if (library.ITEMS / i / "item.json").exists()]:
            small(library.Item(json.loads((library.ITEMS / i / "item.json").read_text(encoding="utf8"))))
        return
    mine = {e["id"] for e in json.loads((pathlib.Path(__file__).parent / "wardrobe.json").read_text(encoding="utf8"))}
    ids = [x for x in a if not x.startswith("-")]
    for i in ids or sorted(library.catalogue()):
        it = library.Item(json.loads((library.ITEMS / i / "item.json").read_text(encoding="utf8")))
        if tris(it.F) > 95000:
            print(i, "tier 1", tris(it.F), "-> 85000", flush=True)
            if "--check" not in a:
                lighter(it)
                it = library.Item(json.loads((library.ITEMS / i / "item.json").read_text(encoding="utf8")))
        n, bad = heavy(it)
        if not (bad or ids):
            continue
        own = i in mine or i in things.THINGS
        if "--check" in a or not (ids or own or "--all" in a):
            print(i, n, "" if own else "(made by another tool)", flush=True)
            continue
        redo(it)
        it.__dict__.pop("mesh", None)
        print(i, n, "->", heavy(it)[0], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
