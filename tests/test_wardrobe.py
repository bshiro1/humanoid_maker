"""The wardrobe itself: looks, garment folders, licences, light versions, and dressing people in complete looks.

python tests/test_wardrobe.py
"""
import json
import pathlib
import re
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from hm import credits, geom  # noqa: E402
from hm.character import Character  # noqa: E402
from hm.outfit import fabric, library, looks, wear  # noqa: E402

DATA = pathlib.Path(library.ITEMS).parent
WHO = {"female": ("female",), "male": ("male",), "any": ("female", "male")}
CLOSED = re.compile(r"boots|sneakers|shoes|oxford|clogs")  # shoes that want socks
BARE = ("mask_domino", "faun_legs")
NO = ("nike", "adidas", "puma", "gucci", "levi", "converse", "vans", "disney", "marvel", "star wars", "jedi", "vader", "batman", "superman", "spiderman", "potter", "hogwarts", "zelda", "witcher", "sexy", "lingerie", "fetish", "erotic", "lolita", "schoolgirl", "nude", "naked", "child", "teen")


def wear_of(look):
    return {s: (w if isinstance(w, str) else w.get("item")) for s, w in look["wear"].items()}


def test_looks():
    T = {k: l for k, l in looks.table().items() if k not in looks.LOOKS}
    C = library.catalogue()
    assert len(T) >= 100, len(T)
    files = {k for f in (DATA / "looks").glob("*.json") for k in json.loads(f.read_text(encoding="utf8"))}
    assert files == set(T), ("a look waits for a garment that is not there", files - set(T))
    day = [l for l in T.values() if "everyday" in l["tags"]]
    for sex in ("female", "male"):
        assert sum(sex in WHO[l["for"]] for l in day) >= 8, sex
    for k, l in T.items():
        w = wear_of(l)
        assert l["label"] and l["tags"], k
        for slot, i in w.items():
            assert C[i]["slot"] == slot, (k, slot, i)
            cut = C[i].get("cut", "any")
            if "everyday" in l["tags"]:  # these are drawn for anybody; a trade or a costume may put a woman into a man's jacket, it is fitted to her
                assert cut in ("any", "unisex", "", None) or set(WHO[l["for"]]) <= {cut}, (k, i, cut, l["for"])
        top = {"top", "one_piece", "mid", "outer", "armor"} & set(w)
        legs = {"bottom", "one_piece"} & set(w)
        assert legs or "everyday" not in l["tags"], (k, "nothing on the legs")
        assert top or l["for"] == "male" or "everyday" not in l["tags"], (k, "nothing on the chest")  # a boxer, a golem: over the base underwear
        if "everyday" in l["tags"]:
            assert "shoes" in w and top, k


def test_folders():
    """Every garment is complete, small enough and has a picture for the menu."""
    from PIL import Image

    total = 0
    for i in library.catalogue():
        it = library.item(i)
        files = {f.name: f.stat().st_size for f in it.folder.iterdir()}
        total += sum(files.values())
        assert not any(".tmp" in n for n in files), (i, "left-over file")
        assert "thumb.jpg" in files, (i, "no thumb.jpg")
        for m in it.info.get("maps", {}).values():
            assert m in files, (i, m)
            assert max(Image.open(it.folder / m).size) <= 2048, (i, m)
        for r in it.regions:
            assert not r.get("fabric") or r["fabric"] in fabric.table(), (i, r["fabric"])
        t = f" {i} {it.info['label']} {' '.join(it.info.get('tags', []))} ".lower().replace("_", " ")
        assert not [w for w in NO if f" {w} " in t], (i, t)
    assert total < 1.5 * 2**30, total


MORE = {"sandals_gladiator": 4100, "dress_tiered_halter": 5000, "jacket_paramedic": 3800, "wings_fairy": 14000}  # straps up to the knee, flounces and cords, a jacket whose bands are in the picture, wings that fall to shreds with less


def test_light_versions():
    for i in library.catalogue():
        it = library.item(i)
        n = [len(geom.triangulate(it.lod(t)[0])[0]) for t in (2, 3, 4)]
        for t in (3, 4):  # a triangle written in the wrong form shows up much later, as a crash of the whole person
            for f in it.lod(t)[:2]:
                geom.unique_edges(f)
        most = (12000, 7000) if it.slot == "armor" else (9000, 3700 if it.slot == "one_piece" else 3000)  # a suit of plates has a hundred loose parts, a suit for the whole body replaces the body
        assert n[1] <= max(most[0], MORE.get(i, 0)) and n[2] <= max(most[1], MORE.get(i, 0)) and n[0] >= n[1] >= n[2] * .98, (i, n)


def test_every_face_is_painted():
    """A mob cap was white from close by and black from afar: its light version lay on a part of the picture that nobody paints. A third of a nose ring was black at every level"""
    bad = []
    for k in library.catalogue():
        it = library.item(k)
        for t in (1, 2, 3, 4):
            F, U, _ = it.lod(t)
            V = it.V[F]
            size = np.linalg.norm(np.cross(V[:, 2] - V[:, 0], V[:, 3] - V[:, 1]), axis=1)
            share = lambda n, u, uv=None: float(size[it.bare(u, it.painted(t).uvF, n, uv)].sum() / size.sum())
            if share(256, U) > .02:  # most pass at once, thin things need the large picture
                uv, u = it.room(t, F, U)
                if share(2048, u, uv) > .08:  # hair-thin rings lie between two points of any picture
                    bad.append((k, t, round(share(2048, u, uv), 2)))
    assert not bad, bad


def test_licences():
    assert not credits.problems(), credits.problems()[:5]
    S = {d["id"]: d for d in json.loads((DATA / "SOURCES.json").read_text(encoding="utf8"))}
    for i in library.catalogue():
        d = library.item(i).info
        if d.get("url") or d.get("source"):
            assert i in S and S[i]["licence"] == d["licence"] and S[i]["author"], (i, "not in SOURCES.json")


def test_dressing():
    """Some looks on the body they were made for: everything is worn, nothing explodes."""
    rnd = np.random.default_rng(int(time.time()) // 86400)
    T = looks.table()
    for k in rnd.choice(sorted(set(T) - set(looks.LOOKS)), 5, replace=False):
        sex = 0 if T[k]["for"] == "female" else 1
        ch = Character({"seed": 3, "params": {"identity.sex": sex, "outfit.look": k}})
        ids = {it.id for it, _ in wear.chosen(ch)}
        assert set(wear_of(T[k]).values()) <= ids, (k, ids)
        for m in ch.scene(3, ("outfit",), posed=False).meshes:
            assert np.isfinite(m.V).all() and np.abs(m.V).max() < 3.5, (k, m.name)


if __name__ == "__main__":
    t0 = time.time()
    for name, f in [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]:
        t = time.time()
        f()
        print(f"{name} ok ({time.time() - t:.1f} s)", flush=True)
    print(f"all good ({time.time() - t0:.0f} s)")
