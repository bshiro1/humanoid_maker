"""Contact sheets of the low-poly tier: 24 very different dressed people, large, small and next to their tier 2 version.

    python tools/lowpoly_sheet.py out_folder [--only 0,5,7] [--style chibi] [--budget 400] [--compare] [--views 25,205]

Writes line.jpg (large), small.jpg (80 pixels high) and, with --compare, compare.jpg. Pictures of tier 2 are kept in the folder."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hm import room, softrender as SR  # noqa: E402
from hm.character import Character  # noqa: E402
from hm.stylized import preview, scene  # noqa: E402

M, W = {"identity.sex": "male"}, {"identity.sex": "female"}
PEOPLE = [
    ("suit", M | {"outfit.look": "black_suit", "hair.style": "side_part", "identity.age": 38}),
    ("nurse", W | {"outfit.look": "nurse", "hair.style": "bun", "identity.age": 30}),
    ("viking", M | {"outfit.look": "viking", "hair.style": "long_layers", "beard.style": "full_beard", "identity.age": 45}),
    ("sundress", W | {"outfit.look": "floral_sundress", "hair.style": "beach_waves", "identity.age": 24}),
    ("biker", M | {"outfit.look": "biker", "hair.style": "mohawk", "identity.age": 29}),
    ("court lady", W | {"outfit.look": "court_lady", "hair.style": "crown_braid", "identity.age": 33}),
    ("star pilot", W | {"outfit.look": "star_pilot", "hair.style": "pixie", "identity.age": 27}),
    ("monk", M | {"outfit.look": "monk", "hair.style": "balding", "beard.style": "full_beard", "identity.age": 61}),
    ("runner", W | {"outfit.look": "runner_her", "hair.style": "high_ponytail", "identity.age": 26}),
    ("cowhand", M | {"outfit.look": "cowhand", "hair.style": "short_messy", "identity.age": 41}),
    ("gown", W | {"outfit.look": "red_gown", "hair.style": "afro", "identity.age": 35}),
    ("racing driver", M | {"outfit.look": "racing_driver", "hair.style": "buzz_cut", "identity.age": 25}),
    ("soft knit", W | {"outfit.look": "soft_knit", "hair.style": "bob", "eyewear.item": "glasses_classic", "identity.age": 52}),
    ("weekend", M | {"outfit.look": "weekend_tee", "hair.style": "dreadlocks", "identity.age": 31}),
    ("flapper", W | {"outfit.look": "flapper", "hair.style": "bob", "identity.age": 28}),
    ("surgeon", M | {"outfit.look": "surgeon", "hair.style": "crew_cut", "identity.age": 48}),
    ("witch", W | {"dress.item": "gown_medieval", "hat.item": "hat_witch", "hair.style": "long_layers", "hair.color": "auburn", "shoes.item": "boots_knee", "identity.age": 58}),
    ("trooper", M | {"armor.item": "armor_scifi_heavy", "shoes.item": "boots_scifi", "hair.style": "undercut", "identity.age": 34}),
    ("winter walk", W | {"outfit.look": "winter_walk", "hair.style": "long_straight", "identity.age": 21}),
    ("grandfather", M | {"outfit.look": "fisherman_knit", "hair.style": "horseshoe", "beard.style": "moustache", "glasses.item": "glasses_classic", "identity.age": 74}),
    ("butterfly", W | {"dress.item": "dress_leopard", "back.item": "wings_butterfly", "hair.style": "pigtails", "shoes.item": "heels_wedge", "identity.age": 22}),
    ("farmer", M | {"outfit.look": "farmer", "hair.style": "curly_short", "beard.style": "stubble", "identity.age": 55}),
    ("hoodie", W | {"outfit.look": "hoodie_and_leggings", "hair.style": "box_braids", "identity.age": 23}),
    ("guitarist", M | {"top.item": "tshirt_basic_old", "bottom.item": "jeans", "layer.item": "vest_leather", "held.item": "electric_guitar", "shoes.item": "boots_combat", "hair.style": "man_bun", "identity.age": 36}),
]


def person(i, extra):
    name, p = PEOPLE[i]
    p = p | extra
    for k in list(p):  # a name that is gone or was never there is simply left out
        try:
            Character({"seed": 1, "params": {k: p[k]}})
        except Exception as e:  # noqa: BLE001
            print("  left out", name, k, p[k], str(e)[:90])
            p.pop(k)
    return name, Character({"seed": 300 + 7 * i, "params": p})


def main():
    a = argparse.ArgumentParser()
    a.add_argument("out")
    a.add_argument("--only", default="")
    a.add_argument("--style", default="")
    a.add_argument("--budget", type=int, default=0)
    a.add_argument("--compare", action="store_true")
    a.add_argument("--views", default="25,205")
    a.add_argument("--size", default="170x340")
    a.add_argument("--columns", type=int, default=0)
    a.add_argument("--region", default="full", help="full, bust or head")
    a.add_argument("--more", default="", help="extra looks: name:sex,name:sex")
    a = a.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    room.wait(2.5)
    size = tuple(int(x) for x in a.size.split("x"))
    for x in filter(None, a.more.split(",")):
        look, _, sex = x.partition(":")
        PEOPLE.append((look, {"outfit.look": look, "identity.sex": sex or "female"}))
    who = [int(x) for x in a.only.split(",")] if a.only else range(len(PEOPLE))
    extra = ({"low_poly.style": a.style} if a.style and a.style != "mix" else {}) | ({"low_poly.triangles": a.budget} if a.budget else {})
    big, small, both, times, tris = [], [], [], [], []
    for i in who:
        name, ch = person(i, extra | ({"low_poly.style": ("adventure", "heroic", "slim", "chibi", "blocky", "toy")[len(big) % 6]} if a.style == "mix" else {}))
        ch.shape
        t = time.time()
        sc = scene(ch)
        times.append(time.time() - t)
        tris.append(sc.meta["low_poly"]["triangles"])
        im = np.concatenate([preview.shot(sc, float(v), size, a.region) for v in a.views.split(",")], 1)
        SR.label(im, f"{name} {tris[-1]}")
        big.append(im)
        small.append(preview.shot(sc, 25, (56, 80), "full"))
        if a.compare:
            f = out / f"tier2_{i}.png"
            if not f.exists():
                from hm import quick

                room.wait(2.5)
                quick.save(f, quick.draw(ch.scene(2, texture_size=512), {"view": "full", "azimuth": 25, "size": size}))
            import cv2

            t2 = cv2.imread(str(f))[..., ::-1]
            both.append(np.concatenate([im[:, :size[0]], cv2.resize(t2, size, interpolation=cv2.INTER_AREA)], 1))
        print(f"{name:14s} {times[-1]:.2f} s  {tris[-1]} triangles  {sc.meta['low_poly']['attitude']}", flush=True)
    tag = (a.style or "") + (str(a.budget) if a.budget else "")
    n = a.columns or max(1, 1370 // big[0].shape[1])
    SR.save(str(out / f"line{tag}.jpg"), SR.sheet(big, n))
    SR.save(str(out / f"small{tag}.jpg"), SR.sheet(small, 24))
    if both:
        SR.save(str(out / f"compare{tag}.jpg"), SR.sheet(both, n))
    print(f"median {np.median(times):.2f} s, triangles {min(tris)} to {max(tris)}")


if __name__ == "__main__":
    main()
