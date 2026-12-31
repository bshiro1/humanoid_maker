"""Makes skin-tight garments. usage: build.py [ids or 'all'] [--sheet out.jpg] [--no-save] [--checks]"""
import argparse
import importlib
import json
import pathlib
import sys
import time
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tight import make, see  # noqa: E402
from hm import room, softrender as sr  # noqa: E402

for f in sorted(pathlib.Path(__file__).parent.glob("recipes_*.py")):
    importlib.import_module("tight." + f.stem)

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("ids", nargs="+"), a.add_argument("--sheet"), a.add_argument("--checks", action="store_true"), a.add_argument("--dirs", default="front,back,side"), a.add_argument("--tier", type=int, default=1), a.add_argument("--size", default="330x560")
    a.add_argument("--only-look", action="store_true"), a.add_argument("--ortho", type=float), a.add_argument("--center", type=lambda s: [float(x) for x in s.split(",")])
    o = a.parse_args()
    ids = list(make.RECIPES) if o.ids == ["all"] else o.ids
    ims, bad = [], 0
    k = len(o.dirs.split(","))
    for i in ids:
        room.wait(4, seconds=40)
        t = time.time()
        try:
            if not o.only_look:
                g = make.RECIPES[i]().finish()
                print(json.dumps(g.report), flush=True)
            if o.sheet:
                v = see.on_ref(type("I", (), {"id": i})(), checks=o.checks, dirs=o.dirs.split(","), tier=o.tier, size=tuple(int(x) for x in o.size.split("x")), ortho=o.ortho, center=o.center)
                sr.label(v[0], i)
                ims += v
        except Exception:
            bad += 1
            print(i, "FAILED", traceback.format_exc()[-700:], flush=True)
    if ims:
        print(see.save(o.sheet, ims, min(len(ims), k * max(1, min(4, 9 // k)))))
    sys.exit(bad)
