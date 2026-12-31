"""Checks the designed people in data/presets and draws their small pictures.

    python tools/build_presets.py                     check everything, then draw the pictures that are missing or out of date
    python tools/build_presets.py --check             only check (a few seconds)
    python tools/build_presets.py --only leads,maya_okafor    only these groups, tags or people
    python tools/build_presets.py --force --only ...  draw again although nothing changed (after a change of the engine)
    python tools/build_presets.py --sheet out.jpg     one picture with all small pictures

Every preset is one file data/presets/<group>/<id>.json:
    {"humanoid": 1, "id", "name", "label", "tags": [...], "about": one line, "seed", "facts": {"fallback_look", "thumb", "shot"}, "params": {...}}
"facts.thumb" chooses the view of the small picture (upper_body if missing), "facts.shot" light and camera of a portrait.
The program can be stopped at any moment and goes on where it was."""
import argparse
import hashlib
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FOLDER = ROOT / "data" / "presets"
THUMBS = FOLDER / "thumbs"
GROUPS = {"everyday": 40, "leads": 12, "jobs": 12, "history": 8, "fantasy": 40, "scifi": 16, "villains": 14, "showcase": 12}  # how many there have to be
SIZE, VERSION = (256, 320), 2


def read():
    """{id: preset with its "file"}"""
    out = {}
    for f in sorted(FOLDER.rglob("*.json")):
        if THUMBS in f.parents:
            continue
        d = json.loads(f.read_text("utf8"))
        d["file"] = f
        out[f.stem] = d
    return out


def check(all_):
    """What is wrong, as [(id, sentence)]"""
    from hm import people, poses, registry
    from hm.outfit import looks

    bad, labels = [], {}
    worn = looks.table()
    worn = set(worn) if isinstance(worn, dict) else {x["id"] for x in worn}
    items = people._wardrobe()[0]
    for i, d in all_.items():
        say = lambda t: bad.append((i, t))
        if d.get("id") != i:
            say(f"the id inside is '{d.get('id')}'")
        for k in ("name", "label", "about"):
            if not isinstance(d.get(k), str) or not d[k].strip() or "\n" in d[k] or len(d[k]) > 110:
                say(f"'{k}' has to be one short line")
        if d["file"].parent.name not in d.get("tags", ()):
            say("the first tag has to be the name of the folder")
        if labels.setdefault(d.get("label"), i) != i:
            say(f"the same label as {labels[d['label']]}")
        if (d.get("facts") or {}).get("fallback_look") not in worn:
            say("facts.fallback_look is not a look that exists")
        vals, notes = registry.resolve({"params": d["params"]})
        for n in notes:
            if n["level"] != "info":
                say(n["message"][:160])
        if vals["identity.age"] < 18:
            say("younger than 18")
        for k, x in d["params"].items():
            if k.endswith(".item") and x not in ("none", "auto") and x not in items and not k.startswith("piercing"):
                say(f"{k}: there is no '{x}'")
        if vals["pose.name"] not in poses.POSES or vals["expression.mood"] not in poses.MOODS:
            say("unknown pose or mood")
    ids = list(all_)
    for a, i in enumerate(ids):
        for j in ids[:a]:
            if all_[i]["params"].get("fantasy.race") or all_[j]["params"].get("fantasy.race"):  # their race and seed say who they are
                if all(all_[i]["params"].get(k) == all_[j]["params"].get(k) for k in ("fantasy.race", "identity.sex")) and all_[i]["seed"] == all_[j]["seed"]:
                    bad.append((i, f"the same person as {j}"))
                continue
            show = {all_[i]["file"].parent.name, all_[j]["file"].parent.name} & {"showcase"}
            if people._apart(all_[i], all_[j]) < (.6 if show else .9):
                bad.append((i, f"looks almost like {j}"))
    for g, n in GROUPS.items():
        have = sum(d["file"].parent.name == g for d in all_.values())
        if have < n:
            bad.append((g, f"{have} people, {n} wanted"))
    return bad


def mark(d):
    """Changes with everything that can be seen in the picture"""
    f = d.get("facts") or {}
    big = FOLDER / "portraits" / f"{d['id']}.jpg"
    return hashlib.sha1(json.dumps([VERSION, d["seed"], d["params"], f.get("thumb"), f.get("shot"), big.stat().st_size if big.exists() else 0], sort_keys=True).encode()).hexdigest()[:16]


def index():
    try:
        return json.loads((THUMBS / "index.json").read_text("utf8"))
    except (OSError, ValueError):
        return {}


def draw(d, tier=3):
    """The small picture (PIL)"""
    from PIL import Image

    from hm import api, quick

    f = d.get("facts") or {}
    face = d["file"].parent.name == "showcase"
    big = FOLDER / "portraits" / f"{d['id']}.jpg"
    if face and big.exists():  # the finished portrait at the top level is the best small picture
        im = Image.open(big).convert("RGB")
        w = min(im.width, round(im.height * SIZE[0] / SIZE[1]))
        x = (im.width - w) // 2
        return im.crop((x, 0, x + w, round(w * SIZE[1] / SIZE[0]))).resize(SIZE, Image.LANCZOS)
    ch = api.create({k: v for k, v in d.items() if k != "file"})
    sc = ch.scene(min(tier, 2) if d["params"].get("fantasy.race") else tier, texture_size=1024)  # fur, scales and wings need the finer one
    view = f.get("thumb") or ("portrait" if face else "upper_body")
    shot = api.shot(view, (SIZE[0] * 2, SIZE[1] * 2), (f.get("shot") or {}).get("light", "studio"))
    shot["azimuth"] = float((f.get("shot") or {}).get("azimuth", 24 if d["params"].get("fantasy.race") else 14))
    return Image.fromarray(quick.draw(sc, shot, ss=1)).resize(SIZE, Image.LANCZOS)


def save(path, data):
    t = path.with_name(path.name + ".tmp")
    t.write_bytes(data)
    os.replace(t, path)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--check", action="store_true")
    a.add_argument("--only", default="")
    a.add_argument("--force", action="store_true")
    a.add_argument("--tier", type=int, default=3, help="2 looks a little better and takes several times as long")
    a.add_argument("--sheet")
    a.add_argument("--columns", type=int, default=12)
    a = a.parse_args()
    all_ = read()
    bad = check(all_)
    for i, t in bad:
        print(f"WRONG {i}: {t}")
    print(f"{len(all_)} presets, {len(bad)} problems")
    if a.check:
        return bool(bad)
    THUMBS.mkdir(parents=True, exist_ok=True)
    want = {x for x in a.only.split(",") if x}
    who = [i for i, d in all_.items() if not want or i in want or want & set(d["tags"])]
    old = index()
    todo = [i for i in who if a.force or old.get(i) != mark(all_[i]) or not (THUMBS / f"{i}.jpg").exists()]
    print(f"{len(todo)} pictures to draw", flush=True)
    import io

    from hm import room

    failed = 0
    for n, i in enumerate(todo, 1):
        room.wait(5)
        t = time.perf_counter()
        try:
            im = draw(all_[i], a.tier)
        except Exception as e:  # one broken garment must not stop the other pictures
            failed += 1
            print(f"FAILED {i}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            continue
        b = io.BytesIO()
        im.save(b, "JPEG", quality=88)
        save(THUMBS / f"{i}.jpg", b.getvalue())
        old = index() | {i: mark(all_[i])}  # read again: another run may have written meanwhile
        save(THUMBS / "index.json", json.dumps({k: v for k, v in sorted(old.items()) if k in all_}, indent=0).encode())
        print(f"{n}/{len(todo)} {i} {time.perf_counter() - t:.0f}s", flush=True)
    for f in THUMBS.glob("*.jpg"):  # pictures of presets that are gone
        if f.stem not in all_:
            f.unlink()
    if a.sheet:
        from PIL import Image

        ims = [THUMBS / f"{i}.jpg" for i in who if (THUMBS / f"{i}.jpg").exists()]
        c = min(a.columns, max(len(ims), 1))
        w = min(SIZE[0], 1400 // c)
        h = round(w * SIZE[1] / SIZE[0])
        S = Image.new("RGB", (c * w, h * ((len(ims) + c - 1) // c)))
        for k, f in enumerate(ims):
            S.paste(Image.open(f).resize((w, h), Image.LANCZOS), (k % c * w, k // c * h))
        S.save(a.sheet, quality=90)
        print(a.sheet, S.size)
    return bool(bad) or bool(failed)


if __name__ == "__main__":
    sys.exit(main())
