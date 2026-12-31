"""Quick look at a character: builds it, renders it in Blender, saves ONE contact sheet and prints the path.

    python tools/look.py --set hair.style=bob --set identity.age=60 --views portrait,closeup --tier 1 --features hair,eyes --out C:/tmp/a.jpg

--views     view[:azimuth[:elevation]] separated by commas. A + starts a new row. Views: full upper_body portrait head face closeup eyes eye
            mouth nose cheek ear hair hands feet legs
--light     studio beauty dramatic outdoor overcast forest night_city flat (one, or one per view separated by commas)
--features  which modules to run (skin eyes mouth outfit hair). Leave out for all of them.
--spec      a JSON file or JSON text. --set id=value on top of it, as often as needed.
--vary      id=v1,v2,v3  one row per value (same views)
"""
import argparse
import atexit
import json
import pathlib
import shutil
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from PIL import Image, ImageDraw  # noqa: E402

from hm import render  # noqa: E402
from hm.character import FEATURES, Character  # noqa: E402

ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
ap.add_argument("--spec", default="{}")
ap.add_argument("--set", action="append", default=[])
ap.add_argument("--vary")
ap.add_argument("--tier", type=int, default=1)
ap.add_argument("--features")
ap.add_argument("--views", default="portrait:25,closeup:-15")
ap.add_argument("--light", default="studio")
ap.add_argument("--size", default="800x1000", help="pixels of each rendered picture")
ap.add_argument("--height", type=int, default=700, help="row height in the sheet")
ap.add_argument("--samples", type=int, default=96)
ap.add_argument("--fstop", type=float, help="lens opening: 2.8 = soft background, 16 = nearly all sharp, 0 = everything sharp. Default: fits the view")
ap.add_argument("--exposure", type=float, default=0)
ap.add_argument("--finish", default="photo", help="photo, film, phone or none: what the camera adds")
ap.add_argument("--opts", default="{}", help="JSON with extra options for the modules")
ap.add_argument("--out", required=True)
a = ap.parse_args()


def value(s):
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return s


t0 = time.perf_counter()
spec = json.loads(pathlib.Path(a.spec).read_text("utf8") if not a.spec.lstrip().startswith("{") else a.spec)
spec.setdefault("params", {})
for s in a.set:
    k, v = s.split("=", 1)
    spec["params"][k] = value(v)
rows = [(None, None)]
if a.vary:
    k, vs = a.vary.split("=", 1)
    rows = [(k, value(v)) for v in vs.split(",")]
feats = FEATURES if a.features is None else [f for f in a.features.split(",") if f]
W, H = (int(x) for x in a.size.split("x"))
lights = a.light.split(",")
opts = json.loads(a.opts)
MACRO = ("cheek", "mouth", "eye", "lips", "nose", "ear", "hand", "feet", "foot", "nail", "macro")
if a.tier == 1 and "texture_size" not in opts and not any(m in a.views for m in MACRO):
    opts["texture_size"] = 4096  # as good at this distance, a quarter of the memory; ask for 8192 with --opts
tmp = pathlib.Path(render.temp_folder("look"))
atexit.register(lambda: shutil.rmtree(tmp, ignore_errors=True))
sheet = []
n = 0
for key, val in rows:
    sp = json.loads(json.dumps(spec))
    if key:
        sp["params"][key] = val
    ch = Character(sp)
    t = time.perf_counter()
    sc = ch.scene(a.tier, feats, **opts)
    tb = time.perf_counter() - t
    notes = [str(x) for x in ch.notes]
    shots, layout = [], [[]]
    for i, v in enumerate(a.views.replace("+", ",+,").strip(",").split(",")):
        if v == "+":
            layout.append([])
            continue
        if not v:
            continue
        q = v.split(":")
        sh = dict(view=q[0], light=lights[min(len(shots), len(lights) - 1)], size=(W, H), samples=a.samples, exposure=a.exposure, finish=a.finish, out=tmp / f"{n}.png")
        if len(q) > 1:
            sh["azimuth"] = float(q[1])
        if len(q) > 2:
            sh["elevation"] = float(q[2])
        if a.fstop is not None:
            sh["fstop"] = a.fstop
        layout[-1].append(n)
        shots.append(sh)
        n += 1
    t = time.perf_counter()
    render.render_scene(sc, shots)
    hair = sum(len(s.P) for s in sc.strands)
    print(f"{'' if not key else f'{key}={val}: '}built {tb:.1f}s, rendered {time.perf_counter() - t:.1f}s, {sc.triangles()} triangles, {hair} hairs; " + ", ".join(f"{m.name} {len(m.F)}f" for m in sc.meshes[:14]) + (" | notes: " + "; ".join(notes[:6]) if notes else ""))
    for r in layout:
        ims = [Image.open(tmp / f"{i}.png").convert("RGB") for i in r]
        ims = [i.resize((round(i.width * a.height / i.height), a.height), Image.LANCZOS) for i in ims]
        c = Image.new("RGB", (sum(i.width for i in ims) + 6 * (len(ims) - 1), a.height), "white")
        x = 0
        for i in ims:
            c.paste(i, (x, 0))
            x += i.width + 6
        if key:
            ImageDraw.Draw(c).text((8, 8), f"{key} = {val}", fill="white", stroke_width=2, stroke_fill="black", font_size=22)
        sheet.append(c)
o = Image.new("RGB", (max(c.width for c in sheet), sum(c.height for c in sheet) + 6 * (len(sheet) - 1)), "white")
y = 0
for c in sheet:
    o.paste(c, (0, y))
    y += c.height + 6
out = pathlib.Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
o.save(out, quality=92)
print(f"{out} {o.width}x{o.height}, total {time.perf_counter() - t0:.1f}s")
