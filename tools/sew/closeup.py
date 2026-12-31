"""Path-traced close-ups of clothes on a character, one contact sheet.

    .venv/Scripts/python.exe tools/sew/closeup.py out.jpg --set top.item=tshirt --set identity.sex=1 --views collar:20,chest,cuff:40,waist:15,seat,knee,hem:30,full:20 [--tier 1] [--pose hands_on_hips]
Views: name[:azimuth[:elevation[:height in metres]]]; full body collar chest back shoulder armpit elbow cuff waist seat hip knee hem. A + starts a new row."""
import argparse
import json
import pathlib
import shutil
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from hm import render  # noqa: E402
from hm.character import Character  # noqa: E402

# view: (joint, offset (left, up, front), height of the picture, azimuth, elevation, lens)
SPOTS = {
    "body": ("hips", (0, .02, 0), 1.95, 20, 0, 70), "full": ("hips", (0, -.05, 0), 1.95, 20, 0, 70), "top": ("spine_2", (0, .02, .02), .95, 20, 0, 80), "collar": ("neck", (0, .005, .05), .26, 18, 8, 100), "chest": ("spine_2", (0, .09, .10), .42, 12, 0, 95), "back": ("spine_2", (0, .06, -.10), .62, 170, 0, 90),
    "shoulder": ("left_arm", (0, .0, .02), .34, 40, 12, 95), "armpit": ("left_arm", (-.02, -.10, .04), .34, 35, -4, 95), "elbow": ("left_elbow", (0, 0, 0), .34, 40, 0, 95), "cuff": ("left_hand", (-.015, .03, 0), .22, 45, 0, 100), "waist": ("hips", (0, .10, .10), .34, 10, 0, 95), "seat": ("hips", (0, .02, -.10), .48, 175, 0, 90),
    "hip": ("left_leg", (.06, .06, .02), .34, 60, 0, 95), "knee": ("left_knee", (0, 0, 0), .42, 30, 0, 90), "hem": ("left_foot", (0, .05, .02), .34, 35, 5, 95), "legs": ("hips", (0, -.42, 0), 1.12, 15, 0, 75),
}
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from sew import follow  # noqa: E402

follow.install()


def shoot(ch, views, tier=1, size=(560, 700), samples=64, light="studio", opts=None, features=("skin", "outfit"), out=None, height=560):
    from hm import model

    sc = ch.scene(tier, list(features), **({"texture_size": 4096} | (opts or {})))
    J = {n: ch.shape.J[i] for i, n in enumerate(model.base().joint_names)}
    if sc.pose is not None:  # joints follow the pose
        names = list(sc.skeleton.names)
        for n in J:
            if n in names:
                J[n] = (sc.pose[names.index(n)] @ np.r_[J[n], 1.0])[:3]
    tmp = pathlib.Path(render.temp_folder("look"))
    shots, rows = [], [[]]
    for v in views.replace("+", ",+,").strip(",").split(","):
        if v == "+":
            rows.append([])
            continue
        if not v:
            continue
        q = v.split(":")
        j, off, h, az, el, lens = SPOTS[q[0]]
        rows[-1].append(len(shots))
        shots.append(dict(view="portrait", target=(np.asarray(J[j]) + off).tolist(), height_m=float(q[3]) if len(q) > 3 else h, azimuth=float(q[1]) if len(q) > 1 and q[1] else az, elevation=float(q[2]) if len(q) > 2 and q[2] else el, lens=lens,
                          light=light, size=tuple(size), samples=samples, out=str(tmp / f"{len(shots)}.png")))
    render.render_scene(sc, shots)
    strips = []
    for r in rows:
        ims = [Image.open(shots[i]["out"]).convert("RGB") for i in r]
        ims = [i.resize((round(i.width * height / i.height), height), Image.LANCZOS) for i in ims]
        c = Image.new("RGB", (sum(i.width for i in ims) + 5 * (len(ims) - 1), height), "white")
        x = 0
        for i in ims:
            c.paste(i, (x, 0))
            x += i.width + 5
        strips.append(c)
    shutil.rmtree(tmp, ignore_errors=True)
    o = Image.new("RGB", (max(c.width for c in strips), sum(c.height for c in strips) + 5 * (len(strips) - 1)), "white")
    y = 0
    for c in strips:
        o.paste(c, (0, y))
        y += c.height + 5
    if out:
        o.save(out, quality=92)
    return o, sc


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out"), a.add_argument("--set", action="append", default=[]), a.add_argument("--views", default="collar,chest,cuff,waist"), a.add_argument("--tier", type=int, default=1), a.add_argument("--pose"), a.add_argument("--size", default="560x700")
    a.add_argument("--samples", type=int, default=64), a.add_argument("--light", default="studio"), a.add_argument("--opts", default="{}"), a.add_argument("--features", default="skin,outfit"), a.add_argument("--height", type=int, default=560)
    o = a.parse_args()
    P = {}
    for s in o.set + ([f"pose.name={o.pose}"] if o.pose else []):
        k, v = s.split("=", 1)
        try:
            P[k] = json.loads(v)
        except ValueError:
            P[k] = v
    t = time.time()
    ch = Character({"params": P})
    im, sc = shoot(ch, o.views, o.tier, [int(x) for x in o.size.split("x")], o.samples, o.light, json.loads(o.opts), o.features.split(","), o.out, o.height)
    print(o.out, im.size, f"{time.time() - t:.0f} s", ", ".join(f"{m.name} {len(m.F)}f" for m in sc.meshes), "|", "; ".join(str(x) for x in ch.notes[:4]))
