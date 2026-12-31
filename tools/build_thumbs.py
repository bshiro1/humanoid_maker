"""Small pictures for the galleries of the studio (hm/studio): hairstyles, beards, brows, lashes, make-up, face paint, tattoos, eyes, skin, shapes,
nails, fabrics, patterns, poses, hands, moods and low-poly styles. Clothes and presets bring their own (outfit_thumbs.py, build_presets.py).

    python tools/build_thumbs.py                              what is missing (about 40 minutes for everything)
    python tools/build_thumbs.py --only hair.style nose.shape [--force]
    python tools/build_thumbs.py --part 1/2                   for two processes side by side
    python tools/build_thumbs.py --few 2                      only so many of each control
    python tools/build_thumbs.py --sheet out.jpg hair.style   one picture of what is there

data/thumbs/<control>/<value>.jpg, 200 x 200 (fabrics and patterns have one folder for all kinds of clothes). They are written one by one, so this
can be stopped at any time. A model whose parts do not change is built once, only the part in question is made again."""
from __future__ import annotations

import argparse
import copy
import os
import pathlib
import re
import sys
import time
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for _k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_k, "3")

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from hm import api, poses, quick, registry, room, tiers  # noqa: E402
from hm.scene import Scene  # noqa: E402
from hm.studio import live  # noqa: E402

OUT, SIZE = ROOT / "data" / "thumbs", 200
OPTS = {"texture_size": 1024, "hair_texture_size": 1024, "morphs": False, "bake": False, "toes": False}
PARTS = ("body", "skin", "eyes", "mouth", "nails", "fantasy", "outfit", "hair")
FACE = {"identity.attractive": .75, "identity.distinct": .2, "outfit.look": "underwear", "makeup.look": "none"}
HER = FACE | {"identity.sex": 0.0, "identity.age": 27, "identity.european": .8, "identity.latin": .4, "hair.style": "sleek_bun", "hair.color": "dark_brown", "eyes.color": "brown"}
HIM = FACE | {"identity.sex": 1.0, "identity.age": 32, "identity.european": .8, "identity.latin": .4, "hair.style": "crew", "hair.color": "dark_brown", "beard.style": "none", "eyes.color": "brown"}
MODELS = {"her": (HER, 21), "him": (HIM, 8), "her_dressed": (HER | {"outfit.look": "tee_and_jeans_her"}, 21), "him_dressed": (HIM | {"outfit.look": "tee_and_jeans_him"}, 8), "her_bob": (HER | {"hair.style": "lob"}, 21)}
SHAPE = ("body", "eyes", "mouth", "nails", "hair", "outfit")
EYE = {"view": "eye", "height_m": .038}
# control: (model, camera, parts that are made again, other values)
JOBS = {
    "hair.style": (None, {"view": "portrait", "height_m": .46, "azimuth": -32}, ("hair",), {}),
    "makeup.look": ("her", {"view": "face", "height_m": .235}, ("skin",), {}),
    "eyes.color": ("her", EYE, ("eyes",), {}),
    "skin.tone": ("her", {"view": "head", "height_m": .30}, ("skin",), {}),
    "hair.color": ("her_bob", {"view": "portrait", "height_m": .42, "azimuth": -32}, ("hair",), {}),
    "beard.style": ("him", {"view": "face", "height_m": .23, "shift": (0, -.035, 0), "azimuth": -30}, ("hair",), {}),
    "face.shape": ("her", {"view": "head", "height_m": .30}, SHAPE, {}),
    "jaw.shape": ("him", {"view": "head", "height_m": .27, "shift": (0, -.02, 0), "azimuth": -28}, SHAPE, {}),
    "nose.shape": ("her", {"view": "face", "height_m": .125, "azimuth": -38, "shift": (0, 0, .02)}, SHAPE, {}),
    "eyes.shape": ("her", {"view": "eyes", "height_m": .115}, SHAPE, {}),
    "lips.shape": ("her", {"view": "mouth", "height_m": .085}, SHAPE, {}),
    "body.type": ("her_dressed", {"view": "full"}, SHAPE, {}),
    "expression.mood": ("her", {"view": "head", "height_m": .29}, (), {}),
    "pose.name": ("her_dressed", {"view": "full"}, (), {}),
    "pose.hands": ("her_dressed", {"view": "hands", "height_m": .27}, (), {}),
    "brows.style": ("her", {"view": "eyes", "height_m": .125, "shift": (0, .012, 0)}, ("hair",), {}),
    "lashes.style": ("her", {"view": "eye", "height_m": .045, "azimuth": 22}, ("hair",), {}),
    "face_paint.design": ("her", {"view": "face", "height_m": .27}, ("skin",), {}),
    "eyeshadow.style": ("her", {"view": "eye", "height_m": .06, "shift": (0, .006, 0)}, ("skin",), {"eyeshadow.amount": .9}),
    "eyeliner.style": ("her", {"view": "eye", "height_m": .055, "azimuth": 12}, ("skin",), {}),
    "lipstick.style": ("her", {"view": "mouth", "height_m": .075}, ("skin",), {"lipstick.amount": .95}),
    "lipstick.finish": ("her", {"view": "mouth", "height_m": .075}, ("skin",), {"lipstick.amount": .95}),
    "blush.style": ("her", {"view": "face", "height_m": .23}, ("skin",), {"blush.amount": .9}),
    "makeup.accents": ("her", {"view": "face", "height_m": .23}, ("skin",), {}),
    "glitter.place": ("her", {"view": "face", "height_m": .23}, ("skin",), {"glitter.amount": 1.0}),
    "marks.beauty": ("her", {"view": "face", "height_m": .23}, ("skin",), {}),
    "marks.birthmark": ("her", {"view": "face", "height_m": .27}, ("skin",), {}),
    "tattoo1.design": (None, "ink", (), {}),
    "eyes.contact": ("her", EYE, ("eyes",), {}), "eyes.pupil_shape": ("her", EYE, ("eyes",), {"eyes.color": "amber"}), "eyes.sclera": ("her", EYE, ("eyes",), {}), "eyes.artificial": ("her", EYE, ("eyes",), {}),
    "hair.fringe": ("her_bob", {"view": "portrait", "height_m": .36}, ("hair",), {}), "hair.hairline_shape": ("her", {"view": "head", "height_m": .27, "shift": (0, .04, 0)}, ("hair",), {}),
    "hair.loss": ("him", {"view": "head", "height_m": .30, "shift": (0, .03, 0), "azimuth": -20, "elevation": 18}, ("hair",), {}), "hair.fade": ("him", {"view": "portrait", "height_m": .32, "azimuth": -70, "shift": (0, .06, 0)}, ("hair",), {}),
    "nails.design": ("her", {"view": "hands", "height_m": .12, "shift": (0, -.05, 0)}, ("nails",), {"nails.length": .5}), "nails.shape": ("her", {"view": "hands", "height_m": .12, "shift": (0, -.05, 0)}, ("nails",), {"nails.length": .7}),
    "nails.finish": ("her", {"view": "hands", "height_m": .12, "shift": (0, -.05, 0)}, ("nails",), {"nails.length": .5}),
    "teeth.grill": ("her", {"view": "mouth", "height_m": .075}, ("mouth",), {"expression.mood": "laughing"}), "teeth.metal": ("her", {"view": "mouth", "height_m": .075}, ("mouth",), {"expression.mood": "laughing"}),
    "low_poly.style": ("him_dressed", {"view": "full"}, 5, {}), "low_poly.attitude": ("her_dressed", {"view": "portrait"}, 5, {}), "low_poly.eye_style": ("her_dressed", {"view": "head"}, 5, {}), "low_poly.mood": ("her_dressed", {"view": "upper_body"}, 5, {}),
    "fabric": ("him_dressed", {"view": "upper_body", "height_m": .30, "azimuth": -24, "shift": (.03, .06, 0)}, ("outfit",), {}),
    "pattern": ("him_dressed", {"view": "upper_body", "height_m": .30, "azimuth": -24, "shift": (.03, .06, 0)}, ("outfit",), {}),
}
SKIP = {"", "auto", "same"}


class Model:
    """A person whose parts are kept."""

    def __init__(self, params, seed):
        P = registry.params()
        self.params = {k: v for k, v in params.items() if k in P and (not P[k].choices or v in P[k].choice_ids)}
        self.seed, self.parts = seed, None

    def scene(self, more, redo, head_only=False):
        ch = api.create({"name": "Thumb", "seed": self.seed, "params": self.params | more})
        if redo == 5:
            return ch.scene(5)
        opts = OPTS | ({"skin_skip": ("body",)} if head_only and self.parts else {})
        sc = Scene(ch.name, 2, ch.skeleton(), meta={"height_cm": round(ch.height_cm, 1)})
        parts = {}
        for name in PARTS:
            old = self.parts and self.parts[name]
            if old and name not in redo:
                p = old
            else:
                n, s, mats, tex = len(sc.meshes), len(sc.strands), dict(sc.materials), dict(sc.textures)
                if name == "body":
                    tiers.add_body(ch, sc, 2, opts)
                else:
                    live._run(name, ch, sc, 2, opts)
                new = {k: v for k, v in sc.materials.items() if mats.get(k) is not v}
                p = types.SimpleNamespace(meshes=sc.meshes[n:], strands=sc.strands[s:], materials=(old.materials if old else {}) | new, textures=(old.textures if old else {}) | {k: v for k, v in sc.textures.items() if tex.get(k) is not v}, hidden=sc.hidden if name == "outfit" else None,
                                          meta={k: v for k, v in sc.meta.items() if k == "headwear"} if name == "outfit" else {})
                del sc.meshes[n:], sc.strands[s:]
            for m in p.meshes:
                m = copy.copy(m)
                m.V = np.array(m.V)
                sc.meshes.append(m)
            sc.strands += [copy.copy(x) for x in p.strands]
            sc.materials.update(p.materials)
            sc.textures.update(p.textures)
            if p.hidden is not None:
                sc.hidden = p.hidden
            sc.meta.update(p.meta)
            parts[name] = p
        if self.parts is None:
            self.parts = parts
        tiers.finish(ch, sc, 2, opts)
        sc.pose, sc.expression = ch.skinning(), ch.expression()
        ch._follow_expression(sc)
        sc.anchors = ch.anchors(sc.pose)
        ch._stand(sc)
        poses.add_seat(ch, sc)
        return sc


_models = {}


def model(name):
    if name not in _models:
        _models[name] = Model(*MODELS[name])
        _models[name].scene({}, PARTS)
    return _models[name]


def ink(design):
    """A tattoo as ink on a card."""
    from hm.skin import tattoo

    a = np.asarray(tattoo.picture(design, 1, "freedom", None), np.float32)
    a = a / max(float(a.max()), 1e-6)
    a = a if a.ndim == 2 else a[..., -1]
    ys, xs = np.nonzero(a > .05)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    k = 340 / max(a.shape)
    m = Image.fromarray((a * 255).astype(np.uint8)).resize((max(1, round(a.shape[1] * k)), max(1, round(a.shape[0] * k))), Image.LANCZOS)
    im = Image.new("RGB", (400, 400), (214, 178, 154))
    im.paste((34, 38, 48), ((400 - m.width) // 2, (400 - m.height) // 2), m)
    return im


def tags(pid, value):
    c = next(c for c in registry.params()[pid].choices if c[0] == value)
    return set(c[2]) if len(c) > 2 else set()


def picture(pid, value):
    who, shot, redo, more = JOBS[pid]
    if shot == "ink":
        return ink(value)
    shot = dict(shot)
    if pid == "hair.style":
        t = tags(pid, value)
        who = "him" if t & {"short", "thinning"} and not re.search(r"bob|pixie|wave|finger", value) else "her"
        if "tied" in t:
            shot["azimuth"] = -62
    target = {"fabric": "top.fabric", "pattern": "top.pattern"}.get(pid, pid)
    sc = model(who).scene(more | {target: value}, redo, head_only=redo == ("skin",))
    im = quick.draw(sc, {"light": "beauty", "size": (400, 400)} | shot, shadow=1024)
    return Image.fromarray(im)


def values(pid):
    real = {"fabric": "top.fabric", "pattern": "top.pattern"}.get(pid, pid)
    p = registry.params().get(real)
    return [c[0] for c in p.choices if c[0] not in SKIP] if p else []


def sheet(out, pids):
    fs = [(p, v, OUT / p / f"{v}.jpg") for p in pids for v in values(p) if (OUT / p / f"{v}.jpg").is_file()]
    n, s = 14, 100
    im = Image.new("RGB", (n * s, max(1, -(-len(fs) // n)) * (s + 11)), (24, 25, 28))
    d = ImageDraw.Draw(im)
    for i, (_, v, f) in enumerate(fs):
        x, y = i % n * s, i // n * (s + 11)
        im.paste(Image.open(f).resize((s - 2, s - 2), Image.LANCZOS), (x + 1, y))
        d.text((x + 2, y + s - 2), v[:17], fill=(200, 203, 208), font_size=9)
    im.save(out, quality=86)
    print(out, im.size, len(fs))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--only", nargs="+", default=list(JOBS), metavar="CONTROL")
    a.add_argument("--force", action="store_true")
    a.add_argument("--few", type=int, default=10 ** 6)
    a.add_argument("--part", default="1/1")
    a.add_argument("--sheet", nargs="+", metavar=("OUT", "CONTROL"))
    a = a.parse_args()
    if a.sheet:
        return sheet(a.sheet[0], a.sheet[1:] or list(JOBS))
    unknown = [p for p in a.only if p not in JOBS]
    if unknown:
        sys.exit(f"No pictures are planned for: {', '.join(unknown)}. Known: {', '.join(JOBS)}")
    i, n = map(int, a.part.split("/"))
    todo = [(p, v) for p in a.only for v in values(p)[:a.few] if a.force or not (OUT / p / f"{v}.jpg").is_file()]
    mine = [p for k, p in enumerate(dict.fromkeys(p for p, _ in todo)) if k % n == i - 1]
    todo = [(p, v) for p, v in todo if p in mine]
    print(f"{len(todo)} pictures", flush=True)
    room.wait(6)
    live.Painter()  # keeps the skin before make-up, so a make-up picture takes a second
    bad, last, t0, count = [], None, time.time(), 0
    for p, v in todo:
        if p != last:
            if last:
                print(f"  {last}: {count} in {time.time() - t0:.0f} s", flush=True)
            last, t0, count = p, time.time(), 0
            room.wait(4)
        try:
            im = picture(p, v).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)
            f = OUT / p / f"{v}.jpg"
            f.parent.mkdir(parents=True, exist_ok=True)
            t = f.with_suffix(f".{os.getpid()}.tmp")
            im.save(t, "JPEG", quality=88)
            os.replace(t, f)
            count += 1
        except Exception as e:
            bad.append(f"{p} {v}: {type(e).__name__} {e}")
            print("  !!", bad[-1], flush=True)
    print(f"  {last}: {count} in {time.time() - t0:.0f} s\ndone, {len(bad)} failed", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
