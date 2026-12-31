"""Pictures for 2D games, without a background and made to fit together.

sheet(ch, ["walk", "run", "attack"], "hero.png")   one sprite sheet: every movement in the same scale, the feet on one line, cells of one size, and a .json beside it that Phaser, PixiJS and others read
same_frame(ch, [{"mood": "happy"}, ...], folder)   one person in several moods or outfits, every picture with the very same camera: nothing jumps when a game changes them
group(people, "family.png")                        several people standing together, each as tall as they are

The movements are the clips of hm/motion, the pictures come from hm/quick.py. Used by api.sprites, api.versions, api.group and by the MCP tools animate_humanoid and view_humanoid."""
from __future__ import annotations

import json
import math
import pathlib
import re
import time
import types

import numpy as np

JUMP = ("jump_start", "jump_air", "jump_land")  # a game shows them one after the other, the middle one as long as somebody is in the air
MOST = 4096  # no wider or higher: the largest picture that every phone can show
IN_HAND = (("shield_idle", "sword_shield"), ("sword_block", "sword_shield"), ("sword", "sword_guard"), ("bow_", "archery"), ("pistol", "pistol_aim"), ("rifle", "rifle_aim"), ("hammer", "hammer"), ("drink", "drink"), ("texting", "texting"), ("phone", "phone_call"), ("read", "read"))  # clip -> the pose that shows the same thing in the hand


def movements(motions):
    """"walk, run, jump" or a list -> [(name in the game, id of the clip)], and what to say about it"""
    from .motion import find

    if isinstance(motions, dict):  # {"walk": "walk_tired"}: names of your own
        pairs = [(str(k), str(v)) for k, v in motions.items()]
    else:
        pairs = [(x, x) for x in ([m.strip() for m in re.split(r"[,;|\n]+|\band\b", motions)] if isinstance(motions, str) else [str(m).strip() for m in motions]) if x]
    out, said = [], []
    for name, x in pairs or [("idle", "idle")]:
        key = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        if re.fullmatch(r"(?i)jump(?:ing|s)?", x):
            out += [(j, j) for j in JUMP]
            said.append("'jump' became jump_start, jump_air (a loop for as long as somebody is in the air) and jump_land.")
        else:
            out.append((key, find(x)))
    seen = set()
    return [(n, i) for n, i in out if not (n in seen or seen.add(n))], said


def hold(ch, sc, p, id):
    """Sword, bow, pistol ... in the hand of a clip that needs one, unless the person holds something of the wardrobe. Returns how many meshes were there before."""
    n = len(sc.meshes)
    pose = next((k for part, k in IN_HAND if id.startswith(part)), None)
    from .outfit import hold as hands

    if pose and not hands.held(ch) and ch.values.get("held.item", "none") in ("none", "auto", "shoulder_bag") and ch.values.get("pose.props", True):
        from . import props

        sc.pose = p.D[0]
        props.add(types.SimpleNamespace(values={"pose.name": pose, "held.item": "none"}, shape=ch.shape, skeleton=ch.skeleton), sc)
    return n


def _path(p, loop):
    """Where the figure stands in every frame (x, z), and how far it gets: loops and long lunges stay in their cell and the game moves them, a fall or a small step happens in the cell"""
    from .motion import core

    hips = np.array([q["hips"] for q in p.anchors])
    way = hips[-1] - hips[0]
    far = float(np.hypot(way[0], way[2]))
    if loop or far > (1.5 if way[1] < -.3 else .35):
        return core.soft(hips * [1, 0, 1], 5), way * [1, 0, 1]
    return np.repeat((hips[:1] * [1, 0, 1]), len(hips), 0), np.zeros(3)


def sheet(ch, motions=("idle", "walk", "run", "jump", "attack", "hurt", "death"), out=None, view="full:right", size=None, tall=256, fps=12, moments=None, tier=None, light="studio", mood=None, progress=None, **opts):
    """One sprite sheet of one person for a 2D game, and a .json with the numbers beside it.

    motions: names of clips ("walk, run, attack") or {"name in the game": "clip"}. view: "full:right" looks to the right as platform games want it, "full:left", "full:front", "full:right:30" from above.
    tall: how many pixels the standing person is high; the cells are as small as the largest moment allows. size: cells of exactly this width and height instead; the person is then as large as fits.
    The same `tall` gives the same scale in every sheet of a person. fps: pictures per second; moments: that many pictures of each movement instead."""
    from PIL import Image

    from . import api, drape, quick
    from .motion import show

    say, t0 = progress or (lambda f, t: None), time.perf_counter()
    clips, notes = movements(motions)
    tier = max(api._tier(tier), 2) if tier not in (None, "") else 3 if (size[1] if size else tall) >= 360 else 4  # nobody sees more in so small a picture
    q = str(view).lower().split(":")
    q = ["full"] + (q if q[0] in api.ANGLES else q[1:]) if q[0] in api.ANGLES or q[0] != "full" else q
    d = api.shot(":".join(q), (64, 64), light)
    az, el = d.get("azimuth", 0.0), d.get("elevation", 0.0)
    if len(q) > 1 and q[1] in ("right", "left"):  # where the figure looks in the picture
        az = -90.0 if q[1] == "right" else 90.0
    elif len(q) > 1 and q[1] in ("side", "profile"):
        az = -90.0
    a, e = math.radians(az), math.radians(el)
    side = np.array([math.cos(a), 0, -math.sin(a)])
    up = np.array([-math.sin(a) * math.sin(e), math.cos(e), -math.cos(a) * math.sin(e)])
    say(.03, "building")
    if "texture_size" not in opts:
        opts["texture_size"] = 1024
    with drape.moving():  # a long skirt swings and shows the legs below it
        sc = ch.scene(tier, posed=False, **opts)
    figure = api._figure(ch) if tier == 5 else ch
    plays, stand = [], None
    for i, (name, id) in enumerate(clips):
        p = show.play(figure, sc, id, None, mood)
        path, way = _path(p, p.loop)
        n = max(2, min(int(moments), 64)) if moments else max(4, min(12, round(p.seconds * fps + (0 if p.loop else 1))))  # a long, slow clip needs no more than a short one
        if name == "jump_air" and not moments:
            n = 6
        ks = [int(round(x)) for x in np.linspace(0, len(p) if p.loop else len(p) - 1, n, endpoint=not p.loop)]
        J = (p.joints - path[:, None])[ks]
        S, U = J @ side, J @ up
        T = np.array([q["head_top"] for q in p.anchors])[ks] - path[ks]
        S, U = np.concatenate([S, (T @ side)[:, None]], 1), np.concatenate([U, (T @ up)[:, None]], 1)
        plays.append({"name": name, "id": id, "p": p, "path": path, "way": way, "ks": ks, "box": [float(S.min()), float(S.max()), float(U.min()), float(U.max())]})
        say(.05 + .15 * (i + 1) / len(clips), f"{name}: moving")
    body = ch.height_cm / 100 if tier != 5 else max(float(plays[0]["p"].anchors[0]["head_top"][1]), .5)
    if size:
        W, H = int(size[0]), int(size[1])
        w, h = (max(x["box"][1] for x in plays) - min(x["box"][0] for x in plays) + .30, max(x["box"][3] for x in plays) - min(x["box"][2] for x in plays) + .22)
        px = min(W / w, H / h)
    else:
        px = float(tall) / body
    cells, total, done = [], sum(len(x["ks"]) for x in plays), 0
    for x in plays:
        p, room = x["p"], .45 if x["id"].startswith(("sword", "bow", "rifle", "chop")) else .30  # metres of hair, hat, skirt and what is in the hand around the joints
        m = hold(ch, sc, p, x["id"]) if tier != 5 else len(sc.meshes)
        long = .85 if len(sc.meshes) > m and x["id"].startswith("sword") else 0.0
        left, right = math.ceil((-x["box"][0] + room + long) * px), math.ceil((x["box"][1] + room + long) * px)
        half, above, below = max(left, right, 8), math.ceil((x["box"][3] + room + long * .6) * px), math.ceil((max(-x["box"][2], 0) + .16) * px)
        w, h = 2 * half, above + below + (above + below) % 2
        shot = {"view": "legs", "size": (w, h), "light": light, "azimuth": az, "elevation": el, "lens": 170, "height_m": h / px, "transparent": True}
        middle = up * ((h / 2 - below) / px)  # of the picture, seen from where the figure stands
        sc._quick = like = None
        for k in x["ks"]:
            sc.pose, sc.expression, sc.anchors = p.D[k], p.faces[k], p.anchors[k]
            if p.cloth is not None:
                p.cloth.dress(sc, k)
            sc._quick = r = quick.prepare(sc, 1024 if px > 300 else 512, like)
            r.floor, like = 0.0, like or r
            im = quick.draw(sc, shot | {"target": x["path"][k] + middle}, shadow=1024, texture_limit=1024 if px > 300 else 512)
            on = np.argwhere(im[..., 3] > 8)
            (y0, x0), (y1, x1) = (on.min(0), on.max(0) + 1) if len(on) else ((h - below, half), (h - below + 1, half + 1))
            cells.append((im[y0:y1, x0:x1], int(x0) - half, int(y0) - (h - below)))  # what is seen, and where it lies from the point between the feet
            done += 1
            say(.2 + .75 * done / total, f"{x['name']}: {done} of {total} pictures")
        sc._quick = None
        if p.cloth is not None:
            p.cloth.dress(sc, None)
        del sc.meshes[m:]
        x["n"] = len(x["ks"])
    # ---- cells of one size around all of it
    L, T = min(c[1] for c in cells), min(c[2] for c in cells)
    R, B = max(c[1] + c[0].shape[1] for c in cells), max(max(c[2] + c[0].shape[0] for c in cells), 1)
    if size:
        k = min(1.0, (W - 4) / (R - L), (H - 4) / (B - T))
        if k < 1:  # a hair or a blade reached further than thought: all of it a little smaller
            small = lambda im: np.asarray(Image.fromarray(im).resize((max(1, round(im.shape[1] * k)), max(1, round(im.shape[0] * k))), Image.LANCZOS))
            cells, px = [(small(i), math.floor(u * k), math.floor(v * k)) for i, u, v in cells], px * k
            L, T = min(c[1] for c in cells), min(c[2] for c in cells)
            R, B = max(c[1] + c[0].shape[1] for c in cells), max(max(c[2] + c[0].shape[0] for c in cells), 1)
        fx, fy = min(max(W // 2, 2 - L), W - 2 - R), H - 2 - B  # in the middle when there is room, the feet near the lower edge
    else:
        W, H = R - L + 4, B - T + 4
        W, H = W + -W % 4, H + -H % 4
        fx, fy = 2 - L, 2 - T
    W, H, fx, fy = (int(x) for x in (W, H, fx, fy))
    most = max(x["n"] for x in plays)
    cols = min(most, max(1, MOST // W))
    rows = sum(-(-x["n"] // cols) for x in plays)
    if rows * H > MOST and cols * W < MOST:  # many short clips: no new row for each
        cols, tight = max(1, MOST // W), True
        rows = -(-total // cols)
    else:
        tight = False
    pic = Image.new("RGBA", (cols * W, rows * H))
    f = pathlib.Path(out).expanduser() if out else api.home() / "pictures" / f"{api.file_name(ch.name)}_sprites.png"
    f = f / f"{api.file_name(ch.name)}_sprites.png" if not f.suffix else f.with_suffix(".png") if f.suffix.lower() not in (".png", ".webp") else f
    frames, tags, names, info, i, at = {}, [], {}, {}, 0, 0
    for x in plays:
        p, first = x["p"], i
        rate = round(x["n"] / p.seconds if p.loop else (x["n"] - 1) / p.seconds, 2) if p.seconds > 0 else 1
        at = at if tight else -(-at // cols) * cols
        names[x["name"]] = []
        for j in range(x["n"]):
            c, r = at % cols, at // cols
            im, u, v = cells[i]
            pic.paste(Image.fromarray(im), (c * W + fx + u, r * H + fy + v))
            key = f"{x['name']}_{j:02d}"
            frames[key] = {"frame": {"x": c * W, "y": r * H, "w": W, "h": H}, "rotated": False, "trimmed": False, "spriteSourceSize": {"x": 0, "y": 0, "w": W, "h": H}, "sourceSize": {"w": W, "h": H},
                           "duration": round(1000 / rate), "pivot": {"x": round(fx / W, 4), "y": round(fy / H, 4)}, "anchor": {"x": round(fx / W, 4), "y": round(fy / H, 4)}}
            names[x["name"]].append(key)
            i, at = i + 1, at + 1
        tags.append({"name": x["name"], "from": first, "to": i - 1, "direction": "forward"})
        way = float(x["way"] @ side) * (1 if abs(az) != 180 else 0)
        info[x["name"]] = {"motion": x["id"], "first": at - x["n"], "frames": x["n"], "fps": rate, "loop": bool(p.loop), "seconds": round(p.seconds, 2)}
        if p.loop and p.speed:
            info[x["name"]]["speed_px_per_s"] = round(float(p.speed) * px)
        elif abs(way) * px >= 1:
            info[x["name"]]["moves_px"] = round(way * px)
        hits = {k: v for k, v in (p.events or {}).items() if k != "steps"}
        if hits:
            info[x["name"]]["events"] = {k: ([round(float(t) * rate) for t in v] if isinstance(v, (list, tuple)) else round(float(v) * rate)) for k, v in hits.items() if isinstance(v, (int, float, list, tuple))}
    f.parent.mkdir(parents=True, exist_ok=True)
    pic.save(f)
    looks = "right" if -170 < az < -10 else "left" if 10 < az < 170 else "to the camera" if abs(az) <= 10 else "away"
    numbers = {"cell": [W, H], "columns": cols, "rows": rows, "frames": total, "feet": [fx, fy], "ground_y": fy, "pixels_per_metre": round(px, 2), "person_px": round(body * px), "looks_to": looks, "clips": info}
    data = f.with_suffix(".json")
    data.write_text(json.dumps({"frames": frames, "animations": names, "meta": {"app": "Humanoid Maker", "version": "1.0", "image": f.name, "format": "RGBA8888", "size": {"w": pic.width, "h": pic.height}, "scale": "1", "frameTags": tags}, "humanoid": {"name": ch.name} | numbers}, indent=1), encoding="utf8")
    say(1, "done")
    if max(pic.size) > MOST:
        notes.append(f"The sheet is {pic.width} x {pic.height} pixels, more than the {MOST} that every phone can show: take fewer movements, fewer moments or a smaller size.")
    if len(plays) == 1:
        numbers["frames_per_second"] = info[plays[0]["name"]]["fps"]
    return {"file": str(f), "data": str(data), "size": list(pic.size), "sprites": numbers, "notes": notes, "tier": tier, "tier_name": api.TIERS[tier], "triangles": sc.triangles(), "took": round(time.perf_counter() - t0, 1), "clips": [x["p"] for x in plays]}


def _named(change):
    """(short name for the file, the change itself): "happy", {"mood": "happy"}, {"label": "gala", "clothes": "red evening gown"}"""
    if isinstance(change, str):
        from . import registry

        moods = registry.params()["expression.mood"].choice_ids
        c = {"mood": change} if change.strip().lower() in moods or len(change.split()) == 1 else {"description": change}
        return change, c
    c = dict(change)
    label = c.pop("label", None) or c.pop("name", None)
    return str(label or " ".join(str(v if not isinstance(v, (list, tuple, dict)) else " ".join(map(str, v.values() if isinstance(v, dict) else v))) for v in c.values()) or "as it is"), c


def same_frame(ch, changes, out=None, view="portrait:15", size=None, tier=None, light="studio", engine="quick", transparent=True, progress=None, **opts):
    """One person in several moods, poses, outfits or ages, one file for each, all of them drawn with the very same camera: nothing jumps when a game changes the picture.

    changes: ["neutral", "happy", {"mood": "angry"}, {"label": "gala", "clothes": "red evening gown"}]. out: a folder. Returns {"files": {name: file}, "file": all of them side by side, "size": of each picture, "problems"}"""
    from PIL import Image

    from . import api, quick

    say = progress or (lambda f, t: None)
    folder = pathlib.Path(out).expanduser() if out else api.home() / "pictures" / api.file_name(ch.name)
    folder.mkdir(parents=True, exist_ok=True)
    pairs = [_named(c) for c in changes]
    near = str(view).split(":")[0].strip().lower() not in api.FAR + ("side", "back", "front")
    tier = api._tier(tier) if tier not in (None, "") else 1 if engine == "blender" else 2 if near else 3
    d = api.shot(view, tuple(size) if size else (800, 1000), light)
    who, bad, files, ims, names = [], [], {}, [], set()
    for label, c in pairs:
        x = api.change(ch, params=c) if c else ch
        bad += [f"{label}: {m['message']}" for m in x.notes if m["level"] != "info"] if x is not ch else []
        who.append(x)
    sc = api._built(who[0], 4, None, {"texture_size": 256}) if engine == "blender" else None
    for i, ((label, _), x) in enumerate(zip(pairs, who)):
        name = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")[:40] or str(i + 1)
        name = name if name not in names else f"{name}_{i + 1}"
        names.add(name)
        f = folder / f"{api.file_name(ch.name)}_{name}{'.png' if transparent else '.jpg'}"
        tell = lambda a, t, i=i: say((i + a) / len(who), f"{pairs[i][0]} ({i + 1} of {len(who)}): {t}")
        if i == 0:  # the camera of the first picture is the camera of all
            if sc is None:
                api.picture(x, f, views=(d,), tier=tier, light=light, size=d["size"], engine=engine, transparent=transparent, progress=tell, **opts)
                sc = api._scenes[-1][1]
            _, t, _, h = quick.camera({k: np.asarray(v, float) for k, v in sc.anchors.items()}, d)
            d = d | {"target": [float(v) for v in t], "height_m": float(h)}
        r = api.picture(x, f, views=(d,), tier=tier, light=light, size=d["size"], engine=engine, transparent=transparent, progress=tell, **opts)
        files[name] = r["file"]
        with Image.open(r["file"]) as im:
            im = im.convert("RGBA")
            grey = Image.new("RGBA", im.size, (112, 116, 122, 255))
            grey.alpha_composite(im)
            ims.append(grey.convert("RGB"))
    all_ = folder / f"{api.file_name(ch.name)}_{api.file_name(str(view).replace(':', ''))}_all.jpg"
    api.sheet(ims, width=1400, labels=[p[0][:60] for p in pairs]).save(all_, quality=90)
    say(1, "done")
    return {"files": files, "file": str(all_), "size": list(d["size"]), "tier": tier, "problems": bad}


def group(people, out=None, view="full:8", size=None, tier=3, light="studio", transparent=False, progress=None, **opts):
    """Several people standing together in one picture, as for a family photo: each as tall as they are, the taller ones behind when there are many. view: "full" or "upper_body", with an angle.

    Poses, moods and clothes are the ones they have. Without `transparent` they stand before a plain backdrop with soft shadows on the floor."""
    import shutil
    import tempfile

    from PIL import Image, ImageDraw, ImageFilter

    from . import api, crew

    people = [api.create(p) if isinstance(p, (str, dict, pathlib.Path)) else p for p in people]
    n = len(people)
    say = progress or (lambda f, t: None)
    d = api.shot(view, (64, 64), light)
    if d["view"] not in ("full", "upper_body"):
        d["view"] = "upper_body"
    tall = [p.height_cm / 100 + .04 + (.13 if str(p.values.get("hat.item", "none")) not in ("none", "auto") else .03) for p in people]
    order = sorted(range(n), key=lambda i: -tall[i])
    back = set(order[:n // 2]) if n > 5 else set()  # a second row
    lo, hi = (-.07, max(tall) + .06) if d["view"] == "full" else (max(tall) - .98, max(tall) + .06)
    W, H = tuple(size) if size else (min(1800, 420 + 230 * n), 1100)
    px = H / (hi - lo)
    cw = 2 * round(.95 * px)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="hm_group_"))
    try:
        jobs = []
        for i, p in enumerate(people):
            turn = float(d.get("azimuth", 0)) + (0 if n == 1 else (i / (n - 1) - .5) * 26)  # the ones at the sides turn a little towards the middle
            jobs.append({"who": p, "out": tmp / f"{i}.png", "views": [{"view": "legs", "azimuth": turn, "target": [0.0, (lo + hi) / 2, 0.0], "height_m": hi - lo, "lens": 85, "size": [cw, H], "light": light, "samples": 64}], "tier": tier, "light": light, "size": [cw, H], "opts": {"transparent": True} | opts})
        rs = crew.pictures(jobs, say)
        cut = []
        for r in rs:
            with Image.open(r["file"]) as im:
                cut.append(np.asarray(im.convert("RGBA")))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # ---- side by side, close enough to belong together
    def edges(a):
        rows = np.arange(a.shape[0])
        on = a[..., 3] > 60
        some = on.any(1)
        return np.where(some, on.argmax(1), a.shape[1]), np.where(some, a.shape[1] - on[:, ::-1].argmax(1), 0), rows

    def place(ids, scale):
        at, x = {}, 0.0
        for j, i in enumerate(ids):
            if j:
                a, b = edges(cut[ids[j - 1]]), edges(cut[i])
                both = (a[1] > 0) & (b[1] > 0)
                gap = float(np.percentile((a[1] - b[0])[both], 96)) if both.any() else cw * .5  # nearly touching at the widest place
                x += (gap - .035 * px) * scale
            at[i] = x
        mid = (min(at.values()) + max(at.values())) / 2
        return {i: v - mid for i, v in at.items()}

    front = [i for i in range(n) if i not in back]
    rear = [i for i in range(n) if i in back]
    spots = [(i, x, .93, -.055 * H) for i, x in place(rear, 1.0).items()] if rear else []
    spots += [(i, x, 1.0, 0.0) for i, x in place(front, 1.0).items()]
    half = max(abs(x) + max(cw / 2 - edges(cut[i])[0].min(), edges(cut[i])[1].max() - cw / 2) for i, x, _, _ in spots) + .10 * px
    fit = min(1.0, W / 2 / half)
    ground = hi * px  # the row of the floor
    wide = W if size else max(int(2 * half * fit), H // 2)
    pic = Image.new("RGBA", (wide, H), (0, 0, 0, 0))
    if not transparent:
        shade = np.linspace(118, 84, H)[:, None, None] * np.array([1.0, 1.02, 1.06])
        bg = np.repeat(np.clip(shade, 0, 255), wide, 1).astype(np.uint8)
        pic = Image.fromarray(np.dstack([bg, np.full((H, wide), 255, np.uint8)]), "RGBA")
        if d["view"] == "full":
            soft = Image.new("L", (wide, H), 0)
            pen = ImageDraw.Draw(soft)
            for i, x, s, dy in spots:
                cx, cy, r = wide / 2 + x * fit, ground * fit + (H - H * fit) / 2 + dy, .36 * px * s * fit
                pen.ellipse([cx - r, cy - r * .16, cx + r, cy + r * .20], fill=120)
            soft = soft.filter(ImageFilter.GaussianBlur(.045 * px))
            pic = Image.composite(Image.new("RGBA", pic.size, (30, 31, 34, 255)), pic, soft)
    for i, x, s, dy in spots:
        k = s * fit
        im = Image.fromarray(cut[i])
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS) if k != 1 else im
        base = ground * fit + (H - H * fit) / 2 + dy  # where the feet stand
        _over(pic, im, round(wide / 2 + x * fit - im.width / 2), round(base - ground * k))
    f = pathlib.Path(out).expanduser() if out else api.home() / "pictures" / ("_".join(api.file_name(p.name) for p in people)[:80] + "_together" + (".png" if transparent else ".jpg"))
    f = f.with_suffix(".png") if transparent and f.suffix.lower() not in (".png", ".webp") else f
    f.parent.mkdir(parents=True, exist_ok=True)
    (pic if transparent else pic.convert("RGB")).save(f, **({"quality": 93, "subsampling": 0} if f.suffix.lower() in (".jpg", ".jpeg") else {}))
    say(1, "done")
    return {"file": str(f), "size": [pic.width, pic.height], "people": [p.name for p in people], "tier": tier}


def _over(pic, im, x, y):
    """Puts a cut-out into the picture, also when it reaches over the edge"""
    l, t = max(-x, 0), max(-y, 0)
    r, b = min(im.width, pic.width - x), min(im.height, pic.height - y)
    if r > l and b > t:
        pic.alpha_composite(im.crop((l, t, r, b)), (x + l, y + t))
