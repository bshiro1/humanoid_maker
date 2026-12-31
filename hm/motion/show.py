"""A dressed character in motion, drawn without Blender: hair, clothes, face and all.

    play(ch, scene, "walk")                       the poses and faces of a clip for a scene of hm.character (made with posed=False)
    play(ch, scene, says="Hello there!")          somebody who talks
    pictures(scene, play(...), view, size)        one picture after the other
    write(images, "walk.mp4", fps)                .mp4 .webm (ffmpeg) .webp .gif
"""
from __future__ import annotations

import math
import pathlib
import shutil
import subprocess

import numpy as np

from . import core

FILMS = (".mp4", ".webm", ".mov", ".webp", ".gif")


class Play:
    """What moves: matrices of the bones, weights of the face, named points, one entry per frame"""

    cloth = None  # how a skirt or a long coat falls while somebody sits, kneels, lies or walks (hm/drape.py Film)

    def __init__(self, name, label, fps, loop, D, faces, anchors, joints, speed=0.0, events=None):
        self.name, self.label, self.fps, self.loop, self.D, self.faces, self.anchors, self.joints, self.speed, self.events = name, label, fps, loop, D, faces, anchors, joints, speed, events or {}

    def __len__(self):
        return len(self.D) - 1 if self.loop else len(self.D)  # the last frame of a loop is its first one

    seconds = property(lambda s: (len(s.D) - 1) / s.fps)


def _seat(ch, sc, id, root):
    """A plain block under somebody who sits on a chair, as pictures of a pose have it (pose.seat = False: none). -> {"top", "centre", "size"} or None"""
    from .. import poses
    from . import seat

    sc.meshes = [m for m in sc.meshes if m.name != "seat"]
    s = seat(ch, id, root, sc.thick) if ch.values.get("pose.seat", True) else None
    if s:
        poses.block(sc, s)
    return s


def play(ch, sc, name=None, says=None, mood=None, root_motion=None):
    """name: a clip (hm.motion.find). says: words the character speaks meanwhile; without a clip the hands talk along."""
    from .. import model
    from . import find, sample, speak

    id = find(name or ("talk_1" if says else "idle"))
    c = sample(ch, [id], root_motion=root_motion)[0]
    L, root, faces, loop = core.mat(c["joints"].astype(float)), c["root"].astype(float), c["morphs"] or {}, c["loop"]
    names, at, _ = core.bones()
    label = c["label"]
    if says:
        s = speak(says, mood=mood, seed=int(getattr(ch, "seed", 0) or 0))
        n, T = len(L) - 1, len(s["head"])
        t = np.arange(max(T, 1 if loop else len(L)))
        i = t % n if loop else np.minimum(t, n)
        far = np.minimum(t, T - 1)
        L, root = L[i].copy(), root[i]
        for j, w in (("head", .6), ("neck", .4)):
            L[:, at[j]] = L[:, at[j]] @ core.rot(np.radians(s["head"][far]) * w)
        e = s["eyes"][far]
        L[:, at["left_eye"]] = L[:, at["right_eye"]] = core.rot(np.stack([-e[:, 1], e[:, 0], 0 * e[:, 0]], 1))
        faces, loop, label = {k: v[far] for k, v in s["morphs"].items()}, False, f"{label}, speaking"
    elif mood:
        from .. import poses

        for k, v in poses.mood(mood, .8).items():
            faces[k] = np.clip(np.maximum(faces.get(k, 0), v), 0, 1) * np.ones(len(L))
    J = np.asarray(ch.shape.J, float)
    up = np.eye(4)
    up[1, 3] = sc.meta.get("lift", 0.0)  # shoes
    down = np.eye(4)
    down[1, 3] = -up[1, 3]
    D, A = [], []
    for k in range(len(L)):
        M = model.pose_transforms(J, {n: L[k, q] for q, n in enumerate(names)}, None, root[k])[1]
        A.append({n: p + up[:3, 3] for n, p in ch.anchors(M).items()})
        D.append(up @ M @ down)
    p = Play(id, label, c["fps"], loop, D, [{n: float(v[k]) for n, v in faces.items() if v[k] > .003} for k in range(len(L))], A, core.fk(J, L, root)[1] + up[:3, 3], c["speed"], c["events"])
    seat = _seat(ch, sc, id, root)
    if len(D) <= 900:
        from .. import drape, poses

        def pose(k):
            r = poses.Pose({n: L[k, q] for q, n in enumerate(names)})
            r.root = tuple(root[k])
            return r

        far = np.asarray(c["travel"]) * (len(D) - 1) / (len(c["joints"]) - 1) if c["loop"] and not root_motion else None  # walked on the spot
        p.cloth = drape.film(ch, sc, D, pose, loop, seat, far)
    return p


def framing(p, view, size):
    """A camera that shows the whole movement and goes along with somebody who walks away: one shot per frame"""
    from .. import quick

    d = dict(view)
    W, H = d["size"] = tuple(size)
    if d["view"] not in ("full", "legs", "feet"):  # near: stay with the head, calmly
        a = np.array([quick.camera(q, d)[1] for q in p.anchors])
        a = core.soft(a, 6)
        return [d | {"target": t} for t in a]
    az = math.radians(d.get("azimuth", 0))
    hips = core.soft(np.array([q["hips"] for q in p.anchors]) * [1, 0, 1], 5)
    P = p.joints - hips[:, None]
    side = P @ np.array([math.cos(az), 0, -math.sin(az)])
    top = max(float(P[..., 1].max()), max(q["head_top"][1] for q in p.anchors))
    low, tall = -.05, top + .10
    wide = 2 * float(np.abs(side).max()) + .30
    height = max(tall - low, wide * H / W, 1.0) * 1.04
    c = np.array([0, low + (tall - low) / 2, 0])
    return [d | {"target": h + c, "height_m": height} for h in hips]


def pictures(sc, p, view, size=(540, 720), frames=None, ss=2, limit=1024, light="studio", progress=None):
    """Draws the frames with the given numbers (default: all of them once)"""
    from .. import drape, quick

    shots = framing(p, view, size)
    frames = range(len(p)) if frames is None else frames
    sc._quick = like = None
    for n, k in enumerate(frames):
        sc.pose, sc.expression, sc.anchors = p.D[k], p.faces[k], p.anchors[k]
        if p.cloth is not None:
            p.cloth.dress(sc, k)
        else:
            drape.lay(sc)
        sc._quick = q = quick.prepare(sc, limit, like)
        q.floor = 0.0  # people jump
        like = like or q
        yield quick.draw(sc, shots[k] | {"light": light}, ss=ss, shadow=1024, texture_limit=limit)
        if progress:
            progress((n + 1) / len(frames))
    sc._quick = None
    if p.cloth is not None:
        p.cloth.dress(sc, None)


def write(images, out, fps, times=1):
    """A film from pictures (H, W, 3). times: how often a loop runs. Returns the path; without ffmpeg an .mp4 becomes a .webp."""
    p = pathlib.Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    tool = shutil.which("ffmpeg")
    if p.suffix.lower() in (".mp4", ".webm", ".mov") and not tool:
        p = p.with_suffix(".webp")
    images = list(images)
    if p.suffix.lower() in (".gif", ".webp"):
        from PIL import Image

        ims = [Image.fromarray(i) for i in images]
        if p.suffix.lower() == ".gif":
            pal = Image.fromarray(np.concatenate([np.asarray(i.resize((i.width // 4, i.height // 4))) for i in ims[:: max(len(ims) // 8, 1)]], 1)).quantize(255)  # one set of colours for all, so that nothing flickers
            ims = [i.quantize(palette=pal, dither=Image.Dither.FLOYDSTEINBERG) for i in ims]
        ims[0].save(p, save_all=True, append_images=ims[1:], duration=max(round(1000 / fps), 20), loop=0, **({"quality": 82} if p.suffix.lower() == ".webp" else {"optimize": False}))
        return p
    h, w, deep = images[0].shape
    code = ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "31"] if p.suffix.lower() == ".webm" else ["-c:v", "libx264", "-crf", "18", "-preset", "fast", "-movflags", "+faststart"]
    cmd = [tool, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba" if deep == 4 else "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2" + (":color=0x00000000" if deep == 4 else ""), "-pix_fmt", "yuva420p" if deep == 4 else "yuv420p", *code, str(p)]
    run = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for _ in range(max(times, 1)):
            for i in images:
                run.stdin.write(i.tobytes())
        run.stdin.close()
    except OSError:
        pass
    said = run.stderr.read().decode(errors="replace")
    if run.wait():
        raise RuntimeError(f"ffmpeg could not write {p.name}: {said.strip()[-300:]}")
    return p
