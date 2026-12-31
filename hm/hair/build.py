"""Puts the hair into a scene."""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import threading

import numpy as np
import scipy.sparse as sp

from .. import model
from ..scene import Material, Strands
from . import engine, options
from . import color as C
from . import field as FD
from . import space as S

_CACHE: "collections.OrderedDict[str, object]" = collections.OrderedDict()  # shared by all characters of the process, newest last
_LOCK = threading.RLock()
COLOR_IDS = ("color", "melanin", "redness", "color_variation", "sun", "grey", "grey_pattern", "dye_color", "dye", "root_length", "root_natural", "root_color", "ombre", "ombre_softness", "tip_color", "streaks", "streak_style", "streak_color", "two_tone", "second_color",
             "shine", "tie", "tie_color", "shade", "shadow", "makeup", "makeup_color")


def keep(key, fn, size=14):
    """Small process-wide memory for expensive products."""
    with _LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    v = fn()
    with _LOCK:
        _CACHE[key] = v
        while len(_CACHE) > size:
            _CACHE.popitem(last=False)
    return v


def digest(*parts):
    h = hashlib.sha1()
    for p in parts:
        h.update(p.tobytes() if isinstance(p, np.ndarray) else json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()


def shape_key(ch):
    return ch.cached("hair_shape_key", lambda: digest(ch.shape.V), id(ch.shape))


def person_key(ch):
    return [ch.face_seed, round(ch.sex, 3), round(ch.age, 1), np.round(ch.ancestry, 3).tolist()]


def geometry_key(ch, *groups):
    return [[k, v] for k, v in sorted(ch.values.items()) if k.split(".")[0] in groups and k.split(".")[1] not in COLOR_IDS]


def body(ch, far=True):
    """Distance field of the character, kept until the shape changes."""
    k = shape_key(ch)
    if not far:
        f = _CACHE.get("field1" + k)
        if f is not None:
            return f
    return keep(f"field{int(far)}{k}", lambda: FD.Field(ch.shape.V, far=far))


def scalp_strands(ch, tier=1):
    so = options.scalp(ch, tier)
    if so is None:
        return None
    st, o = so
    key = "scalp" + digest(shape_key(ch), person_key(ch), geometry_key(ch, "hair"), tier, o["low"])

    def make():
        F = body(ch)
        rng = ch.rng("hair", "strands")
        from . import builders

        h = builders.build(ch, F, st, o, rng)
        h.meta.update(style=o["id"], wet=o["wet"], wave=o["wave"], hem=bool(st.get("hem")))
        return h

    return keep(key, make)


def head_weights(n, bone="head"):
    b = model.base()
    j = b.deform_names.index(bone)
    return sp.csr_matrix((np.ones(n, np.float32), (np.arange(n), np.full(n, j))), shape=(n, len(b.deform_names)))


# ---------------------------------------------------------------- materials
def strand_material(scene, name, t, ch=None, wet=0.0, shine=0.0, **kw):
    s = C.for_strands(t["sigma"], t.get("dyed", 0.0))
    sun = t.get("sun", 0)
    P = dict(sigma=tuple(s), var=.12 + .85 * t["var"], grey=float(t["grey"]), hair_roughness=float(np.clip(.27 - .10 * shine - .10 * wet, .10, .5)), radial_roughness=float(np.clip(.36 - .08 * shine - .10 * wet, .15, .6)), sigma_tip=tuple(s * (1 - .62 * sun)), tip_from=.72, tip_soft=.9)
    if sun <= .01:
        P.pop("sigma_tip")
    P["wet"] = float(wet)
    if wet > 0:
        P["coat"] = float(.8 * wet)
        P["sigma"] = tuple(s * (1 + .55 * wet))
    P.update(kw)
    scene.add_material(Material(name, "hair", tuple(C.seen(np.asarray(t["sigma"], float))), roughness=float(np.clip(.42 - .15 * shine - .2 * wet, .15, .7)), params={k: v for k, v in P.items() if v is not None}))
    return name


def grey_tint(rnd, h, share, pattern):
    """Turn a random number per hair into the 'tint' attribute: hairs with tint < share are white. Where they sit depends on the pattern."""
    if share <= 0 or share >= 1:
        return rnd
    x, y, z = np.abs(h[:, 0]), h[:, 1], h[:, 2]
    if pattern in ("temples", "only_temples"):
        w = np.interp(share, [0, .5, 1], [1, .5, 0])
        clear = pattern == "only_temples"
        k = 1 + w * ((1.5 if clear else .95) * np.exp(-((x - 6.8) ** 2 + (z - 6.5) ** 2 * .5 + (y - 11.5) ** 2 * .25) / (9 if clear else 16)) - (.45 if clear else .35) * S.sstep(12.5, 18.5, y))
        early = np.interp(share, [.4, .7] if clear else [.16, .4], [1, 0])  # the first white hairs keep together: dark hair with grey temples
        if early > 0:
            side = S.sstep(4.6, 6.6, x) * (1 - S.sstep(13.2, 15.5, y)) * S.sstep(-3, 1.5, z) if clear else S.sstep(3.4, 7.2, x) * (1 - S.sstep(11.5, 17.0, y)) * S.sstep(-6, 3, z)
            early = early if clear else .5 * early  # salt and pepper all over with more of it at the temples: white sides against a brown top are two heads in one
            k = k * (1 - early) + early * (.12 + side * (min(.8 / share, 6) if clear else min((.13 + 1.9 * share) / share, 4.5)))  # a fifth of the hairs there when it begins, three of four when the rest follows
    elif pattern == "top":
        k = .3 + 1.4 * S.sstep(13, 19, y)
    elif pattern == "streak":
        k = np.where(np.abs(h[:, 0] - 1.8 - .3 * S.vnoise(h, 2, 5)) < 1.0 + 1.5 * share, 30.0, .02) * np.where(z > 1, 1, .05)
    else:
        k = np.ones(len(h))
    k = k * (1 + .35 * S.vnoise(h, 1.4, 6))
    return np.clip(rnd / np.maximum(k, 1e-3), 0, .9999)


def lock_tint(tint, H, h, rng, sun=.3):
    """Hairs of one lock share part of their shade. The shader reads the shade of a hair from the digits after the first two of its tint."""
    g = np.unique(H.lock, return_inverse=True)[1]
    z = .50 * rng.normal(size=g.max() + 1)[g] + .50 * S.vnoise(h, 2.2, 95) + .35 * S.vnoise(h, .7, 96) + 1.0 * S.vnoise(h, .20, 97) + .65 * rng.normal(size=len(h)) - 1.2 * sun * (H.order - .5)
    z = np.where(H.kind == 1, z - 1.1, z)  # the short fine hairs of the hairline have less pigment
    u = np.clip(.5 + .26 * z, .001, .999)
    return np.clip((np.floor(tint * 91.7) + u) / 91.7, 0, .9999)


def split_key(ch):
    """What decides which strand gets which colour."""
    v = ch.group("hair")
    return [v["two_tone"], round(v["streaks"], 3), v["streak_style"], v["grey_pattern"], round(options.tones(ch)["grey"], 3)]


def split_colors(ch, H, h, tint, clipped=False):
    """Which hairs use which colour: list of (suffix, mask, tones). clipped: very short hairs get a set of their own (strands only)."""
    v = ch.group("hair")
    t = options.tones(ch)
    n = len(tint)
    rng = ch.rng("hair", "streaks")
    sets = []
    left = np.ones(n, bool)
    lin = options._lin
    if v["two_tone"]:
        m = (H.side < 0) if np.ptp(H.side) > 0 else h[:, 0] < .1 * S.vnoise(h, 1.0, 7)
        sets.append(("_b", m, dict(t, sigma=C.dye_sigma(lin(v["second_color"])), grey=0.0, sun=0.0, dyed=1.0)))
        left &= ~m
    if v["streaks"] > 0:
        k = v["streaks"]
        s = v["streak_style"]
        q = h
        if s == "chunky" and H.meta.get("tied") is None:  # by the place where a hair hangs, not by its root: hairs of other roots lie over it, and a streak was a row of blots
            p = H.P[:, int(.55 * (H.P.shape[1] - 1))] - H.P[:, 0].mean(0)
            a = np.arctan2(p[:, 0], p[:, 2])
            far = np.clip((H.L - .03) / .06, 0, 1)[:, None]
            q = h * (1 - far) + np.stack([9 * np.sin(a), 0 * a, 9 * np.cos(a)], 1) * far
        if s == "fine":
            m = (S.vnoise(h, .30, 8) + .55 * S.vnoise(h, 1.2, 9)) * .5 + .5 > 1 - .62 * k - .12
            m &= rng.random(n) < .8
        elif s == "chunky":
            m = S.vnoise(q, 1.1, 8) * .5 + .5 > 1 - .60 * k - .10
        elif s == "face":
            m = (h[:, 2] > 8.6 - 1.6 * k) & (np.abs(h[:, 0]) > .35) & (h[:, 1] > 12.0) & (H.meta["edge"] < .5 + 2.6 * k)
        else:
            m = (h[:, 1] < 9.5 + 5.5 * k)
        m &= left
        sets.append(("_c", m, dict(t, sigma=C.dye_sigma(lin(v["streak_color"])), grey=t["grey"] * .3, sun=.1, dyed=1.0)))
        left &= ~m
    sets = [("", left, t)] + sets
    short = (H.L < .009) & (H.kind == 0)
    if clipped and short.mean() > .08 and not t.get("dyed"):  # clipped sides: single hairs on bright skin let its light through and look like red felt beside the dark top
        from . import facial

        w = float(np.clip(1.2 - t["grey"], 0, 1))
        sets = [(n_, m & ~short, t_) for n_, m, t_ in sets] + [(n_ + "_short", m & short, facial._single(t_, 1 + .9 * w, .45)) for n_, m, t_ in sets if n_ in ("", "_c")] + [(n_ + "_short", m & short, t_) for n_, m, t_ in sets if n_ not in ("", "_c")]
    return sets


def add_scalp(ch, scene, opts):
    from . import extras

    H = extras.under_hat(ch, scene, scalp_strands(ch, 1))
    extras.seat(scene, H)
    if H is None or len(H.P) == 0:
        return
    extras.add_ties(ch, scene, H, 1)
    from . import clothes

    P = clothes.lift(ch, scene, H.P, .0008 + .0040 * np.asarray(H.order))
    H = H if P is H.P else dataclasses.replace(H, P=P)
    v = ch.group("hair")
    pl = FD.pool("scalp")
    h = pl.h[H.unit]
    rng = ch.rng("hair", "tint")
    t = options.tones(ch)
    tint = lock_tint(grey_tint(rng.random(len(H.P)), h, t["grey"], t["pattern"]), H, h, rng, t.get("sun", .3))
    W = hair_weights(ch, H)
    b = model.base()
    for suffix, m, t in split_colors(ch, H, h, tint, True):
        if not m.any():
            continue
        kw = {}
        if v["root_length"] > 0:
            kw = dict(sigma_root=tuple(t["natural"] if v["root_natural"] else C.for_strands(C.dye_sigma(options._lin(v["root_color"])))), root_mm=80 * v["root_length"])
        elif not t.get("dyed"):
            kw = dict(sigma_root=tuple(np.asarray(t["sigma"]) * 1.14), root_mm=22.0)
        if v["ombre"] > 0:
            kw |= dict(sigma_tip=tuple(C.for_strands(C.dye_sigma(options._lin(v["tip_color"])))), tip_from=float(1 - v["ombre"]), tip_soft=float(.9 * v["ombre_softness"]))
        mat = strand_material(scene, "hair" + suffix, t, wet=H.meta.get("wet", 0), shine=v["shine"] + H.meta.get("shine", 0), **kw)
        idx = np.nonzero(m)[0]
        all_ = len(idx) == len(m)
        w = W if all_ else (W[idx] if W.shape[0] == len(m) else W[(idx[:, None] * H.P.shape[1] + np.arange(H.P.shape[1])).ravel()])
        scene.add_strands(Strands("hair" + suffix, "scalp", H.P if all_ else H.P[idx], (H.R if all_ else H.R[idx]) * options.fineness(ch), mat, tint[idx].astype(np.float32), w, (pl.tri[H.unit[idx]], pl.bary[H.unit[idx]]), meta={"style": H.meta["style"]}))


def hair_weights(ch, H):
    """Head bone; long hair below the jaw goes over to the neck and the upper back, so it stays on the shoulders when the head turns."""
    N, K = H.P.shape[:2]
    F = body(ch)
    y = F.h(H.P[:, -1])[:, 1]
    if y.min() > -3 or H.meta.get("rigid"):
        return head_weights(N)
    b = model.base()
    col = {n: b.deform_names.index(n) for n in ("head", "neck", "spine_3")}
    hy = F.h(H.P.reshape(-1, 3))[:, 1].astype(np.float32)
    a = S.sstep(3.5, -7, hy).astype(np.float32)  # share that no longer belongs to the head
    c = S.sstep(-5, -14, hy).astype(np.float32)
    w = np.stack([1 - a, a * (1 - c), a * c], 1).astype(np.float32)
    idx = np.tile(np.array([col["head"], col["neck"], col["spine_3"]], np.int32), len(w))
    M = sp.csr_matrix((w.ravel(), idx, np.arange(0, w.size + 1, 3, dtype=np.int32)), shape=(N * K, len(b.deform_names)))
    return M


def apply(ch, scene, tier, opts):
    if tier == 1:
        add_scalp(ch, scene, opts)
        from . import facial

        facial.add_strands(ch, scene, opts)
    elif tier <= 4:
        from . import cards

        cards.add(ch, scene, tier, opts)
