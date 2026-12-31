"""Animals at tier 5: stripes, rosettes, spots and dark patches as small pictures on the planes of the skin, strokes on the face, manes of a few planes.

    skin(fig)              the pattern on body, limbs and the back of the head
    face(cv, fig, P, s)    the same animal in the painted face: brow stripes of a tiger, the drops of a panda, the mask of a raccoon
    mane(fig)              the ruff of a lion, the crest of a horse or a boar

The pattern is asked for at the places of the template (centimetres), so that it sits where the great tiers have it, only larger and with fewer parts."""
from __future__ import annotations

import numpy as np

from .. import geom, noise
from ..registry import linear
from . import palette as PL


GROWN = {"moss": (.085, .110, .028), "lichen": (.40, .42, .24), "frost": (.74, .80, .86), "slime": (.17, .26, .05), "mud": (.085, .060, .038)}  # what covers a being, see hm/fantasy/growth.py


def _grown(ch):
    v = ch.values
    n = v.get("fantasy.growth", "none")
    return n if getattr(ch, "beyond_human", False) and n in GROWN and float(v.get("fantasy.growth_amount", 0) or 0) > .12 else ""


def _what(ch):
    v = ch.values
    if _grown(ch):
        return "growth"
    n = v.get("fantasy.markings", "none")
    if getattr(ch, "beyond_human", False) and v.get("fantasy.skin") in ("fur", "scales", "fine_scales") and v.get("fantasy.skin_area") in ("legs", "limbs"):
        return v["fantasy.skin_area"]  # a coat or scales on legs or forearms only: the legs of a faun
    if not getattr(ch, "beyond_human", False) or n in ("none", "") or float(v.get("fantasy.markings_amount", 0) or 0) < .15 or v.get("fantasy.skin") == "none":
        return "none"
    return n


def colour(ch):
    if _grown(ch):
        c = ch.values.get("fantasy.growth_color")
        return np.clip(np.array(linear(c) if c else GROWN[_grown(ch)], float), .004, .9)
    c = ch.values.get("fantasy.skin_color" if _what(ch) in ("legs", "limbs") else "fantasy.markings_color")
    return np.clip((np.array(linear(c), float) if c else np.array([.020, .014, .011])) + .008, 0, .9)


def _dots(P, size, seed=3):
    """Distance to the nearest of many points strewn through space, in units of `size`"""
    q = P / size
    c = np.floor(q).astype(np.int64)
    best = np.full(len(P), 9.0)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                n = c + [i, j, k]
                h = (n[:, 0] * 73856093 ^ n[:, 1] * 19349663 ^ n[:, 2] * 83492791 ^ seed * 2654435) & 0x7FFFFFFF
                at = n + .5 + .62 * (np.stack([(h // m) % 997 / 996.0 for m in (1, 997, 991 * 53)], 1) - .5)
                best = np.minimum(best, np.linalg.norm(q - at, axis=1))
    return best


def _dark(ch, name, P, N):
    """Where the pattern is dark, for template points"""
    from ..fantasy import fur

    arm, leg, hand, front, t = fur.body_parts(P, N)
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
    head = (y > 146) & (x < 14)
    f = noise.fbm(P, .13, 2, seed=21).astype(float)
    if name == "growth":  # moss lies on top and in the folds, frost on what looks up, mud from below, slime runs down
        kind, much = _grown(ch), float(np.clip(ch.values.get("fantasy.growth_amount", .55) or 0, 0, 1))
        g, up = 1.6 * noise.fbm(P * [1, .55 if kind == "slime" else 1, 1], .10, 2, seed=31).astype(float), N[:, 1]
        return g + {"moss": .55 * up + .012 * (y - 95), "lichen": .30 * up, "frost": .75 * up, "slime": .35 * up + .006 * (y - 95), "mud": .010 * (70 - y)}[kind] > .62 - .95 * much
    if name == "legs":
        return (y < 97 + 3 * f) & (np.asarray(arm) < .5) & (x < 32)
    if name == "limbs":
        return np.where(np.asarray(arm) > .5, np.asarray(t) > 24 + 4 * f, y < 48 + 4 * f)
    if name in ("tiger", "tabby", "zebra"):
        per, width = {"tiger": (7.6, .36), "tabby": (6.4, .46), "zebra": (7.0, .02)}[name]
        ph = np.where(arm > .5, t / per, np.where(leg > .5, y / per, y / per + .22 * np.minimum(x, 14) / 14 * (1 if name != "zebra" else 2)))
        ph = np.where(head, (y - .5 * z) / (per * .82), ph)
        on = np.sin(6.283 * (ph + .42 * f)) > width - .5 * noise.fbm(P, .3, 2, seed=5)
        clear = (front > .55) & (x < 7.5) & (arm < .5) & (leg < .5) & ~head if name != "zebra" else np.zeros(len(P), bool)
        return on & ~clear & (hand < .75)
    if name == "leopard":
        d = _dots(P, 7.2)
        return np.where(head, d < .22, (d > .17) & (d < .40) & (noise.fbm(P, .5, 2, seed=8) > -.18)) & (hand < .8)
    if name == "spots":
        return (_dots(P, 6.0) < .27) & (hand < .8) & ~((front > .6) & (x < 6))
    if name in ("flecks", "mottled", "marbled", "patches"):  # fine flecks: too small for flat planes. A few dark ones on the outside of the shoulders, thighs and back, never whole dark forearms
        return (_dots(P, 10.5, 9) < .25) & (front < .45) & (hand < .5) & ~head & (noise.fbm(P, .16, 2, seed=8) > -.05)
    big = fur.kind(ch) == "bear" and float(ch.values.get("fantasy.markings_amount", 1) or 0) > 1.2  # a panda: arms, legs and a yoke over the shoulders
    if big:
        return (arm > .4) | (y < 72) | (y > 131) & (y < 143.5) & ~head
    return (arm > .5) & (t > 26) | (y < 36)


def skin(fig):
    ch, kit, sk = fig.ch, fig.kit, fig.sk
    name = _what(ch)
    if name == "none" or not len(kit.V) or len(kit.V[0]) < sk.B.shape[0]:
        return
    dress = fig.dress
    X = np.asarray(sk.B @ fig.b.V, float) * 100
    there = np.asarray(np.abs(sk.B).sum(1)).ravel() > .5
    V, _, F = kit.arrays()
    n, more = len(X), len(kit.V[0]) - len(X)
    if more:  # hands and feet are built from the joints: they take the places next to them
        from scipy.spatial import cKDTree

        i = np.nonzero(there)[0]
        near = i[cKDTree(V[i]).query(V[n:n + more])[1]]
        X = np.concatenate([X, X[near] + (V[n:n + more] - V[near]) * 100])
        there = np.concatenate([there, np.ones(more, bool)])
    uv, part = np.concatenate(kit.uv), np.array(kit.part)
    inside = (F < len(X)).all(1)
    ok = inside & (part == "skin") & np.isnan(uv[:, 0, 0])
    ok[ok] = there[F[ok]].all(1)
    ok &= np.array([k is not None and k[0] == "skin" for k in kit.key])
    if not ok.any():
        return
    N = geom.normalize(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]))
    ink = PL.key("skin", colour(ch))
    keys = dress.keys
    for k in {kit.key[i] for i in np.nonzero(ok)[0]} | {ink}:
        if k not in keys:
            keys.append(k)
    own, dark = np.array([keys.index(k) if ok[i] else 0 for i, k in enumerate(kit.key)]), keys.index(ink)
    full = {}

    def see(f, w):
        P = np.einsum("nk,nkd->nd", w, X[F[f]])
        on = _dark(ch, name, P, N[f])
        for q in np.unique(f):
            full[int(q)] = float(on[f == q].mean())
        return (np.where(on, dark, own[f]),)

    tri = F[:, 2] == F[:, 3]
    small = fig.budget >= 900
    if small:
        dress.cells(see, np.arange(len(F)), 0, ok, F, V, tri)
    else:
        i = np.nonzero(ok)[0]
        c = X[F[i]].mean(1)
        full = dict(zip(i.tolist(), _dark(ch, name, c, N[i]).astype(float)))
    for f, k in full.items():
        if f not in kit.cells and k > .5:
            kit.key[f] = ink


def _eye_x(fig):
    """How far an eye lies from the middle of the face. (face.E is the point between the eyes: its x is 0)"""
    return float(np.mean([abs(float(e["c"][0])) for e in fig.face.eye.values()]))


def _more_eyes(cv, fig):
    """Small black eyes on the forehead, see hm/fantasy/manyeyes.py"""
    from ..fantasy import manyeyes

    E = fig.face.E
    ex, ey = _eye_x(fig), float(E[1])
    for x, y, r in manyeyes.AT[:manyeyes.worn(fig.ch) // 2]:
        for k in (1, -1):
            for c, dx, dy, z in (((.010, .008, .010), 0, 0, 1.0), ((.75, .78, .82), -.32, .34, .24)):
                a, spot = np.zeros(cv.x.shape, np.float32), cv.blob(k * ex * x / 3.15 + dx * r * .017, ey + (y - 160.35) * .0105 + dy * r * .017, r * .017 * z, r * .017 * z, 2)
                a[spot.win] = spot.m
                cv.mix(np.float32(c), a)


def face(cv, fig, P, shade):
    ch = fig.ch
    _more_eyes(cv, fig)
    name = _what(ch)
    if name in ("none", "legs", "limbs"):
        return
    from ..fantasy import fur

    kind, E, tip = fur.kind(ch), fig.face.E, P("c_tip")
    ex, ey = _eye_x(fig), float(E[1])
    s = np.clip(shade, 0, 1)
    tone = lambda c: PL.ramp(PL.mood(np.clip(c, .004, .9), fig.pic.mood, "skin"), PL.steps(s, fig.pic.tones), "skin").astype(np.float32)
    ink, pale = tone(colour(ch)), tone(fur.shades(ch)[0])

    def put(what, spot):
        a = np.zeros(cv.x.shape, np.float32)
        a[spot.win] = spot.m
        cv.mix(what, a)

    if name == "growth":
        g, much = _grown(ch), float(np.clip(ch.values.get("fantasy.growth_amount", .55) or 0, 0, 1))
        low = g == "mud"
        for x, y, rx, ry, turn, least in ((-.034, .050, .026, .013, .5, 0), (.050, -.012, .016, .021, -.3, 0), (.012, .064, .020, .010, -.2, .3), (-.052, -.030, .013, .017, .2, .35), (.022, -.068, .015, .009, .1, .45), (-.010, -.052, .010, .006, 0, .6), (.040, .036, .012, .008, .4, .7)):
            if much > least:
                y = -.052 + .35 * y if low else y
                put(ink, cv.blob(x, ey + y, rx * (.75 + .5 * much), ry * (.75 + .5 * much) * (1.7 if g == "slime" else 1), 4, turn))
        return
    for k in (1, -1):
        if name in ("tiger", "tabby", "zebra"):
            w = {"tiger": .0052, "tabby": .0040, "zebra": .0062}[name]
            put(ink, cv.line([(k * .003, ey + .034), (k * .012, ey + .037), (k * .024, ey + .031)], w))
            put(ink, cv.line([(k * .004, ey + .047), (k * .014, ey + .051), (k * .030, ey + .043)], w))
            put(ink, cv.line([(k * .004, ey + .061), (k * .016, ey + .065), (k * .034, ey + .056)], w))
            for j in range(3):
                y = ey - .012 - .017 * j
                put(ink, cv.line([(k * .080, y + .006), (k * .062, y), (k * (.046 - .004 * j), y - .004)], w * 1.25))
            if name == "zebra":
                for x0 in (.006, .017):
                    put(ink, cv.line([(k * x0, ey + .026), (k * x0 * 1.1, ey + .004), (k * x0 * .9, tip[1] + .020)], w * .9))
        elif name in ("leopard", "spots"):
            for x, y, r in ((.010, .036, .0030), (.024, .042, .0034), (.004, .050, .0032), (.018, .056, .0036), (.034, .054, .0036), (.060, -.012, .0036), (.050, -.026, .0032), (.066, -.030, .0036), (.057, -.044, .0034), (.072, .004, .0034)):
                put(ink, cv.blob(k * x, ey + y, r, r * .85, 3))
            if name == "spots" and kind == "cat":  # the tear line of a cheetah
                put(ink, cv.line([(k * (ex - .012), ey - .008), (k * (ex - .015), ey - .026), (k * (ex - .006), ey - .046)], .0042))
        elif name == "mask":
            if kind == "bear" and float(ch.values.get("fantasy.markings_amount", 1) or 0) > 1.2:
                put(ink, cv.blob(k * (ex + .007), ey - .011, .036, .045, 5, k * .55))
            elif kind == "bear":  # a badger: white head, two black bands through the eyes
                put(pale, cv.blob(0, ey + .045, .012, .070, 3)) if k > 0 else None
                put(pale, cv.blob(k * .058, ey - .010, .016, .060, 3))
                put(ink, cv.line([(k * .036, ey + .080), (k * (ex + .004), ey + .034), (k * ex, ey - .004), (k * .016, tip[1] + .010)], .038))
            else:
                put(pale, cv.blob(k * (ex + .006), ey + .030, .044, .016, 3, -k * .25))
                put(ink, cv.blob(k * (ex + .014), ey - .007, .052, .026, 3, -k * .28))


def mane(fig):
    """Lions: a wreath of locks round the head. Horses and boars: a crest from the brow down the neck"""
    ch, F = fig.ch, fig.face
    v = ch.values
    if not getattr(ch, "beyond_human", False) or v.get("fantasy.skin") != "fur" or fig.budget < 500:
        return
    from ..fantasy import fur

    kind, m, ruff = fur.kind(ch), float(v.get("fur.mane", 0) or 0), float(v.get("fur.ruff", 0) or 0)
    H, head, move = np.asarray(F.P, float), fig.bone("head"), fig.move.head
    own, dark = fur.shades(ch)[1], fur.shades(ch)[2]
    lo, hi = H.min(0), H.max(0)
    few = fig.budget < 1500
    if kind == "cat" and ruff > .8 and v.get("fantasy.markings", "none") == "none":
        c = np.array([0, lo[1] + .50 * (hi[1] - lo[1]), 0])
        zm = .42 * hi[2] + .58 * lo[2]
        Q = H[(H[:, 2] > zm - .05) & (H[:, 2] < zm + .055)]
        way = lambda a: np.stack([np.sin(a), np.cos(a), 0 * a], 1)
        wide = np.linspace(0, 2 * np.pi, 49)
        reach = np.array([max((Q - c) @ q) for q in way(wide)])
        reach = lambda a, r=(np.r_[reach[-2], reach[:-1]] + 2 * reach + np.r_[reach[1:], reach[1]]) / 4: np.interp(a % (2 * np.pi), wide, r)
        ring = lambda a, k, add, z: c + way(a) * (reach(a) * k + add)[:, None] + [0, 0, 1] * np.full((len(a), 1), z)
        tone = [PL.key("skin", np.clip(own * f, .004, .9)) for f in ([.40, .29, .24], [.66, .50, .38], [.92, .76, .60])]
        # what lies under the locks: dark, close to the head, closed at the back
        n = 10 if few else 14
        a = np.arange(n) / n * 2 * np.pi
        X = np.concatenate([ring(a, .90, 0, zm + .034), ring(a, 1.0, .030, zm - .006), ring(a, .94, .016, zm - .062), ring(a, .55, 0, zm - .095)])
        i, j = np.arange(n), (np.arange(n) + 1) % n
        q = np.concatenate([np.stack([k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i], 1) for k in range(3)])
        nn = np.cross(X[q[:, 1]] - X[q[:, 0]], X[q[:, 2]] - X[q[:, 0]])
        t = (nn * (X[q].mean(1) - [0, c[1], zm - .02])).sum(1) < 0
        q[t] = q[t][:, ::-1]
        fig.kit.add(move(X), head, q, tone[0], "being", 1200)
        # the locks: each a pointed blade with a ridge; they hang longer below the chin and sweep back
        for row, (m_, turn, k, z0, z1, long) in enumerate((((9 if few else 13), .5, 1.0, zm + .010, zm - .066, .064), ((8 if few else 12), 0, .90, zm + .046, zm - .022, .058))):
            for u in range(m_):
                a0 = (u + turn) / m_ * 2 * np.pi
                low = float(np.clip(-np.cos(a0), 0, 1))
                L = long * (.80 + .55 * low + .16 * np.sin(u * 2.4 + row))
                h = np.pi / m_ * 1.75
                a1 = a0 + (.20 if np.sin(a0) >= 0 else -.20) * (1 - low) * float(np.clip(abs(np.sin(a0)) * 3, 0, 1))
                V = np.concatenate([ring(np.array([a0 - h]), k, .0, z0), ring(np.array([a0]), k, L * .30, z0 + .016), ring(np.array([a0 + h]), k, .0, z0), ring(np.array([a1]), k, L, z1)])
                f = np.array([[0, 1, 3], [1, 2, 3], [0, 2, 1]])
                nn = np.cross(V[f[:2, 1]] - V[f[:2, 0]], V[f[:2, 2]] - V[f[:2, 0]])
                if nn[:, 2].sum() < 0:
                    f = f[:, ::-1]
                fig.kit.add(move(V), head, f, [tone[1 + (row + u) % 2 if row else 1], tone[1 if not row else 2 - (u % 2)], tone[0]], "being", 1203 + row)
    elif abs(m) > .2:
        n = 6 if few else 9
        s = np.linspace(0, 1, n)
        top = H[np.argmax(H[:, 1])]
        mid = H[np.abs(H[:, 0]) < .012]
        # the midline from the brow over the crown to the nape, by angle round the middle of the skull
        o = np.array([.62 * lo[2] + .38 * hi[2], lo[1] + .55 * (hi[1] - lo[1])])
        ang = np.radians(np.interp(s, [0, 1], [52 if m > 0 else 66, 208]))
        d = np.stack([np.cos(ang), np.sin(ang)], 1)  # z, y
        ma = np.unwrap(np.arctan2(mid[:, 1] - o[1], mid[:, 2] - o[0]))
        mr = np.hypot(mid[:, 1] - o[1], mid[:, 2] - o[0])
        back = np.nonzero(mid[:, 1] > o[1] - .06)[0]
        r = np.array([np.average(mr[back], weights=np.exp(-((((ma[back] - b + np.pi) % (2 * np.pi)) - np.pi) / .30) ** 2) + 1e-6) for b in ang])
        L = (.034 if m > 0 else .042) * np.sin(np.pi * np.clip(.12 + .80 * s, 0, 1)) ** .5 * (np.where(np.arange(n) % 2, 1.0, .72) if m < 0 else 1)
        w = .013 if m > 0 else .008
        at = lambda k, x: np.stack([np.full(n, x), o[1] + d[:, 1] * k, o[0] + d[:, 0] * k], 1)
        lean = -.020 if m < 0 else 0
        T = at(r + L, 0) + [0, 0, lean]
        X = np.concatenate([at(r - .010, w), T, at(r - .010, -w)])
        i = np.arange(n - 1)
        q = np.concatenate([np.stack([i, i + 1, n + i + 1, n + i], 1), np.stack([n + i, n + i + 1, 2 * n + i + 1, 2 * n + i], 1)])
        nn = np.cross(X[q[:, 1]] - X[q[:, 0]], X[q[:, 2]] - X[q[:, 0]])
        want = np.where(np.arange(len(q)) < n - 1, 1, -1)
        t = nn[:, 0] * want < 0
        q[t] = q[t][:, ::-1]
        fig.kit.add(move(X), head, q, PL.key("skin", np.clip(dark * 1.4 + .012, .004, .9)), "being", 1201)
        if m > 0.2:  # the long hair falls to one side
            Y = np.concatenate([T + [.004, .002, 0], at(r + .004, .030) + [.012, -.030, 0], at(r - .004, .040) + [.018, -.075, 0]])[:, :]
            keep = np.arange(2, n - 1)
            q = np.concatenate([np.stack([k * n + keep, k * n + keep + 1, (k + 1) * n + keep + 1, (k + 1) * n + keep], 1) for k in range(2)])
            nn = np.cross(Y[q[:, 1]] - Y[q[:, 0]], Y[q[:, 2]] - Y[q[:, 0]])
            t = nn[:, 0] < 0
            q[t] = q[t][:, ::-1]
            fig.kit.add(move(Y), head, np.concatenate([q, q[:, ::-1]]), PL.key("skin", np.clip(dark * 1.2 + .008, .004, .9)), "being", 1202)
