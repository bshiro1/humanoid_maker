"""Eyes for game engines (tiers 2 to 5): the iris of iris.py baked onto a light eyeball with ordinary textures.

Tier 2 has a flat iris at the depth where the cornea makes it appear, a clear shell above it for the highlight, a soft lid shadow and
a tear line. Tier 3 has one eyeball with the cornea bulge, the shadow and the tear line. Tier 4 is one eyeball under 200 triangles."""
from __future__ import annotations

import cv2
import numba as nb
import numpy as np

from .. import model
from ..scene import Material, Mesh
from . import ball, colour, iris, lids, pupil, sclera

TAU = 2 * np.pi
F = np.float32
SHARE = .5  # of the texture radius that the cornea gets
VEIL = .36  # opacity of the highlight shell: the iris picture is brightened to make up for it


@nb.njit(cache=True, fastmath=True, parallel=True)
def _bake(pol, nrm, white, al, out_line, root, share, pupc, veil, lid, spot, col, nor):
    """Composes the eyeball picture. pol, nrm: polar iris; white, al: shell colour and opacity; out_line: pupil radius per direction."""
    H = col.shape[0]
    ph, pw = pol.shape[:2]
    n = len(out_line)
    half = H / 2
    kh = nor.shape[0]
    for j in nb.prange(H):
        y0 = (half - j - .5) / half
        for i in range(H):
            x0 = (i + .5 - half) / half
            f = np.hypot(x0, y0)
            a = al[j, i]
            r, g, b = white[j, i, 0], white[j, i, 1], white[j, i, 2]
            s = f * sclera.LIMBUS / share if f < share else sclera.LIMBUS + (f - share) / (.955 - share) * (sclera.SEEN - sclera.LIMBUS)
            nx = ny = 0.0
            if a < .998 and f < share * 1.4:
                m = sclera.BALL * np.sin(s / sclera.BALL)
                th = np.arctan2(y0, x0) / TAU
                th -= np.floor(th)
                q = th * n
                k = int(q) % n
                ro = out_line[k] + (out_line[(k + 1) % n] - out_line[k]) * (q - np.floor(q))
                t = iris.RP + (m - ro) / max(root - ro, .2) * (iris.RI - iris.RP)
                v = (iris.R1 - min(max(t, iris.R0), iris.R1 - .01)) / (iris.R1 - iris.R0) * ph - .5
                u = (1 - th) * pw - .5
                u0, v0 = int(np.floor(u)), min(max(int(np.floor(v)), 0), ph - 2)
                fu, fv = u - u0, min(max(v - v0, 0.0), 1.0)
                ua, ub = u0 % pw, (u0 + 1) % pw
                w0, w1, w2, w3 = (1 - fu) * (1 - fv), fu * (1 - fv), (1 - fu) * fv, fu * fv
                ir = pol[v0, ua, 0] * w0 + pol[v0, ub, 0] * w1 + pol[v0 + 1, ua, 0] * w2 + pol[v0 + 1, ub, 0] * w3
                ig = pol[v0, ua, 1] * w0 + pol[v0, ub, 1] * w1 + pol[v0 + 1, ua, 1] * w2 + pol[v0 + 1, ub, 1] * w3
                ib = pol[v0, ua, 2] * w0 + pol[v0, ub, 2] * w1 + pol[v0 + 1, ua, 2] * w2 + pol[v0 + 1, ub, 2] * w3
                px = sclera.LIMBUS / share / half
                hole = min(max((ro + .02 - m) / max(.10, 1.6 * px) + .5, 0.0), 1.0)
                ir, ig, ib = ir + (pupc[0] - ir) * hole, ig + (pupc[1] - ig) * hole, ib + (pupc[2] - ib) * hole
                r, g, b = ir + (r - ir) * a, ig + (g - ig) * a, ib + (b - ib) * a
                tx = (nrm[v0, ua, 0] * w0 + nrm[v0, ub, 0] * w1 + nrm[v0 + 1, ua, 0] * w2 + nrm[v0 + 1, ub, 0] * w3) / 127.5 - 1
                ty = (nrm[v0, ua, 1] * w0 + nrm[v0, ub, 1] * w1 + nrm[v0 + 1, ua, 1] * w2 + nrm[v0 + 1, ub, 1] * w3) / 127.5 - 1
                c_, s_ = np.cos(th * TAU), np.sin(th * TAU)
                k_ = (1 - a) * (1 - hole)
                nx, ny = (tx * s_ + ty * c_) * k_, (-tx * c_ + ty * s_) * k_
            y = y0 / max(f, 1e-6) * s
            x = x0 / max(f, 1e-6) * s
            if lid > 0:  # the lid shadow, painted on
                d = min(max((y + .4) / 6.5, 0.0), 1.0)
                e = 1 - lid * (.62 * d * d * (3 - 2 * d) + .22 * min(max((abs(x) - 6.0) / 9.0, 0.0), 1.0))
                r, g, b = r * e, g * e, b * e * (1 - .03 * lid)
            if veil > 0:
                d = min(max((7.0 - s) / 1.4, 0.0), 1.0)
                e = 1 / (1 - veil * d * d * (3 - 2 * d))
                r, g, b = r * e, g * e, b * e
            if spot != 0:
                d = np.hypot((x - spot * 1.55) * 1.15, y - 1.9)
                e = min(max((1.02 - d) / .28, 0.0), 1.0) * .92
                d = np.hypot(x + spot * 1.7, y + 2.3)
                e = max(e, .22 * min(max((1.5 - d) / 1.2, 0.0), 1.0))
                r, g, b = r + (.95 - r) * e, g + (.96 - g) * e, b + (.97 - b) * e
            col[j, i, 0], col[j, i, 1], col[j, i, 2] = r, g, b
            if kh == H:
                z = np.sqrt(max(1 - nx * nx - ny * ny, .05))
                nor[j, i, 0], nor[j, i, 1], nor[j, i, 2] = 127.5 + 127.5 * nx + .5, 127.5 + 127.5 * ny + .5, 127.5 + 127.5 * z + .5


def _white_small(c, a, size):
    if c.shape[0] == size:
        return c, a
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA), cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA)


def pictures(ch, q, tier, size, polar, white_and_edge, spot):
    """(colour sRGB, normal map or None, light or None) for one eye."""
    ps = {2: 2048, 3: 1024, 4: 1024}.get(tier, 512)
    rgb, light, st = polar(ch, q, ps)
    art = q["artificial"] not in ("none", "glass")
    nrm = iris.normal_map(st, (1.6 if tier == 2 else .28) * (1 if not art else .6), .85 if tier == 2 else .35)
    c, a = white_and_edge(ch, q, max(size, 1024), SHARE)
    c, a = _white_small(c, a, size)
    th = np.arange(720) / 720 * TAU
    line = pupil.outline(q["shape"], q["pupil"], th).astype(F) if q["shape"] != "none" else np.full(720, .02, F)
    dark = np.maximum(q["pupil_colour"], .0008)
    pc = dark + (np.array([.42, .40, .34]) - dark) * q["cataract"] ** .8
    col, nor = np.empty((size, size, 3), F), np.empty((size, size, 3) if tier <= 3 else (1, 1, 3), np.uint8)
    lid = ch["eyes.lid_shadow"] * (0.0 if tier <= 3 else 1.0)
    root = q["root"] + .35 * (tier >= 2)
    _bake(rgb, nrm, c, a, line, root, SHARE, pc.astype(np.float64), VEIL if tier == 2 else 0.0, lid, spot, col, nor)
    if tier > 3:
        n = max(size // 16, 4)
        col[-n:, :n] = (.40, .175, .135) if q["flesh"] == "human" else (.018, .014, .013)  # colour of the wet lid edge, see `build`
    glow = None
    if light is not None or q["glow"]:
        lo, dummy = np.zeros((size, size, 3), F), np.empty((1, 1, 3), np.uint8)
        part = q["glow_part"]
        if light is None:
            rr = (iris.R1 - (np.arange(rgb.shape[0]) + .5) / rgb.shape[0] * (iris.R1 - iris.R0))[:, None]
            g = np.exp(-((rr - 5.35) / .30) ** 2) if part == "ring" else np.clip((rgb.mean(-1) / max(float(rgb.mean()), 1e-3)) ** 1.3, 0, 2.4) * .42 if part in ("iris", "all") else np.zeros((rgb.shape[0], 1))
            light = (g[..., None] * q["glow_colour"] * np.ones((*rgb.shape[:2], 1))).astype(F)
        base = np.zeros((size, size, 3), F) + (np.asarray(q["glow_colour"], F) * .35 if part == "all" and q["glow"] else 0)
        pg = np.asarray(q["glow_colour"], float) * (1.0 if part in ("pupil", "all") and q["glow"] else 0.0)
        _bake(np.ascontiguousarray(light, F), nrm, base, a, line, root, SHARE, pg, 0.0, 0.0, 0.0, lo, dummy)
        glow = colour.to_srgb8(lo)
    return colour.to_srgb8(col), nor if tier <= 3 else None, glow


# ---------------------------------------------------------------- geometry
def eyeball(name, role, c, r, side, material, tier, pupil_mm, root_mm):
    """Closed eyeball. Rings sit on the pupil edge and the rim of the iris, so the pupil can be animated (see `pupil_morphs`)."""
    s0, sl = pupil_mm, sclera.LIMBUS
    if tier == 2:
        s = [s0 * .55, s0, s0 + (sl - s0) * .3, s0 + (sl - s0) * .65, sl - .35, sl, sl + .5, 7.6, 9, 11, 13.2, 15.8, 19, 22, 26, 32, 39]
        segs = 48
    elif tier == 3:
        s, segs = [s0 * .6, s0, s0 + (sl - s0) * .5, sl, 8, 11, 14.5, 18.5, 24, 34], 24
    else:
        s, segs = [s0, s0 + (sl - s0) * .5, sl, 9.4, 14.5, 23], 13
    ang = np.array(s) / sclera.BALL
    D, F_, a, phi = ball.dome(ang, segs)
    rad = ball.surface_radius(a, r, 0.0 if tier == 2 else 1.0)
    P = D * rad[:, None]
    if tier == 4:
        P *= 1 + .7 * (1 / np.cos(np.pi / segs) - 1)  # so that the flat faces do not shrink away from the lids
    if tier == 2:  # the iris is flat and slightly hollow, at the depth where it appears through the cornea
        m = a * sclera.BALL <= sl + 1e-6
        rim = (r + ball.GROW) * np.cos(sl / sclera.BALL)
        g = np.hypot(P[m, 0], P[m, 1])
        P[m, 2] = rim - .00022 * np.clip(1 - g / g.max(), 0, 1) ** .7
    V, Fv = ball.place(P, F_, c, side)
    m = Mesh(name, role, V, Fv, ball.front_uv(a, phi, SHARE).astype(F), Fv.copy(), material, ball.rigid(len(V), side))
    m.morphs = pupil_morphs(P, a * sclera.BALL, s0, sl, side)
    return m


def pupil_morphs(P, s, s0, edge, side):
    """Two extra shapes a game can animate: pupilWide (about 7 mm) and pupilNarrow (about 2 mm)."""
    out = {}
    for n, target in (("pupilWide", min(3.5, edge - 1.4)), ("pupilNarrow", 1.0)):
        k = np.where(s <= s0, target / s0, 1 + (target - s0) * (edge - s) / np.maximum((edge - s0) * s, 1e-6))
        i = np.nonzero((s > 1e-6) & (s < edge - 1e-6))[0]
        d = P[i] * [1, 1, 0] * (k[i, None] - 1)
        out[n] = (i.astype(np.int32), (d * [side, 1, 1]).astype(F))
    return out


def cornea(name, role, c, r, side, material):
    a = np.array([.09, .18, .27, .35, .415, .47, .54])
    m, ang, phi = ball.shell(name, role, c, r + 2.5e-5, side, material, SHARE, a, 40, back=False)
    f = .5 * ang / a[-1]
    m.uv = np.stack([.5 + f * np.cos(phi), .5 + f * np.sin(phi)], 1).astype(F)
    return m


def cornea_alpha(size=128):
    x = (np.arange(size) + .5) / size * 2 - 1
    s = np.hypot(*np.meshgrid(x, x)) * .54 * sclera.BALL
    t = np.clip((7.0 - s) / 1.4, 0, 1)
    return (VEIL * t * t * (3 - 2 * t) * 255 + .5).astype(np.uint8)[..., None]


def iris_matt(rough, size=256):
    """Roughness of the eyeball of tier 2: wet white, matt iris. The iris lies in the water behind the cornea, the shell above it does the shining;
    with one roughness for both, the relief of the iris glitters."""
    x = (np.arange(size) + .5) / size * 2 - 1
    f = np.hypot(*np.meshgrid(x, x)) / SHARE
    t = np.clip((1.04 - f) / .10, 0, 1)
    return ((rough + (max(.62, rough) - rough) * t * t * (3 - 2 * t)) * 255 + .5).astype(np.uint8)[..., None]


def shadow(L, name, side, material, per=1, rows=4):
    """A dark see-through band behind the lids: the shadow of lid and lashes, which game light usually misses."""
    n = int(lids.COLS * per)
    k = np.arange(n) / per
    low = lids.lid_part(k)
    rim = L.at(k, np.zeros(n)) @ L.V
    o = rim - L.at(k, np.full(n, 1.2)) @ L.V
    for _ in range(4):
        o = .5 * o + .25 * (np.roll(o, 1, 0) + np.roll(o, -1, 0))
    gap = np.linalg.norm(rim - rim[(n - np.arange(n)) % n], axis=1)  # height of the opening here
    reach = np.minimum((4.6 - 2.7 * low) * 1e-3, .62 * gap + .5e-3)
    M = L.on_ball(rim, 0.0)
    t = np.linspace(-.12, 1, rows)
    X = np.stack([L.on_ball(L.along(M, o, reach * q), (.10 + .75 * max(q, 0)) * 1e-3) for q in t], 1)
    W = L.tie(X.reshape(-1, 3), np.repeat(k, rows))
    return lids._strip(name, "tear_l" if side > 0 else "tear_r", X, W, material, True, side)


def shadow_alpha(amount, w=64, h=32):
    """u runs around the opening (0-.5 upper lid, .5-1 lower lid), v from the lid inward."""
    k = (np.arange(w) + .5) / w * lids.COLS
    low = lids.lid_part(k)[None]
    v = (1 - (np.arange(h) + .5) / h)[:, None]
    end = np.exp(-(np.minimum(k, 40 - k) / 3.0) ** 2) + np.exp(-((k - 20) / 3.0) ** 2)
    a = np.clip(1 - v, 0, 1) ** 1.7 * (.95 - .50 * low + .10 * end[None]) * amount
    return (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)[..., None]


def build(ch, scene, tier, qs, opts, size, polar, white_and_edge, wet):
    paint = tier >= 3 and ch["eyes.baked_highlight"]
    shared = qs[0]["shared"] and not paint and abs(qs[0]["pupil"] - qs[1]["pupil"]) < 1e-6
    for q in qs:
        s, side = q["side"], q["sign"]
        c, r = ch.shape.eye[s]
        key = "eye" if shared else f"eye_{s}"
        q = dict(q, seed="l")  # one picture of the white serves both eyes, mirrored
        if key not in scene.materials:
            col, nor, glow = ch.cached(f"eyes.rt.{tier}.{size}.{key}", lambda: pictures(ch, q, tier, size, polar, white_and_edge, (side * -1.0) if paint else 0.0), {k: str(v) for k, v in q.items()}, ch["eyes.lid_shadow"], paint,
                                       [ch["eyes." + k] for k in ("crypts", "furrows", "waves", "iris_detail", "nodules", "pattern_seed")], ch.face_seed)
            maps = {"base_color": scene.add_texture(key + "_color", col)}
            if nor is not None:
                maps["normal"] = scene.add_texture(key + "_normal", nor if tier == 2 else cv2.resize(nor, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), "data")
            P = {"mode": "ball", "ior": 1.45}
            rough = {2: .24, 3: .09, 4: .10}.get(tier, .2) + .4 * q["dull"] - .04 * (q["wet"] - .5)
            if tier == 2:
                maps["roughness"] = scene.add_texture("eye_roughness", iris_matt(rough), "data")
            if glow is not None:
                maps["emission"] = scene.add_texture(key + "_light", glow)
                P |= {"emission_color": (1, 1, 1), "emission_strength": 4.0 if q["artificial"] not in ("none", "glass") else 1.7 * q["glow"]}
            scene.add_material(Material(key, "eye", (.62, .57, .52), rough, maps=maps, params=P))
        scene.add_mesh(eyeball(f"eye_{s}", f"eye_{s}", c, r, side, key, tier, q["pupil"] if q["shape"] == "round" else 1.9, q["root"]))
        if tier > 3:  # the edge of the lid, so that the coarse lids never show a gap beside the eyeball
            m = lids.film(lids.Lids(ch, s, smooth=False), f"eye_rim_{s}", side, key, .75, .0, .5, 2)
            m.uv = (.03 + (m.uv - m.uv.mean(0)) * .001).astype(F)  # the pink corner of the picture
            lids.settle(ch, m, 2, s, opts.get("posed", True))
            scene.add_mesh(m)
            continue
        if tier == 2 and q["dull"] < .95:
            if "cornea" not in scene.materials:
                # ior: a cornea reflects 2.5 % and the shell shows only VEIL of what it reflects
                scene.add_material(Material("cornea", "cornea", (.004, .004, .004), .045 + .25 * q["dull"], alpha=VEIL, maps={"alpha": scene.add_texture("cornea_alpha", cornea_alpha(), "data")}, params={"ior": 1.72, "transmission_hint": 1.0}))
            scene.add_mesh(cornea(f"cornea_{s}", f"cornea_{s}", c, r, side, "cornea"))
        wet(ch, scene, tier, q, opts)
        if ch["eyes.lid_shadow"] > 0:
            if "eye_shadow" not in scene.materials:
                scene.add_material(Material("eye_shadow", "eye_shadow", (.022, .009, .007), 1.0, alpha=.5, maps={"alpha": scene.add_texture("eye_shadow_alpha", shadow_alpha(ch["eyes.lid_shadow"]), "data")}, params={"specular": 0.0}))
            m = shadow(lids.Lids(ch, s, smooth=False), f"eye_shadow_{s}", side, "eye_shadow", 1 if tier == 2 else .5, 5 if tier == 2 else 3)
            m.meta["layer"] = "occlusion"
            scene.add_mesh(m)
