"""Nails, hands and feet.

    skin_delta(ch)      what hands and feet need on top of the scanned body: knuckles, tendons, finger pads, nail beds with their folds,
                        toes. Character._shape adds it to the skin points.
    apply(ch, scene, tier, opts)   nail plates with polish and art, and at tiers 1 and 2 real separate toes

plate.py shape, polish.py paint, feet.py toes, relief.py the skin around the nails.
"""
from __future__ import annotations

import functools

import numpy as np

from .. import model
from ..scene import Material, Mesh
from . import details, extras, feet, plate, polish, relief

PIXELS = {1: 512, 2: 256, 3: 128, 4: 64, 5: 32}  # picture of one finger nail; toe nails get half


@functools.lru_cache(maxsize=1)
def _deltas():
    z = np.load(model.base().dir / "toes.npz")
    return {k: z[k] for k in z.files}


def template(sex):
    """The template body with these hands and feet: what nails and toes were fitted on. sex 0 female .. 1 male."""
    d = _deltas()
    return (model.base().V + d["female"] * np.float32(1 - sex) + d["male"] * np.float32(sex)).astype(np.float32)


def skin_delta(ch):
    """(nv, 3) metres to add to the skin points of a character."""
    d = _deltas()
    ch.hands_done = True
    out = d["female"] * np.float32(1 - ch.sex) + d["male"] * np.float32(ch.sex)
    if "old" in d and ch.aging > 0:
        out = out + d["old"] * np.float32(ch.aging * ch.values.get("body.age_effect", 1))
    return out


def worn_points(ch):
    """(nv, 3) float64: the skin as shoes and socks feel it. The base mesh has one dent per gap between the toes and one per nail; leather
    and knitwear bridge them, so shoes are fitted to this smooth foot, or they come out dented like the toes."""
    V = ch.shape.V.astype(np.float64)
    ids, C = _bridge(round(float(ch.sex), 1))
    V[ids] += C
    return V


@functools.lru_cache(maxsize=11)
def _bridge(sex):
    """Skin points of the feet and the way from the real skin to the smooth foot around it."""
    import scipy.sparse as sp

    from .. import geom

    b, d = model.base(), _deltas()
    F = b.F[b.faces_of("body")]
    F = F[(b.V[F][:, :, 1] < .14).all(1)]
    ids, i = np.unique(F, return_inverse=True)
    F = i.reshape(F.shape)
    A = geom.adjacency(len(ids), F).tocsr()
    A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    D = (d["female"][ids] * (1 - sex) + d["male"][ids] * sex).astype(np.float64)
    N = geom.vertex_normals(b.V[ids].astype(np.float64), F)
    for _ in range(6):
        N = geom.normalize(N + A @ N)
    h = np.einsum("nd,nd->n", D, N)
    t = D - h[:, None] * N
    e, q = h.copy(), t.copy()
    for _ in range(26):  # stretched over the toes like a sock: valleys fill up, tops stay
        e = np.maximum(A @ e, h)
        q = .5 * q + .5 * (A @ q)
    for _ in range(4):
        e = np.maximum(A @ e, h - .0003)
    z, y = b.V[ids, 2], b.V[ids, 1]
    on = plate.smooth(.035, .070, z) * plate.smooth(.13, .10, y)
    return ids, (((e - h)[:, None] * N + q - t) * on[:, None])


def body_points(ch):
    """The skin points with hands and feet, also when Character._shape does not add them yet."""
    V = ch.shape.V
    return V if getattr(ch, "hands_done", False) else (V + ch.cached("nails_delta", lambda: _quiet(ch), ch.sex, ch.age)).astype(np.float32)


def _quiet(ch):
    d = skin_delta(ch)
    ch.hands_done = False
    return d


# ---------------------------------------------------------------- controls -> one Look per nail
def looks(ch, nails):
    v = ch.values
    skin = (.02, .011, (1, 1, 1))
    try:
        from ..skin import paint

        skin = paint.tone(ch)
    except ImportError:
        pass
    r = ch.rng("nails")
    every = [d for d in polish.ART + ("galaxy", "plain")]
    r.shuffle(every)
    out = []
    for n in nails:
        g = "toenails" if n.toe else "nails"
        same = n.toe and v["toenails.same"]
        c = "nails" if same else g
        L = polish.Look(v[c + ".color"], v[c + ".color2"], v[c + ".finish"], v[c + ".design"], v[c + ".chipped"], v[c + ".gel"], v[g + ".condition"], v[g + ".condition_amount"],
                        float(np.clip(ch.aging, 0, 1)), ch.sex, skin)
        k = n.index % 5
        if L.design == "accent":  # ring finger in the second colour
            L.design = "plain"
            if k == (3 if not n.toe else 0):
                L.color = L.color2 or "#d8b46a"
                L.finish = "glitter" if L.finish != "glitter" else "chrome"
                L.color2 = ""
        elif L.design == "all_different":
            L.design = every[k]
        if L.design == "gems" and k not in (0, 3) and not n.toe:
            L.design = "plain"
        out.append(L)
    return out


def shape_nails(ch, nails):
    """Length and form of every free edge."""
    v = ch.values
    for n in nails:
        g = "toenails" if n.toe else "nails"
        r = ch.rng("nail shape", n.name)
        L, shape = float(v[g + ".length"]), v[g + ".shape"]
        natural = shape == "auto"
        if natural:
            shape = "squoval" if n.toe or (ch.sex > .5 and n.index % 5 in (0,)) else "round"
        if L <= 0:
            L = (.4 if n.toe else 1.35 - .65 * ch.sex) * float(1 + .18 * r.uniform(-1, 1))
            if not natural and not n.toe and shape in ("almond", "coffin", "stiletto"):
                L = 9.0
            elif not natural and not n.toe and shape in ("oval", "squoval", "square"):
                L = 2.4
        elif not n.toe:
            L *= (.92, .97, 1.03, 1.0, .86)[n.index]
        else:
            L *= (1.0, .8, .75, .7, .6)[n.index - 5]
        n.length, n.shape = L, shape
        n.thick = (.42 + .10 * ch.sex + .25 * float(np.clip(ch.aging, 0, 1))) * (1.5 if n.index == 5 else 1.0) + (.22 if L > 6 else 0) + .25 * float(v[g + ".gel"])
        bumps = []  # (mm, how many bends along the edge)
        cond, amt = v[g + ".condition"], v[g + ".condition_amount"]
        if shape == "bitten":
            n.length = -1.0 - 1.1 * r.random()
            bumps.append((.38, 8))
        elif natural and L < 3:
            bumps.append((.035 + .05 * ch.sex, 4))
        if cond in ("brittle", "dirty"):
            bumps.append((amt * (.42 if cond == "brittle" else .18) * min(1.0, .4 + L / 4), 11))
        n.rag = _edge([(np.linspace(0, 1, k), r.normal(0, a, k)) for a, k in bumps]) if bumps else None
    return nails


def _edge(parts):
    """A gently wavy line through random heights."""
    from scipy.interpolate import PchipInterpolator

    f = [PchipInterpolator(x, y - y.mean()) for x, y in parts]
    return lambda q: sum(g(np.clip(q, 0, 1)) for g in f)


def make(ch):
    """All twenty nails on this body, with their final form."""
    return shape_nails(ch, plate.nails(body_points(ch), template(ch.sex), ch.sex))


# ---------------------------------------------------------------- the atlas: five columns of finger nails, below them the toes at half size
def cell(n, px):
    """Left, bottom, size of a nail's picture in pixels from the bottom left, and the atlas size."""
    W, H = 5 * px, 2 * px + (px // 2) * 1
    if n.toe:
        return (n.index - 5 + (0 if n.side > 0 else 5)) * (px // 2), 0, px // 2, (W, H)
    return n.index * px, px // 2 + (0 if n.side > 0 else px), px, (W, H)


def pictures(ch, nails, px):
    """base colour, orm and normal pictures plus shine (clear coat) of all nails."""
    from ..softrender import srgb

    _, _, _, (W, H) = cell(nails[0], px)
    col, orm = np.full((H, W, 3), 200, np.uint8), np.full((H, W, 3), (255, 110, 0), np.uint8)
    nor, coat = np.full((H, W, 3), (128, 128, 255), np.uint8), np.zeros((H, W), np.uint8)
    for n, L in zip(nails, looks(ch, nails)):
        x, y, z, _ = cell(n, px)
        S = polish.paint(n, L, ch.rng("nail", n.name), z)
        r = slice(H - y - z, H - y), slice(x, x + z)
        q = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)[::-1]
        col[r] = q(srgb(S.C))
        orm[r] = np.stack([np.full_like(q(S.R), 255), q(S.R), q(S.M)], -1)
        nor[r] = polish.normal(S)[::-1]
        coat[r] = q(S.K)
    return col, orm, nor, coat


def _merge(parts, name, material, meta):
    """One mesh from (V, F, uv, uvF, bind) pieces."""
    import scipy.sparse as sp

    P, F, U, UF, B, k, u = [], [], [], [], [], 0, 0
    for p, f, uv, uf, b in parts:
        P.append(p), F.append(f + k), U.append(uv), UF.append(uf + u), B.append(b)
        k, u = k + len(p), u + len(uv)
    m = Mesh(name, "body", np.concatenate(P).astype(np.float32), np.concatenate(F).astype(np.int32), np.concatenate(U).astype(np.float32), np.concatenate(UF).astype(np.int32), material, None, {}, meta=meta | {"part": "nails"})
    m.bind = sp.vstack(B).tocsr()  # role "body" plus this: gloves and shoes hide nails like skin
    m.W = (m.bind @ model.base().weights).tocsr()
    return m


def _rest_on(scene, nails, claws):
    """Coarse bodies are a little thicker or thinner than the real one and have flat faces: shift and tilt each nail as a whole until it
    lies on the skin that is really there."""
    from .. import geom

    body = next((m for m in scene.meshes if m.role == "body" and m.meta.get("lod")), None)
    if body is None:
        return None
    S = geom.Surface(body.V, body.F)
    for n, claw in zip(nails, claws):
        s, y = np.meshgrid(np.linspace(-.85, .85, 7), np.linspace(n.p[4] + .4, n.bed_end + .3, 7))
        x, h = n.place(s, y)
        P = n.world(x, y, h).reshape(-1, 3).astype(np.float64)
        up = n.frame[3] / np.linalg.norm(n.frame[3])
        t, tri = S.raycast(P + up * .006, np.tile(-up, (len(P), 1)), tmax=.014)
        ok = tri >= 0
        if ok.sum() < 12:
            continue
        gap = .006 - t[ok]  # metres the skin stands above the nail here
        xc, yc = float(x.mean()), float(y.mean())
        A = np.stack([np.ones(ok.sum()), x.ravel()[ok] - xc, y.ravel()[ok] - yc], 1)
        q = np.linalg.solve(A.T @ A + np.diag([0, 30.0, 30.0]), A.T @ gap)
        if claw:  # it keeps the direction of its toe, however round the coarse tip is
            q[1:] = q[1:].clip(-2e-4, 2e-4)
        lift = q[0] + np.quantile(gap - A @ q, .93) + .00012
        n.frame = n.frame.copy()
        n.frame[0] += up * (lift - q[1] * xc - q[2] * yc)
        n.frame[1] += up * q[1]
        n.frame[2] += up * q[2]
    return S


def _above(S, n, P, F):
    """Flat faces of a coarse nail cut through the skin's flat faces: lift the whole nail until its skin side is free."""
    if S is None:
        return P
    up = n.frame[3] / np.linalg.norm(n.frame[3])
    u = np.linspace(.03, .97, 7)
    a, c = (q.ravel() for q in np.meshgrid(u, u))
    w = np.stack([(1 - a) * (1 - c), a * (1 - c), a * c, (1 - a) * c])  # 49 points on every face
    Q = np.einsum("kp,fkd->fpd", w, P[F].astype(np.float64)).reshape(-1, 3)
    t, tri = S.raycast(Q + up * .004, np.tile(-up, (len(Q), 1)), tmax=.0045)
    if not (tri >= 0).any():
        return P
    need = .004 - t[tri >= 0]
    return (P + up * float(np.clip(need.max() + .0001, 0, .0016))).astype(np.float32)


def _horn(ch, scene, group, px):
    """Material of the claws."""
    from ..registry import linear

    v = ch.values
    name = "claws" if group == "nails" else "toe_claws"
    dirt = v[group + ".condition_amount"] if v[group + ".condition"] == "dirty" else .15
    C, R, H = ch.cached(f"{name}{px}", lambda: extras.horn(px, linear(v[group + ".claw_color"] or "#3a302b"), ch.rng(name), dirt), v[group + ".claw_color"], dirt)
    from ..softrender import srgb

    q = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)[::-1]
    mat = Material(name, "nail", (.05, .04, .03), .4, params={"sss_weight": .15, "coat": .12, "coat_roughness": .2})
    mat.maps["base_color"] = scene.add_texture(name + "_color", q(srgb(C)))
    mat.maps["orm"] = scene.add_texture(name + "_orm", np.stack([np.full_like(q(R), 255), q(R), np.zeros_like(q(R))], -1), "data")
    gx, gy = np.gradient(H, axis=1) * px / 26, np.gradient(H, axis=0) * px / 30
    k = 1 / np.sqrt(gx * gx + gy * gy + 1)
    mat.maps["normal"] = scene.add_texture(name + "_normal", ((np.stack([-gx * k, -gy * k, k], -1)[::-1] * .5 + .5) * 255 + .5).astype(np.uint8), "data")
    return scene.add_material(mat)


def apply(ch, scene, tier, opts):
    if tier >= 5:
        return
    if not getattr(ch, "hands_done", False):  # the core does not add the hands yet: do it on the meshes that are there
        d = body_points(ch) - ch.shape.V
        for m in scene.meshes:
            if m.role == "body" and m.bind is not None:
                m.V = (m.V + m.bind @ d).astype(np.float32)
    v = ch.values
    toes = feet.sew(ch, scene, body_points(ch), tier) if tier <= 2 and opts.get("toes", True) else {}
    if toes:
        feet.pictures(ch, scene, toes)
    elif tier >= 3:
        feet.shade_gaps(ch, scene, tier)
    details.paint(ch, scene, tier, toes)
    nails = make(ch)
    details.toe_creases(ch, scene, [n for n in nails if n.toe], body_points(ch), tier, toes)
    px = int(opts.get("nail_pixels", PIXELS[tier]))
    dirty = lambda g: v[g + ".condition_amount"] if v[g + ".condition"] == "dirty" else 0.0
    for toe in (False, True):
        relief.around(ch, scene, [n for n in nails if n.toe == toe], body_points(ch), tier, dirty("toenails" if toe else "nails"), toes if toe else {})
    horned = {g: v[g + ".claws"] > .01 for g in ("nails", "toenails")}
    group = lambda n: "toenails" if n.toe else "nails"
    ground = _rest_on(scene, nails, [horned[group(n)] for n in nails]) if tier >= 3 else None

    # claws
    for g in horned:
        if horned[g]:
            parts, size, floor = [], float(v[g + ".claws"]), float(ch.shape.V[:, 1].min()) + .0005
            for i, n in enumerate(k for k in nails if group(k) == g):
                curve, long = 1.0, size
                low = lambda: n.toe and min(extras.claw(n, t, long, curve)[0][:, 1].min() for t in {3, tier}) < floor
                while curve > -.75 and low():  # a claw on a toe bends until it touches the ground, not through it
                    curve -= .1
                while long > .03 and low():
                    long *= .85
                p, f, uv, uf = extras.claw(n, tier, long, curve)
                parts.append((p, f, uv + np.array([(i * .37) % 1, 0], np.float32), uf, plate.bones(n, len(p))))
            scene.add_mesh(_merge(parts, "claws" if g == "nails" else "toe_claws", _horn(ch, scene, g, max(px, 64)), {}))

    # nails
    keys = {k: x for k, x in v.items() if k.startswith(("nails.", "toenails.", "skin.tone", "skin.undertone", "skin.redness", "skin.color", "identity."))}
    col, orm, nor, coat = ch.cached(f"nail_pictures{px}", lambda: pictures(ch, nails, px), keys, ch.face_seed)
    parts = []
    for n in nails:
        if horned[group(n)]:
            continue
        if tier == 4 and n.toe:  # too small for triangles: a coloured patch on the skin
            relief.patch(ch, scene, n, body_points(ch), _mean_color(col, n, px))
            continue
        p, f, uv, _ = plate.mesh(n, tier)
        p = _above(ground, n, p, f)
        x, y, z, (W, H) = cell(n, px)
        parts.append((p, f, np.stack([(x + uv[:, 0] * z) / W, (y + uv[:, 1] * z) / H], 1), f, plate.bones(n, len(p))))
    if not parts:
        return
    scene.add_mesh(_merge(parts, "nails", "nails", {"two_sided": tier >= 3}))
    mat = Material("nails", "nail", (.62, .40, .33), .35)
    mat.maps["base_color"] = scene.add_texture("nails_color", col)
    mat.maps["orm"] = scene.add_texture("nails_orm", orm, "data")
    mat.maps["normal"] = scene.add_texture("nails_normal", nor, "data")
    if tier <= 2:
        mat.maps["coat"] = scene.add_texture("nails_coat", coat, "data")
        mat.params.update(coat=float(coat.mean() / 255), coat_roughness=.05)
    scene.add_material(mat)

    # rhinestones
    if tier <= 2:
        parts = []
        for n, L in zip(nails, looks(ch, nails)):
            if L.design == "gems" and not horned[group(n)]:
                p, f = extras.stones(n, tier, ch.rng("stones", n.name))
                parts.append((p, f, np.full((1, 2), .5, np.float32), np.zeros_like(f), plate.bones(n, len(p))))
        if parts:
            from ..registry import linear

            c = v["nails.color2"]
            m = scene.add_mesh(_merge(parts, "nail_gems", "nail_gems", {"flat": True}))
            scene.add_material(Material("nail_gems", "nail_gem", tuple(np.clip(np.array(linear(c)) * .8 + .15, 0, 1)) if c else (.90, .92, .97), .04, .9))


def _mean_color(col, n, px):
    x, y, z, (W, H) = cell(n, px)
    return col[H - y - z:H - y, x:x + z][z // 4:z * 3 // 4, z // 4:z * 3 // 4].reshape(-1, 3).mean(0)
