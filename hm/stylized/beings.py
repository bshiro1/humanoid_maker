"""What fantasy peoples have beyond a human, in the flat language of tier 5: colour of the skin, horns, beast ears, fins, crests, tails, wings, tusks.

    skin(ch, c)      the skin colour of the figure: pale and cool without blood, stained by the grave, the colour of scales or fur
    sclera(ch, c)    the white of the eye, dark or stained for creatures
    parts(fig)       the real parts of tier 4 (hm/fantasy/parts.py, the face plates of panels.py), reduced to a few planes, coloured flat, moved with the little body; wings are drawn new (wings.py)
    machine(fig)     robots and machine limbs: the plates of hm/fantasy/machines.py take the place of the skin

New parts of hm/fantasy need nothing here: every mesh those modules add to a scene is taken."""
from __future__ import annotations

import numpy as np

from .. import geom
from ..registry import linear
from . import few, palette as PL

SHARE = {"fantasy_hooves": 64, "fantasy_parts": 210, "fantasy_tail": 90, "fantasy_tusks": 28, "fantasy_beak": 48, "face_plate": 110, "fantasy_snakes": 640}  # triangles of a figure with 2400


def _value(ch, k):
    return float(ch.values.get("fantasy." + k, 0) or 0)


def skin(ch, c):
    if not getattr(ch, "beyond_human", False):
        return c
    v, c = ch.values, np.asarray(c, float).copy()
    kind, k = v.get("fantasy.skin", "none"), min(_value(ch, "skin_amount"), 1.0)
    if kind == "bandages" and not v.get("fantasy.skin_color"):
        c += (np.array((.31, .245, .16)) - c) * (.95 * k)
    if v.get("fantasy.skin_area") in ("legs", "limbs"):  # the body keeps the colour of the skin, see markings.skin
        kind = "none"
    if kind in ("fur", "scales", "fine_scales", "stone", "metal", "bark", "bandages") and v.get("fantasy.skin_color"):
        c += (np.array(linear(v["fantasy.skin_color"])) - c) * (.95 * k)
    own = PL.lch(c)
    if kind == "fur":  # a coat keeps its colour: black stays black, grey does not turn blue
        return np.clip(PL.rgb([own[0] * 1.02 + .01, own[1] * (.75 + .45 * float(np.clip((own[0] - .22) / .2, 0, 1)) * float(np.clip(own[1] / .03, 0, 1))), own[2]]), .004, .92)
    if kind == "none" and _value(ch, "rhino_face") > .3:  # the hide of a rhino or a hippo is grey, not sand
        return np.clip(PL.rgb([own[0] * 1.02 + .01, own[1] * .8, own[2]]), .004, .92)
    if own[0] < .70 and _value(ch, "grave") < .2 and _value(ch, "drained") < .2 and (v.get("skin.color") and (own[1] < .035 or not .2 < own[2] < 1.45) or 1.45 <= own[2] < 3.0 and own[1] > .02):  # green, blue or ash-coloured people: a clear colour, in life it is hardly more than a grey
        green = 1.45 <= own[2] < 3.0  # the eye reads a clear green as neon much sooner than any other colour
        c = PL.rgb([own[0] * 1.03 + .015, min(own[1] * (1.6 if green else 2.1) + .012, max(own[1] * (.80 if green else 1), .098 if green else .15)), max(own[2], 2.18) if green else own[2]])
    Y = float(c @ [.2126, .7152, .0722])
    d, g = min(_value(ch, "drained"), 1.0), min(_value(ch, "grave"), 1.0)
    if d > 0:
        pale = float(np.clip((Y - .10) / .25, 0, 1))
        c = (Y + (c - Y) * (1 - .66 * d)) * (1 + .34 * d * pale) * np.exp(d * np.array([-.05, .0, .06]) * pale)
    if g > 0:
        c = (Y + (c - Y) * (1 - .3 * g)) * (1 - .20 * g)
    return np.clip(c, .004, .92)


def sclera(ch, white):
    v = ch.values
    s = v.get("eyes.sclera", "natural")
    if s == "natural":
        return white
    from ..eyes import look

    c = np.array(linear(v["eyes.sclera_color"])) if s == "custom" else np.array(look.SCLERA.get(s, white), float)
    return np.clip(c * 1.15 + .02, 0, .9)  # a little lighter than life: the picture is tiny


def back(fig):
    """Countershading: crown, back and the outside of the limbs are darker than face and belly (merfolk, newt people, lizards)."""
    ch, kit = fig.ch, fig.kit
    if not getattr(ch, "beyond_human", False):
        return
    v, k = ch.values, min(_value(ch, "shading"), 1.0)
    scaly = v.get("fantasy.skin") in ("scales", "fine_scales") and _value(ch, "skin_amount") > .5
    if k < .2 and not scaly:
        return
    skin_ = np.array(fig.skin[1:], float)
    c = np.array(linear(v["fantasy.shading_color"] or v["fantasy.skin_color2"])) if v.get("fantasy.shading_color") or v.get("fantasy.skin_color2") else skin_ * [.42, .50, .56]
    dark = PL.key("skin", skin_ + (c - skin_) * (max(k, .2) * .85 if not scaly else .7))
    V, _, F = kit.arrays()
    n = geom.normalize(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]))
    m, H = V[F].mean(1), V[fig.face.rows]  # points of the head
    top = (m[:, 1] > H[:, 1].min()) & (np.abs(m[:, 0]) < 1.2 * np.abs(H[:, 0]).max())
    behind = m[:, 2] < .45 * H[:, 2].max() + .55 * H[:, 2].min()
    uv = np.concatenate(kit.uv)
    for i in np.nonzero(np.isnan(uv[:, 0, 0]) & np.where(top, behind & (n[:, 2] < .35), (n[:, 2] < -.30) | (n[:, 1] > .62)))[0]:
        if kit.key[i] == fig.skin:
            kit.key[i] = dark


def face(cv, fig, P, shade):
    from . import markings

    _face(cv, fig, P, shade)
    markings.face(cv, fig, P, shade)


def _face(cv, fig, P, shade):
    """Beasts: the pale lower half of the face and the dark leather of the nose. Called by facepaint.face before anything else is painted"""
    ch = fig.ch
    if ch.values.get("fantasy.skin") != "fur" or _value(ch, "skin_amount") < .5:
        return
    from ..fantasy import creature, fur

    pale, own, dark = fur.shades(ch)
    tip, cheek = P("c_tip"), P("k2")
    kind = fur.kind(ch)
    if kind == "bird":
        return
    if kind == "ape":  # the bare face in its frame of hair
        lip = P("c_sub")
        r = np.hypot(cv.x / (1.04 * abs(cheek[0])), (cv.y - .55 * tip[1] - .45 * lip[1] - .012) / .052)
        k = np.clip((1 - r) / .10 + .5, 0, 1)
        bare = np.array(linear(ch.values["skin.color"] or "#5a463a"), float)
        cv.mix(PL.ramp(PL.mood(np.clip(bare, .004, .9), fig.pic.mood, "skin"), PL.steps(np.clip(shade, 0, 1), fig.pic.tones), "skin").astype(np.float32), k)
        return
    if kind == "horse":  # a dark velvet muzzle
        pale = own * .35 + dark * .3
    elif kind == "bear":
        pale = own * .72 + pale * .28
    elif kind == "pig":
        pale = own * .84 + pale * .06
    elif kind in ("goat", "deer", "mouse"):  # long jaws show the border as a white bandage
        if creature.padded(ch.values) > .3:
            cv.mix(np.array([.022, .019, .019]) if kind != "mouse" else np.array([.36, .17, .15]), cv.blob(tip[0], tip[1] - .001, .0105, .0085, 3))
        return
    line = np.interp(np.abs(cv.x), [0, .012, abs(cheek[0]), 2.0 * abs(cheek[0])], [tip[1] + .001, tip[1] - .002, cheek[1] - .004, cheek[1] + .006])
    k = np.clip((line - cv.y) / .006 + .5, 0, 1)
    k = k * k * (3 - 2 * k)
    s = np.clip(shade, 0, 1)
    cv.mix(PL.ramp(PL.mood(np.clip(pale, .004, .9), fig.pic.mood, "skin"), PL.steps(s, fig.pic.tones), "skin").astype(np.float32), k)
    if creature.padded(ch.values) > .3:
        cv.mix(np.array([.022, .019, .019]) if kind not in ("mouse", "rabbit") else np.array([.36, .17, .15]), cv.blob(tip[0], tip[1] - .001, .0105, .0085, 3))


def nose(fig):
    """The leather of a beast's nose as a small form of its own; a bull has a broad one with open nostrils at its corners"""
    ch, F = fig.ch, fig.face
    v = ch.values
    from ..fantasy import creature

    SIZE = {"bull_face": (.0370, .0200, .010), "muzzle": (.0110, .0085, .008), "fox_face": (.0085, .0068, .007), "cat_face": (.0092, .0062, .005), "bear_face": (.0135, .0105, .008), "deer_face": (.0120, .0090, .008), "mouse_face": (.0062, .0050, .005), "rabbit_face": (.0070, .0050, .004), "pig_face": (.0215, .0185, .009)}
    kinds = {n: float(v.get("fantasy." + n, 0) or 0) for n in SIZE}
    kind = max(kinds, key=kinds.get)
    if kinds[kind] < .5 or fig.budget < 700 or kind != "pig_face" and (creature.padded(v) < .3 or v.get("fantasy.skin") != "fur"):
        return
    w, h, d = SIZE[kind]
    P = lambda n: F.P[F.row[n]]
    tip = P("c_tip")
    front = max(tip[2], P("c_sub")[2]) if kind == "bull_face" else tip[2]
    c = np.array([0, tip[1] - (.30 if kind != "bull_face" else .55) * h, front])
    # seen from the front: broad above, narrower below
    ring = np.array([[.55, 1.0], [1.0, .45], [.80, -.45], [.28, -1.0], [-.28, -1.0], [-.80, -.45], [-1.0, .45], [-.55, 1.0]]) if kind != "bull_face" else np.array([[.62, 1.0], [1.0, .50], [1.0, -.45], [.62, -1.0], [-.62, -1.0], [-1.0, -.45], [-1.0, .50], [-.62, 1.0]])
    A = np.stack([ring[:, 0] * w * 1.12, ring[:, 1] * h * 1.12, np.full(8, -d) - .25 * np.abs(ring[:, 0]) * w], 1)
    B = np.stack([ring[:, 0] * w * .82, ring[:, 1] * h * .78, np.full(8, .0032) - .22 * np.abs(ring[:, 0]) * w], 1)
    f = [[i, (i + 1) % 8, 8 + (i + 1) % 8, 8 + i] for i in range(8)] + [[8, 9, 10, 11], [8, 11, 12, 15], [12, 13, 14, 15]]
    V = c + np.concatenate([A, B])
    q = np.asarray(f)
    n = np.cross(V[q[:, 1]] - V[q[:, 0]], V[q[:, 2]] - V[q[:, 0]])
    t = (n * (V[q].mean(1) - V.mean(0))).sum(1) < 0
    q[t] = q[t][:, ::-1]
    dark = PL.key("leather", {"bull_face": (.085, .060, .055), "mouse_face": (.42, .20, .18), "rabbit_face": (.36, .17, .15), "pig_face": tuple(np.array(fig.skin[1:], float) * [.86, .66, .62])}.get(kind, (.030, .026, .026)))
    head = fig.bone("head")
    fig.kit.add(fig.move.head(V), head, q, dark, "being", 1100)
    hole = PL.key("flat", (.010, .008, .009))
    for k in (1, -1):  # nostrils
        x, y, r = (.60, -.02, (.30, .44)) if kind == "bull_face" else (.46, -.10, (.20, .24))
        a = np.radians(np.array([0, 72, 144, 216, 288]))
        X = np.stack([k * (x + r[0] * np.cos(a)) * w, (y + r[1] * np.sin(a)) * h, np.full(5, .0040)], 1)
        X[:, 2] -= .22 * np.abs(X[:, 0])
        g = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]])
        fig.kit.add(fig.move.head(c + X), head, g if k > 0 else g[:, ::-1], hole, "being", 1101)


def beak(fig):
    """A bird's beak in a few clear planes. The sculpted one loses its hook and its line when it is reduced"""
    from ..fantasy import beak as B

    v = fig.ch.values
    style = v.get("beak.style", "none")
    if style == "none":
        return
    d = B.STYLES[style]
    O, k = B._frame(fig.ch)
    k *= 1.12  # bold enough to be read from across a room
    n = 7 if fig.budget >= 1500 else 5
    s, C, a = B._ridge(d, n)
    down = np.stack([-np.sin(a), -np.cos(a)], 1)
    if d.get("spoon"):
        thick, wide = d["H"] * (1 - s) ** .85 + .25, d["W"] * (1 + .22 * s ** 1.5) * np.where(s > .99, .45, 1)
    else:
        thick, wide = d["H"] * np.maximum(1 - s ** 1.55, .05), d["W"] * np.maximum(1 - s ** 1.7, .035) ** .85
    ridge, shoulder, rim = .46 if d.get("spoon") else .16, .30, .93
    put = lambda x, P: np.stack([x, P[:, 1], P[:, 0]], -1) * .01 * k + O + np.array([0, d["H"] * .40 - .75, -1.35]) * .01 * k
    own, cere = np.array(linear(v.get("beak.color") or d["color"]), float), d["cere"]
    if style == "eagle" and not v.get("beak.color"):  # what everybody knows an eagle by
        own = np.array(linear("#d19a2c"), float)
    tip = np.array(linear(d["tip"]), float) if not v.get("beak.color") else own * .22
    horn, dark = PL.key("leather", np.clip(own * 1.15 + .010, 0, .9)), PL.key("leather", np.clip(tip + .010, 0, .9))
    root = PL.key("leather", np.clip(np.array(linear(cere), float) * (1.2 if style != "eagle" else .82) + .012, 0, .9)) if cere else horn
    head = fig.bone("head")

    def add(rings, keys, part):
        m, N = rings.shape[1], len(rings)
        V = rings.reshape(-1, 3)
        i, j = (q.ravel() for q in np.meshgrid(np.arange(N - 1), np.arange(m), indexing="ij"))
        f = np.stack([i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j], 1)
        c = rings.mean(1)
        out = (np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 3]] - V[f[:, 0]]) * (V[f].mean(1) - .5 * (c[i] + c[i + 1]))).sum(1)
        if out.sum() < 0:
            f = f[:, ::-1]
        fig.kit.add(fig.move.head(fig.hair_space(V)), head, f, [keys[q] for q in i], "being", part)

    up = [put(x * wide, C + down * (thick * y)[:, None]) for x, y in ((-ridge, 0), (ridge, 0), (.80, shoulder), (rim, 1.0), (-rim, 1.0), (-.80, shoulder))]
    mid = .5 * (s[1:] + s[:-1])
    late = .60 if d["turn"] > 60 else .74
    add(np.stack(up, 1), [root if q < .20 else dark if q > late else horn for q in mid], 1110)
    e = n - 2 if d["turn"] > 60 else n - 1  # the lower one ends behind the tip
    q = np.linspace(0, 1, e)
    edge = C[:e] + down[:e] * (thick[:e] * 1.02 + .06)[:, None]
    w2, t2 = wide[:e] * .86 * np.maximum(1 - q ** 3.0, .12) ** .6, d["D"] * np.maximum(1 - q ** 1.8, .06)
    low = [put(x * w2, edge + down[:e] * (t2 * y)[:, None]) for x, y in ((-1, 0), (1, 0), (.55, 1.0), (-.55, 1.0))]
    add(np.stack(low, 1), [root if x < .15 else horn for x in .5 * (q[1:] + q[:-1])], 1111)


def earless(ch):
    return _value(ch, "no_ears") > .5


def _halves(F):
    """Quads -> triangles; a quad that repeats its last corner is one triangle."""
    return np.concatenate([F[:, :3], F[:, [0, 2, 3]]]) if F.shape[1] == 4 else F


def _colours(scene, m):
    """Average colour of every triangle of a mesh (linear), and how much of it is there (cut-out pictures)."""
    n = len(_halves(m.F))
    mat = scene.materials[m.materials[0]]
    uv = m.uv[_halves(m.uvF)] if m.uv is not None and m.uvF is not None else np.zeros((n, 3, 2))
    t = mat.maps.get("base_color")
    if t is None:
        return np.tile(np.asarray(mat.base_color[:3], float), (n, 1)), np.ones(n)
    a = np.asarray(scene.textures[t].data)
    w = np.array([[.6, .2, .2], [.2, .6, .2], [.2, .2, .6], [1 / 3] * 3])
    p = np.einsum("sk,fkd->fsd", w, uv)
    y, x = np.clip(((1 - p[..., 1]) * a.shape[0]).astype(int), 0, a.shape[0] - 1), np.clip((p[..., 0] * a.shape[1]).astype(int), 0, a.shape[1] - 1)
    q = a[y, x].astype(float) / 255
    there = q[..., 3].mean(1) if q.shape[-1] == 4 else np.ones(n)
    return PL.to_linear(q[..., :3]).mean(1), there


def _meshes(ch):
    """The parts as tier 4 builds them, in a scene that nobody sees."""
    from ..fantasy import panels, parts as P
    from ..scene import Scene

    sc = Scene("parts", 4, ch.skeleton())
    P.apply(ch, sc, 4, {"fantasy_pixels": 256})
    from ..fantasy import hooves, snakes

    hooves.apply(ch, sc, 4, {})
    if snakes.wanted(ch.values):
        snakes.apply(ch, sc, 4, {"texture_size": 256, "few": True})
    if panels.head_style(ch) not in ("none", "access"):
        panels.apply(ch, sc, 4, {})
        sc.meshes = [m for m in sc.meshes if m.name != "face_plate_screws"]
    return sc


# ---------------------------------------------------------------- machines
def _drop(fig, gone):
    """Takes faces out of the figure; the points stay, nothing refers to them any more"""
    kit, gone = fig.kit, np.asarray(gone, bool)
    keep, o = ~gone, 0
    new = np.cumsum(keep) - 1
    kit.cells = {int(new[f]): c for f, c in kit.cells.items() if keep[f]}
    fig.region = np.concatenate([fig.region, np.full(len(gone) - len(fig.region), "")])[keep]
    for i, F in enumerate(kit.F):
        k = keep[o:o + len(F)]
        o += len(F)
        kit.F[i], kit.hard[i], kit.uv[i], kit.lift[i] = F[k], kit.hard[i][k], kit.uv[i][k], kit.lift[i][k]
    kit.key, kit.part = [x for x, k in zip(kit.key, keep) if k], [x for x, k in zip(kit.part, keep) if k]


def _plates(fig, k, bits, colours, total):
    """Pieces of a machine as flat planes: those of one colour on one bone become one shape, every shape gets triangles after its size"""
    from ..fantasy import machines as M

    head, jaw = fig.bone("head"), M._hinge
    groups, eyes = {}, []
    far = fig.budget < 1000  # a crowd: closed simple bodies, one colour each
    for q in bits:
        mat = str(np.asarray(q["mat"]).ravel()[0]).replace("_edge", "")
        if q["host"] is not None or mat not in colours:
            continue
        f = _halves(np.asarray(q["F"]))
        V = np.asarray(q["V"], float)
        area = np.linalg.norm(np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]]), axis=1).sum() / 2
        bone = max(q["W"], key=lambda w: float(np.sum(w[1])))[0]
        if mat == "mech_light" and bone == "head":
            eyes.append(V)
        if mat in ("mech_light", "mech_lens") or area < (1.6e-2 if far else 2.2e-3) or far and mat == "mech_visor":
            continue
        groups.setdefault((bone, mat, q["tag"] == "jaw"), []).append((V, f, np.stack([np.asarray(x, np.float32) for _, x in q["W"]], 1), [z for z, _ in q["W"]], area))
    if far:
        for g in {g[0] for g in groups}:
            own = sorted((x for x in groups if x[0] == g and not x[2]), key=lambda x: -sum(p[4] for p in groups[x]) * (1 if x[1] in ("mech_main", "mech_second") else .5))
            for x in own[1:]:
                groups[own[0]] += groups.pop(x)
    size = {g: sum(x[4] for x in p) ** .5 * (1.5 if g[0] in ("head", "neck") else 1.0) for g, p in groups.items()}
    whole, shown = sum(size.values()), []
    for g, p in sorted(groups.items(), key=lambda x: str(x[0])):
        want = max(int(total * size[g] / whole), 8)
        n, V, f, W = 0, [], [], []
        for v, t, w, names, _ in p:
            full = np.zeros((len(v), len(fig.bones)), np.float32)
            for j, z in enumerate(names):
                full[:, fig.bones.index(z)] += w[:, j]
            V.append(v), f.append(t + n), W.append(full / np.maximum(full.sum(1, keepdims=True), 1e-6))
            n += len(v)
        V, f, W = np.concatenate(V), np.concatenate(f), np.concatenate(W)
        first, inv = few.weld(V, 2e-4)
        f = inv[f]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        V, W = V[first], W[first]
        if far or g[0] == "head" and g[1] == "mech_rubber" or g[1] == "mech_main" and g[0].endswith(("_elbow", "_knee", "_leg")):  # one closed body: nobody looks through the gaps between the plates
            from scipy.spatial import ConvexHull

            h = ConvexHull(V)
            f = h.simplices.astype(np.int64)
            a, b, c = V[f[:, 0]], V[f[:, 1]], V[f[:, 2]]
            turn = (np.cross(b - a, c - a) * h.equations[:, :3]).sum(1) < 0
            f[turn] = f[turn][:, ::-1]
        P, t = few.simplify(V, f, want, border=.4)[:2] if len(f) > want else (V, f)
        if not len(t):
            continue
        u, t = np.unique(t, return_inverse=True)
        P, t = P[u], t.reshape(-1, 3)
        from scipy.spatial import cKDTree

        W = W[cKDTree(V).query(P)[1]]
        put = lambda x: np.where(W[:, head:head + 1] > .5, fig.move.head(x), fig.move(x, W))
        X, mor = put(P), {}
        if g[2]:
            mor = {s: put(P + d) - X for s, d in jaw(k, P).items() if s == "jawOpen"}
        fig.kit.add(X, W, t, PL.key("leather", colours[g[1]]), "machine", 96, None, mor)
        if g[0] == "head":
            shown.append(P)
    # the eyes: a dark lens and a light in it, flat on whatever is in front
    a = np.radians(np.arange(8) * 45 + 22.5)
    ring = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    if far and eyes and shown:  # a dark band and two lights are read as a face from across a square
        E, S = np.concatenate(eyes), np.concatenate(shown)
        z = max(E[:, 2].max(), S[:, 2].max()) + .001
        x, y = np.ptp(E[:, 0]) / 2 + .014, E[:, 1].mean()
        fig.kit.add(fig.move.head(np.array([[-x, y - .021, z], [x, y - .021, z], [x, y + .021, z], [-x, y + .021, z]])), head, [[0, 1, 2, 3]], PL.key("flat", colours["mech_visor"]), "machine", 94)
        shown.append(np.array([[q, y, z] for q in np.linspace(-x, x, 9)]))
    for E in eyes if shown else []:
        c, r = .5 * (E.min(0) + E.max(0)), float(np.ptp(E[:, :2], axis=0).max()) / 2
        if r < .003:
            continue
        S = np.concatenate(shown)
        near = np.linalg.norm(S[:, :2] - c[:2], axis=1) < (.05 if far else .042)
        z = max(E[:, 2].max(), S[near, 2].max() if near.any() else -1) + .002
        for q, (size_, key, up) in enumerate(((max(2.4 * r, .017), PL.key("flat", colours["mech_lens"]), 0), (max(1.15 * r, .008), PL.key("flat", colours["mech_light"]), .4))):
            if far and q == 0:
                continue
            P = np.array([c[0], c[1], z + .0025 * q]) + ring * size_
            fig.kit.add(fig.move.head(P), head, [[0, 1, 2, 3], [0, 3, 4, 7], [4, 5, 6, 7]], key, "machine", 95 + 4 * q, lift=up)


def machine(fig):
    """A robot keeps nothing of the person but his bones and his clothes; a cyborg loses the arm or the leg"""
    from ..fantasy import machines as M

    ch, v = fig.ch, fig.ch.values
    style, want = M.kind(ch), M.limbs(ch) if getattr(ch, "beyond_human", False) else []
    if style == "none" and not want:
        return False
    V, W, F = fig.kit.arrays()
    part, mid = np.array(fig.kit.part), V[F].mean(1)
    cloth = np.isin(part, ("cloth", "rim", "thing"))
    worn = fig.dress.things or [g for g in fig.dress.cloth if g.slot not in ("underwear_bottom", "underwear_top")]
    whole = style != "none"
    rng = ch.rng("machine", "paint" if whole else "limbs")
    if whole:
        c = M.PAINTS[style][int(rng.integers(len(M.PAINTS[style])))]
        c, glow = (v["cyber.color"] or c[0], *c[1:]), {"worker": (1.0, .80, .50), "scout": (.80, .92, 1.0), "veteran": (1.0, .62, .28)}.get(style, (.5, .8, 1.0))
        if float(v.get("eyes.glow") or 0) > 0 and v.get("eyes.glow_color"):  # "a robot with blue eyes"
            glow = tuple(np.clip(np.array(linear(v["eyes.glow_color"])) * 1.15 + .06, 0, 1))
        k = M.build(ch, 4)
        if style == "skeleton":
            from ..fantasy import bones

            bones.bite(k)
        gone = np.ones(len(F), bool) if not worn else ~cloth
        bits, total = k.bits, .80 * fig.budget
    else:
        c, glow = (v["cyber.color"] or v["face_plate.color"] or "#5b5e62", "#2b2d30", "#7a2f22"), (.10, 1.0, .30)
        k = M.arms_and_legs(ch, 4)[0]
        main = W[F[:, 0]].copy()
        main += W[F[:, 1]] + W[F[:, 2]]
        at = np.array(fig.bones)[main.argmax(1)]
        names = {"arm": ("elbow", "hand", "arm"), "hand": ("hand",), "leg": ("knee", "foot", "toe", "leg")}
        gone = np.zeros(len(F), bool)
        for what, sd in want:
            gone |= np.array([n.startswith(sd) and any(x in n for x in names[what]) for n in at]) & ~cloth
        bits, total = k.bits, .16 * fig.budget * len(want)
    if worn and cloth.any():  # what clothes cover is not built
        from scipy.spatial import cKDTree

        tree = cKDTree(mid)
        B = []
        for q in bits:
            P = np.asarray(q["V"], float)
            w = np.zeros((1, len(fig.bones)), np.float32)
            w[0, fig.bones.index(max(q["W"], key=lambda z: float(np.sum(z[1])))[0])] = 1
            x = fig.move(P.mean(0)[None], w)
            if q["tag"] in ("", "jaw", "neck") or not cloth[tree.query(x, k=5)[1][0]].mean() > .5:
                B.append(q)
        bits = B
    _drop(fig, gone)
    colours = {"mech_main": linear(c[0]), "mech_second": linear(c[1]), "mech_stripe": linear(c[2]), "mech_dark": (.055, .056, .060), "mech_steel": (.30, .30, .30), "mech_rubber": (.035, .035, .037), "mech_black": (.018, .018, .020), "mech_visor": (.02, .024, .03), "mech_lens": (.02, .024, .03), "mech_light": glow, "mech_status": (.10, 1.0, .30)}
    if style == "skeleton":
        bone = np.array(linear(v["skin.color"] or "#c4b08a"))
        colours |= {"bone": tuple(bone), "bone_dark": tuple(bone * [.13, .10, .08]), "tooth": tuple(np.clip(bone * [1.25, 1.25, 1.2], 0, 1))}
    if not whole and "mech_main" in colours and not v["cyber.color"]:
        colours["mech_main"] = tuple(np.clip(np.array(colours["mech_main"]), 0, 1))
    _plates(fig, k, bits, colours, total)
    return whole


def parts(fig):
    ch = fig.ch
    if not getattr(ch, "beyond_human", False) or fig.budget < 250:
        return
    v = ch.values
    if machine(fig):
        return
    from . import markings

    markings.skin(fig), markings.mane(fig)
    nose(fig)
    beak(fig)
    from ..fantasy import snakes

    if not snakes.wanted(v) and all(v.get(k, "none") in ("none", "") for k in ("horns.style", "animal_ears.style", "tail.style", "crest.style", "antenna.style", "halo.style", "grown_wings.style", "hooves.style", "fantasy.eye_housing", "face_plate.style")) and not float(v.get("teeth.tusks", 0) or 0):
        return
    from . import wings

    wings.add(fig)
    sc = _meshes(ch)
    size = float(np.clip(fig.budget / 2400, .3, 1.5))
    head = fig.bone("head")
    for m in sc.meshes:
        if m.name in ("fantasy_tail_fur", "fantasy_beak", "fantasy_eyes") or not len(m.F):  # the extra eyes of spider people are painted, see markings._more_eyes
            continue
        col, there = _colours(sc, m)
        first, inv = few.weld(np.asarray(m.V, float), 2e-4)
        f = inv[_halves(m.F)]
        ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0]) & (there > .25)
        f, col = f[ok], col[ok]
        if not len(f):
            continue
        if m.name == "fantasy_tail" and v.get("tail.style") in ("fox", "wolf"):  # the brush: the coat itself is left out here
            X = np.asarray(m.V, float)
            r = np.linalg.norm(X - X[X[:, 2].argmax()], axis=1)
            r = r / max(r.max(), 1e-6)
            m.V = X + ((.050 if v["tail.style"] == "fox" else .036) * np.sin(np.pi * np.clip(r, 0, 1) ** 1.25) ** .8)[:, None] * geom.vertex_normals(X, m.F)
        if m.name == "face_plate":  # clear of the simplified face
            y = np.asarray(m.V, float)[:, 1:2]
            m.V = np.asarray(m.V, float) + (.0035 + .0085 * np.clip((y - float(ch.shape.eye["l"][0][1]) - .035) / .02, 0, 1)) * geom.vertex_normals(np.asarray(m.V, float), m.F)
        V, W = np.asarray(m.V, float)[first], np.asarray(m.W.todense() if hasattr(m.W, "todense") else m.W, np.float32)[first]
        want = int(SHARE.get(m.name, 180) * size)
        from scipy.spatial import cKDTree

        P, g, _, _ = few.simplify(V, f, max(want, 12), border=.8) if len(f) > want else (V, f, None, None)
        u, g = np.unique(g, return_inverse=True)
        P, g = P[u], g.reshape(-1, 3)
        near = cKDTree(V).query(P)[1]
        W = W[near]
        tri = cKDTree(V[f].mean(1)).query(P[g].mean(1), k=min(4, len(f)))[1].reshape(len(g), -1)
        c = col[tri].mean(1)
        # three flat colours are enough: dark, middle, light
        y = c @ [.2126, .7152, .0722]
        o = np.searchsorted(np.quantile(y, [.34, .67]), y) if len(g) > 8 else np.zeros(len(g), int)
        keys = [None] * 3
        for i in range(3):
            if (o == i).any():
                keys[i] = PL.key("leather" if m.name != "fantasy_tail" else "skin", np.clip(c[o == i].mean(0) * 1.15 + .012, 0, .9))
        if m.name == "fantasy_tusks":  # big enough to be read from across a room
            for s in (1, -1):
                q = P[:, 0] * s > 0
                if q.any():
                    root = np.array([P[q, 0].mean(), P[q, 1].min(), P[q, 2].mean()])
                    P[q] = root + (P[q] - root) * [1.7, 1.55, 1.7]
        up = W[:, head] > .5
        X = np.empty_like(P)
        if up.any():
            X[up] = fig.move.head(fig.hair_space(P[up]))
        if (~up).any():
            X[~up] = fig.move(P[~up], W[~up])
        x = V[f]
        thin = abs(np.einsum("fi,fi->f", x[:, 0], np.cross(x[:, 1], x[:, 2])).sum()) / 6 < 2e-6 and m.name.startswith("fantasy_w")
        fig.kit.add(X, W, g, [keys[i] for i in o], "being", 97)
        if thin:
            fig.kit.add(X, W, g[:, ::-1], [keys[i] for i in o], "being", 98)
