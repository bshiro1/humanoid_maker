"""Clothes, shoes and accessories.

`apply` picks the clothes (wear.py), fits them to the body from the skin outwards (fit.py), paints them (paint.py) and adds one mesh per
garment. Tier 1 keeps every region as its own material with the scanned weave tiled at full sharpness; the lower tiers get one material per
garment with everything baked in."""
from __future__ import annotations

import copy

import numpy as np

from .. import geom, model
from ..scene import Material, Mesh

SIZE = {1: 4096, 2: 2048, 3: 1024, 4: 512, 5: 256}  # texture of a garment of about a square metre or more
GAP = {3: .002, 4: .005}  # coarse triangles need a little air above the skin
SINK = {1: .001, 2: .0025, 3: .005, 4: .009}  # metres that covered skin and cloth give way inwards
LIFT = {2: .0006}  # metres that a layer must stay above the covered parts of the ones below it; tiers 3 and 4: coarse.py


def texture_size(item, tier, opts):
    k = float(opts.get("cloth_scale", 1.0)) * min(1.0, opts["texture_size"] / {1: 8192, 2: 4096, 3: 2048, 4: 1024}.get(tier, 512) if opts.get("texture_size") else 1.0)
    want = SIZE.get(tier, 256) * k * np.clip(item.metres / .9, .12, 1)
    return int(np.clip(2 ** round(np.log2(max(want, 1))), 64, 4096))


def apply(ch, scene, tier, opts):
    from . import fit, wear
    from .. import drape

    worn = wear.chosen(ch)
    if not worn:
        return
    placed, thick, hidden, deep = clothed(ch, worn)
    if tier > 1 and any(fit.skirt(p.item) for p in placed) and not drape.lowered(ch):
        legs, parts = ch.cached("in_skirts", lambda: fit.in_skirts(ch, placed), [(p.item.id, p.layer, float(np.abs(p.V).sum())) for p in placed])
        hidden = hidden | legs
        for p, m in zip(placed, parts):
            if m is not None and m.any():  # placed are copies, the kept ones stay as they are
                p.hidden = m if p.hidden is None else p.hidden | m
    _, _, N = fit.felt(ch)
    scene.thick = thick
    scene.hidden = hidden if scene.hidden is None else scene.hidden | hidden
    if tier in SINK:
        scene.sink = (-N * fit.depth(deep, SINK[tier])[:, None]).astype(np.float32)
    below, laid = [], {}
    if tier in GAP:
        from . import coarse

        laid = coarse.stack(ch, tier, placed, GAP[tier], SINK[tier])
    for p in placed:
        if p.hidden is not None and p.hidden[np.unique(p.item.F)].all():
            continue  # nobody can see it
        add(ch, scene, tier, opts, p, below, laid.get(id(p)))
    if tier == 1 and opts.get("fuzz", True):
        from . import fuzz

        fuzz.apply(ch, scene, placed, opts)


def clothed(ch, worn=None):
    """Everything worn, sitting on the body: garments (fit.Placed), thickness of the cloth on every skin vertex, hidden skin, and how far it may give way."""
    from . import fit, wear
    from .. import drape

    worn = wear.chosen(ch) if worn is None else worn
    opens = any(fit.skirt(it) for it, _ in worn) and drape.lowered(ch)

    def make():
        placed = fit.dress(ch, worn)
        V, _, N = fit.felt(ch)
        thick = fit.thickness(ch, placed)
        if opens:  # the tail of the coat will not lie on the thigh the way it hangs in front of it now
            foot = float(V[:, 1].min())
            low = V[:, 1] < foot + .60 * (float(V[:, 1].max()) - foot)
            thick = np.where(low, np.minimum(thick, fit.thickness(ch, [p for p in placed if not fit.skirt(p.item)]) + .004), thick).astype(np.float32)
        return placed, thick, *fit.cover(placed, V, N, opens)

    shape = lambda st: {k: v for k, v in st.items() if k in ("fit", "layer", "gap", "slot")}
    placed, *rest = ch.cached("clothed", make, opens, float(np.abs(fit.felt(ch)[0]).sum()), [(it.id, it.info.get("without"), it.info.get("see_through"), shape(st)) for it, st in worn])
    now, out = list(worn), []
    for p in placed:  # where it sits is kept, but its colour, pattern, dirt and holes are those of today: another person of api.change may share this
        i = next((i for i, (it, st) in enumerate(now) if it.id == p.item.id and shape(st) == shape(p.options)), None)
        q = copy.copy(p)
        if i is not None:
            q.options = dict(now.pop(i)[1])
        out.append(q)
    return out, *rest


def add(ch, scene, tier, opts, p, below=(), laid=None):
    """One garment as a mesh. laid: its points and faces from coarse.py, else below: [(garment, surface of its covered part, normals)] of what lies under it; it adds itself."""
    from .. import tiers
    from . import fit, paint, strings

    it, st = p.item, p.options
    slot = st.get("slot", it.slot)
    name = f"{slot}_{it.id}"
    if laid is not None:
        X, F, uvF, region = laid
        return _mesh(ch, scene, tier, opts, p, name, X, F, uvF, region) if len(F) else None
    F, uvF, region = it.lod(tier)
    X = p.V
    if p.sink is not None and it.moves == "cloth" and tier in SINK and it.slot != "armor":
        X = X - fit.outward(p, fit.felt(ch)[2]) * fit.depth(p.sink, SINK[tier])[:, None]
    if tier in LIFT and it.moves == "cloth" and len(F):
        from . import coarse

        o = fit.outward(p, fit.felt(ch)[2])
        X0 = X = coarse.fold_in(it, X, o, tier)
        lo, hi = X.min(0) - .02, X.max(0) + .02
        for q, S, N in below:
            if q.layer < p.layer and np.all(S.V.max(0) > lo) and np.all(S.V.min(0) < hi):
                X = coarse.lift(X, F, o, S, N, None, LIFT[tier], ridges=True)
        if it.slot == "back" and isinstance(below, list):
            X = coarse.over_hanging(ch, p, X, F, o, below, LIFT[tier])
        X = coarse._most(X0, X, .03)
        inside, own = coarse.sheets(p, o)
        if (own is not o or np.abs(X - X0).max() > 5e-4) and .1 < inside[np.unique(F)].mean() < .6:  # the lining of a cape over armour, or in its pleats
            X = coarse.over_lining(X0, X, F, own, inside, .0015 if it.slot != "armor" else .0005, coarse.folds(it)[0])
        X = strings.over(it, fit.line(it, coarse.whole(it, X0, X, F), F, own, .0012), F, o)
        if p.sink is not None:
            T = F[(p.sink[:, 0] > .3)[F].all(1)]
            if len(T) > 20 and isinstance(below, list):
                below.append((p, geom.Surface(X, T), o))
    if p.hidden is not None:
        k = ~p.hidden[F].all(1)
        if tier > 1 and it.slot == "armor":  # big faces of a plate that would come through the cape
            k &= ~(p.hidden[F].any(1) & (p.sink[:, 0] > 0)[F].all(1))
        F, uvF, region = F[k], uvF[k], region[k]
    _mesh(ch, scene, tier, opts, p, name, X, F, uvF, region)


def _mesh(ch, scene, tier, opts, p, name, X, F, uvF, region):
    from .. import tiers
    from . import paint

    from . import sleeves

    it, st = p.item, p.options
    slot = st.get("slot", it.slot)
    v, f, uv, uvf, keep = tiers.compact_mesh(X.astype(np.float32), F, *it.room(tier, F, uvF))
    if tier > 1 and (f"normal{tier}" not in it.info.get("maps", {}) or it.info.get("crisp")):  # a relief made for the light version of a sewn garment has it in itself, tools/outfit_relief.py made its own with split edges
        v, f, keep = crisp(v, f, keep)
    size = texture_size(it, tier, opts)
    fine = tier == 1
    key = (it.id, size, fine, tier, {k: v_ for k, v_ in st.items() if k not in ("fit", "layer", "slot")})
    maps = ch.cached(("cloth", slot, it.id), lambda: paint.paint(it.painted(tier), st | {"fine": fine, "tier": tier}, size), key)
    tex = {s: scene.add_texture(f"{name}_{s}", a, "srgb" if s == "base_color" else "data") for s, a in maps.items()}
    strips, light = glowing(it, maps["base_color"]) if any(r.get("glow") for r in it.regions) else ([], {})
    if strips:
        tex["emission"] = scene.add_texture(f"{name}_emission", light.pop("picture"), "srgb")
    mats, fmat = [], None
    if fine:
        ids = np.unique(region)
        for r in ids:
            on = int(r) in strips
            m = close_up(scene, it, st, int(r), f"{name}_{it.regions[min(int(r), len(it.regions) - 1)]['name']}", tex if on else {k: t for k, t in tex.items() if k != "emission"})
            m.params.update(light if on else {})
            mats.append(scene.add_material(m))
        if len(ids) > 1:
            fmat = np.searchsorted(ids, region).astype(np.int32)
        else:
            mats = mats[0]
    else:
        cloth, _ = paint.region_cloth(it, 0, st)
        mats = scene.add_material(Material(name, cloth["shader"], (1.0, 1.0, 1.0), 1.0, 0.0, 1.0, dict(tex), {k: cloth[k] for k in ("sheen", "sheen_roughness", "specular", "coat", "coat_roughness") if k in cloth} | clear_glass(it) | light))
    thick = float(it.info.get("thickness", paint.region_cloth(it, 0, st)[0].get("thickness", .001)))
    m = Mesh(name, "garment" if it.moves == "cloth" else "accessory", v, f, uv, uvf, mats, fmat=fmat, meta={"layer": p.layer, "item": it.id, "slot": slot, "label": it.info.get("label", it.id), "two_sided": True, "thickness": thick if it.moves == "cloth" and not it.info.get("shell") else 0.0,
             "render_subdiv": int(it.info.get("subdiv", 1 if len(f) < 40000 else 0)) if tier <= 2 else 0, "licence": it.info.get("licence", ""), "author": it.info.get("author", "")})
    if it.id in sleeves.WIDE:
        m.meta["wide_sleeves"] = True
    b = model.base()
    if it.moves == "rigid":
        import scipy.sparse as sp

        j = b.deform_names.index(it.info.get("bone", "head"))
        m.W = sp.csr_matrix((np.ones(len(v), np.float32), (np.arange(len(v)), np.full(len(v), j))), shape=(len(v), len(b.deform_names)))
    else:
        T = p.T[keep]
        face = np.asarray(T[:, np.nonzero(b.V[:, 1] > 1.42)[0]].sum(1)).ravel().max() > .05
        plates = it.mesh.get("plate") is not None
        tiers.follow(m, T, morphs=bool(face and not plates and opts.get("morphs", True)))
        if plates:
            fit.stiffen(m, it, keep)
    scene.add_mesh(m)
    if tier in (2, 3, 4) and opts.get("pile", True):
        from . import pile

        pile.grow(ch, scene, tier, p, m, np.asarray(region), np.asarray(keep), opts)
    if it.info.get("hair"):
        scene.meta["headwear"] = {"mesh": name, "mode": it.info["hair"]} | ({"tie": True} if it.info.get("tie") else {})


def crisp(V, F, keep):
    """The two sides of a lapel or a hem get points of their own where they meet. With few triangles a normal in between points into the cloth, and the edge is drawn with black dashes. keep: ids of the points, goes along."""
    d1, d2 = V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]]
    n = np.cross(d1, d2)
    area = np.linalg.norm(n, axis=1)
    n = n / np.maximum(area, 1e-12)[:, None]
    c, at = F.ravel(), np.repeat(np.arange(len(F)), 4)
    N = np.stack([np.bincount(c, n[at, k] * area[at], len(V)) for k in range(3)], 1)
    ok = area[at] > 1e-9
    torn = np.zeros(len(V), bool)
    torn[c[ok & (np.einsum("nd,nd->n", n[at], geom.normalize(N)[c]) < .17)]] = True
    if not torn.any():
        return V, F, keep
    o = np.argsort(area[at], kind="stable")
    big = np.zeros(len(V), np.int64)
    big[c[o]] = at[o]  # the largest face of every point is written last
    other = torn[c] & (np.einsum("nd,nd->n", n[at], n[big[c]]) <= 0)
    ids = np.unique(c[other])
    new = np.full(len(V), -1)
    new[ids] = len(V) + np.arange(len(ids))
    F = np.where(other, new[c], c).reshape(F.shape).astype(F.dtype)
    return np.concatenate([V, V[ids]]), F, np.concatenate([keep, keep[ids]])


def glowing(it, base):
    """Light strips: numbers of the regions that shine, and their picture (the painted colour, black elsewhere) with colour and strength."""
    from . import paint

    on = [i for i, r in enumerate(it.regions) if r.get("glow")]
    m = np.isin(paint.sheet(it, base.shape[0]).region, on)[..., None]
    return on, {"picture": np.where(m, base[..., :3], 0).astype(np.uint8), "emission_color": (1.0, 1.0, 1.0), "emission_strength": max(float(it.regions[i]["glow"]) for i in on)}


def clear_glass(it):
    return {"transmission": .95, "ior": 1.5} if it.regions[0].get("fabric") == "glass" else {}


def close_up(scene, it, st, r, name, tex):
    """Material of one region for tier 1: painted colour and folds from the garment's own maps, weave from the tiling scan."""
    from . import fabric, paint

    cloth, reg = paint.region_cloth(it, r, st)
    P = {k: cloth[k] for k in ("sheen", "sheen_roughness", "specular", "coat", "coat_roughness", "anisotropic") if k in cloth}
    P["fabric"] = cloth["id"]
    if cloth.get("lining"):
        P["lined"] = True
    T = fabric.scan(cloth["id"])
    if T is not None:
        for s, (img, space) in T.items():
            n = f"fabric_{cloth['id']}_{s}"
            if n not in scene.textures:
                scene.add_texture(n, img, space)
            P[f"tile_{s}"] = n
        h, w = T["normal"][0].shape[:2]
        k = it.metres / cloth["size"]
        aspect = 1.0 if abs(h / w - 1) < .06 else h / w
        P["tile_repeat"] = [k, k / aspect]
        P["tile_mean"] = [float(x) for x in fabric.mean_color(cloth["id"])]
        P["tile_amount"] = 1.0 if it.picture("color") is None or st.get("fabric") else .75
    return Material(name, cloth["shader"], (1.0, 1.0, 1.0), 1.0, 0.0, 1.0, dict(tex), P | clear_glass(it))
