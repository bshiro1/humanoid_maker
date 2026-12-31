"""Light versions of garments that are tied with a rope or a ribbon: python tools/outfit_ropes.py [ids]

A rope is made of three real strands (tools/sew/robes.py). In the light versions these strands took two thirds of all triangles of a robe, and tier 4 had no rope at all. Here tier 2
keeps every second bend of the strands, tiers 3 and 4 get one plain tube around all three with the twist in the relief picture, and the cloth gets the triangles back.

The loose ends of sashes and ribbons are thin boxes. Reduced to a few triangles their two sides cut through each other; tiers 3 and 4 get a plain strip of cloth instead."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hm import bake, geom, lod  # noqa: E402
from hm.outfit import library, strings  # noqa: E402

ROPED = ("robe_hooded", "chiton_long", "tunic_antique")
RIBBONS = ("robe_wizard", "hanfu", "hanbok", "bathrobe", "dress_wrap", "gi_jacket", "tabard", "wrap_hide")
SIDES = 6
FULL = {2: 20000, 3: 4500, 4: 1400}
PITCH = .036


class Tube:
    """A piece of the mesh that is a regular tube: n places along it, `sides` points around, two caps"""

    def __init__(self, V, F, uvF, uv, first, sides):
        self.first, self.sides, self.n = first, sides, (F.max() - first - 1) // sides
        body = F[:, 2] != F[:, 3]
        at = F[body][:, 0] - first
        order = np.argsort(at)
        self.ids = first + np.arange(self.n * sides).reshape(self.n, sides)
        self.P = V[self.ids]
        q = uv[uvF[body][order]].reshape(self.n - 1, sides, 4, 2)  # corners: here, one further round, along and round, along
        self.uv = np.zeros((self.n, sides + 1, 2))
        self.uv[:-1, :-1], self.uv[:-1, -1], self.uv[-1, :-1], self.uv[-1, -1] = q[:, :, 0], q[:, -1, 1], q[-1, :, 3], q[-1, -1, 2]

    def at(self, i, j):
        """uv at a place along and a place around, both may lie in between"""
        a, b = min(int(i), self.n - 2), min(int(j), self.sides - 1)
        f, g = i - a, j - b
        U = self.uv
        return (1 - f) * ((1 - g) * U[a, b] + g * U[a, b + 1]) + f * ((1 - g) * U[a + 1, b] + g * U[a + 1, b + 1])


def grid(ids, uv, first_uv):
    """Quads of a tube: ids (places, sides), uv (places, sides + 1, 2)"""
    n, s = ids.shape
    i, j = np.meshgrid(np.arange(n - 1), np.arange(s), indexing="ij")
    i, j = i.ravel(), j.ravel()
    F = np.stack([ids[i, j], ids[i, (j + 1) % s], ids[i + 1, (j + 1) % s], ids[i + 1, j]], 1)
    k = first_uv + np.arange(n * (s + 1)).reshape(n, s + 1)
    U, rows, corners = np.stack([k[i, j], k[i, j + 1], k[i + 1, j + 1], k[i + 1, j]], 1), [], []
    for r, f in enumerate(F):  # where two directions meet the same point: a triangle, or nothing
        c = [m for m in range(4) if f[m] != f[m - 1]]
        if len(set(f[c])) == len(c) and len(c) > 2:
            rows.append(r), corners.append(c if len(c) == 4 else c + c[-1:])
    r, c = np.array(rows)[:, None], np.array(corners)
    return F[r, c], U[r, c], uv.reshape(-1, 2)


def places(n, step):
    k = max(int(round((n - 1) / step)), 2)
    return np.unique(np.round(np.linspace(0, n - 1, k + 1)).astype(int))


def around(three, step, sides):
    """One tube around three strands, made of their outermost points: (ids, uv, place along, angle)"""
    n = three[0].n
    at = places(n, step)
    C = np.mean([t.P.mean(1) for t in three], 0)
    T = geom.normalize(np.gradient(C, axis=0))
    A = geom.normalize(np.cross(T[0], [.3, .2, 1.0]))
    frame = []
    for i in range(n):  # carried along without a twist
        A = geom.normalize(A - T[i] * (A @ T[i]))
        frame.append((A, np.cross(T[i], A)))
    ids = np.zeros((len(at), sides), int)
    for r, i in enumerate(at):
        P, I = np.concatenate([t.P[i] for t in three]) - C[i], np.concatenate([t.ids[i] for t in three])
        for j in range(sides):
            a = 2 * np.pi * j / sides
            ids[r, j] = I[np.argmax(P @ (frame[i][0] * np.cos(a) + frame[i][1] * np.sin(a)))]
    uv = np.array([[three[0].at(i, three[0].sides * j / sides) for j in range(sides + 1)] for i in at])
    return ids, uv


def _triangles(F):
    return len(F) + int((F[:, 3] != F[:, 2]).sum())


def redo(id):
    t0 = time.time()
    f = library.ITEMS / id
    z, info = dict(np.load(f / "mesh.npz")), json.loads((f / "item.json").read_text(encoding="utf8"))
    if "ropes" in info:
        return print(id, "has its rope")
    V, F, uv, uvF, reg = z["V"].astype(np.float64), z["F"], z["uv"].astype(np.float64), z["uvF"], z["region"]
    belt = [r["name"] for r in info["regions"]].index("belt")
    lab = geom.connected_components(len(V), F)[1][F[:, 0]]
    tubes = []
    for p in np.unique(lab[reg == belt]):
        k = lab == p
        first, m = int(F[k].min()), len(np.unique(F[k])) - 2
        tubes.append(Tube(V, F[k], uvF[k], uv, first, 9 if (F[k][0] - first).tolist() == [0, 1, 10, 9] else SIDES))
        assert tubes[-1].n * tubes[-1].sides == m, (id, p, m)
    ropes, solid, k = [], [], 0
    while k < len(tubes):
        if tubes[k].sides == SIDES:
            ropes.append(tubes[k:k + 3])
            k += 3
        else:
            solid.append(tubes[k])
            k += 1
    cloth = reg != belt
    inner = (z["lead"][F] != F).all(1) & cloth  # hems turned inwards
    made, new_uv = {}, [uv]
    count = lambda: sum(map(len, new_uv))
    for tier in (2, 3, 4):
        rf, ru = [], []

        def add(ids, u):
            a, b, w = grid(ids, u, count())
            rf.append(a), ru.append(b), new_uv.append(w)

        for three in ropes:
            knot = three[0].n < 24
            if tier == 2:
                for t in three:
                    i = places(t.n, 1.5 if knot else 2)
                    add(t.ids[i], t.uv[i])
            else:
                add(*around(three, {3: 2.5, 4: 4}[tier] if knot else {3: 4, 4: 8}[tier], {3: 5 if knot else 6, 4: 3 if knot else 4}[tier]))
        for t in solid:  # tassels and the knots above them
            i, j = (np.arange(t.n), np.arange(9)) if tier == 2 else (places(t.n, 2), np.arange(0, 9, 2)[:4] * 9 // 8) if tier == 4 else (places(t.n, 1.5), np.arange(0, 9, 1.5).astype(int))
            add(t.ids[np.ix_(i, j)], np.array([[t.at(a, b) for b in [*j, 9]] for a in i]))
        rf, ru = np.concatenate(rf), np.concatenate(ru)
        if tier == 4:  # its cloth is all right
            old = z["region4"] != belt
            a, b, c = z["F4"][old], z["uvF4"][old], z["region4"][old]
        else:
            k = cloth if tier == 2 else cloth & ~inner
            L = lod.simplify(V, F[k], uv, uvF[k], target=FULL[tier] - _triangles(rf), fmat=reg[k])
            a, b, c = L.vertices[L.F], L.uvs[L.uvF], reg[k][L.face_source]
        made[tier] = np.concatenate([a, rf]), np.concatenate([b, ru]), np.concatenate([c, np.full(len(rf), belt)]), len(a)
        print(f"  {id} tier {tier}: cloth {len(a)}, rope {len(rf)}, {time.time() - t0:.0f} s", flush=True)
    UV = np.concatenate(new_uv).astype(np.float32)
    # the relief of tiers 3 and 4: cloth as before from the full mesh, the rope from its twist
    high = bake.Corners(V, F[cloth & ~inner], UV, uvF[cloth & ~inner])
    for tier, size in ((3, 1024), (4, 512)):
        a, b, c, n = made[tier]
        old = np.asarray(Image.open(f / f"normal{tier}.png").convert("RGB"))
        if tier == 3:
            N, m = bake.rebase_normals(high, bake.Corners(V, a[:n], UV, b[:n]), size)
            N = bake.pad(N, m)
        else:
            N, m = old.copy(), geom.UVRaster(UV, b[:n], size).mask
        for three in ropes:  # every texel of the first strand: how far along and around the rope
            t = three[0]
            g = t.n * (t.sides + 1)
            i, j = np.meshgrid(np.arange(t.n - 1), np.arange(t.sides), indexing="ij")
            k = np.arange(g).reshape(t.n, t.sides + 1)
            q = np.stack([k[i, j], k[i, j + 1], k[i + 1, j + 1], k[i + 1, j]], -1).reshape(-1, 4)
            R = geom.UVRaster(t.uv.reshape(-1, 2), q, size)
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(t.P.mean(1), axis=0), axis=1))]
            along = R.interpolate(np.repeat(s, t.sides + 1)[:, None].astype(np.float32), q)[..., 0]
            turn = R.interpolate(np.tile(np.arange(t.sides + 1) / t.sides * 2 * np.pi, t.n)[:, None].astype(np.float32), q)[..., 0]
            r = float(np.linalg.norm(t.P[0] - t.P[0].mean(0), axis=1).mean())
            H = .55 * r * np.abs(np.cos(1.5 * (turn - 2 * np.pi * along / PITCH)))
            from tools.outfit_kit import slopes

            sl = slopes(H, info["metres"] / size, R.mask)
            v = geom.normalize(np.concatenate([-sl, np.ones(sl.shape[:2] + (1,))], -1))
            w = bake.pad(np.clip(v * 127.5 + 128.5, 0, 255).astype(np.uint8), R.mask) if R.mask.any() else None
            grow = _grown(R.mask, 3) & ~m
            N = np.where(grow[..., None], w, N).astype(np.uint8)
        Image.fromarray(N).save(f / f"normal{tier}.new.png", optimize=True)
    for tier, (a, b, c, n) in made.items():
        z[f"F{tier}"], z[f"uvF{tier}"], z[f"region{tier}"] = a.astype(np.int32), b.astype(np.int32), c.astype(np.uint8)
        info["triangles"][str(tier)] = _triangles(a)
    z["uv"] = UV
    info["ropes"] = True
    np.savez_compressed(f / "mesh.new.npz", **z)
    (f / "item.new").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    for a, b in (("mesh.new.npz", "mesh.npz"), ("normal3.new.png", "normal3.png"), ("normal4.new.png", "normal4.png"), ("item.new", "item.json")):
        os.replace(f / a, f / b)
    print(id, f"{time.time() - t0:.0f} s", flush=True)


def strip(V, N, F, uvF, at, columns):
    """Quads down a ribbon through its own points: places `at` (heights), `columns` points across. N: outward direction of the cloth behind every point"""
    n = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]])
    front = np.einsum("nd,nd->n", geom.normalize(n), geom.normalize(N[F].mean(1))) > .5
    uv = {}
    for f, u in zip(F[front], uvF[front]):
        for a, b in zip(f, u):
            uv.setdefault(int(a), int(b))
    ids = np.array(sorted(uv))
    P, rows = V[ids], []
    for y in at:
        near = np.abs(P[:, 1] - y) < .016
        if near.sum() < 2:
            continue
        w = geom.normalize(np.cross([0, 1.0, 0], N[ids[near]].mean(0)))
        x, off = P[near] @ w, .4 * np.abs(P[near, 1] - y)
        a, b = int(np.argmax(-x - off)), int(np.argmax(x - off))
        row = [a, *(int(np.argmin(np.abs(x - (x[a] + (x[b] - x[a]) * k / (columns - 1))) + off)) for k in range(1, columns - 1)), b]
        row = ids[near][row].tolist()
        if len(set(row)) == columns and (not rows or not set(row) & set(rows[-1])):
            rows.append(row)
    Q = np.array([[r[k], r[k + 1], q[k + 1], q[k]] for q, r in zip(rows, rows[1:]) for k in range(columns - 1)], int).reshape(-1, 4)
    n = np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 1]])
    Q = np.where((np.einsum("nd,nd->n", n, N[Q].mean(1)) < 0)[:, None], Q[:, ::-1], Q)
    return Q, np.vectorize(uv.get)(Q) if len(Q) else Q, front


def ribbons(id):
    """The loose ends of a sash as plain strips in tiers 3 and 4"""
    from hm.outfit import fit

    f, it = library.ITEMS / id, library.item(id)
    z, info = dict(np.load(f / "mesh.npz")), json.loads((f / "item.json").read_text(encoding="utf8"))
    V, F, uv, uvF, reg = z["V"].astype(np.float64), z["F"], z["uv"].astype(np.float64), z["uvF"], z["region"]
    N = fit.outward(fit.Placed(it, V, fit.bind(it), it.layer, {}), fit._ref(it.info.get("ref", "template"))[2])
    good, tree = strings._cloth(it)
    pics = {t: np.asarray(Image.open(f / f"normal{t}.png").convert("RGB")).copy() for t in (3, 4) if (f / f"normal{t}.png").exists()}
    lab, told = it.pieces, []
    for e in strings.ends(it):
        p = np.bincount(lab[e]).argmax()  # the ribbon itself, not its knot
        g = lab[F[:, 0]] == p
        P = V[np.unique(F[g])]
        out = np.zeros_like(V)
        ids = np.unique(F[g])
        out[ids] = geom.normalize(N[good[tree.query(V[ids], 32)[1]]].mean(1) * [1, .2, 1])
        for t, (step, columns) in {3: (.028, 3), 4: (.055, 2)}.items():
            hi, lo = P[:, 1].max(), P[:, 1].min()
            Q, U, front = strip(V, out, F[g], uvF[g], np.linspace(hi, lo, max(int(round((hi - lo) / step)), 2) + 1), columns)
            old = lab[z[f"F{t}"][:, 0]] == p
            if len(Q) < 2:
                told.append("left as it is")
                continue
            told.append(f"{int(old.sum())}->{len(Q)}")
            z[f"F{t}"] = np.concatenate([z[f"F{t}"][~old], Q]).astype(np.int32)
            z[f"uvF{t}"] = np.concatenate([z[f"uvF{t}"][~old], U]).astype(np.int32)
            z[f"region{t}"] = np.concatenate([z[f"region{t}"][~old], np.full(len(Q), np.bincount(reg[g]).argmax())]).astype(np.uint8)
            if t in pics:
                n, m = bake.rebase_normals(bake.Corners(V, F[g][front], uv, uvF[g][front]), bake.Corners(V, Q, uv, U), len(pics[t]))
                k = _grown(m, 2)
                pics[t][k] = bake.pad(n, m)[k]
    for t in (3, 4):
        info["triangles"][str(t)] = len(z[f"F{t}"])
    for t, a in pics.items():
        Image.fromarray(a).save(f / f"normal{t}.new.png", optimize=True)
        os.replace(f / f"normal{t}.new.png", f / f"normal{t}.png")
    np.savez_compressed(f / "mesh.new.npz", **z)
    (f / "item.new").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    os.replace(f / "mesh.new.npz", f / "mesh.npz"), os.replace(f / "item.new", f / "item.json")
    print(id, "faces of the loose ends at tiers 3 and 4:", ", ".join(told), flush=True)


def _grown(m, n):
    from scipy.ndimage import binary_dilation

    return binary_dilation(m, iterations=n)


if __name__ == "__main__":
    for x in sys.argv[1:] or ROPED + RIBBONS:
        redo(x) if x in ROPED else ribbons(x)
