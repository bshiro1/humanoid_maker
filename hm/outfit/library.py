"""The wardrobe. One item is one folder in data/outfit/items/: item.json says what it is, mesh.npz holds its shape, pictures lie next to them.

Geometry is stored the way the item sits on a reference body (data/outfit/bodies.npz) in the rest pose; `fit.py` moves it to any
other body. The uv map is metric: uv * item["metres"] = metres of cloth, the V axis runs up the garment. So every fabric has its
true size and its thread direction on every garment.

item.json
    id label slot          see SLOTS
    layer                  order from the skin outwards, default from the slot
    cut                    any | female | male   who it was cut for (it still fits everybody)
    ref                    reference body it was made on: template | female | male
    tags                   words people search for
    moves                  cloth (follows skin and joints) | rigid (keeps its shape, one bone) | parts (each loose piece keeps its shape)
    bone                   for rigid things: head, left_hand ...
    metres thickness gap   size of the uv square, thickness of the cloth, smallest distance to the skin (metres)
    regions                list of {"name", "fabric", "color", ...}: the default cloth of each material region (see paint.py)
    maps                   {"color": file, "normal": file, "ao": file, "alpha": file, "mask": file}: pictures in the item's folder
    see_through            true for lace, mesh and glass: what lies underneath stays visible
    hair                   for things on the head: "tuck" (hair is pressed under it), "inside" (a closed helmet with a visor: long hair stays in it) or "hide"
    gives_way              {"top": ["shirt", "tie"], "kimono": ["leather"]}: regions that are left out when something is worn in that slot, or when that very garment is worn
    sole heel              metres the shoe lifts the person: sole under the toes, and how much higher the heel is
    title author licence url changes   where it came from
"""
from __future__ import annotations

import functools
import json
import pathlib
import sys
import time

import numpy as np

from .. import geom, model

DATA = pathlib.Path(__file__).resolve().parents[2] / "data" / "outfit"
ITEMS = DATA / "items"

# slot: (label, layer, prefix of its controls, how many controls: 3 everything, 2 some, 1 item and colours). Higher layers go over lower ones.
SLOTS = {
    "underwear_bottom": ("Underwear", 0, "underwear", 2), "underwear_top": ("Bra or undershirt", 1, "undertop", 2), "legwear": ("Tights", 4, "tights", 2), "socks": ("Socks", 6, "socks", 2), "shoes": ("Shoes", 14, "shoes", 2),
    "bottom": ("Trousers or skirt", 20, "bottom", 3), "belt": ("Belt", 24, "belt", 1), "top": ("Top", 30, "top", 3), "one_piece": ("Dress, suit or overall", 30, "dress", 3), "neckwear": ("Tie, scarf or bandana", 36, "neckwear", 2), "mid": ("Second layer", 40, "layer", 3),
    "gloves": ("Gloves", 44, "gloves", 2), "outer": ("Jacket or coat", 50, "jacket", 3), "armor": ("Armour", 60, "armor", 2), "necklace": ("Necklace", 62, "necklace", 1), "bracelet": ("Bracelet", 63, "bracelet", 1), "watch": ("Watch", 64, "watch", 1), "ring": ("Ring", 8, "ring", 1),
    "earrings": ("Earrings", 8, "earrings", 1), "piercing": ("Piercing", 8, "piercing", 1), "eyewear": ("Glasses", 9, "glasses", 1), "mask": ("Mask", 66, "mask", 2), "head": ("Hat or helmet", 68, "hat", 2), "back": ("On the back", 70, "back", 2), "held": ("In the hand", 80, "held", 1), "held_left": ("In the left hand", 81, "held_left", 1),
}


@functools.lru_cache(maxsize=1)
def bodies():
    """The bodies items were made on: name -> (nv, 3) points in the rest pose."""
    z = np.load(DATA / "bodies.npz")
    return {"template": model.base().V} | {k: z[k] for k in z.files}


class Item:
    def __init__(self, info, folder=None):
        self.info = info
        self.folder = pathlib.Path(folder) if folder else ITEMS / info["id"]

    id = property(lambda s: s.info["id"])
    slot = property(lambda s: s.info["slot"])
    layer = property(lambda s: int(s.info.get("layer", SLOTS[s.info["slot"]][1])))
    metres = property(lambda s: float(s.info.get("metres", 1.0)))
    moves = property(lambda s: s.info.get("moves", "cloth"))
    regions = property(lambda s: s.info.get("regions") or [{"name": "main"}])

    @functools.cached_property
    def mesh(self):
        z = np.load(self.folder / "mesh.npz")
        d = {k: z[k] for k in z.files}
        d["F"], d["uvF"] = geom.as_quads(d["F"].astype(np.int32)), geom.as_quads(d["uvF"].astype(np.int32))
        d.setdefault("region", np.zeros(len(d["F"]), np.int32))
        return d

    V = property(lambda s: s.mesh["V"])
    F = property(lambda s: s.mesh["F"])
    uv = property(lambda s: s.mesh["uv"])
    uvF = property(lambda s: s.mesh["uvF"])
    region = property(lambda s: s.mesh["region"].astype(np.int32))

    def without(self, names):
        """The same item without some of its regions (names): dungarees without the T-shirt that belongs to them."""
        off = [i for i, r in enumerate(self.regions) if r.get("name") in names]
        it = Item(self.info | {"without": sorted(names)}, self.folder)
        m = dict(self.mesh)
        for t in ("", "2", "3", "4"):
            if f"F{t}" in m and f"region{t}" in m:
                k = ~np.isin(m[f"region{t}"], off)
                m |= {f"{n}{t}": m[f"{n}{t}"][k] for n in ("F", "uvF", "region")}
        it.__dict__["mesh"] = m
        return it

    def other_hand(self):
        """The same thing made for the other hand (a thing of the right hand carried in the left)."""
        if "_other" not in self.__dict__:
            bone = self.info.get("bone", "right_hand")
            it = Item(self.info | {"bone": bone.replace("right_", "left_") if bone.startswith("right_") else bone.replace("left_", "right_"), "slot": "held_left" if bone.startswith("right_") else "held"}, self.folder)
            m = dict(self.mesh)
            m["V"] = m["V"] * np.array([-1, 1, 1], m["V"].dtype)
            for t in ("", "2", "3", "4"):
                for n in ("F", "uvF"):
                    if n + t in m:
                        q = geom.as_quads(m[n + t].astype(np.int32))
                        c = geom.as_quads(m["F" + t].astype(np.int32)) if n == "uvF" else q  # a triangle is a quad whose last corner counts twice
                        three = c[:, 2:3] == c[:, 3:4]
                        m[n + t + "_"] = np.where(three, q[:, [2, 1, 0, 0]], q[:, [3, 2, 1, 0]])
            for k in [k for k in m if k.endswith("_")]:
                m[k[:-1]] = m.pop(k)
            it.__dict__["mesh"] = m
            self.__dict__["_other"] = it
        return self.__dict__["_other"]

    ref = property(lambda s: bodies()[s.info.get("ref", "template")])

    def lod(self, tier):
        """Faces for a tier: F, uvF, region. They index the full vertex and uv lists."""
        m = self.mesh
        if int(tier) in (3, 4) and self.slot in ("necklace", "bracelet"):
            key = f"_beads{int(tier)}"
            if key not in self.__dict__:
                self.__dict__[key] = self._beads(int(tier))
            if self.__dict__[key] is not None:
                return self.__dict__[key]
        return self._lod(tier)

    def _lod(self, tier):
        m = self.mesh
        for t in range(int(tier), 1, -1):  # a missing step falls back to the next finer one
            if f"F{t}" in m:
                return geom.as_quads(m[f"F{t}"].astype(np.int32)), geom.as_quads(m[f"uvF{t}"].astype(np.int32)), m[f"region{t}"].astype(np.int32)
        return m["F"], m["uvF"], self.region

    def painted(self, tier):
        """The item as the painter has to see it. A light level that was modelled again (a frill, a skirt of net) has places of its own in the picture: without this they stay black."""
        t = int(tier)
        if t < 2:
            return self
        key = f"_painted{t}"
        if key not in self.__dict__:
            F, U, R = self.lod(t)
            it = self
            if len(F) and self.bare(U, self.uvF, 256).mean() > .3 and self.bare(U, self.uvF, 1024).mean() > .3:
                it = Item(self.info | {"painted": t}, self.folder)
                it.__dict__["mesh"] = dict(self.mesh) | {"F": F, "uvF": U, "region": R}
            self.__dict__[key] = it
        return self.__dict__[key]

    def room(self, tier, F, uvF):
        """(uv, uvF) for faces of a tier. A face that lies where nothing is painted (all of its corners on one spot, or beside the panels) borrows the place of the nearest one that has some;
        it would be black."""
        s, t = self.painted(tier), int(tier)
        if f"_bare{t}" not in self.__dict__:
            self.__dict__[f"_bare{t}"] = bool(self.bare(self.lod(t)[1], s.uvF, 1024).any())
        if not self.__dict__[f"_bare{t}"] or not len(F):
            return self.uv, uvF
        bad, good = self.bare(uvF, s.uvF, 1024), s.uvF[~self.bare(s.uvF, s.uvF, 1024)]
        if not bad.any() or not len(good):
            return self.uv, uvF
        from scipy.spatial import cKDTree

        P = self.V[s.F].mean(1)[~self.bare(s.uvF, s.uvF, 1024)]
        G = good[cKDTree(P).query(self.V[F[bad]].mean(1))[1]]
        U, n = uvF.copy(), np.arange(4 * len(G)).reshape(-1, 4) + len(self.uv)
        n[:, 3] = np.where(F[bad][:, 2] == F[bad][:, 3], n[:, 2], n[:, 3])
        U[bad] = n
        return np.concatenate([self.uv, self.uv[G].reshape(-1, 2)]).astype(self.uv.dtype), U

    def bare(self, U, uvF, n, uv=None):
        """Which faces (uv corners U, of uv) lie where nothing is painted, when the faces uvF are: looked at in a picture of n points"""
        on, c = np.pad(geom.UVRaster(self.uv, uvF, n).mask, 1), (self.uv if uv is None else uv)[U].mean(1)
        y, x = np.clip(((1 - c[:, 1]) * n).astype(int), 0, n - 1) + 1, np.clip((c[:, 0] * n).astype(int), 0, n - 1) + 1
        return ~np.any([on[y + a, x + b] for a in (-1, 0, 1) for b in (-1, 0, 1)], 0)

    def _beads(self, tier):
        """Chains and strings of beads: every link or bead becomes eight triangles between its own outermost points. Hundreds of tiny pieces reduced as one mesh end as white shards.
        None: this one is not made of many small pieces."""
        lab, F, V = self.pieces, self.F, self.V.astype(np.float64)
        n, used = int(lab.max()) + 1, np.unique(F)
        lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
        np.minimum.at(lo, lab[used], V[used]), np.maximum.at(hi, lab[used], V[used])
        there = np.isfinite(lo[:, 0])
        big = np.where(there, np.linalg.norm(np.where(there[:, None], hi - lo, 0), axis=1), np.inf)
        small = there & (big < 3 * np.median(big[there]))
        if small.sum() < 12 or np.median(big[there]) > .035:  # the wound strips of a bandage are no beads
            return None
        mid, order = .5 * (lo + hi), np.nonzero(small)[0]
        c = mid[small].mean(0)
        most, group = int(self.info.get("beads", {}).get(str(tier), {3: 200, 4: 100}[tier])), np.full(n, -1)  # item.json "beads": {"3": 400}: a necklace of twenty strands needs more
        s = self._string(tier, lab, small, mid) if small.sum() > 1.5 * most and "beads" not in self.info else None
        if s:
            F, uvF, region = self._lod(tier)
            k = ~s[3][lab[F[:, 0]]]
            return tuple(np.concatenate([a, b[k]]).astype(np.int32) for a, b in zip(s, (F, uvF, region)))
        group[order], box = np.arange(len(order)), .003
        while group.max() >= most:  # too many: what lies in the same little box becomes one, never pieces of two strands far apart
            box *= 1.12
            group[order] = np.unique(np.floor(mid[order] / box).astype(np.int64) @ np.array([1, 4096, 4096 * 4096]), return_inverse=True)[1].ravel()
        reg_of, g = np.zeros(n, np.int64), group[lab]
        fg, away = g[F[:, 0]], ((V[F].mean(1) - mid[lab[F[:, 0]]]) * geom.normalize((mid[lab[F[:, 0]]] - c) * [1, 0, 1])).sum(1)
        look = np.nonzero(fg >= 0)[0]
        look = look[np.lexsort((-away[look], fg[look]))]
        front = np.zeros(group.max() + 1, np.int64)  # the face of every group that looks outwards: all its triangles take their colour there. Corners from different pieces of the picture show what lies between them
        k = np.r_[True, np.diff(fg[look]) > 0]
        front[fg[look][k]] = look[k]
        reg_of[lab[F[:, 0]]] = self.region
        rows = used[g[used] >= 0]
        rows = rows[np.argsort(g[rows], kind="stable")]
        out, uvs = [], []
        for r in np.split(rows, np.nonzero(np.diff(g[rows]))[0] + 1):
            P = V[r] - V[r].mean(0)
            t = P @ (np.linalg.svd(P, full_matrices=False)[2] if len(r) > 3 else np.eye(3)).T
            ends = r[t.argmax(0)], r[t.argmin(0)]
            for i in range(8):
                f = [ends[i >> k & 1][k] for k in range(3)]
                if len(set(f)) == 3:
                    if np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]) @ (V[f].mean(0) - V[r].mean(0)) < 0:
                        f = f[::-1]
                    out.append([*f, f[2]])
                    uvs.append(self.uvF[front[g[r[0]]]][[0, 1, 2, 2]])
        out = np.array(out, np.int32)
        F, uvF, region = self._lod(tier)  # pendants and clasps keep their own faces
        k = ~small[lab[F[:, 0]]]
        return np.concatenate([out, F[k]]), np.concatenate([uvs, uvF[k]]).astype(np.int32), np.concatenate([reg_of[lab[out[:, 0]]], region[k]]).astype(np.int32)

    def _string(self, tier, lab, small, mid):
        """A fine chain with more links than a light level can show, as one string: (faces, uv corners, regions, pieces it stands for). None: beads and stones that do not follow each other in one line.
        Links joined two and three at a time are loose splinters from one metre away. A string of four sides that swells and shrinks reads as a chain, and its corners are points of the links, so it moves with them."""
        import scipy.sparse as sp
        from scipy.spatial import cKDTree

        F, V = self.F, self.V.astype(np.float64)
        of = np.zeros(len(small), np.int64)
        of[lab[F[:, 0]]] = self.region
        main = int(np.bincount(of[small]).argmax())
        ids = np.nonzero(small & (of == main))[0]
        used = np.unique(F)
        rows = used[np.isin(lab[used], ids)]
        rows = rows[np.argsort(lab[rows], kind="stable")]
        parts = np.split(rows, np.nonzero(np.diff(lab[rows]))[0] + 1)
        if len(ids) < 24 or min(map(len, parts)) < 8:
            return None
        # the links in their order: the longest way through the shortest net that joins them all
        c, k = mid[ids], min(8, len(ids) - 1)
        d, j = cKDTree(c).query(c, k=k + 1)
        G = sp.coo_matrix((d[:, 1:].ravel() + 1e-9, (np.repeat(np.arange(len(c)), k), j[:, 1:].ravel())), shape=(len(c),) * 2).tocsr()
        T = sp.csgraph.minimum_spanning_tree(G.maximum(G.T))
        T = T + T.T
        far = lambda q: int(np.argmax(np.where(np.isfinite(q), q, -1)))
        a = far(sp.csgraph.dijkstra(T, indices=0))
        q, before = sp.csgraph.dijkstra(T, indices=a, return_predecessors=True)
        path = [far(q)]
        while path[-1] != a:
            path.append(int(before[path[-1]]))
        n = len(path)
        if n < .8 * len(ids):
            return None
        P, r = c[path], [parts[x] for x in path]
        closed = np.linalg.norm(P[0] - P[-1]) < 2.6 * np.median(np.linalg.norm(np.diff(P, axis=0), axis=1))
        # a smooth middle line, directions outwards and across, how thick a link is
        e = np.concatenate([P[-4:], P, P[:4]]) if closed else np.concatenate([2 * P[:1] - P[4:0:-1], P, 2 * P[-1:] - P[-2:-6:-1]])
        e = np.stack([np.convolve(e[:, x], [.06, .12, .2, .24, .2, .12, .06], "same") for x in range(3)], 1)
        t = geom.normalize(np.gradient(e, axis=0))[4:-4]
        e = e[4:-4]
        o = (e - e.mean(0)) * [1, .25, 1]
        o = geom.normalize(o - (o * t).sum(1)[:, None] * t)
        w = np.cross(t, o)
        wide, deep = (.5 * float(np.median([max(np.ptp(V[r[min(x + y, n - 1)]] @ D[x]) for y in (0, 1)) for x in range(n)])) for D in (w, o))
        m = min({3: 112, 4: 56}[tier], n)
        look = np.unique(np.round(np.linspace(0, n, m - m % 2, endpoint=False) if closed else np.linspace(0, n - 1, m)).astype(int))
        ring, spot, owner = [], [], lab[F[:, 0]]
        for y, x in enumerate(look):
            near = np.concatenate([r[(x + z) % n] if closed else r[min(max(x + z, 0), n - 1)] for z in (-1, 0, 1)])
            g = 1.0 if y % 2 == 0 else .55
            ring.append([near[np.linalg.norm(V[near] - q, axis=1).argmin()] for q in (e[x] + o[x] * deep * g, e[x] + w[x] * wide * g, e[x] - o[x] * deep * g, e[x] - w[x] * wide * g)])
            f = np.nonzero(owner == ids[path[x]])[0]  # every length shows one spot of the picture: where its link looks outwards
            N = geom.normalize(np.cross(V[F[f, 1]] - V[F[f, 0]], V[F[f, 2]] - V[F[f, 0]]))
            spot.append(self.uvF[f[(N @ o[x] + .3 * geom.normalize(V[F[f]].mean(1) - e[x]) @ o[x]).argmax()]][[0, 1, 2, 2]])
        sides, ring = [], np.array(ring)
        for y in range(len(look) - (not closed)):
            A, B = ring[y], ring[(y + 1) % len(look)]
            sides += [([A[z], A[(z + 1) % 4], B[(z + 1) % 4], B[z]], y, .5 * (V[A].mean(0) + V[B].mean(0))) for z in range(4)]
        if not closed:
            sides += [(ring[0], 0, e[look[1]]), (ring[-1], -1, e[look[-2]])]
        out, uvs = [], []
        for f, y, middle in sides:
            f = np.asarray(f)
            if np.cross(V[f[2]] - V[f[0]], V[f[3]] - V[f[1]]) @ (V[f].mean(0) - middle) < 0:
                f = f[::-1]
            for u in ([0, 1, 2, 2], [0, 2, 3, 3]):
                if len(set(f[u].tolist())) == 3:
                    out.append(f[u]), uvs.append(spot[y])
        gone = np.zeros(len(small), bool)
        gone[ids] = True
        return np.array(out, np.int32), np.array(uvs, np.int32), np.full(len(out), main, np.int32), gone

    @functools.cached_property
    def pieces(self):
        """Connected piece of every vertex."""
        return geom.connected_components(len(self.V), self.F)[1]

    @functools.cached_property
    def border(self):
        """True for points on an open edge."""
        m = np.zeros(len(self.V), bool)
        m[np.asarray(geom.boundary_edges(self.F))[:, :2].astype(int)] = True
        return m

    @functools.cached_property
    def leg(self):
        """Metres around one trouser leg at mid shin (on the reference body). 0: it ends higher up, 9: a skirt or a dress."""
        V, H = self.V, self.ref[:, 1].max()
        knee = V[np.abs(V[:, 1] - .33 * H) < .025 * H]
        if len(knee):  # cloth between the knees at the very front or back: one tube around both legs
            lo, hi = knee[:, 2].min(), knee[:, 2].max()
            if ((np.abs(knee[:, 0]) < .015 * H) & (np.abs(knee[:, 2] - .5 * (lo + hi)) > .3 * (hi - lo))).any():
                return 9.0
        p = V[(np.abs(V[:, 1] - .15 * H) < .03 * H) & (V[:, 0] > 0)][:, ::2]
        if len(p) < 8:
            return 0.0
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        return float((p @ np.stack([np.cos(a), np.sin(a)])).max(0).mean() * 2 * np.pi)  # Cauchy: the mean width of a hull gives its girth

    @functools.cached_property
    def feet(self):
        """True for armour and legs that have boots, or hooves, of their own."""
        return self.slot not in ("shoes", "socks", "legwear") and int((self.V[:, 1] < 0).sum()) >= 20

    @functools.cached_property
    def stiff(self):
        """bool per piece: named in item.json "stiff" (names of regions). Such a piece keeps its shape and hangs on the points closest to the body."""
        names, lab = set(self.info.get("stiff", ())), self.pieces
        out = np.zeros(lab.max() + 1, bool)
        if names:
            q = np.isin(self.region, [i for i, r in enumerate(self.regions) if r.get("name") in names])
            out[lab[self.F[q].ravel()]] = True
        return out

    @functools.cached_property
    def solids(self):
        """(label per point, bool per label: named as stiff). Like `pieces`, but the parts of one stiff thing (blade, grip and scabbard tip of a sword) that lie together are one."""
        lab, stiff = self.pieces.copy(), self.stiff
        names = set(self.info.get("stiff", ()))
        if stiff.any():
            import scipy.sparse as sp

            n, rows, cols, k = lab.max() + 1, [], [], lab.max() + 1
            for g in {x.split("_")[0] for x in names}:
                q = np.isin(self.region, [i for i, r in enumerate(self.regions) if r.get("name") in names and r["name"].split("_")[0] == g])
                p = np.unique(self.F[q])
                for shift in (0.0, .5) if len(p) else ():
                    _, c = np.unique(np.floor(self.V[p] / .02 + shift).astype(np.int64), axis=0, return_inverse=True)
                    rows.append(lab[p]), cols.append(c.ravel() + k)
                    k += c.max() + 1
            r, c = np.concatenate(rows), np.concatenate(cols)
            to = sp.csgraph.connected_components(sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(k, k)), directed=False)[1][:n]
            _, to = np.unique(to, return_inverse=True)
            both = np.zeros(to.max() + 1, bool)
            np.logical_or.at(both, to, stiff)
            return to[lab], both
        return lab, stiff

    def picture(self, slot):
        """One of the item's own pictures as an array (H, W, C), or None."""
        f = self.info.get("maps", {}).get(slot)
        return None if not f else _picture(str(self.folder / f), (self.folder / f).stat().st_mtime)


@functools.lru_cache(maxsize=24)
def _picture(path, stamp):
    from PIL import Image

    im = Image.open(path)
    if im.mode == "P":
        im = im.convert("RGBA" if "transparency" in im.info else "RGB")
    return np.asarray(im)


@functools.lru_cache(maxsize=1)
def _index(stamp):
    out = {}
    for p in sorted(ITEMS.glob("*/item.json")):
        for wait in (.1, .4, 1.0, None):  # a tool may be writing this garment again at this very moment
            try:
                d = json.loads(p.read_text(encoding="utf8"))
                break
            except (OSError, ValueError):
                d = {}
                if wait is None:
                    print(f"left out: {p.parent.name} cannot be read", file=sys.stderr)
                else:
                    time.sleep(wait)
        if d.get("slot") in SLOTS and (p.parent / "mesh.npz").exists():
            out[d["id"]] = d
    order = {s: i for i, s in enumerate(SLOTS)}
    return dict(sorted(out.items(), key=lambda kv: (order[kv[1]["slot"]], kv[1].get("label", kv[0]))))


def catalogue() -> dict:
    """id -> item.json of everything in the wardrobe, sorted by slot and label."""
    return dict(_index(ITEMS.stat().st_mtime_ns if ITEMS.exists() else 0))  # a folder's time changes when something comes or goes in it


@functools.lru_cache(maxsize=64)
def _item(id, stamp):
    return Item(json.loads((ITEMS / id / "item.json").read_text(encoding="utf8")))


def item(id) -> Item:
    p = ITEMS / id / "item.json"
    if not p.exists():
        raise KeyError(f"no garment called {id!r}")
    return _item(id, p.stat().st_mtime)


def save(info, mesh, folder=None):
    """Write an item. mesh: dict with V F uv uvF region and optional F2 uvF2 region2 ... for the lower tiers."""
    d = pathlib.Path(folder) if folder else ITEMS / info["id"]
    d.mkdir(parents=True, exist_ok=True)
    kind = {"V": np.float32, "uv": np.float32}
    np.savez_compressed(d / "mesh.npz", **{k: np.asarray(v).astype(kind.get(k, np.uint8 if k.startswith("region") else np.int32)) if k in kind or k.startswith(("F", "uvF", "region")) else np.asarray(v) for k, v in mesh.items()})
    (d / "item.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf8")
    return d
