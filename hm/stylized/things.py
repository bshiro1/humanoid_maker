"""Things that keep their shape: hats, helmets, horns, wings, bags, things in the hand. Their own mesh is reduced to a few planes and coloured flat.
Glasses are drawn new, because thin wire does not survive that and big eyes need big glasses."""
from __future__ import annotations

import functools

import numpy as np

from .. import geom
from . import few, palette as PL, template as T, wardrobe as WR

MANY = {"head": 140, "back": 230, "held": 130, "held_left": 130, "mask": 70, "armor": 160}


_DIRS = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if abs(x) + abs(y) + abs(z) in (1, 3)], float)
_DIRS /= np.linalg.norm(_DIRS, axis=1, keepdims=True)


def _seen(c):
    """Triangles of an item that somebody can see while it is worn."""
    from ..outfit import fit

    B = fit._ref(c.name)[0]
    S = geom.Surface(np.concatenate([c.V, B.V]), np.concatenate([np.concatenate([c.T, c.T[:, 2:]], 1), np.concatenate([B.T, B.T[:, 2:]], 1) + len(c.V)]))
    x = c.V[c.T]
    p, n = x.mean(1), geom.normalize(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]))
    seen = np.zeros(len(p), bool)
    for d in _DIRS:
        k = n @ d
        m = np.nonzero((np.abs(k) > .05) & ~seen)[0]
        if len(m):
            t = S.raycast(p[m] + n[m] * (np.sign(k[m]) * 4e-4)[:, None], np.tile(d, (len(m), 1)), 1e-5, 2.5)[1]
            seen[m[t < 0]] = True
    return seen


def _pieces(V, f, lab, target):
    """For things made of many loose pieces (feathers, strings): big pieces are reduced, small flat ones become a kite, small thick ones a box."""
    x = V[f]
    A = np.bincount(lab, np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1))
    big = A > .06 * A.sum()
    P, F, n, left = [], [], 0, float(target)
    for k in np.argsort(-A):
        g = f[lab == k]
        if not len(g) or A[k] < .001 * A.sum():
            continue
        u, inv = np.unique(g, return_inverse=True)
        q = V[u]
        c = q.mean(0)
        ax = np.linalg.svd(q - c, full_matrices=False)[2]
        y = (q - c) @ ax.T
        size = np.ptp(y, axis=0)
        if big[k]:
            p, t, _, _ = few.simplify(q, inv.reshape(-1, 3), int(max(12, .75 * target * A[k] / A[big].sum())), border=.8)
            u, t = np.unique(t, return_inverse=True)
            p, t = p[u], t.reshape(-1, 3)
        elif len(size) < 3 or size[2] < .22 * size[1]:
            p, t = q[[y[:, 0].argmin(), y[:, 1].argmin(), y[:, 0].argmax(), y[:, 1].argmax()]], np.array([[0, 1, 2], [0, 2, 3]])
        else:
            m = c + (.5 * (y.max(0) + y.min(0))) @ ax
            s = np.array([[a, b, e] for a in (-1, 1) for b in (-1, 1) for e in (-1, 1)]) * .46
            p, t = m + (s * size) @ ax, np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        if len(t) > left:
            continue
        left -= len(t)
        P.append(p), F.append(t + n)
        n += len(p)
    return np.concatenate(P), np.concatenate(F)


def _shape(V, f, corners):
    """The outline of many loose flat pieces (wings of feathers) as one or two flat shapes, for crowds."""
    import cv2

    x = V[f].mean(1)[:, 0]
    wide = np.ptp(V[f].reshape(-1, 3), axis=0)
    halves = [x > 0, x <= 0] if wide[0] > .5 * wide.max() and min((x > 0).mean(), (x <= 0).mean()) > .3 else [x == x]
    P, G, n = [], [], 0
    for h in halves:
        g = f[h]
        p = V[np.unique(g)]
        c = p.mean(0)
        ax = np.linalg.svd(p - c, full_matrices=False)[2]
        y = (p - c) @ ax.T
        lo, k = y[:, :2].min(0), 150 / np.ptp(y[:, :2], axis=0).max()
        im = np.zeros((190, 190), np.uint8)
        for t in np.round(((V[g] - c) @ ax[:2].T - lo) * k + 20).astype(np.int32):
            cv2.fillConvexPoly(im, t, 255)
        im = cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
        line = max(cv2.findContours(im, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
        for e in np.arange(2, 40, .5):
            q = cv2.approxPolyDP(line, e, True)[:, 0]
            if len(q) <= corners:
                break
        q = (q - 20) / k + lo
        near = np.argsort(((y[:, None, :2] - q[None]) ** 2).sum(-1), 0)[:12]
        P.append(c + np.concatenate([q, y[near, 2].mean(0)[:, None]], 1) @ ax)
        left, u = list(range(len(q))), lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        turn = np.sign(sum(u(q[0], q[i], q[i + 1]) for i in range(1, len(q) - 1))) or 1.0
        while len(left) > 2:  # cut off the best shaped corner that has nothing inside
            best = None
            for i in range(len(left)):
                a, b, d = (q[left[(i + s) % len(left)]] for s in (-1, 0, 1))
                size = turn * u(a, b, d)
                if len(left) > 3 and (size <= 0 or any(min(turn * u(a, b, o), turn * u(b, d, o), turn * u(d, a, o)) > 0 for o in q[[j for j in left if j not in (left[i - 1], left[i], left[(i + 1) % len(left)])]])):
                    continue
                good = size / max(((a - d) ** 2).sum(), 1e-12)
                if best is None or good > best[0]:
                    best = good, i
            if best is None:
                break
            i = best[1]
            G.append([n + left[i - 1], n + left[i], n + left[(i + 1) % len(left)]])
            left.pop(i)
        n += len(q)
    return np.concatenate(P), np.array(G)


@functools.lru_cache(maxsize=64)
def _few(id, stamp, target, crowd=False):
    """Mesh of an item with few triangles: (points, faces, sample triangles and corner shares per face, needs both sides)."""
    from ..outfit import library

    it = library.item(id)
    c = WR.cut(it)
    solid = np.ones(len(c.T), bool)
    if it.info.get("see_through") and it.info.get("hair") == "inside":  # a clear visor is left out: one wants to see the face
        solid = ~np.isin(c.reg, [i for i, r in enumerate(it.info["regions"]) if r.get("fabric") == "glass"])
    t = c.T[_seen(c) & solid]
    first, inv = few.weld(c.V, 3e-4)
    whole, f = inv[c.T[solid]], inv[t]
    w = np.array([[.6, .2, .2], [.2, .6, .2], [.2, .2, .6], [1 / 3] * 3])
    real = geom.Surface(c.V, np.concatenate([c.T[solid], c.T[solid][:, 2:]], 1))
    e = np.sort(np.concatenate([whole[:, [0, 1]], whole[:, [1, 2]], whole[:, [2, 0]]]), 1)
    opened = float((np.unique(e, axis=0, return_counts=True)[1] == 1).mean())
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    want = int(target / (1.5 if opened > .02 else 1))
    _, lab = np.unique(geom.connected_components(len(first), np.concatenate([f, f[:, 2:]], 1))[1][f[:, 0]], return_inverse=True)
    if lab.max() >= 10 and crowd:
        P, g = _shape(c.V[first], f, max(6, want // 8))
        opened = 1.0
    elif lab.max() >= 10:
        P, g = _pieces(c.V[first], f, lab.reshape(-1), want)
    else:
        size = np.linalg.norm(np.ptp(c.V[np.unique(c.T)], axis=0))
        for more in (1, 1.5, 2.2) if not crowd else (1,):  # a skull with horns needs more planes than a cap
            P, g, _, _ = few.simplify(c.V[first], f, int(want * more), border=.8)
            far = np.concatenate([geom.Surface(P, np.concatenate([g, g[:, 2:]], 1)).closest(c.V[np.unique(t)])[2], real.closest(P[g].mean(1))[2]])
            if np.percentile(far, 90) < .014 * size:
                break
    if not crowd and not solid.all():  # planes that close the opening of the visor
        junk = real.closest(np.einsum("sk,fkd->fsd", w, P[g]).reshape(-1, 3))[2].reshape(-1, 4).max(1) > max(.03, .1 * np.linalg.norm(np.ptp(c.V[np.unique(c.T)], axis=0)))
        g = g[~junk] if junk.mean() < .2 else g
    u, g = np.unique(g, return_inverse=True)
    P, g = P[u], g.reshape(-1, 3)
    S = c.surface("all")[0] if solid.all() else real
    tri, b, _, _ = S.closest(np.einsum("sk,fkd->fsd", w, P[g]).reshape(-1, 3))
    tri = np.nonzero(solid)[0][tri]
    return P, g, tri, b, opened


def small(item, target, crowd=False):
    p = item.folder / "mesh.npz"
    return _few(item.id, p.stat().st_mtime, int(target), crowd)


def carried(c, V, P, stiff):
    """Points P of the item on a real body V. stiff: the shape stays, only size and place change."""
    j, w = WR.near_skin(P, c.name, 24)
    X = P + np.einsum("nk,nkd->nd", w, (V - c.R)[j])
    if stiff:
        out = np.empty_like(P)
        for a in range(3):
            p, x = P[:, a], X[:, a]
            k = np.clip(((p - p.mean()) @ (x - x.mean())) / max(((p - p.mean()) ** 2).sum(), 1e-12), .85, 1.25)
            out[:, a] = (p - p.mean()) * k + x.mean()
        X = out
    return X


class Things:
    def __init__(self, fig):
        self.fig, self.list, self.hat = fig, [], None
        ch = fig.ch
        for it, st in fig.dress.things:
            slot = st.get("slot", it.slot)
            if slot in ("eyewear", "earrings"):
                continue
            c = WR.cut(it)
            want = MANY.get(slot, 60) * np.clip(fig.budget / 2400, .5, 1.6)
            v, f, tri, b, opened = small(it, want, fig.budget < 700)
            bone = it.info.get("bone") or ("head" if slot in ("head", "mask") else "spine_3")
            X = carried(c, ch.shape.V.astype(float), v, it.moves != "cloth" or slot == "head")
            if bone == "head":
                X = fig.hair_space(X)
                if it.info.get("hair") not in (None, "", "on") or slot == "head" and it.moves == "cloth":
                    X = self.clear(X, f)
                    X = self.lift(X, f)
                    self.hat = geom.Surface(X, f), it.info.get("hair") or "tuck"
            self.list.append((it, st, slot, bone, X, f, tri, b, opened))

    def clear(self, X, f):
        """Makes a hat as big as the simplified head with its hair needs."""
        F = self.fig.face
        E = F.E
        c = np.array([0, E[1] + .015, .035])
        head = np.array([n.split(".")[-1] in ("c_top", "c_fh0", "f0", "s0", "b0", "c_bk0", "s1", "b1", "b2", "c_bk1", "t1", "c_fh1", "f1") for n in F.names])
        d = F.P[head] - c
        r = np.linalg.norm(d, axis=1)
        t, h = geom.Surface(X, f).raycast(np.tile(c, (len(d), 1)), d / r[:, None], 1e-4, .4)
        ok = h >= 0
        k = np.percentile((r[ok] + .0085) / t[ok], 85) if ok.sum() > 3 else 1.03
        return c + (X - c) * float(np.clip(k, 1.0, 1.22))

    def lift(self, X, f):
        """The brim of an open hat never hangs before the big eyes"""
        F = self.fig.face
        E = F.E
        d = np.array([[x, y, 1.0] for x in (-.35, 0, .35) for y in (-.55, -.25)])
        c = np.array([0, E[1] - .01, .035])
        if (geom.Surface(X, f).raycast(np.tile(c, (6, 1)), geom.normalize(d), 1e-4, .4)[1] >= 0).any():
            return X  # a helmet that goes down before the face
        a = X[f].mean(1)
        P = np.concatenate([X[np.unique(f)], a, .5 * (X[f[:, 0]] + X[f[:, 1]]), .5 * (X[f[:, 1]] + X[f[:, 2]])])
        front = (np.abs(P[:, 0]) < .055) & (P[:, 2] > .085)
        if not front.any() or P[front, 1].min() < E[1] - .07:  # nothing in front of the face, or a ring below the chin
            return X
        top = max(e["c"][1] + e["h"] for e in F.eye.values())
        up = float(np.clip(top + .012 - P[front, 1].min(), 0, .045))
        k = np.clip((X[:, 2] - .0) / .10, .35, 1)  # mostly in front: the hat is pushed back a little
        return X + np.stack([0 * k, up * k, 0 * k], 1)

    def add(self):
        fig = self.fig
        mv, kit = fig.move, fig.kit
        for n, (it, st, slot, bone, X, f, tri, b, opened) in enumerate(self.list):
            look = WR.look(it, st)
            k = look.at(tri, b).reshape(-1, 4)
            pick = np.array([np.bincount(q[q >= 0]).argmax() if (q >= 0).any() else -1 for q in k])
            f, pick = f[pick >= 0], pick[pick >= 0]
            if not len(f):
                continue
            j = fig.bone(bone)
            if bone == "head":
                P = mv.head(X)
            else:
                W = np.zeros((len(X), len(fig.bones)), np.float32)
                W[:, j] = 1
                P = mv(X, W)
            keys = [look.key(q) for q in pick]
            q = np.concatenate([f, f[:, 2:]], 1)
            kit.add(P, j, q, keys, "thing", 50 + n)
            if opened > .02:
                kit.add(P - geom.vertex_normals(P, q) * .0022, j, q[:, [0, 2, 1, 1]], keys, "thing", 70 + n, lift=-.20)  # the inside lies a little deeper: engines draw both sides, and two faces in one place flicker

    # ---- glasses
    def glasses(self):
        fig = self.fig
        F, mv, kit = fig.face, fig.move, fig.kit
        for it, st in fig.dress.things:
            if st.get("slot", it.slot) != "eyewear":
                continue
            look = WR.look(it, st)
            order = np.argsort(-look.weight)
            glass = [k for k in order if look.kind[k] == "glass"]
            frame = [k for k in order if look.kind[k] != "glass"]
            tone = lambda k: PL.lch(look.col[k])[0]
            rim = look.key(frame[0]) if frame else PL.key("leather", (.03, .03, .035))
            name = it.id + " " + " ".join(it.info.get("tags", ()))
            dark = "sun" in name or "shades" in name or bool(glass) and tone(glass[0]) < .55
            mask = "goggle" in name or "visor" in name or "sport" in name or "swim" in name
            lens = look.key(glass[0]) if glass else PL.key("glass", (.02, .022, .03))
            if dark and glass and tone(glass[0]) > .35:
                lens = PL.key("glass", (.02, .022, .03))
            n = 2.2 if "round" in name else 4.5 if "slim" in name or "angular" in name or "rect" in name or "classic" in name else 3.0
            front = max(F.P[F.row["c_nas"], 2] + .004, *(F.eye[q]["o"][2] + F.eye[q]["R"] for q in "LR")) + .0035
            a = np.radians(np.arange(8) * 45 + 22.5)
            side = {}
            for q, k in (("L", 1), ("R", -1)):
                e = F.eye[q]
                w, h = max(e["w"] * 1.22, .0205), max(e["h"] * 1.30, .0165 if "slim" not in name else .0135)
                if mask:
                    w, h = w * 1.12, h * 1.22
                c, s = np.cos(a), np.sin(a)
                r = (np.abs(c) ** n + np.abs(s) ** n) ** (-1 / n)
                cx = k * max(k * e["c"][0], w + .0045)
                ring = lambda g: np.stack([cx + r * c * (w + g), e["c"][1] - .0005 + r * s * (h + g), front - .10 * np.abs(cx + r * c * (w + g)) - 1.6 * np.abs(cx + r * c * (w + g)) ** 2], 1)
                t = .0026 if "rimless" not in name else .0008
                V = np.concatenate([ring(t), ring(-t * .5) + [0, 0, .0004], ring(t) - [0, 0, .0045]])
                f = [[i, (i + 1) % 8, 8 + (i + 1) % 8, 8 + i] for i in range(8)] + [[16 + i, 16 + (i + 1) % 8, (i + 1) % 8, i] for i in range(8)]
                kit.add(mv.head(V), fig.bone("head"), f, rim, "thing", 81)
                if dark or mask:
                    L = ring(-t * .4) + [0, 0, .0002]
                    kit.add(mv.head(np.concatenate([L, L.mean(0)[None] + [0, 0, .0012]])), fig.bone("head"), [[8, i, (i + 1) % 8] for i in range(8)], lens, "thing", 82, lift=np.array([.0, .10, .16, .06, -.05, -.10, -.10, -.05]))
                side[q] = cx, w, e["c"][1]
            (xl, wl, y), (xr, wr, _) = side["L"], side["R"]
            z = front + .0006
            bar = np.array([[xl - wl + .002, y + .0045, z], [xr + wr - .002, y + .0045, z], [xr + wr - .002, y + .0010, z], [xl - wl + .002, y + .0010, z]])
            kit.add(mv.head(bar), fig.bone("head"), fig._facing(bar, [[0, 1, 2, 3]], np.array([0, 0, 1.0])), rim, "thing", 83)
            for k, x, w in ((1, xl, wl), (-1, xr, wr)):  # arms to the ears
                x0 = x + k * (w + .0018)
                ear = np.array([k * (abs(F.P[F.row["t2"], 0]) + .0035), F.E[1] + .004, .045])
                p0 = np.array([x0, y + .004, front - .10 * abs(x0) - 1.6 * x0 ** 2 - .001])
                p1 = np.array([k * (abs(F.P[F.row["o4"], 0]) + .0075), y + .004, F.P[F.row["o4"], 2] - .004])
                p1[0] = k * max(abs(p1[0]), abs(p0[0]))
                Q = np.concatenate([[p + [0, .0022, 0], p - [0, .0022, 0]] for p in (p0, p1, ear)])
                f = fig._facing(Q, [[0, 1, 3, 2], [2, 3, 5, 4]], np.array([k * 1.0, 0, .3]))
                kit.add(mv.head(Q), fig.bone("head"), f, rim, "thing", 84)

    def earrings(self):
        if self.fig.hooded:
            return
        fig = self.fig
        for it, st in fig.dress.things:
            if st.get("slot", it.slot) != "earrings" or not getattr(fig, "lobe", None):
                continue
            look = WR.look(it, st)
            u = it.V
            left = u[u[:, 0] > 0]
            tall = float(np.clip(np.ptp(left[:, 1]), .006, .045)) if len(left) else .01
            wide = float(np.clip(np.ptp(left[:, 2]), .006, .030)) if len(left) else .01
            for q, k in (("L", 1), ("R", -1)):
                p = fig.lobe[q]
                h, w = max(tall * .62, .0048), max(wide * .5, .0044, .22 * tall)
                c = p + [k * .003, -.004 - h * .85, .001]
                V = c + np.array([[0, h, 0], [0, -h, 0], [w * .6, 0, 0], [-w * .6, 0, 0], [0, 0, w], [0, 0, -w]])
                f = T.oriented([[0, 4, 2], [0, 2, 5], [0, 5, 3], [0, 3, 4], [1, 2, 4], [1, 5, 2], [1, 3, 5], [1, 4, 3]], V)
                fig.kit.add(fig.move.head(V), fig.bone("head"), f, look.key(look.main), "thing", 85)
