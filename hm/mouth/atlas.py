"""What the mouth is made of: 32 teeth with coordinates of their own, gums that know how far the next tooth is, the tongue.

All of it is measured once on the neutral base model and is the same for every character, so pictures painted with these
coordinates can be reused when the face changes. Lengths are in millimetres.

Teeth are numbered 0-7 upper left (0 = front, 7 = wisdom tooth; left is the character's left), 8-15 upper right, 16-23 lower
left, 24-31 lower right."""
from __future__ import annotations

import functools

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .. import geom, model, tiers

NAMES = [q + str(i + 1) for q in ("UL", "UR", "LL", "LR") for i in range(8)]
TYPES = ("central incisor", "lateral incisor", "canine", "first premolar", "second premolar", "first molar", "second molar", "wisdom tooth")
FRONT, BACK = 640 / 4096, 384 / 4096  # width of a cell in the 2:1 tooth picture: front teeth get more pixels


@functools.lru_cache(maxsize=1)
def teeth():
    """dict of arrays per tooth: centre of the neck (c), directions (a: to the biting edge, f: outward, t: away from the midline),
    length, half width, half depth, plus `of_vertex` (base vertex -> tooth or -1) and `uv0`, `uvs`: the island in the base uv map."""
    b = model.base()
    V = b.V.astype(np.float64) * 1000
    f = b.faces_of("teeth")
    n, lab = geom.connected_components(b.nv, b.F[f])
    ids = np.unique(lab[b.F[f][:, 0]])
    part = []
    for q in ids:
        ff = f[lab[b.F[f][:, 0]] == q]
        v = np.unique(b.F[ff])
        ring = np.unique(geom.boundary_edges(b.F[ff]))
        c = V[ring].mean(0)
        far = V[v][np.argsort(-np.abs(V[v][:, 1] - c[1]))[:6]].mean(0)
        part.append(dict(v=v, faces=ff, c=c, a=geom.normalize(far - c), mid=V[v].mean(0)))
    y = np.array([p["mid"][1] for p in part])
    upper = np.array([p["a"][1] < 0 for p in part])
    order = []
    for up in (True, False):
        for sign in (1, -1):
            side = [i for i in range(len(part)) if upper[i] == up and part[i]["mid"][0] * sign > 0]
            order.append(sorted(side, key=lambda i: -part[i]["mid"][2]))
    out = {k: np.zeros((32, 3)) for k in ("c", "a", "f", "t")}
    out |= {k: np.zeros(32) for k in ("length", "width", "depth")}
    of_vertex = np.full(b.nv, -1, np.int32)
    uv0, uvs = np.zeros((32, 2)), np.zeros(32)
    faces = np.full(b.F.shape[0], -1, np.int32)
    for j, (r, l) in enumerate(((1, 0), (3, 2))):  # one arch from the right end to the left end
        arch = [part[i] for i in order[r][::-1]] + [part[i] for i in order[l]]
        num = [r * 8 + 7 - i for i in range(8)] + [l * 8 + i for i in range(8)]
        C = np.array([p["mid"] for p in arch])
        T = np.gradient(C, axis=0)
        for i, (p, k) in enumerate(zip(arch, num)):
            a = p["a"]
            o = np.cross(T[i], a)
            o = geom.normalize(o - a * (o @ a))
            if o @ (C[i] - [0, C[i, 1], 95.0]) < 0:
                o = -o
            t = np.cross(o, a)
            t = t if t @ T[i] * (1 if k // 8 in (0, 2) else -1) > 0 else -t
            q = V[p["v"]] - p["c"]
            out["c"][k], out["a"][k], out["f"][k], out["t"][k] = p["c"], a, o, t
            out["length"][k], out["width"][k], out["depth"][k] = (q @ a).max(), np.abs(q @ t).max(), np.abs(q @ o).max()
            of_vertex[p["v"]] = k
            faces[p["faces"]] = k
            u = b.uv[np.unique(b.uv_faces[p["faces"]])]
            uv0[k], uvs[k] = (u.min(0) + u.max(0)) / 2, (u.max(0) - u.min(0)).max() / 2
    return out | dict(of_vertex=of_vertex, of_face=faces, uv0=uv0, uvs=uvs, upper=np.arange(32) < 16)


def cells():
    """Centre and half size (in u) of every tooth's place in the tooth picture (width 1, height 0.5)."""
    c, h = np.zeros((32, 2)), np.zeros(32)
    for k in range(32):
        q, i = divmod(k, 8)
        row = 0 if q < 2 else 1
        at = i if q % 2 == 0 else -1 - i  # left side to the right of the middle
        if i < 3:
            c[k], h[k] = (.5 + (at + .5) * FRONT, .5 - (row + .5) * FRONT), FRONT / 2
        else:
            j = at - 3 if at >= 0 else at + 3
            c[k], h[k] = (.5 + (j + .5) * BACK, .5 - 2 * FRONT - (row + .5) * BACK), BACK / 2
    return c, h


def tooth_uv(uv, tooth):
    """Move uvs of the base map into the cells of the tooth picture (u 0-1, v 0-1)."""
    T = teeth()
    c, h = cells()
    q = (uv - T["uv0"][tooth]) / T["uvs"][tooth][:, None] * .965
    q = q * np.maximum(np.hypot(q[:, 0], q[:, 1]), 1e-6)[:, None] ** -.28  # more room for the biting edge in the middle
    p = c[tooth] + q * h[tooth][:, None]
    return np.stack([p[:, 0], p[:, 1] * 2], 1).astype(np.float32)


def local(X, tooth):
    """Coordinates on a tooth: sideways (away from the midline), outward, height above the neck."""
    T = teeth()
    q = X - T["c"][tooth]
    return np.stack([np.einsum("ni,ni->n", q, T[k][tooth]) for k in ("t", "f", "a")], 1)


# ---------------------------------------------------------------- meshes at every level, bound to the base model
def _uv_owner(F, uvF, of_vertex, n):
    out = np.zeros(n, np.int64)
    out[uvF.ravel()] = of_vertex[F.ravel()]
    return out


@functools.lru_cache(maxsize=12)
def template(part, level=0, lod=0):
    """A part of the mouth as (bind, F, uv, uvF, tooth per vertex, tooth per face); `bind` places it on any character. Teeth know a level 1.5, see teeth_of_tier2."""
    if part == "teeth" and level == 1.5:
        return teeth_of_tier2()
    b = model.base()
    if lod:
        R = tiers.reduced(lod, part)
        bind, F, uv, uvF, near = R["fit"], R["F"], R["uv"], R["uvF"], R["vertices"]
        if lod == 4 and part == "teeth":
            return few_teeth()
        if lod == 4 and part == "tongue":  # with the stored gums (260) and few_teeth this keeps the mouth under 600
            from .. import lod as simple

            q = simple.simplify(bind @ b.V.astype(np.float64), F, uv, uvF, 108)
            bind, F, uv, uvF, near = bind[q.vertices], q.F, uv[q.uvs], q.uvF, near[q.vertices]
    else:
        L = b.level(level)
        sel = L["part"] == b.part_names.index(part)
        S = L["S"]
        n = b.nv if S is None else S.shape[0]
        _, F, uv, uvF, keep = tiers.compact_mesh(np.zeros((n, 3), np.float32), L["faces"][sel], L["uv"], L["uv_faces"][sel])
        bind = (sp.identity(b.nv, format="csr", dtype=np.float32) if S is None else S.tocsr())[keep].astype(np.float32)
        rows = np.repeat(np.arange(bind.shape[0]), np.diff(bind.indptr))
        o = np.lexsort((-bind.data, rows))
        near = bind.indices[o[bind.indptr[:-1]]]  # the base vertex that counts most
    out = dict(bind=bind.tocsr(), F=np.asarray(F, np.int32), uv=np.asarray(uv, np.float32), uvF=np.asarray(uvF, np.int32))
    if part == "teeth":
        t = teeth()["of_vertex"][near]
        out |= dict(tooth=t, tooth_face=t[out["F"][:, 0]], uv=tooth_uv(out["uv"], _uv_owner(out["F"], out["uvF"], t, len(uv))))
    return out


@functools.lru_cache(maxsize=1)
def teeth_of_tier2():
    """Front teeth and premolars round enough for a laugh in a close-up, the twelve molars behind them plain: a third fewer triangles, and nobody sees which."""
    out = []
    for level, front in ((1, True), (0, False)):
        G = template("teeth", level)
        f = (G["tooth_face"] % 8 < 5) == front
        v, F = np.unique(G["F"][f], return_inverse=True)
        t, uvF = np.unique(G["uvF"][f], return_inverse=True)
        out.append(dict(bind=G["bind"][v], F=F.reshape(G["F"][f].shape), uv=G["uv"][t], uvF=uvF.reshape(G["F"][f].shape), tooth=G["tooth"][v], tooth_face=G["tooth_face"][f]))
    a, b = out
    b["F"], b["uvF"] = b["F"] + len(a["tooth"]), b["uvF"] + len(a["uv"])
    both = {k: np.concatenate([a[k], b[k]]) for k in ("F", "uv", "uvF", "tooth", "tooth_face")}
    return both | dict(bind=sp.vstack([a["bind"], b["bind"]]).tocsr().astype(np.float32), F=both["F"].astype(np.int32), uvF=both["uvF"].astype(np.int32))


def few_teeth():
    """The medium tier: front teeth and premolars as small rounded boxes (228 triangles) laid on the surface of the full teeth."""
    b, T = model.base(), teeth()
    G = template("teeth", 1)
    X = G["bind"] @ b.V.astype(np.float64) * 1000
    corners = np.zeros((len(X), 2))
    corners[G["F"].ravel()] = G["uv"][G["uvF"].ravel()]
    rows, F, own, src = [], [], [], []
    for k in range(32):
        if k % 8 > 4:
            continue
        S = geom.Surface(X, G["F"][G["tooth_face"] == k])
        c, a, t, f = T["c"][k], T["a"][k], T["t"][k] * T["width"][k], T["f"][k] * T["depth"][k]
        L = T["length"][k]
        mid = X[G["tooth"] == k] - c
        c = c + T["f"][k] * np.median(mid @ T["f"][k])

        def skin(h, x, y):
            """Weights of the surface point at height h in direction (x, y)."""
            d = geom.normalize(x * t + y * f)
            dist, tri = S.raycast((c + a * L * h)[None], d[None])
            w = np.zeros(len(X))
            if tri[0] < 0:
                w[np.nonzero(G["tooth"] == k)[0][np.argmin(np.linalg.norm(X[G["tooth"] == k] - c - a * L * h - d * 3, axis=1))]] = 1
                return w
            p = c + a * L * h + d * dist[0]
            q = S.T[tri[0]]
            e0, e1, e2 = X[q[1]] - X[q[0]], X[q[2]] - X[q[0]], p - X[q[0]]
            m = np.linalg.lstsq(np.stack([e0, e1], 1), e2, rcond=None)[0]
            w[q] = 1 - m.sum(), m[0], m[1]
            return w

        cols = [(-1, -.15), (-.72, .75), (.72, .75), (1, -.15)] if k % 8 < 3 else [(-1, 0), (0, 1), (1, 0)]
        n0, w = len(rows), len(cols)
        neck = [skin(.10, *q) for q in cols]
        hs = (.62, .94) if k % 8 < 3 else (.88,)
        body = [[skin(h, *q) for q in cols] for h in hs]
        rows += [n + .60 * (n - m) for n, m in zip(neck, body[0])]  # reach up behind the coarse gum line
        for r in body:
            rows += r
        rows.append(skin(.85, 0, -1))
        back = len(rows) - 1
        for r in range(len(hs)):
            F += [[n0 + r * w + i, n0 + r * w + i + 1, n0 + (r + 1) * w + i + 1, n0 + (r + 1) * w + i] for i in range(w - 1)]
        e = n0 + len(hs) * w
        F += [[e + i, e + i + 1, back, back] for i in range(w - 1)]
        own += [k] * (len(rows) - n0)
    R = sp.csr_matrix(np.array(rows))
    own, F = np.array(own), np.array(F)
    P = R @ X
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    k = own[F[:, 0]]
    flip = np.einsum("ij,ij->i", n, P[F].mean(1) - (T["c"][k] + T["a"][k] * T["length"][k][:, None] * .4)) < 0
    F[flip] = np.where(F[flip][:, 2:3] == F[flip][:, 3:4], F[flip][:, [1, 0, 2, 3]], F[flip][:, ::-1])
    F = geom.as_quads(F.astype(np.int32))
    return dict(bind=(R @ G["bind"]).tocsr().astype(np.float32), F=F, uv=(R @ corners).astype(np.float32), uvF=F.copy(), tooth=own, tooth_face=own[F[:, 0]])


def ordered_loops(F):
    """Open borders of a mesh as closed vertex loops, in the direction of the faces beside them."""
    e = geom.boundary_edges(F)
    T = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]])
    n = int(F.max()) + 1
    have = set((T[:, 0].astype(np.int64) * n + T[:, 1]).tolist())
    nxt = {}
    for p, q in e.tolist():
        if p * n + q not in have:
            p, q = q, p
        nxt[p] = q
    out = []
    while nxt:
        s, c = next(iter(nxt.items()))
        loop = [s]
        del nxt[s]
        while c != s and c in nxt:
            loop.append(c)
            c = nxt.pop(c)
        if c == s:
            out.append(np.array(loop))
    return out


def _gum_map():
    """Per jaw: centre and front direction in the base uv map, angle and distance of the tooth row around that centre."""
    G = template("gums")
    T, V = teeth(), model.base().V.astype(np.float64) * 1000
    X = G["bind"] @ V
    out = []
    for arch in (range(0, 16), range(16, 32)):
        U = {}
        for loop in ordered_loops(G["F"]):
            d = np.linalg.norm(T["c"] - X[loop].mean(0), axis=1)
            k = int(d.argmin())
            if d[k] < 4 and k in arch:
                hit = np.isin(G["F"], loop)
                U[k] = G["uv"][np.unique(G["uvF"][hit])].mean(0)
        a = arch[0]
        back = (U[a + 7] + U[a + 15]) / 2
        front = (U[a] + U[a + 8]) / 2
        c = back + .10 * (front - back)
        e = geom.normalize(front - c)
        q = np.array([U[k] for k in arch]) - c
        s = np.array([q @ [e[1], -e[0]], q @ e]).T
        th = np.arctan2(s[:, 0], s[:, 1])
        o = np.argsort(th)
        out.append((c, e, th[o], np.hypot(s[:, 0], s[:, 1])[o]))
    return out


def gum_uv(uv):
    """Unroll the base map: the upper jaw fills the top half, the lower jaw the bottom half, and the outer side of the gums, which
    people see, gets most of the room."""
    J = gum_map()
    out = np.zeros_like(uv, np.float64)
    side = np.argmin([np.linalg.norm(uv - c - .5 * e * r.mean(), axis=1) for c, e, _, r in J], 0)
    for j, (c, e, th, r) in enumerate(J):
        q = uv - c
        s = np.stack([q @ [e[1], -e[0]], q @ e], 1)
        rho, a = np.hypot(s[:, 0], s[:, 1]), np.arctan2(s[:, 0], s[:, 1])
        row = np.interp(a, th, r)
        x = rho / row
        y = np.where(x < .84, .62 * x, .62 * .84 + 1.75 * (x - .84))
        k = r.mean() * 1.62
        p = np.stack([np.sin(a), np.cos(a)], 1) * (y * row / k)[:, None]
        out = np.where((side == j)[:, None], [.5, .53 if j == 0 else .03] + p * [.485, .44], out)
    return out.astype(np.float32)


@functools.lru_cache(maxsize=1)
def gum_map():
    return _gum_map()


@functools.lru_cache(maxsize=6)
def gum(level=0, lod=0):
    """The gums with every tooth socket closed by a small healed ridge.

    dict as `template`, plus `fill`: per face the tooth whose socket it closes (-1 for ordinary gum)."""
    b, T = model.base(), teeth()
    G = template("gums", level, lod)
    X0 = G["bind"] @ b.V.astype(np.float64) * 1000
    F, uvF, uv, bind = [G["F"]], [G["uvF"]], [G["uv"]], [G["bind"]]
    fill = [np.full(len(G["F"]), -1, np.int32)]
    nv, nu = len(X0), len(G["uv"])
    look = {}
    for f, g in zip(G["F"].tolist(), G["uvF"].tolist()):
        for i in range(4):
            look[(f[i], f[(i + 1) % 4])] = (g[i], g[(i + 1) % 4])
    taken = set()
    for loop in ordered_loops(G["F"]):
        m = len(loop)
        P = X0[loop]
        d = np.linalg.norm(T["c"] - P.mean(0), axis=1)
        k = int(d.argmin())
        if d[k] > 4.0 or k in taken or np.ptp(P, 0).max() > 20:
            continue
        taken.add(k)
        U = np.array([look[(loop[i], loop[(i + 1) % m])][0] for i in range(m)])
        if np.ptp(uv[0][U], 0).max() > .4:
            U0 = np.zeros((m, 2)) + uv[0][U].mean(0)
        else:
            U0 = uv[0][U]
        D = lambda r: sp.csr_matrix(r)
        ring = D(.52 * np.eye(m) + .48 / m) @ G["bind"][loop]
        mid = D(np.full((1, m), 1 / m)) @ G["bind"][loop]
        bind += [ring, mid]
        uv += [U0 * .52 + U0.mean(0) * .48, U0.mean(0)[None]]
        i = np.arange(m)
        j = (i + 1) % m
        F += [np.stack([loop[j], loop[i], nv + i, nv + j], 1), np.stack([nv + j, nv + i, np.full(m, nv + m), np.full(m, nv + m)], 1)]
        uvF += [np.stack([U[j], U[i], nu + i, nu + j], 1), np.stack([nu + j, nu + i, np.full(m, nu + m), np.full(m, nu + m)], 1)]
        fill += [np.full(2 * m, k, np.int32)]
        nv, nu = nv + m + 1, nu + m + 1
    return dict(bind=sp.vstack(bind).tocsr().astype(np.float32), F=np.concatenate(F).astype(np.int32), uv=gum_uv(np.concatenate(uv)), uvF=np.concatenate(uvF).astype(np.int32),
                fill=np.concatenate(fill), open=len(G["F"]))


# ---------------------------------------------------------------- where things are, for painting
@functools.lru_cache(maxsize=4)
def gum_fields(level=2, lod=0):
    """Per vertex of the finely divided gums: millimetres to the gum line, number of the nearest tooth, how much it lies between two
    teeth, position, and 1 on the outer side (0 toward the tongue)."""
    b, T = model.base(), teeth()
    G = gum(level, lod)
    X = G["bind"] @ b.V.astype(np.float64) * 1000
    pts, own = [], []
    for k in range(32):
        r = np.unique(G["F"][G["fill"] == k])
        if len(r):
            edge = np.unique(G["F"][:G["open"]])
            r = r[np.isin(r, edge)]
            pts.append(X[r])
            own.append(np.full(len(r), k))
    tree = cKDTree(np.concatenate(pts))
    own = np.concatenate(own)
    d, i = tree.query(X)
    k = own[i]
    side = np.einsum("ni,ni->n", X - T["c"][k], T["t"][k]) / T["width"][k]
    N = geom.vertex_normals(X, G["F"])
    out = np.clip(np.einsum("ni,ni->n", X - T["c"][k], T["f"][k]) / 3.5 + .35 * np.einsum("ni,ni->n", N, T["f"][k]), -1, 1)
    inside = np.zeros(len(X))
    inside[np.unique(G["F"][G["fill"] >= 0])] = 1
    inside[np.unique(G["F"][:G["open"]])] = 0
    away = np.einsum("ni,ni->n", X - T["c"][k], T["a"][k])  # up the root is negative
    return dict(X=X, d=np.where(inside > 0, 0, d), tooth=k, side=side, out=out, away=away, N=N, F=G["F"], uv=G["uv"], uvF=G["uvF"])


@functools.lru_cache(maxsize=4)
def tongue_fields(level=2, lod=0):
    b = model.base()
    G = template("tongue", level, lod)
    X = G["bind"] @ b.V.astype(np.float64) * 1000
    N = geom.vertex_normals(X, G["F"])
    return dict(X=X, N=N, **G)
