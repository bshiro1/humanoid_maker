"""Light versions of modelled plates, taken from the nets they were made of.

A simplifier that gets a thin double sheet with a rolled edge breaks it into shards. A plate is a net of rows and columns, so its light version is the same net with fewer of them:
one sheet instead of two, the rolled edge as a small roof along the very same border points. Rows and columns are left out as long as the surface moves by less than `TOL`; every tier takes
its points from those of the finer one. `build(..., nets=True)` in outfit_model.py uses it."""
from __future__ import annotations

import numpy as np
from outfit_kit import clean, geom, tris

TOL = {1: .00008, 2: .0005, 3: .0014, 4: .0028}  # metres the surface may move
FAR = {1: .040, 2: .060, 3: .110, 4: .200}  # longest edge
ROOF = {2: (0, 2, 3, 5), 3: (0, 2, 5), 4: (0, 2, 5)}  # points of the round of a rolled edge (9 in all, 0 .. 4 look outwards)


def pick(P, tol, far, cand=None, forced=(), least=1):
    """Which rows of a net P (m, n, 3) can stay, so that no point lies further than tol from the line between the kept ones."""
    m = len(P)
    cand = np.arange(m) if cand is None else np.unique(np.r_[0, cand, m - 1])
    forced = set(int(i) for i in forced)

    def go(tol):
        out, a = [0], 0
        while cand[a] < m - 1:
            best = a + 1
            for b in range(a + 1, len(cand)):
                i, j = cand[a], cand[b]
                s = P[j] - P[i]
                L = np.einsum("nd,nd->n", s, s)
                if b > a + 1:
                    if L.max() > far * far:
                        break
                    Q = P[i + 1:j] - P[i]
                    t = np.clip(np.einsum("knd,nd->kn", Q, s) / np.maximum(L, 1e-12), 0, 1)
                    if np.linalg.norm(Q - t[..., None] * s, axis=-1).max() > tol:
                        break
                best = b
                if int(cand[b]) in forced:
                    break
            out.append(int(cand[best]))
            a = best
        return np.array(out)

    out = go(tol)
    for f in (.85, .72, .6, .5):  # as many rows, but evenly spread
        q = go(tol * f)
        if len(q) != len(out):
            break
        out = q
    if len(out) - 1 < least:
        out = np.unique(np.r_[cand[np.round(np.linspace(0, len(cand) - 1, least + 1)).astype(int)], sorted(forced)].astype(int))
    return out


class Nets:
    """All nets of an item while `build` puts it together. add: one net with the numbers of its points, uv points and faces in the whole item."""

    def __init__(self):
        self.all = []  # [part, kind, ids, uvs, faces]

    def add(self, part, net, n, m, f):
        kind, ids, uvs, faces = net
        self.all.append([part, kind, ids + n, uvs + m, np.where(faces >= 0, faces + f, -1)])

    def map(self, to):
        for q in self.all:
            q[2] = to[q[2]]

    def faces(self, q, I, J, isl, keys, old):
        """Faces of net q with the rows I and columns J. isl: piece of the picture per face, keys: piece * (old + 1) + uv point, sorted."""
        _, _, ids, uvs, face = q
        a, b = (x.ravel() for x in np.meshgrid(np.arange(len(I) - 1), np.arange(len(J) - 1), indexing="ij"))
        i0, i1, j0, j1 = I[a], I[a + 1], J[b], J[b + 1]
        c = face[i0, j0]
        c = np.where(c >= 0, c, face[(i0 + i1 - 1) // 2, (j0 + j1 - 1) // 2])
        c = np.where(c >= 0, c, face.max())
        k = isl[c][:, None].astype(np.int64) * (old + 1) + np.stack([uvs[i0, j0], uvs[i1, j0], uvs[i1, j1], uvs[i0, j1]], 1)
        u = np.minimum(np.searchsorted(keys, k), len(keys) - 1)
        bad = (keys[u] != k).any(1)
        F = np.stack([ids[i0, j0], ids[i1, j0], ids[i1, j1], ids[i0, j1]], 1)
        return F[~bad].astype(np.int32), u[~bad].astype(np.int32)

    def tiers(self, parts, X, isl, keys, old, want, extra=lambda t: 0):
        """{tier: (F, uvF, part of every face)} and the set of parts that have nets. want: {tier: triangles}; extra(tier): triangles of what has no net."""
        have = {q[0] for q in self.all}
        size = {i: np.linalg.norm(np.ptp(parts[i].V, axis=0)) for i in have}
        cut = [[1 + np.nonzero([(isl[np.maximum(f.take(i, ax), 0)] != isl[np.maximum(f.take(i + 1, ax), 0)]).any() for i in range(f.shape[ax] - 1)])[0] for ax in (0, 1)] for f in (q[4] for q in self.all)]
        P = [X[q[2]] for q in self.all]
        ring = [[bool((q[2][0] == q[2][-1]).all()), bool((q[2][:, 0] == q[2][:, -1]).all())] for q in self.all]
        before, out = [None] * len(self.all), {}
        for t in sorted(want):
            k = 1.0
            for _ in range(30):
                rows, F, U, W = self._rows(parts, P, ring, cut, before, size, t, TOL[t] * k), [], [], []
                for q, r in zip(self.all, rows):
                    if r is not None:
                        f, u = self.faces(q, *r, isl, keys, old)
                        F.append(f), U.append(u), W.append(np.full(len(f), q[0]))
                F, U, W = clean(np.concatenate(F), np.concatenate(U), np.concatenate(W))
                if tris(F) + extra(t) <= want[t] * 1.04:
                    break
                k *= 1.16
            out[t] = F, U, W
            before = [r or b for r, b in zip(rows, before)]
        return out, have

    def _rows(self, parts, P, ring, cut, before, size, t, tol):
        rows, main = [], {}
        for n, (part, kind, ids, _, _) in enumerate(self.all):  # the outer sheets first, the rest follows their borders
            p, c = P[n], before[n] or (None, None)
            if kind != "net" or size[part] < {1: 0, 2: 0, 3: .006, 4: .013}[t]:
                rows.append(None)
                continue
            near = parts[part].lean  # metres that something else lies close to it: there the surface may move less
            q = min(tol, near) if near else tol
            r = pick(p, q, FAR[t], c[0], cut[n][0], 3 if ring[n][0] else 1), pick(p.transpose(1, 0, 2), q, FAR[t], c[1], cut[n][1], 3 if ring[n][1] else 1)
            rows.append(r)
            main.setdefault(part, []).append((ids, r))
        for n, (part, kind, ids, _, _) in enumerate(self.all):
            c, edge = before[n] or (None, None), parts[part].edge
            if kind == "in" and t == 1:  # the inside has the rows of the outside
                if part - 1 in main:  # it runs the other way
                    r = main[part - 1][0][1]
                    rows[n] = r[0], ids.shape[1] - 1 - r[1][::-1]
                else:
                    rows[n] = np.arange(ids.shape[0]), np.arange(ids.shape[1])
            elif kind == "rim" and part in main and (t == 1 or not parts[part].rolled):
                b = np.unique(np.concatenate([np.r_[i[r[0], 0], i[r[0], -1], i[0, r[1]], i[-1, r[1]]] for i, r in main[part]]))
                I = np.nonzero(np.isin(ids[:, 0], b))[0]
                rows[n] = np.unique(np.r_[0, I, len(ids) - 1]), np.arange(ids.shape[1]) if t == 1 and not parts[part].rolled else np.array([0, ids.shape[1] - 1])
            elif kind == "tube" and size[part] >= {1: 0, 2: 0, 3: .006, 4: .013}[t]:
                p = P[n]
                if edge and part - edge in main:
                    if t == 4 and parts[part].fabric == parts[part - edge].fabric:
                        continue  # of the same metal: the shading shows it
                    b = np.concatenate([np.concatenate([P0[r[0], 0], P0[r[0], -1], P0[0, r[1]], P0[-1, r[1]]]) for P0, r in [(P[k], rows[k]) for k, q in enumerate(self.all) if q[0] == part - edge and q[1] == "net"]])
                    mid = p[:-1].mean(0)
                    d = np.linalg.norm(b[:, None] - mid[None], axis=2)
                    if t == 1:
                        J = pick(p.transpose(1, 0, 2), tol, FAR[t], None, cut[n][1], 3)
                        J = np.unique(np.r_[J, d.argmin(1)[d.min(1) < .006]])
                    else:
                        J = d.argmin(1)[d.min(1) < .006]
                        if c[1] is not None and len(J):
                            J = c[1][np.abs(c[1][:, None] - J[None]).argmin(0)]
                    J = np.unique(np.r_[0, J, len(mid) - 1, cut[n][1]]).astype(int)
                    I = np.arange(len(p)) if t == 1 else np.array(ROOF[t] + ((len(p) - 1,) if t == 2 else ()))
                    rows[n] = I, J
                else:
                    rows[n] = pick(p, tol, FAR[t], c[0], cut[n][0], 3 if ring[n][0] else 1), pick(p.transpose(1, 0, 2), tol, FAR[t], c[1], cut[n][1], 3 if ring[n][1] else 1)
        return rows
