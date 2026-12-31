"""Builds data/base/lods.npz: the reduced body topologies of tiers 3 and 4 (and spare ones for the small parts).

    python tools/build_lods.py            about a minute

The reduction is computed once on the template and stored as indices, so every character only needs a sparse matrix product.
It looks at a dozen example shapes at the same time (closed eyes, open mouth, smile, fists, bent limbs, a heavy body ...): a
vertex may only go when it is not missed in any of them. That keeps the loops that eyelids, lips and joints need.
"""
from __future__ import annotations

import heapq
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numba as nb  # noqa: E402
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.sparse.linalg import splu  # noqa: E402

from hm import geom, lod, model, poses  # noqa: E402
from hm.character import Character  # noqa: E402

BUDGET = {  # tier: (triangles of the skin mesh, share per region)
    3: (22600, {"head": .445, "mouth": .012, "hands": .215, "feet": .062, "limbs": .266}),
    4: (8300, {"head": .455, "mouth": .012, "hands": .230, "feet": .055, "limbs": .248}),
}
SMALL = {"teeth": {3: 1300, 4: 420}, "gums": {3: 700, 4: 260}, "tongue": {3: 420, 4: 150}}


# ---------------------------------------------------------------- example shapes
def examples(b):
    """(name, points, weight): everything the reduced mesh has to be good at."""
    E = lambda **w: model.expression_delta(w, b)
    both = lambda **w: E(**{k + s: v for k, v in w.items() for s in ("Left", "Right")})
    V, J = b.V.astype(np.float64), b.joints.astype(np.float64)
    out = [("rest", V, 1.0), ("blink", V + both(eyeBlink=1.0), .9), ("half", V + both(eyeBlink=.5, browDown=.6), .4), ("open", V + E(jawOpen=.8), .7), ("sealed", V + E(jawOpen=.7, mouthClose=.7), .4),
           ("smile", V + both(mouthSmile=1, cheekSquint=.8, mouthUpperUp=.3), .8), ("pucker", V + E(mouthPucker=1, browInnerUp=1) + both(browOuterUp=1, eyeWide=1), .7), ("sad", V + both(mouthFrown=1, mouthStretch=.7, noseSneer=.8, mouthLowerDown=.6), .7)]
    rot = {"spine_1": [.25, .15, 0], "neck": [.2, .4, 0]}
    for s, k in (("left", 1), ("right", -1)):
        rot |= {f"{s}_arm": [-.5, 0, k * .9], f"{s}_elbow": [-1.0, -k * 1.4, 0], f"{s}_leg": [-1.35, 0, k * .1], f"{s}_knee": [1.6, 0, 0], f"{s}_foot": [-.35, 0, 0], f"{s}_hand": [0, 0, k * .7], f"{s}_toe_base": [-.4, 0, 0]}
        for f in ("index", "middle", "ring", "pinky"):
            rot |= {f"{s}_hand_{f}_{i}": [0, 0, -k * a] for i, a in ((1, 1.2), (2, 1.5), (3, 1.0))}
        rot |= {f"{s}_hand_thumb_2": [0, k * .5, 0], f"{s}_hand_thumb_3": [0, k * .7, 0]}
    out.append(("bent", model.skin(V, model.pose_transforms(J, rot, b)[1], b=b), .8))
    rot = {"spine_2": [-.15, -.2, .1], "neck": [-.2, -.3, .1], "left_arm": [0, 0, -.65], "right_arm": [.6, 0, .6], "left_leg": [.35, 0, 0], "right_leg": [-.5, 0, -.4], "left_hand": [0, 0, -.6], "right_hand": [0, .5, .6], "right_knee": [.7, 0, 0], "left_elbow": [0, -.7, 0], "right_elbow": [-.6, .6, 0]}
    out.append(("twisted", model.skin(V, model.pose_transforms(J, rot, b)[1], b=b), .5))
    for n, p, w in (("heavy", {"identity.sex": 1, "body.bmi": 37, "identity.age": 60, "identity.african": 1}, .5), ("thin", {"identity.sex": 0, "body.bmi": 18, "identity.asian": 1}, .5), ("strong", {"identity.sex": 1, "body.muscle": 1.2, "identity.european": 1}, .4)):
        out.append((n, Character({"params": p, "seed": 5}).shape.V.astype(np.float64), w))
    return out


# ---------------------------------------------------------------- reduction over several shapes at once
@nb.njit(cache=True)
def _cost(QS, VS, sw, u, v):
    e = 0.0
    for k in range(len(sw)):
        e += sw[k] * lod._err(QS[k], u, v, VS[k, v])
    return e


@nb.njit(cache=True)
def _flips(VS, T, head, nxt, dead, u, v, lim, b1):
    """Would the collapse turn a triangle over in any example shape?"""
    n = lod._corners(u, head, nxt, dead, T, b1)
    for i in range(n):
        t, c = b1[i] // 3, b1[i] % 3
        a, b = T[t, (c + 1) % 3], T[t, (c + 2) % 3]
        if a == v or b == v:
            continue
        for k in range(1, len(VS)):
            X = VS[k]
            ox, oy, oz = lod._nrm(X[u], X[a], X[b])
            nx, ny, nz = lod._nrm(X[v], X[a], X[b])
            if ox * nx + oy * ny + oz * nz < lim * np.sqrt((ox * ox + oy * oy + oz * oz) * (nx * nx + ny * ny + nz * nz)):
                return True
    return False


@nb.njit(cache=True)
def _best(u, VS, UV, T, TU, QS, sw, imp, head, nxt, dead, kind, mirror, nmin, sharp, limit, b1, b2, b3):
    n = lod._corners(u, head, nxt, dead, T, b3)
    bc, bv = np.inf, -1
    if kind[u] == 2 or n >= len(b3):
        return bc, bv
    V = VS[0]
    for i in range(n):
        t, c = b3[i] // 3, b3[i] % 3
        for s in (1, 2):
            v = T[t, (c + s) % 3]
            if (mirror[u] == u and mirror[v] != v) or mirror[u] == v:
                continue
            l2 = (V[u][0] - V[v][0]) ** 2 + (V[u][1] - V[v][1]) ** 2 + (V[u][2] - V[v][2]) ** 2
            if l2 > limit[u] * limit[u]:
                continue
            w = max(imp[u], .25 * imp[v])
            if sharp * l2 * imp[u] >= bc:
                continue
            e = _cost(QS, VS, sw, u, v) * w + sharp * l2 * imp[u]
            if e >= bc:
                continue
            edge = False
            if kind[u] == 1:  # seam or border vertices may only slide along their line
                cnt, ua, ub = 0, -1, -1
                for j in range(n):
                    q, d = b3[j] // 3, b3[j] % 3
                    for e2 in range(3):
                        if T[q, e2] == v:
                            if cnt == 0:
                                ua, ub = TU[q, d], TU[q, e2]
                            elif TU[q, d] != ua or TU[q, e2] != ub:
                                edge = True
                            cnt += 1
                if cnt == 1:
                    edge = True
                if not edge or kind[v] == 0:
                    continue
            if lod._allowed(u, v, V, UV, T, TU, head, nxt, dead, kind, edge, nmin, b1, b2) and not _flips(VS, T, head, nxt, dead, u, v, .05, b1):
                bc, bv = e, v
    return bc, bv


@nb.njit(cache=True)
def _run(VS, UV, T, TU, QS, sw, imp, kind, mirror, region, goal, nmin, sharp, limit):
    """Collapses the cheapest vertices until every region is down to its goal."""
    nv, nt = VS.shape[1], len(T)
    head, nxt = np.full(nv, -1, np.int32), np.full(3 * nt, -1, np.int32)
    live = np.zeros(len(goal), np.int64)
    for t in range(nt):
        live[region[T[t, 0]]] += 1
        for c in range(3):
            nxt[3 * t + c] = head[T[t, c]]
            head[T[t, c]] = 3 * t + c
    dead, gone = np.zeros(nt, np.bool_), np.zeros(nv, np.bool_)
    b1, b2, b3, ring = np.zeros(96, np.int32), np.zeros(96, np.int32), np.zeros(96, np.int32), np.zeros(400, np.int32)
    stamp = np.zeros(nv, np.int64)
    heap = [(0.0, np.int64(0), np.int64(0), np.int64(-1))]
    heap.pop()
    for u in range(nv):
        if head[u] >= 0:
            c, v = _best(u, VS, UV, T, TU, QS, sw, imp, head, nxt, dead, kind, mirror, nmin, sharp, limit, b1, b2, b3)
            if v >= 0:
                heap.append((c, np.int64(u), np.int64(0), np.int64(v)))
    heapq.heapify(heap)
    while heap and np.any(live > goal):
        c, u, s, v = heapq.heappop(heap)
        if gone[u] or gone[v] or s != stamp[u] or live[region[u]] <= goal[region[u]]:
            continue
        pairs = 1
        mu = mv = -1
        if mirror[u] != u:
            mu, mv = mirror[u], mirror[v]
            if gone[mu] or gone[mv] or kind[mu] == 2:
                continue
            pairs = 2
        ok = True
        for k in range(pairs):
            a, b = (u, v) if k == 0 else (mu, mv)
            c2, v2 = _best(a, VS, UV, T, TU, QS, sw, imp, head, nxt, dead, kind, mirror, nmin, sharp, limit, b1, b2, b3)
            if v2 != b:
                if k == 0:
                    ok = False
                    if v2 >= 0:
                        stamp[u] += 1
                        heapq.heappush(heap, (c2, np.int64(u), stamp[u], np.int64(v2)))
                    break
                if not lod._allowed(a, b, VS[0], UV, T, TU, head, nxt, dead, kind, kind[a] == 1, nmin, b1, b2):
                    ok = False
                    break
        if not ok:
            continue
        for k in range(pairs):
            a, b = (u, v) if k == 0 else (mu, mv)
            live[region[a]] -= lod._collapse(a, b, T, TU, head, nxt, dead, b1)
            gone[a] = True
            for j in range(len(QS)):
                for i in range(11):
                    QS[j, b, i] += QS[j, a, i]
            imp[b] = max(imp[b], imp[a] * .9)
        for k in range(pairs):
            b = v if k == 0 else mv
            n = lod._corners(b, head, nxt, dead, T, b1)
            m = 1
            ring[0] = b
            for i in range(n):
                t, cc = b1[i] // 3, b1[i] % 3
                for s2 in (1, 2):
                    if m < len(ring):
                        ring[m] = T[t, (cc + s2) % 3]
                        m += 1
            for i in range(m):
                w = ring[i]
                dup = False
                for j in range(i):
                    if ring[j] == w:
                        dup = True
                        break
                if dup or gone[w]:
                    continue
                c2, v2 = _best(w, VS, UV, T, TU, QS, sw, imp, head, nxt, dead, kind, mirror, nmin, sharp, limit, b2, b3, b1)
                stamp[w] += 1
                if v2 >= 0:
                    heapq.heappush(heap, (c2, np.int64(w), stamp[w], np.int64(v2)))
    return dead


def reduce(shapes, F, uv, uvF, part, imp, region, goal, mirror, limit, border=6.0, even=2e-4, nmin=.2, lock=None):
    """Returns vertex ids, triangles, uv ids, uv triangles, source faces."""
    VS = np.stack([s[1] for s in shapes]).astype(np.float64)
    sw = np.array([s[2] for s in shapes], np.float64)
    sw /= sw.sum()
    T, src = geom.triangulate(geom.as_quads(F))
    TU, _ = geom.triangulate(geom.as_quads(uvF))
    T, TU = T.astype(np.int32).copy(), TU.astype(np.int32).copy()
    nv = VS.shape[1]
    # special edges: open borders, uv seams, part borders
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    EU = np.concatenate([TU[:, [0, 1]], TU[:, [1, 2]], TU[:, [2, 0]]])
    ti = np.tile(np.arange(len(T)), 3)
    s = E[:, 0] > E[:, 1]
    E[s], EU[s] = E[s][:, ::-1], EU[s][:, ::-1]
    o = np.lexsort((E[:, 1], E[:, 0]))
    E, EU, ti = E[o], EU[o], ti[o]
    new = np.r_[True, np.any(E[1:] != E[:-1], 1)]
    cnt, first = np.bincount(np.cumsum(new) - 1), np.nonzero(new)[0]
    two = np.nonzero(cnt == 2)[0]
    seam = np.zeros(len(cnt), bool)
    seam[two] = np.any(EU[first[two]] != EU[first[two] + 1], 1)
    pt = part[src]
    seam[two] |= pt[ti[first[two]]] != pt[ti[first[two] + 1]]
    special = (cnt != 2) | seam
    deg = np.bincount(E[first[special]].ravel(), minlength=nv)
    kind = np.zeros(nv, np.int32)
    kind[deg > 0] = 1
    kind[(deg > 0) & (deg != 2)] = 2
    if lock is not None:
        kind[lock] = 2
    se = first[special]
    QS = np.zeros((len(VS), nv, 11))
    for k, V in enumerate(VS):
        a = V[T[:, 0]]
        n = np.cross(V[T[:, 1]] - a, V[T[:, 2]] - a)
        area = np.linalg.norm(n, axis=1)
        n /= np.maximum(area, 1e-20)[:, None]
        lod._planes(QS[k], T, n, -np.einsum("ij,ij->i", n, a), area / 2)
        p, q = V[E[se, 0]], V[E[se, 1]]
        d = q - p
        ln = np.linalg.norm(d, axis=1)
        m = np.cross(d / np.maximum(ln, 1e-20)[:, None], n[ti[se]])
        lod._edge_planes(QS[k], E[se], m, -np.einsum("ij,ij->i", m, p), ln * ln * border)
    dead = _run(VS, np.ascontiguousarray(uv, np.float64), T, TU, QS, sw, imp.astype(np.float64).copy(), kind, np.asarray(mirror, np.int32), region.astype(np.int64), np.asarray(goal, np.int64), nmin, even, limit.astype(np.float64))
    k = ~dead
    vid, f = np.unique(T[k], return_inverse=True)
    uid, uf = np.unique(TU[k], return_inverse=True)
    return vid, f.reshape(-1, 3), uid, uf.reshape(-1, 3), src[k]


# ---------------------------------------------------------------- better diagonals
def turn_edges(shapes, F, vid, f, uv, uid, uf, part, mirror, body=1, needle=(.30, .20), follow=(6.0, 30.0), rounds=60):
    """Swap the diagonal of neighbouring triangles wherever that removes needles and folds or follows the full surface better.

    needle, follow: (head, body). A head tolerates a lot of evening out, it has many small triangles; the limbs do not:
    there the long thin triangles lie along the bone and carry the round shape.
    Left and right are always turned together. Returns new triangles and uv triangles."""
    VS = np.stack([x[1] for x in shapes]).astype(np.float64)
    sw = np.array([x[2] for x in shapes], np.float64)
    sw /= sw.sum()
    NS = np.stack([geom.vertex_normals(V, F) for V in VS])[:, vid]
    VS = VS[:, vid]
    f, uf, n = f.astype(np.int64).copy(), uf.astype(np.int64).copy(), len(vid)
    where = np.full(len(mirror), -1, np.int64)
    where[vid] = np.arange(n)
    twin = where[np.asarray(mirror)[vid]]
    UV = np.asarray(uv, np.float64)[uid]
    code = lambda a, b: np.minimum(a, b) * n + np.maximum(a, b)

    def tri_cost(a, b, c, thin):
        out = 0
        for w, V, N in zip(sw, VS, NS):
            A, B, C = V[a], V[b], V[c]
            x = np.cross(B - A, C - A)
            two = np.linalg.norm(x, axis=1)
            m = N[a] + N[b] + N[c]
            d = np.einsum("ij,ij->i", x, m) / np.maximum(two * np.linalg.norm(m, axis=1), 1e-20)
            L = np.maximum(np.maximum(((B - A) ** 2).sum(1), ((C - B) ** 2).sum(1)), ((A - C) ** 2).sum(1))
            q = two / np.maximum(L, 1e-20)  # .87 for an even triangle, 0 for a needle
            out = out + w * (two * (1 - d) + L * (1.2 * np.maximum(thin - q, 0) ** 2 + .25 * np.maximum(.35 - d, 0)))
        return out

    def edge_cost(a, b):  # how far the middle of a straight edge is from the round surface
        out = 0
        for w, V, N in zip(sw, VS, NS):
            out = out + w * (((V[b] - V[a]) * (N[a] - N[b])).sum(1) / 8) ** 2
        return out

    area = lambda a, b, c: (UV[b, 0] - UV[a, 0]) * (UV[c, 1] - UV[a, 1]) - (UV[b, 1] - UV[a, 1]) * (UV[c, 0] - UV[a, 0])
    turned = 0
    for _ in range(rounds):
        m = len(f)
        E = np.concatenate([np.stack([f[:, i], f[:, (i + 1) % 3], f[:, (i + 2) % 3], uf[:, i], uf[:, (i + 1) % 3], uf[:, (i + 2) % 3], np.arange(m)], 1) for i in range(3)])
        k = code(E[:, 0], E[:, 1])
        o = np.argsort(k, kind="stable")
        E, k = E[o], k[o]
        keys, first, cnt = np.unique(k, return_index=True, return_counts=True)
        i = first[cnt == 2]
        one, two = E[i], E[i + 1]
        ok = (one[:, 0] == two[:, 1]) & (one[:, 1] == two[:, 0]) & (one[:, 3] == two[:, 4]) & (one[:, 4] == two[:, 3]) & (part[one[:, 6]] == part[two[:, 6]])
        a, b, c, d = one[:, 0], one[:, 1], one[:, 2], two[:, 2]
        ua, ub, uc, ud = one[:, 3], one[:, 4], one[:, 5], two[:, 5]
        new = code(c, d)
        ok &= (c != d) & ~np.isin(new, keys)
        s0, s1, t0, t1 = area(ua, ub, uc), area(ub, ua, ud), area(uc, ua, ud), area(ud, ub, uc)
        sign = np.sign(s0 + s1)
        ok &= (np.minimum(t0 * sign, t1 * sign) > .06 * (s0 + s1) * sign) | (np.minimum(t0 * sign, t1 * sign) > np.minimum(s0 * sign, s1 * sign))
        q = np.nonzero(ok)[0]
        a, b, c, d, ua, ub, uc, ud, one, two, new = (x[q] for x in (a, b, c, d, ua, ub, uc, ud, one, two, new))
        limb = (part[one[:, 6]] == body).astype(int)
        thin, near = np.array(needle)[limb], np.array(follow)[limb]
        old = tri_cost(a, b, c, thin) + tri_cost(b, a, d, thin) + near * edge_cost(a, b)
        gain = old - (tri_cost(c, a, d, thin) + tri_cost(d, b, c, thin) + near * edge_cost(c, d))
        # the same edge on the other side of the body
        key = code(a, b)
        o = np.argsort(key)
        mk = np.where((twin[a] >= 0) & (twin[b] >= 0), code(np.maximum(twin[a], 0), np.maximum(twin[b], 0)), -1)
        at = np.searchsorted(key[o], mk)
        at = o[np.minimum(at, len(o) - 1)]
        pair = np.where(key[at] == mk, at, -1)
        same = pair >= 0
        same[same] = new[pair[same]] == code(np.maximum(twin[c[same]], 0), np.maximum(twin[d[same]], 0))
        pair = np.where(same, pair, -1)
        both = np.where(pair >= 0, (gain + gain[pair]) / 2, gain)
        cost = np.where(pair >= 0, (old + old[pair]) / 2, old)
        want = np.nonzero(both > .02 * cost + 1e-13)[0]
        want = want[np.argsort(-both[want], kind="stable")]
        busy, made, pick = np.zeros(m, bool), set(), []
        for j in want:
            js = [j] if pair[j] < 0 or pair[j] == j else [j, pair[j]]
            t = [x for jj in js for x in (one[jj, 6], two[jj, 6])]
            if len(set(t)) < len(t) or busy[t].any() or any(int(new[jj]) in made for jj in js):
                continue
            busy[t] = True
            made.update(int(new[jj]) for jj in js)
            pick += js
        if not pick:
            break
        j = np.array(pick)
        t1, t2 = one[j, 6], two[j, 6]
        f[t1], f[t2] = np.stack([c[j], a[j], d[j]], 1), np.stack([d[j], b[j], c[j]], 1)
        uf[t1], uf[t2] = np.stack([uc[j], ua[j], ud[j]], 1), np.stack([ud[j], ub[j], uc[j]], 1)
        turned += len(j)
    return f, uf, turned


# ---------------------------------------------------------------- fitting
def fit_operator(b, faces, vid, f, uid, uf, hold, shapes):
    """Sparse matrix (reduced vertices x base vertices) that places the reduced vertices.

    A flat triangle between points of a curved surface cuts inside it, so limbs would look thinner in every lower tier. Each vertex
    therefore moves out along its own bulge: point + alpha * (point - average of the skin around it). alpha is fitted on the example
    shapes. The rule is linear and turns with the body, so one matrix serves every character, expression and pose. `hold` keeps
    vertices on their original point (lids, lips). Also returns which triangle each base vertex lies in."""
    F, UF = b.F[faces], b.uv_faces[faces]
    T, _ = geom.triangulate(F)
    TU, _ = geom.triangulate(UF)
    # where does each original (vertex, uv) pair land in the reduced triangles? The uv layout is the shared address of a skin point
    pairs = np.unique(np.stack([T.ravel(), TU.ravel()], 1), axis=0)
    g = uv_group(b, faces)
    tri, bary, dist = locate(b.uv[pairs[:, 1]], b.uv[uid], uf, g[pairs[:, 1]], g[uid][uf[:, 0]])
    area = np.zeros(b.nv)
    np.add.at(area, T.ravel(), np.repeat(np.linalg.norm(np.cross(b.V[T[:, 1]] - b.V[T[:, 0]], b.V[T[:, 2]] - b.V[T[:, 0]]), axis=1) / 6, 3))
    share = np.bincount(pairs[:, 0], minlength=b.nv)
    w = area[pairs[:, 0]] / share[pairs[:, 0]] / area[area > 0].mean()
    w[dist > .02] = 0
    n, m = len(pairs), len(vid)
    P = sp.csr_matrix((bary.ravel(), f[tri].ravel(), np.arange(0, 3 * n + 1, 3)), shape=(n, m))
    around = (P.T @ sp.csr_matrix((w, pairs[:, 0], np.arange(n + 1)), shape=(n, b.nv))).tocsr()
    around, lopsided = balance(around, b.V.astype(np.float64), vid, geom.vertex_normals(b.V, F).astype(np.float64)[vid])
    hold = hold + 1e4 * lopsided
    S = sp.csr_matrix((np.ones(m), vid, np.arange(m + 1)), shape=(m, b.nv))
    A, r = sp.csc_matrix((m, m)), np.zeros(m)
    for _, V, k in shapes:
        N = geom.vertex_normals(V, F).astype(np.float64)[pairs[:, 0]]
        bulge = V[vid] - around @ V
        gap = np.einsum("ij,ij->i", N, V[pairs[:, 0]] - P @ V[vid])
        rows = np.repeat(np.arange(n), 3)
        c = bary * np.einsum("ij,ikj->ik", N, bulge[f[tri]]) * 1000  # millimetres
        M = sp.csr_matrix((c.ravel(), (rows, f[tri].ravel())), shape=(n, m))
        A = A + k * (M.T @ sp.diags(w) @ M)
        r += k * (M.T @ (w * gap * 1000))
    alpha = np.clip(splu((A + sp.diags(hold)).tocsc()).solve(r), -.5, 1.5)
    X = (S + sp.diags(alpha) @ (S - around)).tocsr()
    X.eliminate_zeros()
    return X.astype(np.float32), pairs[:, 0], tri


def balance(W, V, vid, N):
    """Reweight each row so that its average point sits straight below the vertex: the bulge then has no sideways part."""
    W = W.tocsr()
    row = np.repeat(np.arange(len(vid)), np.diff(W.indptr))
    d = V[W.indices] - V[vid[row]]
    t1 = geom.normalize(np.cross(N, np.where(np.abs(N[:, :1]) < .7, [[1.0, 0, 0]], [[0, 1.0, 0]])))
    t2 = np.cross(N, t1)
    q = np.stack([np.einsum("ij,ij->i", d, t1[row]), np.einsum("ij,ij->i", d, t2[row])], 1)
    total = lambda a: np.stack([np.bincount(row, a[:, i], minlength=len(vid)) for i in range(a.shape[1])], 1)
    w = W.data / np.maximum(np.bincount(row, W.data, minlength=len(vid)), 1e-12)[row]
    for _ in range(12):
        m = total(w[:, None] * q)
        M = total(w[:, None] * q[:, [0, 0, 1, 1]] * q[:, [0, 1, 0, 1]]).reshape(-1, 2, 2) + 1e-9 * np.eye(2)
        a = -np.linalg.solve(M, m[:, :, None])[:, :, 0]
        w = np.maximum(w * (1 + np.einsum("ij,ij->i", a[row], q)), 0)
        w /= np.maximum(np.bincount(row, w, minlength=len(vid)), 1e-12)[row]
    side = np.linalg.norm(total(w[:, None] * q), axis=1)
    size = np.sqrt(total(w[:, None] * q ** 2).sum(1))
    W.data = w
    return W, side > .02 * size


def uv_group(b, faces):
    """Which uv square (head, body, mouth) each uv belongs to: they overlap, so a uv alone does not say where on the body it is."""
    g = np.full(len(b.uv), -1)
    p = b.part[faces]
    for i in np.unique(p):
        g[np.unique(b.uv_faces[faces][p == i])] = i
    return g


def locate(q, uv, tris, qg, tg):
    """Closest triangle in uv space, separately per group. Returns tri, barycentric, distance."""
    tri, bary, dist = np.zeros(len(q), np.int64), np.zeros((len(q), 3)), np.full(len(q), 1e9)
    for g in np.unique(tg):
        ti, qi = np.nonzero(tg == g)[0], np.nonzero(qg == g)[0]
        s = geom.Surface(np.c_[uv, np.zeros(len(uv))], geom.as_quads(tris[ti]))
        t, w, d, _ = s.closest(np.c_[q[qi], np.zeros(len(qi))])
        tri[qi], bary[qi], dist[qi] = ti[t], w, d
    return tri, bary, dist


# ---------------------------------------------------------------- what matters where
def regions(b):
    """Region number per vertex and the detail weights."""
    V = b.V
    part = np.full(b.nv, -1)
    for i in range(len(b.part_names)):
        part[np.unique(b.F[b.part == i])] = i
    names = ["head", "mouth", "hands", "feet", "limbs"]
    r = np.full(b.nv, 4)
    r[part == b.part_names.index("head")] = 0
    r[part == b.part_names.index("mouth")] = 1
    r[(b.group("left_hand") | b.group("right_hand")) & (r == 4)] = 2
    r[(V[:, 1] < .115) & (r == 4)] = 3
    return names, r


def bump(d, r):
    return np.exp(-.5 * (d / r) ** 2)


def importance(b, tier):
    from scipy.spatial import cKDTree

    V = b.V
    L = b.landmarks(V)
    imp = np.ones(b.nv)
    near = lambda P: cKDTree(np.atleast_2d(P)).query(V)[0]
    dense = lambda P: np.concatenate([P[i] + (P[(i + 1) % len(P)] - P[i]) * np.linspace(0, 1, 8)[:, None] for i in range(len(P))])
    eyes = near(np.concatenate([dense(L[36:42]), dense(L[42:48])]))
    lips = near(np.concatenate([dense(L[48:60]), dense(L[60:68])]))
    nose = near(L[31:36])
    imp *= 1 + 9 * bump(eyes, .006) + 3 * bump(eyes, .016)
    imp *= 1 + 7 * bump(lips, .005) + 2.5 * bump(lips, .014)
    imp *= 1 + 2.5 * bump(nose, .009)
    imp *= 1 + 1.5 * bump(near(L[17:27]), .012)
    imp *= 1 + 1.2 * bump(near(L[0:17]), .012)  # the jaw line is a silhouette
    ears = b.group_weight("ears") > .5
    imp[ears] *= .55
    scalp = (V[:, 1] > L[19:25, 1].max() + .045) | ((V[:, 2] < .0) & (V[:, 1] > 1.50) & ~ears)
    imp[scalp] *= .55  # usually under hair, and very smooth
    for n in ("left_eye", "right_eye"):  # the socket lining sits inside the eyeball, nobody ever sees it
        m = b.group(n) & b.group("scleras")
        c, r = model.fit_sphere(V[m])
        d = np.linalg.norm(V - c, axis=1)
        imp[(d < r + .012) & ((d < r * .985) | (V[:, 2] < c[2] - .003))] = .01
    for j, r, k in (("left_elbow", .055, 2.2), ("right_elbow", .055, 2.2), ("left_knee", .075, 1.8), ("right_knee", .075, 1.8), ("left_arm", .08, 1.6), ("right_arm", .08, 1.6), ("left_hand", .035, 1.6), ("right_hand", .035, 1.6), ("left_foot", .05, 1.3), ("right_foot", .05, 1.3), ("left_leg", .10, 1.2), ("right_leg", .10, 1.2)):
        imp *= 1 + k * bump(np.linalg.norm(V - b.joints[b.joint_names.index(j)], axis=1), r)
    return imp


def eye_lip_distance(b):
    from scipy.spatial import cKDTree

    L = b.landmarks(b.V)
    loop = lambda P: np.concatenate([P[i] + (P[(i + 1) % len(P)] - P[i]) * np.linspace(0, 1, 8)[:, None] for i in range(len(P))])
    q = lambda *P: cKDTree(np.concatenate([loop(p) for p in P])).query(b.V)[0]
    return q(L[36:42], L[42:48]), q(L[48:60], L[60:68])


def build(b, tier, shapes, verbose=True):
    faces = b.faces_of("head", "body", "mouth")
    names, reg = regions(b)
    total, share = BUDGET[tier]
    goal = [int(total * share[n]) for n in names]
    imp = importance(b, tier)
    limit = np.full(b.nv, {3: .055, 4: .11}[tier])  # longest collapse: stops needle triangles on flat areas
    vid, f, uid, uf, src = reduce(shapes, b.F[faces], b.uv, b.uv_faces[faces], b.part[faces], imp, reg, goal, b.mirror, limit)
    f, uf, turned = turn_edges(shapes, b.F[faces], vid, f, b.uv, uid, uf, b.part[faces[src]], b.mirror)
    got = np.bincount(reg[vid[f[:, 0]]], minlength=len(names))
    if verbose:
        print(f"tier {tier}: {len(f)} triangles, {len(vid)} vertices, {turned} diagonals turned: " + ", ".join(f"{n} {g}/{w}" for n, g, w in zip(names, got, goal)))
    eye, lip = eye_lip_distance(b)  # lids and lips stay exactly where they were
    hold = .02 + 50 * bump(eye[vid], .006) + 20 * bump(lip[vid], .006)
    fit, inside, tri = fit_operator(b, faces, vid, f, uid, uf, hold, shapes)
    return dict(vertices=vid, F=f, uvs=uid, uvF=uf, part=b.part[faces[src]], fit=fit, inside=inside, tri=tri)


def small(b, name, tier, target):
    faces = b.faces_of(name)
    L = lod.simplify(b.V, b.F[faces], b.uv, b.uv_faces[faces], target, mirror=b.mirror)
    return dict(vertices=L.vertices, F=L.F[:, :3], uvs=L.uvs, uvF=L.uvF[:, :3], part=b.part[faces[L.face_source]])


def pack(out, key, d):
    for k, a in d.items():
        if sp.issparse(a):
            out |= {f"{key}_{k}_data": a.data.astype(np.float32), f"{key}_{k}_indices": a.indices.astype(np.int32), f"{key}_{k}_indptr": a.indptr.astype(np.int32)}
        else:
            a = np.asarray(a)
            out[f"{key}_{k}"] = a.astype(np.uint16) if a.max() < 65536 else a.astype(np.int32)


if __name__ == "__main__":
    t0 = time.perf_counter()
    b = model.base()
    S = examples(b)
    out = {}
    for tier in (3, 4):
        t = time.perf_counter()
        d = build(b, tier, S)
        pack(out, f"skin{tier}", d)
        for n, k in SMALL.items():
            e = small(b, n, tier, k[tier])
            pack(out, f"{n}{tier}", e)
            print(f"  {n} {len(e['F'])}", end="")
        e = d["fit"] @ b.V - b.V[d["vertices"]]
        print(f"  fit: {d['fit'].nnz / len(e):.0f} terms per vertex, moved {1000 * np.linalg.norm(e, axis=1).mean():.2f} mm on average, {1000 * np.linalg.norm(e, axis=1).max():.1f} at most; {time.perf_counter() - t:.1f} s")
    np.savez_compressed(b.dir / "lods.npz", **out)
    print(f"lods.npz {(b.dir / 'lods.npz').stat().st_size / 1e6:.2f} MB, {time.perf_counter() - t0:.0f} s")
