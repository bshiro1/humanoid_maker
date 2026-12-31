"""Cut the left hand and left foot out of both bodies and give both the same vertex order (walk over the shared topology)."""
import sys; sys.path.insert(0, __import__('os').environ['HM_NAILS_WORK'] + '/')
from view import *
import scipy.sparse as sp
from collections import deque
from scipy.sparse.csgraph import dijkstra
z = np.load(S + "hbm_full.npz")
A, B, M, W = z["F_male"], z["F_female"], z["male"].astype(float), z["female"].astype(float)
p = np.full(len(M), -1); p[A.ravel()] = B.ravel()
good = (p[A] == B).all(1)
E = np.concatenate([A[:, [0, 1]], A[:, [1, 2]], A[:, [2, 3]], A[:, [3, 0]]])
def geo(V, src, lim):
    e = E[(np.linalg.norm(V[E[:, 0]] - V[src], axis=1) < lim + .02)]
    w = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    return dijkstra(sp.csr_matrix((w, (e[:, 0], e[:, 1])), shape=(len(V), len(V))), directed=False, indices=src, limit=lim)
tip = int(np.argmax(M[:, 0]))
d = geo(M, tip, .30)
toe = int(np.argmax(np.where((M[:, 0] > 0) & (M[:, 1] < .08), M[:, 2], -9)))
def edges(F, ids):
    D = {}
    for i in ids:
        f = F[i]
        for k in range(4):
            D[(int(f[k]), int(f[(k + 1) % 4]))] = (int(i), k)
    return D
out = {}
n_ = np.load(S + "polys.npy"); blk = np.repeat(np.arange(len(n_)), n_ * 16)
nearB = np.nonzero(((W[B[:, 0], 0] > .22)) | ((W[B[:, 0], 0] > 0) & (W[B[:, 0], 1] < .24)))[0]
DB = edges(B, nearB)
for name, keep in (("hand", d < .29), ("foot", (M[:, 0] > 0) & (M[:, 1] < .17))):
    ids = np.nonzero(keep[A].all(1))[0]
    _, lab = geom.connected_components(len(M), A[ids])
    ids = ids[lab[A[ids, 0]] == lab[tip if name == "hand" else toe]]
    inside = np.zeros(len(A), bool); inside[ids] = True
    DA = edges(A, ids)
    seed = ids[good[ids]][len(ids[good[ids]]) // 2]
    q, m, seen = deque([int(seed)]), {}, {int(seed)}
    for a, b_ in zip(A[seed], B[seed]): m[int(a)] = int(b_)
    clash = 0
    while q:
        f = q.popleft(); fa = A[f]
        for k in range(4):
            u, v = int(fa[k]), int(fa[(k + 1) % 4])
            n = DA.get((v, u))
            if n is None or n[0] in seen: continue
            g = DB.get((m[v], m[u]))
            if g is None: continue
            seen.add(n[0]); q.append(n[0])
            for j in range(4):
                x, y = int(A[n[0]][(n[1] + j) % 4]), int(B[g[0]][(g[1] + j) % 4])
                clash += m.setdefault(x, y) != y
    f = A[ids]
    f = f[np.isin(ids, list(seen))]
    v = np.unique(f); r = np.full(len(M), -1); r[v] = np.arange(len(v))
    mv = np.array([m[int(x)] for x in v])
    out[name + "_block"] = blk[np.array([i for i in ids if i in seen])].astype(np.int32)
    out[name + "_F"], out[name + "_male"], out[name + "_female"] = r[f].astype(np.int32), M[v].astype(np.float32), W[mv].astype(np.float32)
    e = np.linalg.norm(W[mv][r[f]] - np.roll(W[mv][r[f]], 1, 1), axis=2)
    print(name, 'faces', len(ids), 'reached', len(f), 'clashes', clash, 'bijective', len(np.unique(mv)) == len(mv), 'female edge mm max', e.max() * 1000, 'median', np.median(e) * 1000)
np.savez(S + "ref.npz", **out)
