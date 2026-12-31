"""Step 2: the new front of the foot. Level 2 and level 1 of the reference's own grid, cut behind the toes and sewn to our mesh. Writes blocks for the unwrapping."""
from foot_mesh import *
from scipy.spatial import cKDTree
fd = np.load(S + "foot_delta.npz"); blk = z["foot_block"] if False else np.load(S + "ref.npz")["foot_block"]
P = {s: carve(ft[s].astype(float), s) for s in ("male", "female")}
B = {s: V0.copy() for s in P}
for s in P: B[s][fd["sel"]] += fd["D_" + s]
mean = .5 * (P["male"] + P["female"]); bm = .5 * (B["male"] + B["female"])
FO = None
# ---- blocks of 4 x 4 quads -> 5 x 5 grids of vertices
o = np.argsort(blk, kind="stable"); u, st, cn = np.unique(blk[o], return_index=True, return_counts=True); full = np.load(S + "polys.npy")[u] * 16 == cn; FO = F[o].tolist()
G = []
for a_, c_ in zip(st[full], cn[full]):  # every corner of a polygon carries a grid of 4 x 4 quads: walk it from the corner
    f = F[o][a_:a_ + c_].tolist() if False else FO[a_:a_ + c_]
    de = {(q[k], q[(k + 1) % 4]): (i, k) for i, q in enumerate(f) for k in range(4)}; cnt = defaultdict(list)
    for i, q in enumerate(f):
        for v in q: cnt[v].append(i)
    for c, fs in cnt.items():
        if len(fs) != 1: continue
        q = f[fs[0]]; k = q.index(c); row = q[k:] + q[:k]; g = np.empty((5, 5), np.int64); ok = True
        for j in range(4):
            cur = row
            for i in range(4):
                g[j, i], g[j, i + 1], g[j + 1, i + 1], g[j + 1, i] = cur
                if i < 3:
                    n = de.get((cur[2], cur[1]))
                    if n is None: ok = False; break
                    q = f[n[0]]; k = q.index(cur[1]); cur = q[k:] + q[:k]
            if not ok: break
            if j < 3:
                n = de.get((row[3], row[2]))
                if n is None: ok = False; break
                q = f[n[0]]; k = q.index(row[3]); row = q[k:] + q[:k]
        if ok: G.append(g)
G = np.array(G); print("polygons", len(u), "complete", full.sum(), "corner grids", len(G))
def quads(step):
    g = G[:, ::step, ::step]; return np.stack([g[:, :-1, :-1], g[:, :-1, 1:], g[:, 1:, 1:], g[:, 1:, :-1]], -1).reshape(-1, 4)
# ---- our faces that go
fid = np.nonzero(np.isin(np.arange(len(b.F)), b.faces_of("body")))[0]; X = bm[b.F]
gone = np.zeros(len(b.F), bool); k = (X[..., 0] > 0).all(1) & (X[..., 1] < .10).all(1) & (X[..., 2].mean(1) > zcut(X[..., 0].mean(1)) + .001); gone[fid[k[fid]]] = True
A = [[] for _ in range(b.nv)]
for it in range(6):  # smooth the stairs: a face joins the majority of its neighbours
    e = np.sort(np.stack([b.F, np.roll(b.F, -1, 1)], 2).reshape(-1, 2), 1); key = e[:, 0] * b.nv + e[:, 1]; o_ = np.argsort(key); kk = key[o_]; pair = np.nonzero(kk[1:] == kk[:-1])[0]
    f1, f2 = o_[pair] // 4, o_[pair + 1] // 4; cnt = np.zeros(len(b.F)); np.add.at(cnt, f1, gone[f2]); np.add.at(cnt, f2, gone[f1]); new = np.where(cnt >= 3, True, np.where(cnt <= 1, False, gone)); new &= np.isin(np.arange(len(b.F)), fid)
    if (new == gone).all(): break
    gone = new
gf = np.nonzero(gone)[0]; print("our quads removed", len(gf))
def loops(Fs, V=None):
    """Border loops of a set of faces, walked in face order."""
    e = np.stack([Fs, np.roll(Fs, -1, 1)], 2).reshape(-1, 2); e = e[e[:, 0] != e[:, 1]]; s_ = {(int(a), int(c)) for a, c in e}; nxt = {a: c for a, c in s_ if (c, a) not in s_}; out = []
    while nxt:
        a = next(iter(nxt)); L = [a]
        while nxt.get(L[-1]) is not None:
            n = nxt.pop(L[-1])
            if n == L[0]: break
            L.append(n)
        out.append(L)
    return sorted(out, key=len, reverse=True)
kept = np.setdiff1d(fid[(b.V[b.F[fid]][:, :, 1] < .2).all(1) & (b.V[b.F[fid]][:, :, 0] > 0).all(1)], gf)
SG = geom.Surface(bm, b.F[np.r_[gf, kept]]); lp0 = loops(b.F[gf]); print("our border loops", [len(l) for l in lp0])
bl = bm[lp0[0]]; dens = np.concatenate([bl + (np.roll(bl, -1, 0) - bl) * t for t in np.linspace(0, 1, 12, endpoint=False)]); tb = cKDTree(dens)
tri, _, dist, _ = SG.closest(mean); nq = len(gf); isgone = tri % (nq + len(kept)) < nq if len(SG.T) == 2 * (nq + len(kept)) else None
print("triangles", len(SG.T), 2 * (nq + len(kept)), "surface distance", np.percentile(dist, 50))
# which half of the triangles belong to removed quads: triangulate puts both halves together or apart, so test by vertices instead
tv = SG.T[tri]; ingone = np.zeros(b.nv, bool); ingone[np.unique(b.F[gf])] = True; rim = np.zeros(b.nv, bool); rim[lp0[0]] = True
inside = ingone[tv].all(1) & ~rim[tv].all(1); far = tb.query(mean)[0] > .0021; vok = inside & far
bok = vok[G].all((1, 2))
for it in range(5):
    q = G[:, ::4, ::4].reshape(-1, 4)[:, [0, 1, 3, 2]]; e = np.sort(np.stack([q, np.roll(q, -1, 1)], 2).reshape(-1, 2), 1); key = e[:, 0] * 10 ** 6 + e[:, 1]; o_ = np.argsort(key); kk = key[o_]; pair = np.nonzero(kk[1:] == kk[:-1])[0]
    f1, f2 = o_[pair] // 4, o_[pair + 1] // 4; cnt = np.zeros(len(q)); np.add.at(cnt, f1, bok[f2]); np.add.at(cnt, f2, bok[f1]); bok &= cnt >= 2
_, lab = geom.connected_components(len(mean), q[bok]); l = lab[q[bok][:, 0]]; big = np.bincount(l).argmax(); w = np.nonzero(bok)[0]; bok[:] = False; bok[w[l == big]] = True
G = G[bok]; q1, q2 = quads(4), quads(2); lp1, lp2 = loops(q1), loops(q2); print("new quads", len(q1), len(q2), "loops", [len(l) for l in lp1], [len(l) for l in lp2])
ids = np.unique(q2); m = np.full(len(mean), -1); m[ids] = np.arange(len(ids)); q1, q2 = m[q1], m[q2]
XN = {s: P[s][ids] for s in P}
def zipper(a, A3, b_, B3, NA):
    """Triangles between two loops that run the same way: the strip with the least area that keeps facing outwards."""
    d = np.linalg.norm(A3[:, None] - B3[None], axis=2); i0, j0 = np.unravel_index(np.argmin(d), d.shape); na, nb_ = len(a), len(b_)
    A3, NA, B3 = np.roll(A3, -i0, 0), np.roll(NA, -i0, 0), np.roll(B3, -j0, 0); A4, B4, N4 = np.r_[A3, A3[:1]], np.r_[B3, B3[:1]], np.r_[NA, NA[:1]]
    def cost(p, q, r, n):
        c = np.cross(q - p, r - p); ar = np.linalg.norm(c, axis=-1); f = (c * n).sum(-1) / np.maximum(ar, 1e-15); return ar * (1 + 6 * np.clip(.6 - f, 0, 2)) * 1e6 + .02 * np.linalg.norm(q - r, axis=-1) * 1e3
    ca = cost(A4[:-1, None], A4[1:, None], B4[None], SIGN * N4[:-1, None]); cb = cost(A4[:, None], B4[None, 1:], B4[None, :-1], SIGN * N4[:, None])
    M_ = np.full((na + 1, nb_ + 1), np.inf); M_[0, 0] = 0; W_ = np.zeros(M_.shape, int)
    for i in range(na + 1):
        for j in range(nb_ + 1):
            if i and M_[i - 1, j] + ca[i - 1, j] < M_[i, j]: M_[i, j], W_[i, j] = M_[i - 1, j] + ca[i - 1, j], 1
            if j and M_[i, j - 1] + cb[i, j - 1] < M_[i, j]: M_[i, j], W_[i, j] = M_[i, j - 1] + cb[i, j - 1], 2
    T = []; i, j = na, nb_
    while i or j:
        if W_[i, j] == 1: i -= 1; T.append((("a", (i0 + i) % na), ("a", (i0 + i + 1) % na), ("b", (j0 + j) % nb_)))
        else: j -= 1; T.append((("a", (i0 + i) % na), ("b", (j0 + j + 1) % nb_), ("b", (j0 + j) % nb_)))
    return T[::-1]
def sew(level, loopnew, Fnew):
    if level == 0: Vb, Fr = bm, b.F[gf]
    else: Vb, Fr = (L1["S"] @ bm), L1["faces"][(gf[:, None] * 4 + np.arange(4)).ravel()]
    lb = loops(Fr)[0]; ln = [int(m[i]) for i in loopnew[0]]; XM = .5 * (XN["male"] + XN["female"]); ln = ln  # both walk with their own faces on the same side
    # our removed patch and the new patch lie on the same side of their loops: same direction
    nb0 = geom.vertex_normals(Vb, Fr)[lb]
    global SIGN
    best = None
    for SIGN in (1, -1):
        T = zipper(lb, Vb[lb], ln, XM[ln], nb0); pp = np.array([[Vb[lb[i]] if k == 'a' else XM[ln[i]] for k, i in t] for t in T]); area = np.linalg.norm(np.cross(pp[:, 1] - pp[:, 0], pp[:, 2] - pp[:, 0]), axis=1).sum()
        if best is None or area < best[0]: best = (area, T)
    T = best[1]; C_ = Vb[lb].mean(0)
    out = np.array([[(-(lb[i] + 1) if k == "a" else ln[i]) for k, i in t] for t in T]); pos = lambda v: Vb[-v - 1] if v < 0 else XM[v]
    p = np.array([[pos(v) for v in t] for t in out]); nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]); _, ba, _, _ = SG.closest(p.mean(1)); tn = geom.vertex_normals(bm, b.F[np.r_[gf, kept]])
    tr, ba, _, _ = SG.closest(p.mean(1)); nn = np.einsum("nk,nkd->nd", ba, tn[SG.T[tr]]); flip = np.einsum("nd,nd->n", nrm, nn) < 0; print("level", level, "sewing triangles", len(out), "facing in", flip.sum(), "of them, longest edge mm", round(float(np.linalg.norm(p - np.roll(p, 1, 1), axis=2).max() * 1000), 1))
    if flip.mean() > .5: out = out[:, ::-1]
    return out.astype(np.int32)
T1, T2 = sew(0, lp1, q1), sew(1, lp2, q2)
XM = .5 * (XN["male"] + XN["female"]); nv_ = geom.vertex_normals(XM, q2)
# top or sole: by the direction the skin faces, cleaned by majority
qn = geom.normalize(np.cross(XM[q1[:, 2]] - XM[q1[:, 0]], XM[q1[:, 3]] - XM[q1[:, 1]])); low = qn[:, 1] < -.28
e = np.sort(np.stack([q1, np.roll(q1, -1, 1)], 2).reshape(-1, 2), 1); key = e[:, 0] * 10 ** 6 + e[:, 1]; o_ = np.argsort(key); kk = key[o_]; pair = np.nonzero(kk[1:] == kk[:-1])[0]; f1, f2 = o_[pair] // 4, o_[pair + 1] // 4
val = np.bincount(np.r_[f1, f2], minlength=len(q1))
for it in range(40):
    c = np.zeros(len(q1)); np.add.at(c, f1, low[f2]); np.add.at(c, f2, low[f1]); new = np.where(c * 2 > val + .5, True, np.where(c * 2 < val - .5, False, low))
    if (new == low).all(): break
    low = new
np.savez(S + "front.npz", V=XM, q1=q1, q2=q2, T1=T1, T2=T2, gone=gf, V_male=XN["male"].astype(np.float32), V_female=XN["female"].astype(np.float32), low=low, G=m[G[:, ::2, ::2]], loop=np.array(lp0[0]))
f_isl = lambda k: len(np.unique(geom.connected_components(len(XM), q1[k])[1][q1[k][:, 0]])); print("islands top", f_isl(~low), "sole", f_isl(low), low.mean().round(2))
im = []
for s in ("male", "female"):
    Vb = L1["S"] @ B[s]; keep = np.ones(len(L1["faces"]), bool); keep[(gf[:, None] * 4 + np.arange(4)).ravel()] = False; keep &= L1["part"] == b.part_names.index("body"); Fk = L1["faces"][keep]; Fk = Fk[(Vb[Fk][:, :, 1] < .2).all(1) & (Vb[Fk][:, :, 0] > 0).all(1)]
    n_ = len(Vb); A2 = np.concatenate([Vb, XN[s]]); T = np.where(T2 < 0, -T2 - 1, T2 + n_); FA = np.concatenate([Fk, q2 + n_, geom.as_quads(T)]); col = np.tile([.47, .30, .235], (len(FA), 1)); col[-len(T):] = (.3, .45, .3)
    for d, c, h in (((.1, .8, 1), (.188, .03, .10), .13), ((0, -1, .01), (.188, .03, .10), .14), ((.9, .5, .45), (.19, .03, .09), .13), ((-.6, .7, .9), (.185, .03, .115), .09)): im.append(shot(A2, FA, np.array(c), d, h, size=(374, 374), face_color=col if d[0] == .9 else None, w=d[0] == -.6 and s == "male"))
cv2.imwrite(S + "f4.jpg", SR.sheet(im, 4)[..., ::-1], [1, 88])
