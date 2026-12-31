"""Pack the new front of the foot: data/nails/feet.npz"""
from view import *
import os
from scipy.spatial import cKDTree
P = __import__('os').getcwd() + '/data/'
z = np.load(S + "front.npz"); q1, q2, G, low = z["q1"], z["q2"], z["G"], z["low"]; cu = np.load(S + "front_uv.npy").astype(float); 
for k in (True, False): q = cu[low == k].reshape(-1, 2); cu[low == k] += -q.min(0) + ([0, 0] if not k else [np.ptp(cu[~low].reshape(-1, 2)[:, 0]) + .012, 0])
cu = cu / cu.reshape(-1, 2).max() ; print("uv square used", cu.reshape(-1, 2).max(0).round(3))
def uniq(c): k = np.round(c.reshape(-1, 2) * 2e5).astype(np.int64); u, i, inv = np.unique(k, axis=0, return_index=True, return_inverse=True); return c.reshape(-1, 2)[i].astype(np.float32), inv.reshape(c.shape[:-1]).astype(np.int32)
uv1, uq1 = uniq(cu)
g = np.empty((len(cu), 3, 3, 2)); t = np.linspace(0, 1, 3)
for j in range(3):
    for i in range(3): g[:, j, i] = (1 - t[j]) * ((1 - t[i]) * cu[:, 0] + t[i] * cu[:, 1]) + t[j] * ((1 - t[i]) * cu[:, 3] + t[i] * cu[:, 2])
c2 = np.stack([g[:, :-1, :-1], g[:, :-1, 1:], g[:, 1:, 1:], g[:, 1:, :-1]], 3).reshape(-1, 4, 2); assert len(c2) == len(q2); uv2, uq2 = uniq(c2)
n = len(z["V"]); s = np.zeros(n); c = np.zeros(n); lo = np.repeat(low, 4)
np.add.at(s, q2.ravel(), np.repeat(lo, 4).astype(float)); np.add.at(c, q2.ravel(), 1); s /= np.maximum(c, 1)
A = geom.adjacency(n, q2); import scipy.sparse as sp; A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
for _ in range(8): s = .4 * s + .6 * (A @ s)
# right side
V0 = b.V.astype(float); L1 = b.level(1); X1 = L1["S"] @ V0; keyf = {tuple(sorted(q)): i for i, q in enumerate(b.F.tolist())}; gone = z["gone"]; mir = b.mirror
gone_r = np.array([keyf[tuple(sorted(mir[q].tolist()))] for q in b.F[gone]]); out = {}
rr = np.random.default_rng(5).random((b.nv, 3)); h1, h2 = L1["S"] @ rr, L1["S"] @ rr[mir]; d, near = cKDTree(h1).query(h2); print("mirror by topology, worst", d.max()); a_ = np.linalg.norm(V0[mir] * [-1, 1, 1] - V0, axis=1) * 1000; print("template asymmetry mm: feet", a_[V0[:, 1] < .1].max().round(2), "hands", a_[np.abs(V0[:, 0]) > .6].max().round(2))
D = np.load(P + "base/toes.npz")["delta"] if os.path.exists(P + "base/toes.npz") else 0
f = np.load(S + "foot_delta.npz"); Vm = V0.copy(); Vm[f["sel"]] += .5 * (f["D_male"] + f["D_female"]); XM = z["V"].astype(float); Xm1 = L1["S"] @ Vm
SG = geom.Surface(Vm, b.F[gone])
def corner_uv(p, cen):
    """uv of points (t, 3, 3) on the removed skin near their triangle's centre, left and mirrored right."""
    tri, _, _, _ = SG.closest(cen); T = SG.T[tri]; a, e1, e2 = Vm[T[:, 0]], Vm[T[:, 1]] - Vm[T[:, 0]], Vm[T[:, 2]] - Vm[T[:, 0]]
    M = np.stack([e1, e2], 2); w = np.einsum("tij,tkj->tki", np.linalg.pinv(M), p - a[:, None]); w = np.concatenate([1 - w.sum(2, keepdims=True), w], 2)
    face_of = {}
    for i, q in zip(gone, b.F[gone]):
        for v in q: face_of.setdefault(int(v), []).append(int(i))
    ul, ur = np.empty((len(T), 3, 2)), np.empty((len(T), 3, 2))
    rf = dict(zip(gone.tolist(), gone_r.tolist()))
    for k, tv in enumerate(T):
        fc = next(i for i in face_of[int(tv[0])] if set(tv.tolist()) <= set(b.F[i].tolist())); q, qr = b.F[fc].tolist(), b.F[rf[fc]].tolist()
        for j, v in enumerate(tv): ul[k, j] = b.uv[b.uv_faces[fc][q.index(v)]]; ur[k, j] = b.uv[b.uv_faces[rf[fc]][qr.index(int(mir[v]))]]
    return np.einsum("tki,tij->tkj", w, ul), np.einsum("tki,tij->tkj", w, ur)
for lv, T, Vb in ((0, z["T1"], Vm), (1, z["T2"], Xm1)):
    p = np.where((T < 0)[..., None], Vb[np.maximum(-T - 1, 0)], XM[np.maximum(T, 0)]); ul, ur = corner_uv(p, p.mean(1)); m_ = mir if lv == 0 else near
    ids = np.unique(-T[T < 0] - 1); print("level", lv, "mirror error mm", (np.linalg.norm(Vb[m_[ids]] * [-1, 1, 1] - Vb[ids], axis=1).max() * 1000).round(3) if lv == 0 else (d[ids].max() * 1000).round(3))
    Tr = np.where(T < 0, -(m_[np.maximum(-T - 1, 0)] + 1), T)[:, ::-1]; out |= {f"sew{lv}_l": T.astype(np.int32), f"sew{lv}_r": Tr.astype(np.int32), f"sewuv{lv}_l": ul.astype(np.float32), f"sewuv{lv}_r": ur[:, ::-1].astype(np.float32)}
# how deep the gaps between the toes are below the plain mitten, as a picture in our uv space (for the coarse tiers)
q = b.uv[b.uv_faces[gone]].reshape(-1, 2); lo_, hi = q.min(0) - .002, q.max(0) + .002; ext = (hi - lo_).max(); par = (gone[:, None] * 4 + np.arange(4)).ravel(); R = geom.UVRaster((L1["uv"] - lo_) / ext, L1["uv_faces"][par], 256); Fp = L1["faces"][par]
N1 = geom.vertex_normals(X1, L1["faces"][L1["part"] == b.part_names.index("body")]); gp = []
for sx in ("female", "male"):
    Vk = V0.copy(); Vk[f["sel"]] += f["D_" + sx]; kf = b.F[b.faces_of("body")]; kf = kf[(V0[kf][:, :, 0] > 0).all(1) & (V0[kf][:, :, 1] < .15).all(1) & ~np.isin(b.faces_of("body"), gone)]; nn_ = len(z["V_" + sx]); SF = geom.Surface(np.r_[z["V_" + sx].astype(float), Vk], np.r_[q2, kf + nn_]); Pq, Nq = R.interpolate(X1.astype(np.float32), Fp)[R.mask].astype(float), geom.normalize(R.interpolate(N1.astype(np.float32), Fp)[R.mask].astype(float)); t, tt = SF.raycast(Pq + Nq * .008, -Nq, tmax=.03); dep = np.where(tt >= 0, t - .008, .02)
    im = np.zeros((256, 256)); im[R.mask] = np.clip((dep - .0008) / .0042, 0, 1); gp.append((im * 255).astype(np.uint8))
uvr = b.uv[b.uv_faces[gone_r]].reshape(-1, 2); print("right window", uvr.min(0).round(4), uvr.max(0).round(4), "left", q.min(0).round(4), q.max(0).round(4))
np.savez_compressed(P + "nails/feet.npz", V=np.stack([z["V_female"], z["V_male"]]), q1=q1.astype(np.int32), uq1=uq1, uv1=uv1, q2=q2.astype(np.int32), uq2=uq2, uv2=uv2, gone_l=gone, gone_r=gone_r, sole=s.astype(np.float32), gap=np.stack(gp), gap_window=np.r_[lo_, ext], **out)
print("feet.npz", os.path.getsize(P + "nails/feet.npz") // 1024, "KB"); cv2.imwrite(S + "gap.jpg", np.hstack([gp[0], gp[1]])[::-1])
im = np.full((700, 700, 3), 40, np.uint8)
for q_, l_ in zip(cu, low): cv2.polylines(im, [np.round(q_ * 690 * 16 + 80).astype(np.int32)], True, (90, 200, 120) if l_ else (200, 170, 90), 1, cv2.LINE_AA, 4)
cv2.imwrite(S + "uv.jpg", np.hstack([im[::-1], cv2.resize(cv2.cvtColor(np.vstack([gp[0][::-1], gp[1][::-1]]), cv2.COLOR_GRAY2BGR), (350, 700))]))
