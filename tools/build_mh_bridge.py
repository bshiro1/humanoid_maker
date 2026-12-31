"""Lines the CC0 MakeHuman base mesh (hm08) up with the GNM body.

Gives three things to the rest of the program (data/base/mh_bridge.npz):
  * hm08 in GNM template space, helpers included, so any MakeHuman garment can be placed on our body
  * for every GNM skin vertex the matching point on hm08, so MakeHuman shape changes can be carried over
  * muscle and age shape changes for women and men, which GNM does not have
Usage: build_mh_bridge.py <folder of makehuman/data>
"""
import collections
import json
import pathlib
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.spatial import cKDTree

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hm import geom, model  # noqa: E402

SRC = pathlib.Path(sys.argv[1])
b = model.base()
JG = {n: p.astype(float) for n, p in zip(b.joint_names, b.joints)}


def load_obj(path):
    v, faces, grp, cur = [], [], [], ""
    for line in open(path, encoding="utf8"):
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("g "):
            cur = line.split()[1]
        elif line.startswith("f "):
            ids = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            faces.append(ids if len(ids) == 4 else ids + ids[-1:])
            grp.append(cur)
    return np.array(v) * 0.1, np.array(faces, np.int64), np.array(grp)


def target(name):
    d = np.zeros((len(V0), 3))
    for line in open(SRC / "targets" / (name + ".target"), encoding="utf8"):
        if line.strip() and line[0] != "#":
            a = line.split()
            d[int(a[0])] = [float(a[1]), float(a[2]), float(a[3])]
    return d * 0.1


V0, FA, GRP = load_obj(SRC / "3dobjs/base.obj")
BODY = GRP == "body"
FB = FA[BODY]
NB = FB.max() + 1
JCUBE = {}
for f, g in zip(FA, GRP):
    if g.startswith("joint-"):
        JCUBE.setdefault(g[6:], set()).update(f.tolist())
JCUBE = {k: np.array(sorted(s)) for k, s in JCUBE.items()}
RACES = ("african", "asian", "caucasian")


def macro(sex, age="young", muscle="average", weight="average"):
    d = target(f"macrodetails/universal-{sex}-{age}-{muscle}muscle-{weight}weight")
    for r in RACES:
        d += target(f"macrodetails/{r}-{sex}-{age}") / 3
    return d


def grounded(V):
    return V - [0, V[:NB, 1].min(), 0]


def joints_of(V):
    return {k: V[i].mean(0) for k, i in JCUBE.items()}


def frame(a, c, side):
    """Orthonormal frame with x along a->c and y close to `side`."""
    x = (c - a) / np.linalg.norm(c - a)
    y = side - x * (side @ x)
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], 1)


def segments(JM, V):
    """name -> (matching source frame + origin + length, target frame + origin + length)"""
    seg = {}
    toe_tip = {}
    for s, g in (("l", 1), ("r", -1)):
        n = "left" if g > 0 else "right"
        m = b.V[:, 0] * g > .05
        m &= b.V[:, 1] < .05
        i = np.nonzero(m)[0]
        toe_tip[n] = b.V[i[np.argmax(b.V[i, 2])]].astype(float)
    front = np.array([0, 0, 1.0])

    def add(name, a, c, p, q, sa=front, sg=front, keep=False):
        seg[name] = (frame(a, c, sa), a, np.linalg.norm(c - a), frame(p, q, sg), p, np.linalg.norm(q - p), keep)

    add("pelvis", JM["pelvis"], JM["spine-3"], JG["hips"], JG["spine_1"])
    add("spine_a", JM["spine-3"], JM["spine-2"], JG["spine_1"], JG["spine_2"])
    add("spine_b", JM["spine-2"], JM["spine-1"], JG["spine_2"], JG["spine_3"])
    add("spine_c", JM["spine-1"], JM["neck"], JG["spine_3"], JG["neck"])
    add("neck", JM["neck"], JM["head"], JG["neck"], JG["head"])
    em = 0.5 * (JM["l-eye"] + JM["r-eye"])
    eg = 0.5 * (JG["left_eye"] + JG["right_eye"])
    up = np.array([0, 1.0, 0])
    add("head", em, em + up * .1, eg, eg + up * .1)
    for s, g in (("l", 1), ("r", -1)):
        n = "left" if g > 0 else "right"
        J = lambda k: JM[f"{s}-{k}"]
        G = lambda k: JG[f"{n}_{k}"]
        side = np.array([g, 0, 0.0])
        add(n + "_clavicle", J("shoulder") - side * .1, J("shoulder"), G("arm") - side * .1, G("arm"))
        add(n + "_arm", J("shoulder"), J("elbow"), G("arm"), G("elbow"))
        across_m, across_g = J("finger-2-1") - J("finger-5-1"), G("hand_index_1") - G("hand_pinky_1")
        add(n + "_elbow", J("elbow"), J("hand"), G("elbow"), G("hand"), .5 * front + .5 * across_m / np.linalg.norm(across_m), .5 * front + .5 * across_g / np.linalg.norm(across_g))
        add(n + "_hand", J("hand"), J("finger-3-1"), G("hand"), G("hand_middle_1"), across_m, across_g)
        for k, f in ((1, "thumb"), (2, "index"), (3, "middle"), (4, "ring"), (5, "pinky")):
            for i in (1, 2, 3):
                add(f"{n}_{f}_{i}", J(f"finger-{k}-{i}"), J(f"finger-{k}-{i+1}"), G(f"hand_{f}_{i}"), G(f"hand_{f}_{i+1}"), across_m, across_g)
        add(n + "_leg", J("upper-leg"), J("knee"), G("leg"), G("knee"))
        add(n + "_knee", J("knee"), J("ankle"), G("knee"), G("foot"))
        add(n + "_foot", J("ankle"), J("foot-1"), G("foot"), G("toe_base"), up, up)
        add(n + "_toe", J("foot-1"), J("foot-2"), G("toe_base"), toe_tip[n] * [1, 0, 1] + [0, JG[f"{n}_toe_base"][1], 0], up, up)
    return seg


def segment_of(bone):
    side = "left" if bone.endswith(".L") else "right" if bone.endswith(".R") else ""
    n = bone.rsplit(".", 1)[0]
    if n in ("root", "spine05") or n.startswith("pelvis"):
        return "pelvis"
    if n in ("spine04", "spine03"):
        return "spine_a"
    if n == "spine02" or n == "breast":
        return "spine_b"
    if n == "spine01":
        return "spine_c"
    if n.startswith("neck"):
        return "neck"
    if n in ("clavicle", "shoulder01"):
        return side + "_clavicle"
    if n.startswith("upperarm"):
        return side + "_arm"
    if n.startswith("lowerarm"):
        return side + "_elbow"
    if n == "wrist" or n.startswith("metacarpal"):
        return side + "_hand"
    if n.startswith("finger"):
        return f"{side}_{('', 'thumb', 'index', 'middle', 'ring', 'pinky')[int(n[6])]}_{n[8]}"
    if n.startswith("upperleg"):
        return side + "_leg"
    if n.startswith("lowerleg"):
        return side + "_knee"
    if n == "foot":
        return side + "_foot"
    if n.startswith("toe"):
        return side + "_toe"
    return "head"


def skin_matrix(names):
    w = json.load(open(SRC / "rigs/default_weights.mhw"))["weights"]
    M = np.zeros((len(V0), len(names)))
    ix = {n: i for i, n in enumerate(names)}
    for bone, pairs in w.items():
        p = np.array(pairs)
        if len(p):
            np.add.at(M[:, ix[segment_of(bone)]], p[:, 0].astype(int), p[:, 1])
    s = M.sum(1)
    miss = np.nonzero(s[:NB] < 1e-4)[0]
    if len(miss):
        M[miss, ix["head"]] = 1
    M[:NB] /= M[:NB].sum(1, keepdims=True)
    return M


def rotation_between(P, Q, w):
    """Weighted best rotations taking neighbourhoods P (n,k,3) to Q."""
    H = np.einsum("nk,nki,nkj->nij", w, P, Q)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum("nji,nkj->nik", Vt, U)))
    D = np.tile(np.eye(3), (len(P), 1, 1))
    D[:, 2, 2] = d
    return np.einsum("nji,njk,nlk->nil", Vt, D, U)


def main():
    t0 = time.time()
    V = grounded(V0 + 0.5 * (macro("female") + macro("male")))
    JM = joints_of(V)
    seg = segments(JM, V)
    names = list(seg)
    W = skin_matrix(names)
    # ---- 1. match the skeletons
    A = np.zeros((len(names), 3, 4))
    for i, n in enumerate(names):
        Fs, a, la, Ft, p, lp, _ = seg[n]
        girth = np.clip(lp / la, .8, 1.25) ** .5
        S = np.diag([lp / la, girth, girth])
        R = Ft @ S @ Fs.T
        A[i, :, :3] = R
        A[i, :, 3] = p - R @ a
    X = np.einsum("nb,bij->nij", W[:NB], A)
    P0 = np.einsum("nij,nj->ni", X[:, :, :3], V[:NB]) + X[:, :, 3]
    # ---- 2. wrap the surface
    skinf = b.F[np.isin(b.part, [b.part_names.index("head"), b.part_names.index("body")])]
    inner = b.group("eye_sockets") | b.group("mouth_sock")
    skinf = skinf[~inner[skinf].all(1)]
    tgt = geom.Surface(b.V, skinf)
    Ng = geom.vertex_normals(b.V, b.F)
    # body-part labels stop fingers from matching the wrong finger
    fam = lambda n: ("L" if "left" in n else "R" if "right" in n else "") + next((k for k in ("thumb", "index", "middle", "ring", "pinky") if k in n), "arm" if any(k in n for k in ("arm", "elbow", "hand", "clavicle", "shoulder")) else
                                                                                 "leg" if any(k in n for k in ("leg", "knee", "foot", "toe")) else "core")
    lab_s = np.array([fam(n) for n in names])[W[:NB].argmax(1)]
    lab_t = np.array([fam(n) for n in b.deform_names])[np.asarray(b.weights.argmax(1)).ravel()]
    ok_pair = lambda s_, t_: (s_ == t_) | np.isin(s_, ("core", "Larm", "Rarm", "Lleg", "Rleg")) & np.isin(t_, ("core", "Larm", "Rarm", "Lleg", "Rleg"))
    e, _ = geom.unique_edges(FB)
    ln = np.linalg.norm(P0[e[:, 0]] - P0[e[:, 1]], axis=1)
    we = np.clip(np.median(ln) / np.maximum(ln, 1e-5), .2, 5)
    n = NB
    Lp = sp.coo_matrix((np.r_[we, we], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    Lp = sp.diags(np.asarray(Lp.sum(1)).ravel()) - Lp
    P = P0.copy()
    # interior of mouth, nose and eye sockets on hm08 just follows along: find it by looking for skin that faces a wall right in front
    N0 = geom.vertex_normals(P0, FB)
    free = np.ones(n, bool)
    from_head = lab_s == "core"
    own = geom.Surface(P0, FB)
    hit = own.raycast(P0 + N0 * 5e-4, N0)[0]
    free &= ~(from_head & (P0[:, 1] > 1.44) & (hit < 0.012))
    gv = np.unique(skinf)
    for it, al in enumerate(np.geomspace(60, .12, 26)):
        Np = geom.vertex_normals(P, FB)
        fi, bc, d, q = tgt.closest(P, Np, .2)
        hit_ = fi >= 0
        tri = tgt.T[np.maximum(fi, 0)]
        nq = geom.normalize(np.einsum("nk,nkd->nd", bc, Ng[tri]))
        w = hit_ * free * np.clip(((Np * nq).sum(1) - .2) / .5, 0, 1) * ok_pair(lab_s, lab_t[tri[:, 0]])
        w = w * np.clip(1 - (np.abs(d) / (.06 if it < 10 else .03)) ** 2, .02, 1)
        src = geom.Surface(P, FB)
        f2, b2, d2, _ = src.closest(b.V[gv], Ng[gv], .2)
        ok2 = f2 >= 0
        t2 = src.T[np.maximum(f2, 0)]
        b2 = np.where(ok2[:, None], b2, 1 / 3)
        nk = geom.normalize(np.einsum("nk,nkd->nd", b2, Np[t2]))
        w2 = np.clip(((nk * Ng[gv]).sum(1) - .2) / .5, 0, 1) * ok_pair(lab_s[t2[:, 0]], lab_t[gv]) * np.clip(1 - (np.abs(d2) / .04) ** 2, 0, 1) * .5
        w2 *= free[t2].all(1) * ok2
        B = sp.coo_matrix((b2.ravel(), (np.repeat(np.arange(len(gv)), 3), t2.ravel())), shape=(len(gv), n)).tocsr()
        U = P - P0
        M = sp.diags(w + 1e-6) + B.T @ sp.diags(w2) @ B + al * Lp
        rhs = w[:, None] * (q - P0) + B.T @ (w2[:, None] * (b.V[gv] - B @ P0)) + 1e-6 * U
        P = P0 + spl.splu(M.tocsc()).solve(np.asarray(rhs))
    d = tgt.closest(P[free])[2]
    d2 = geom.Surface(P, FB).closest(b.V[gv])[2]
    print(f"wrapped in {time.time()-t0:.1f}s; hm08->GNM mean {1000*np.abs(d).mean():.2f} mm, 99% {1000*np.quantile(np.abs(d), .99):.2f}; GNM->hm08 mean {1000*np.abs(d2).mean():.2f}, 99% {1000*np.quantile(np.abs(d2), .99):.2f}")
    # ---- 3. local rotation and stretch of every hm08 vertex, used to carry shape changes and garments across
    adj = geom.adjacency(n, FB).tolil().rows
    k = 12
    nb_ = np.array([(r * k)[:k] for r in adj])
    Rl = rotation_between(V[nb_] - V[:n, None], P[nb_] - P[:, None], np.ones(nb_.shape))
    # ---- 4. helpers (tights, skirt, hair, eyes ...) ride on the nearest skin
    allP = np.zeros_like(V)
    allP[:n] = P
    tree = cKDTree(V[:n][free])
    fidx = np.nonzero(free)[0]
    rest = np.arange(n, len(V))
    dd, ii = tree.query(V[rest], k=24)
    ii = fidx[ii]
    ww = 1 / (dd + .004) ** 2
    ww /= ww.sum(1, keepdims=True)
    allP[rest] = np.einsum("nk,nkd->nd", ww, np.einsum("nkij,nkj->nki", Rl[ii], V[rest][:, None] - V[ii]) + P[ii])
    # ---- 5. where does each GNM vertex sit on hm08
    src = geom.Surface(P, FB)
    f2, b2, _, _ = src.closest(b.V, Ng, 0.0)
    f3, b3, _, _ = src.closest(b.V)
    f2, b2 = np.where(f2 >= 0, f2, f3), np.where((f2 >= 0)[:, None], b2, b3)
    t2 = src.T[f2]
    B = sp.coo_matrix((b2.ravel(), (np.repeat(np.arange(b.nv), 3), t2.ravel())), shape=(b.nv, n)).tocsr()
    # ---- 6. muscle and age
    skin_v = np.zeros(b.nv, bool)
    skin_v[np.unique(b.F[np.isin(b.part, [0, 1])])] = True
    avg = geom.adjacency(b.nv, b.F)
    avg = sp.diags(1 / np.maximum(np.asarray(avg.sum(1)).ravel(), 1)) @ avg
    out, jout = {}, {}

    def carry(D, name, smooth=2):
        D = D[:n] - 0
        G = B @ np.einsum("nij,nj->ni", Rl, D)
        G[~skin_v] = 0
        for _ in range(smooth):
            G = np.where(skin_v[:, None], .5 * G + .5 * (avg @ G), G)
        out[name] = G.astype(np.float32)

    def soft_only(ref, D):
        """Remove size and position changes of whole limbs; what is left is flesh."""
        A0, A1 = V0[:n] + ref[:n], V0[:n] + ref[:n] + D[:n]
        lead = W[:n].argmax(1)
        pred = np.zeros_like(A0)
        for i in range(len(names)):
            m = (lead == i) & free & (W[:n, i] > .6)
            if m.sum() < 12:
                m = lead == i
            if m.sum() < 4:
                pred += W[:n, i:i + 1] * A1
                continue
            a, c = A0[m].mean(0), A1[m].mean(0)
            U, S_, Vt = np.linalg.svd((A0[m] - a).T @ (A1[m] - c))
            Dg = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
            R = Vt.T @ Dg @ U.T
            k_ = (S_ * np.diag(Dg)).sum() / ((A0[m] - a) ** 2).sum()
            pred += W[:n, i:i + 1] * ((A0 - a) @ R.T * k_ + c)
        E = np.zeros_like(D)
        E[:n] = A1 - pred
        return E

    for si, sex in enumerate(("female", "male")):
        ref = macro(sex)
        for m in ("max", "min"):
            carry(macro(sex, muscle=m) - ref, f"muscle_{m}_{sex}")
        carry(soft_only(ref, macro(sex, age="old") - ref), f"old_{sex}", 2)
        # same change measured on lean and heavy bodies tells how definition shows through fat
        carry(macro(sex, muscle="max", weight="min") - macro(sex, weight="min"), f"muscle_max_lean_{sex}")
        print(sex, {k: f"{1000*np.linalg.norm(v,axis=1).max():.0f} mm" for k, v in out.items() if k.endswith("_" + sex)})
    np.savez_compressed(b.dir / "mh_bridge.npz", hm08=allP.astype(np.float32), hm08_neutral=V.astype(np.float32), faces=FA.astype(np.int32), groups=GRP, body_verts=n, local_rot=Rl.astype(np.float32), free=free,
                        on_face=f2.astype(np.int32), on_tri=t2.astype(np.int32), on_bary=b2.astype(np.float32), **out)
    print(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
