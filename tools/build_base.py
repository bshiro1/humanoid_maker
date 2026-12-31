"""Builds data/base/*.npy|npz from the GNM v4 weights (Google, Apache 2.0).

Conventions used by the whole tool (identical to glTF):
  metres, Y up, the character faces +Z, the character's own left is +X.

Outputs
  base.npz       template, faces, face parts, UVs, vertex groups, landmarks, skeleton, skin weights, expressions
  id_head.npy    (173, N, 3) float16  head identity modes mapped onto the body mesh (170 face + 3 eye), neck-anchored
  id_teeth.npz   teeth identity modes (first 24, compact)
  id_body.npy    (169, V, 3) float16  61 bone lengths + 100 soft-tissue + 8 hand modes
  semantic.npz   scan-derived averages: sex x ancestry means and within-group spread in head-mode space
  subdiv.npz     Catmull-Clark operators, level 0->1 and 1->2
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hm import geom  # noqa: E402

SRC = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "_sources" / "google-gnm"
OUT = ROOT / "data" / "base"

# Parts are per-face labels. Order matters: it is the material order everywhere.
PARTS = ["head", "body", "mouth", "teeth", "gums", "tongue", "eye_l", "eye_r", "cornea_l", "cornea_r"]

# OpenXR face-tracking shapes -> ARKit 52. Each ARKit shape is a weighted sum.
ARKIT = {
    "browDownLeft": {"brow_lowerer_l": 1}, "browDownRight": {"brow_lowerer_r": 1},
    "browInnerUp": {"inner_brow_raiser_l": 1, "inner_brow_raiser_r": 1},
    "browOuterUpLeft": {"outer_brow_raiser_l": 1}, "browOuterUpRight": {"outer_brow_raiser_r": 1},
    "cheekPuff": {"cheek_puff_l": 1, "cheek_puff_r": 1},
    "cheekSquintLeft": {"cheek_raiser_l": 1}, "cheekSquintRight": {"cheek_raiser_r": 1},
    "eyeBlinkLeft": {"eyes_closed_l": 1}, "eyeBlinkRight": {"eyes_closed_r": 1},
    "eyeLookDownLeft": {"eyes_look_down_l": 1}, "eyeLookDownRight": {"eyes_look_down_r": 1},
    "eyeLookInLeft": {"eyes_look_right_l": 1}, "eyeLookInRight": {"eyes_look_left_r": 1},
    "eyeLookOutLeft": {"eyes_look_left_l": 1}, "eyeLookOutRight": {"eyes_look_right_r": 1},
    "eyeLookUpLeft": {"eyes_look_up_l": 1}, "eyeLookUpRight": {"eyes_look_up_r": 1},
    "eyeSquintLeft": {"lid_tightener_l": 1}, "eyeSquintRight": {"lid_tightener_r": 1},
    "eyeWideLeft": {"upper_lid_raiser_l": 1}, "eyeWideRight": {"upper_lid_raiser_r": 1},
    "jawForward": {"jaw_thrust": 1}, "jawLeft": {"jaw_sideways_left": 1}, "jawRight": {"jaw_sideways_right": 1},
    "jawOpen": {"jaw_drop": 1}, "mouthClose": {"lips_toward": 1},
    "mouthDimpleLeft": {"dimpler_l": 1}, "mouthDimpleRight": {"dimpler_r": 1},
    "mouthFrownLeft": {"lip_corner_depressor_l": 1}, "mouthFrownRight": {"lip_corner_depressor_r": 1},
    "mouthFunnel": {"lip_funneler_lb": 1, "lip_funneler_lt": 1, "lip_funneler_rb": 1, "lip_funneler_rt": 1},
    "mouthLeft": {"mouth_left": 1}, "mouthRight": {"mouth_right": 1},
    "mouthLowerDownLeft": {"lower_lip_depressor_l": 1}, "mouthLowerDownRight": {"lower_lip_depressor_r": 1},
    "mouthPressLeft": {"lip_pressor_l": 1}, "mouthPressRight": {"lip_pressor_r": 1},
    "mouthPucker": {"lip_pucker_l": 1, "lip_pucker_r": 1},
    "mouthRollLower": {"lip_suck_lb": 1, "lip_suck_rb": 1}, "mouthRollUpper": {"lip_suck_lt": 1, "lip_suck_rt": 1},
    "mouthShrugLower": {"chin_raiser_b": 1}, "mouthShrugUpper": {"chin_raiser_t": 1},
    "mouthSmileLeft": {"lip_corner_puller_l": 1}, "mouthSmileRight": {"lip_corner_puller_r": 1},
    "mouthStretchLeft": {"lip_stretcher_l": 1}, "mouthStretchRight": {"lip_stretcher_r": 1},
    "mouthUpperUpLeft": {"upper_lip_raiser_l": 1}, "mouthUpperUpRight": {"upper_lip_raiser_r": 1},
    "noseSneerLeft": {"nose_wrinkler_l": 1}, "noseSneerRight": {"nose_wrinkler_r": 1},
    "tongueOut": {"tongue_out": 1},
}
EXTRA = {
    "cheekSuckLeft": {"cheek_suck_l": 1}, "cheekSuckRight": {"cheek_suck_r": 1},
    "lipTightenerLeft": {"lip_tightener_l": 1}, "lipTightenerRight": {"lip_tightener_r": 1},
    "tongueLeft": {"tongue_left": 1}, "tongueRight": {"tongue_right": 1},
    "tongueUp": {"tongue_up": 1}, "tongueDown": {"tongue_down": 1},
}


def names(z, key="vertex_group_names"):
    return [str(s) for s in z[key]]


def match_head_to_body(b, h):
    """Index of the body-mesh vertex for each head-model vertex, exact (positions seed it, connectivity finishes it)."""
    bn, hn = names(b), names(h)
    Tb, Th = b["template_vertex_positions"], h["template_vertex_positions"]
    gb, gh = b["vertex_groups"] > 0.5, h["vertex_groups"] > 0.5
    head = gb[bn.index("head")]
    m = np.full(len(Th), -1, np.int64)
    off = None
    for comp in ("left_eye", "right_eye", "upper_teeth_and_gums", "lower_teeth_and_gums", "tongue"):
        vb = np.nonzero(gb[bn.index(comp)] & head)[0]
        vh = np.nonzero(gh[hn.index(comp)])[0]
        m[vh] = vb
        if off is None:
            off = (Tb[vb] - Th[vh]).mean(0)
    vh = np.nonzero(gh[hn.index("skin")])[0]
    vb = np.nonzero(gb[bn.index("skin")] & head)[0]
    d, i = cKDTree(Tb[vb]).query(Th[vh] + off)
    ok = d < 6e-5
    m[vh[ok]] = vb[i[ok]]

    def rotations(q):
        return [tuple(q[(k + j) % 4] for j in range(4)) for k in range(4)]

    by_edge = defaultdict(list)
    for q in b["quads"].tolist():
        for c in rotations(q):
            by_edge[c[:2]].append(c)
    hq = h["quads"].tolist()
    grew = True
    while grew:
        grew = False
        for q in hq:
            known = [m[v] >= 0 for v in q]
            if all(known) or sum(known) < 2:
                continue
            for c in rotations(q):
                if m[c[0]] >= 0 and m[c[1]] >= 0:
                    cand = [x for x in by_edge.get((m[c[0]], m[c[1]]), [])
                            if all(m[c[j]] < 0 or m[c[j]] == x[j] for j in range(4))]
                    if len(cand) == 1:
                        for j in range(4):
                            if m[c[j]] < 0:
                                m[c[j]] = cand[0][j]
                                grew = True
                    break
    assert (m >= 0).all() and len(np.unique(m)) == len(m), "head/body match incomplete"
    err = np.abs(b["expression_basis"][:, m] - h["expression_basis"]).max()
    assert err < 1e-6, f"expression basis disagrees after matching: {err}"
    return m, off


def index_uv(corner_uv):
    """Per-corner UVs -> unique UV vertices and index quads."""
    flat = np.round(corner_uv.reshape(-1, 2).astype(np.float64), 6)
    u, inv = np.unique(flat, axis=0, return_inverse=True)
    return u.astype(np.float32), inv.reshape(-1, 4).astype(np.int32)


def density_warp(x, knots, density, lo, hi):
    """Monotone remap of [lo, hi] to [0, 1] whose local stretch follows `density`."""
    t = np.linspace(lo, hi, 4001)
    rho = np.interp(t, knots, density)
    k = np.ones(161) / 161
    rho = np.convolve(np.pad(rho, 80, mode="edge"), k, mode="valid")
    cum = np.concatenate([[0], np.cumsum((rho[1:] + rho[:-1]) * 0.5 * np.diff(t))])
    return np.interp(x, t, cum / cum[-1])


def decode_identity(path, z, cond):
    D = np.load(path)
    x = np.concatenate([z, cond], 1)
    for i, a in enumerate(D["activations"]):
        a = a.decode() if isinstance(a, bytes) else str(a)
        x = x @ D[f"kernel_{i}"] + D[f"bias_{i}"]
        if a == "relu":
            x = np.maximum(x, 0)
    return x


def sparse_deltas(D, thresh=2e-6):
    """(K, V, 3) -> CSR (V*3, K)"""
    A = D.reshape(len(D), -1).T.astype(np.float32).copy()
    A[np.abs(A) < thresh] = 0
    return sp.csr_matrix(A)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b = np.load(SRC / "weights_v4" / "gnm_body.npz")
    h = np.load(SRC / "weights_v4" / "gnm_head.npz")
    ox = np.load(SRC / "weights_v4" / "gnm_openxr_head.npz")
    bn, hn = names(b), names(h)
    V = b["template_vertex_positions"].astype(np.float32)
    F = b["quads"].astype(np.int32)
    nv = len(V)
    G = b["vertex_groups"]
    Gb = G > 0.5
    grp = lambda n: Gb[bn.index(n)]
    h2b, off = match_head_to_body(b, h)

    # ---- face parts
    in_all = lambda n: grp(n)[F].all(1)
    part = np.full(len(F), -1, np.int8)
    skin = in_all("skin")
    part[skin] = PARTS.index("body")
    part[in_all("upper_teeth_and_gums") | in_all("lower_teeth_and_gums")] = PARTS.index("gums")
    part[in_all("teeth")] = PARTS.index("teeth")
    part[in_all("tongue")] = PARTS.index("tongue")
    for side, s in (("left", "l"), ("right", "r")):
        e = in_all(f"{side}_eye")
        part[e] = PARTS.index("eye_" + s)
        part[e & grp("eye_exteriors")[F].any(1)] = PARTS.index("cornea_" + s)

    # head UVs live on the head variant; carry them over to the body's faces
    key = {}
    for i, q in enumerate(np.sort(F, 1).tolist()):
        key[tuple(q)] = i
    hq_b = h2b[h["quads"]]
    fidx = np.array([key[tuple(q)] for q in np.sort(hq_b, 1).tolist()])
    corner = np.argmax(F[fidx][:, :, None] == hq_b[:, None, :], axis=2)  # body corner -> head corner
    uvh = np.full((len(F), 4, 2), np.nan, np.float32)
    uvh[fidx] = np.take_along_axis(h["quad_uvs"], corner[..., None], axis=1)

    # neck split: everything of the head variant above a slanted plane that follows the collar line
    fc = V[F].mean(1)
    neck_y = 1.455 - 0.18 * (fc[:, 2] - 0.0)  # lower at the front, higher at the nape
    is_head = np.zeros(len(F), bool)
    is_head[fidx] = True
    head_faces = skin & is_head & (fc[:, 1] > neck_y) & (np.abs(fc[:, 0]) < 0.12)
    part[head_faces] = PARTS.index("head")
    # keep the part border clean: relabel stray faces by majority of neighbours
    e, fe = geom.unique_edges(F)
    for _ in range(12):
        side = [[] for _ in range(len(e))]
        cnt = np.zeros((len(F), 2), int)
        ef = np.full((len(e), 2), -1)
        for k in range(4):
            idx = np.arange(len(F))
            first = ef[fe[:, k], 0] < 0
            ef[fe[first, k], 0] = idx[first]
            ef[fe[~first, k], 1] = idx[~first]
        a, c = ef[:, 0], ef[:, 1]
        ok = (a >= 0) & (c >= 0)
        for x, y in ((a[ok], c[ok]), (c[ok], a[ok])):
            np.add.at(cnt[:, 0], x, (part[y] == 0).astype(int))
            np.add.at(cnt[:, 1], x, (part[y] == 1).astype(int))
        flip0 = (part == 1) & (cnt[:, 0] >= 3)
        flip1 = (part == 0) & (cnt[:, 1] >= 3)
        if not (flip0.any() or flip1.any()):
            break
        part[flip0], part[flip1] = 0, 1
    part[in_all("mouth_sock") & skin] = PARTS.index("mouth")
    assert (part >= 0).all()

    # ---- UVs: per part tile, all inside [0, 1]
    uv = b["quad_uvs"].astype(np.float32).copy()
    hs = part == PARTS.index("head")
    assert not np.isnan(uvh[hs]).any()
    u, v = uvh[hs][..., 0], uvh[hs][..., 1]
    lo_v, hi_v = float(v.min()), float(v.max())
    # spend texels on the front of the face, not on the scalp, nape and neck
    U = density_warp(u, [0, .12, .24, .32, .68, .76, .88, 1], [.30, .34, .62, 1, 1, .62, .34, .30], 0.008, 0.992)
    W = density_warp(v, [0, .26, .35, .42, .78, .86, 1], [.34, .42, .80, 1, 1, .60, .34], lo_v - .004, hi_v + .004)
    uv[hs] = np.stack([U, W], -1) * 0.992 + 0.004
    ms = part == PARTS.index("mouth")
    muv = uvh[ms]
    lo, hi = muv.reshape(-1, 2).min(0), muv.reshape(-1, 2).max(0)
    uv[ms] = (muv - lo) / (hi - lo) * 0.98 + 0.01
    bs = part == PARTS.index("body")
    # the head island of the body tile is now nearly empty; it stays, because collars cut there anyway
    uvv, uvf = index_uv(uv)

    # ---- landmarks (68 point layout), as three weighted vertices each
    L = np.loadtxt(SRC / "repo" / "gnm" / "shape" / "data" / "landmarks" / "head_sparse_68.txt")
    lm_idx = h2b[L[:, ::2].astype(int)].astype(np.int32)
    lm_w = L[:, 1::2].astype(np.float32)
    lm_w /= lm_w.sum(1, keepdims=True)

    # ---- skeleton
    jn = names(b, "joint_names")
    dj = names(b, "deformation_rig/joint_names")
    SW = b["deformation_rig/skinning_weights"].T.astype(np.float32)
    SW[SW < 1e-4] = 0
    SW /= SW.sum(1, keepdims=True)

    # ---- identity: body
    idn = names(b, "identity_names")
    Bb = b["vertex_identity_basis"]
    sel = list(range(0, 161)) + list(range(341, 349))
    np.save(OUT / "id_body.npy", Bb[sel].astype(np.float16))
    jb = b["joint_identity_basis"][sel].astype(np.float32)

    # ---- identity: head modes on the body mesh, anchored at the neck so the join never shears
    Bh = h["vertex_identity_basis"][:173].copy()
    Th = h["template_vertex_positions"]
    hskin = h["vertex_groups"][hn.index("skin")] > 0.5
    ring = hskin & (np.abs(Th[:, 1] - 0.185) < 0.012)
    Bh[:170] -= Bh[:170][:, ring].mean(1, keepdims=True)
    y = Th[:, 1] + 0.12 * Th[:, 2]
    w = np.clip((y - 0.150) / (0.255 - 0.150), 0, 1)
    w = (w * w * (3 - 2 * w)).astype(np.float32)
    w[~hskin] = 1
    Bh[:170] *= w[None, :, None]
    full = np.zeros((173, nv, 3), np.float16)
    full[:, h2b] = Bh.astype(np.float16)
    np.save(OUT / "id_head.npy", full)
    blend = np.zeros(nv, np.float32)
    blend[h2b] = w
    hidn = names(h, "identity_names")
    ti = [i for i, n in enumerate(hidn) if n.startswith("teeth")][:24]
    tv = np.nonzero((h["vertex_groups"][hn.index("upper_teeth_and_gums")] > .5)
                    | (h["vertex_groups"][hn.index("lower_teeth_and_gums")] > .5))[0]
    np.savez_compressed(OUT / "id_teeth.npz", verts=h2b[tv].astype(np.int32),
                        basis=h["vertex_identity_basis"][ti][:, tv].astype(np.float16))

    # ---- scan-derived averages for sex and ancestry
    dec = SRC / "repo" / "gnm" / "shape" / "data" / "semantic_sampler" / "identity_decoder_model.npz"
    rng = np.random.default_rng(20261223)
    # the decoder's order is head(170), then eyes(3), then teeth(80), the same as identity_names
    sex, anc = ["female", "male"], ["middle_eastern", "asian", "white", "black"]
    means, spreads = np.zeros((2, 4, 253), np.float32), []
    for g in range(2):
        for a in range(4):
            c = np.zeros((20000, 6), np.float32)
            c[:, g] = 1
            c[:, 2 + a] = 1
            s = decode_identity(dec, rng.standard_normal((20000, 64)).astype(np.float32), c)
            means[g, a] = s.mean(0)
            spreads.append(s - s.mean(0))
    S = np.concatenate(spreads)[:, :173]
    ev, evec = np.linalg.eigh(np.cov(S.T))
    order = np.argsort(ev)[::-1]
    np.savez_compressed(OUT / "semantic.npz", sex=np.array(sex), ancestry=np.array(anc), means=means[:, :, :173],
                        teeth_means=means[:, :, 173:173 + 24], within_vals=ev[order].astype(np.float32),
                        within_vecs=evec[:, order].astype(np.float32))

    # ---- expressions
    on = names(ox, "expression_names")
    Eh = ox["expression_basis"]
    shapes = {**ARKIT, **EXTRA}
    E = np.zeros((len(shapes), nv, 3), np.float32)
    for i, (n, mix) in enumerate(shapes.items()):
        E[i][h2b] = sum(Eh[on.index(k)] * w_ for k, w_ in mix.items())
    ES = sparse_deltas(E)
    pupil = np.zeros((nv, 3), np.float32)
    pupil[h2b] = h["expression_basis"][names(h, "expression_names").index("pupils_000")]

    # ---- subdivision operators
    S1, F1, L1 = geom.subdivide(nv, F)
    p1 = np.repeat(np.arange(len(F)), 4)
    S2, F2, L2 = geom.subdivide(len(F1) * 0 + S1.shape[0], F1)
    US1, UF1, UL1 = geom.subdivide(len(uvv), uvf)
    US2, UF2, UL2 = geom.subdivide(UL1.shape[0], UF1)
    sp_out = {}
    for n, M in (("S1", S1), ("S2", S2), ("UL1", UL1), ("UL2", UL2)):
        M = M.tocsr().astype(np.float32)
        sp_out |= {n + "_data": M.data, n + "_indices": M.indices.astype(np.int32), n + "_indptr": M.indptr.astype(np.int32),
                   n + "_shape": np.array(M.shape)}
    np.savez(OUT / "subdiv.npz", F1=F1, F2=F2, UF1=UF1, UF2=UF2, **sp_out)

    ws = sp.csr_matrix(SW)
    np.savez_compressed(
        OUT / "base.npz", V=V, F=F, part=part, part_names=np.array(PARTS), uv=uvv, uv_faces=uvf,
        group_names=np.array(bn), groups=(G * 255 + .5).astype(np.uint8), head_blend=blend, head_verts=h2b.astype(np.int32),
        mirror=b["mirror_indices"].astype(np.int32), landmark_idx=lm_idx, landmark_w=lm_w,
        joints=b["template_joint_positions"].astype(np.float32), joint_names=np.array(jn),
        joint_parents=b["joint_parent_indices"].astype(np.int32),
        joint_axes=b["bone_aligned_template_joint_orientations"].astype(np.float32),
        joint_identity=jb, deform_names=np.array(dj),
        deform_control=b["deformation_rig/control_joint_indices"].astype(np.int32),
        deform_twist_driver=b["deformation_rig/twist_driver_indices"].astype(np.int32),
        deform_twist_fraction=b["deformation_rig/twist_fractions"].astype(np.float32),
        weights_data=ws.data, weights_indices=ws.indices.astype(np.int32), weights_indptr=ws.indptr.astype(np.int32),
        skeletal_pca=b["skeletal_pca_mapping"].astype(np.float32),
        body_mode_names=np.array([idn[i] for i in sel]),
        expr_names=np.array(list(shapes)), expr_data=ES.data, expr_indices=ES.indices.astype(np.int32),
        expr_indptr=ES.indptr.astype(np.int32), pupil_delta=pupil)
    info = {
        "source": "GNM v4.0 body, head and OpenXR head weights, Google, Apache License 2.0",
        "vertices": nv, "quads": len(F), "faces_per_part": {n: int((part == i).sum()) for i, n in enumerate(PARTS)},
        "deform_joints": len(dj), "expressions": len(shapes),
        "max_influences": int((SW > 0).sum(1).max()),
        "level1_quads": len(F1), "level2_quads": len(F2),
        "stature_m": float(V[:, 1].max()),
    }
    (OUT / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
