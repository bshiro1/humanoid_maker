"""The parametric human: identity numbers in, vertices and skeleton out. numpy/scipy only.

Units are metres, Y up, facing +Z, the character's left is +X (same as glTF).
"""
from __future__ import annotations

import functools
import pathlib

import numpy as np
import scipy.sparse as sp

from . import geom

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"


def _csr(z, name, shape=None):
    return sp.csr_matrix((z[name + "_data"], z[name + "_indices"], z[name + "_indptr"]),
                         shape=tuple(z[name + "_shape"]) if shape is None else shape)


def axis_angle(r):
    """(..., 3) axis-angle in radians -> (..., 3, 3)"""
    r = np.asarray(r, dtype=np.float64)
    a = np.linalg.norm(r, axis=-1)[..., None, None]
    k = r / np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-12)
    K = np.zeros(r.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


class Base:
    """Everything that never changes between characters. Loaded once per process."""

    def __init__(self, folder=None):
        self.dir = pathlib.Path(folder or DATA / "base")
        z = np.load(self.dir / "base.npz")
        self.V = z["V"]
        self.F = z["F"]
        self.part = z["part"]
        self.part_names = [str(s) for s in z["part_names"]]
        self.uv = z["uv"]
        self.uv_faces = z["uv_faces"]
        self.group_names = [str(s) for s in z["group_names"]]
        self.groups = z["groups"].astype(np.float32) / 255.0
        self.head_blend = z["head_blend"]
        self.head_verts = z["head_verts"]
        self.mirror = z["mirror"]
        self.landmark_idx = z["landmark_idx"]
        self.landmark_w = z["landmark_w"]
        self.joints = z["joints"]
        self.joint_names = [str(s) for s in z["joint_names"]]
        self.joint_parents = z["joint_parents"]
        self.joint_axes = z["joint_axes"]
        self.joint_identity = z["joint_identity"]
        self.deform_names = [str(s) for s in z["deform_names"]]
        self.deform_control = z["deform_control"]
        self.deform_twist_driver = z["deform_twist_driver"]
        self.deform_twist_fraction = z["deform_twist_fraction"]
        nv = len(self.V)
        self.weights = _csr(z, "weights", (nv, len(self.deform_names)))
        self.skeletal_pca = z["skeletal_pca"]
        self.body_mode_names = [str(s) for s in z["body_mode_names"]]
        self.expr_names = [str(s) for s in z["expr_names"]]
        self.expr = _csr(z, "expr", (nv * 3, len(self.expr_names)))
        # the stored tongue swings 39 mm sideways and 25 mm up: through cheek and palate. At full strength it now reaches the teeth and the ridge behind them
        self.expr = (self.expr @ sp.diags([{"tongueLeft": .32, "tongueRight": .32, "tongueUp": .5, "tongueDown": .4}.get(n, 1.0) for n in self.expr_names])).tocsr().astype(np.float32)
        self.pupil_delta = z["pupil_delta"]
        self.nv = nv
        self.expr = self._ease_smile()
        self.expr = self._flat_tongue()

    def _flat_tongue(self):
        """The stored tongue only turns with the jaw: in a shout it stood in the mouth like a ball and hid the throat. Here its back sinks by up to 13 mm with the jaw
        wide open; tip and root stay. Stuck out it keeps its height: those faces open the jaw by about a third, which `tongueOut` adds again."""
        t = np.unique(self.F[self.faces_of("tongue")])
        z, y = self.V[t, 2], self.V[t, 1]
        tip = z.max()
        bins = np.linspace(z.min(), tip + 1e-6, 25)
        j = np.digitize(z, bins) - 1
        lo, hi = (np.array([f(y[j == q]) if (j == q).any() else np.nan for q in range(24)]) for f in (np.min, np.max))
        mid, ok = .5 * (bins[:-1] + bins[1:]), ~np.isnan(lo)
        lo, hi = np.interp(z, mid[ok], lo[ok]), np.interp(z, mid[ok], hi[ok])
        w = np.clip((y - lo) / np.maximum(hi - lo, 1e-4), 0, 1) ** 1.1
        down = -w * np.interp(tip - z, [0, .003, .010, .018, .034, .050, .062, .070], [.0024, .0044, .0092, .0128, .0136, .0112, .0044, 0])
        more = [(t * 3 + 1, np.full(len(t), self.expr_names.index(n)), k * down) for n, k in (("jawOpen", 1.0), ("tongueOut", -.35)) if n in self.expr_names]
        r, c, d = (np.concatenate([m[i] for m in more]) for i in range(3))
        return (self.expr + sp.csr_matrix((d, (r, c)), shape=self.expr.shape)).tocsr().astype(np.float32)

    def _ease_smile(self):
        """The recorded smile lifts the cheek by 7 mm and stops dead at the cheekbone: within a centimetre the skin was squeezed into a step that shone as a thin
        bright line beside the eye. Spreads the squeeze over the whole way up to the temple; the lids stay where they are."""
        P = self.V * 1000
        a, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]

        def step(p, q, x):
            t = np.clip((x - p) / (q - p), 0, 1)
            return t * t * (3 - 2 * t)

        k = step(35, 44, a) * step(82, 70, a) * step(1562, 1576, y) * step(1624, 1606, y) * step(66, 78, z) * step(15.5, 21, np.hypot(a - 31.1, y - 1604.4))
        i = np.nonzero(k > 0)[0]
        A = geom.adjacency(self.nv, self.F[self.faces_of("head", "body")])[i].astype(np.float64)
        A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
        rows, cols, data = [], [], []
        for n in ("mouthSmile", "cheekSquint", "mouthDimple"):
            for s in ("Left", "Right"):
                j = self.expr_names.index(n + s)
                d = self.expr[:, j].toarray().reshape(-1, 3).astype(np.float64)
                d0 = d[i].copy()
                for _ in range(90):
                    d[i] += .7 * k[i, None] * (A @ d - d[i])
                rows.append((i[:, None] * 3 + np.arange(3)).ravel())
                cols.append(np.full(3 * len(i), j))
                data.append((d[i] - d0).ravel())
        more = sp.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=self.expr.shape)
        more.data[np.abs(more.data) < 1e-7] = 0
        more.eliminate_zeros()
        return (self.expr + more).tocsr().astype(np.float32)

    @functools.cached_property
    def id_body(self):
        """(169, V*3) float32: 61 bone lengths, 100 soft tissue, 8 hand modes."""
        a = np.load(self.dir / "id_body.npy").astype(np.float32)
        return a.reshape(len(a), -1)

    @functools.cached_property
    def id_head(self):
        """(173, V*3) float32: 170 face modes and 3 eyeball modes."""
        a = np.load(self.dir / "id_head.npy").astype(np.float32)
        return a.reshape(len(a), -1)

    @functools.cached_property
    def id_teeth(self):
        z = np.load(self.dir / "id_teeth.npz")
        return z["verts"], z["basis"].astype(np.float32)

    @functools.cached_property
    def semantic(self):
        z = np.load(self.dir / "semantic.npz")
        return {k: z[k] for k in z.files}

    @functools.cached_property
    def _sub(self):
        return np.load(self.dir / "subdiv.npz")

    def group(self, name, thresh=0.5):
        return self.groups[self.group_names.index(name)] > thresh

    def group_weight(self, name):
        return self.groups[self.group_names.index(name)]

    def faces_of(self, *parts):
        ids = [self.part_names.index(p) for p in parts]
        return np.nonzero(np.isin(self.part, ids))[0]

    @functools.lru_cache(maxsize=4)
    def level(self, n):
        """Topology at subdivision level n (0, 1, 2).

        Returns dict(faces, uv, uv_faces, part, S) where S maps base vertices to this level (None at level 0).
        """
        if n == 0:
            return dict(faces=self.F, uv=self.uv, uv_faces=self.uv_faces, part=self.part, S=None)
        z = self._sub
        S = _csr(z, "S1")
        U = _csr(z, "UL1")
        part = np.repeat(self.part, 4)
        if n == 2:
            S = (_csr(z, "S2") @ S).tocsr()
            U = (_csr(z, "UL2") @ U).tocsr()
            part = np.repeat(part, 4)
        return dict(faces=z[f"F{n}"], uv=U @ self.uv, uv_faces=z[f"UF{n}"], part=part, S=S)

    def landmarks(self, V):
        """68 facial landmarks (iBUG layout)."""
        return np.einsum("lk,lkd->ld", self.landmark_w, V[self.landmark_idx])


@functools.lru_cache(maxsize=1)
def base() -> Base:
    return Base()


CORNEA_ANGLE = 0.415  # radians between the gaze axis and the edge of the cornea
CORNEA_RISE = 0.00125  # metres the corneal apex stands above the eyeball sphere


def eye_radius(cos_angle, r):
    """Distance from the eyeball centre to its surface in a direction at the given angle from the gaze axis."""
    a = np.arccos(np.clip(cos_angle, -1, 1))
    t = np.clip(1 - (a / CORNEA_ANGLE) ** 2, 0, 1)
    return r + CORNEA_RISE * t


def _lid_zone(b: Base):
    """Skin around each eye that has to rest on the eyeball: indices and how strongly the push spreads."""
    if not hasattr(b, "_lids"):
        ball = b.group("left_eye") | b.group("right_eye") | b.group("eye_interiors")
        out = {}
        for s, n in (("l", "left_eye"), ("r", "right_eye")):
            m = b.group(n) & b.group("scleras")
            c, r = fit_sphere(b.V[m])
            d = np.linalg.norm(b.V - c, axis=1)
            idx = np.nonzero((d < r + 0.006) & (b.V[:, 2] > c[2] - 0.004) & ~ball)[0]
            loc = -np.ones(b.nv, np.int64)
            loc[idx] = np.arange(len(idx))
            e, _ = geom.unique_edges(b.F)
            e = loc[e]
            e = e[(e >= 0).all(1)]
            A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(idx),) * 2).tocsr()
            out[s] = (idx, sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A)
        b._lids = out
    return b._lids


def rest_lids(V, eye, gaze=None, margin=0.00030, b: Base | None = None):
    """Push eyelids out of the eyeballs (in place). Also makes the lids ride over the cornea when the eyes move."""
    b = b or base()
    for s, (idx, avg) in _lid_zone(b).items():
        c, r = eye[s]
        g = np.array([0, 0, 1.0]) if gaze is None else np.asarray(gaze[s], dtype=np.float64)
        q = V[idx].astype(np.float64) - c
        d = np.linalg.norm(q, axis=1)
        need = np.maximum(eye_radius(q @ g / np.maximum(d, 1e-9), r) + margin - d, 0)
        need[d < r * 0.80] = 0  # deep socket lining
        push = need
        for _ in range(3):  # spread so the lid bends instead of denting
            push = np.maximum(need, 0.5 * push + 0.5 * (avg @ push))
        V[idx] = (c + q * ((d + push) / np.maximum(d, 1e-9))[:, None]).astype(V.dtype)
    return V


class Shape:
    """An unposed body: vertices plus matching joints."""

    __slots__ = ("V", "J", "eye")

    def __init__(self, V, J, eye):
        self.V, self.J, self.eye = V, J, eye


def evaluate(body=None, head=None, teeth=None, delta=None, joint_delta=None, b: Base | None = None) -> Shape:
    """body: 169 coefficients, head: 173, teeth: up to 24, delta: extra (V, 3) offsets from sliders."""
    b = b or base()
    V = b.V.reshape(-1).astype(np.float32).copy()
    J = b.joints.astype(np.float32).copy()
    if body is not None:
        body = np.asarray(body, dtype=np.float32)
        V += body @ b.id_body[: len(body)]
        J += np.tensordot(body, b.joint_identity[: len(body)], 1)
    if head is not None:
        head = np.asarray(head, dtype=np.float32)
        V += head @ b.id_head[: len(head)]
    V = V.reshape(-1, 3)
    if teeth is not None and np.any(teeth):
        vi, B = b.id_teeth
        V[vi] += np.tensordot(np.asarray(teeth, np.float32), B[: len(teeth)], 1)
    if delta is not None:
        V = V + delta
    if joint_delta is not None:
        J = J + joint_delta
    # feet stay on the ground
    lift = float(V[b.group("feet_bases")][:, 1].min()) if "feet_bases" in b.group_names else float(V[:, 1].min())
    V[:, 1] -= lift
    J[:, 1] -= lift
    # eyeballs define their own pivots
    eye = {}
    for s, n in (("l", "left_eye"), ("r", "right_eye")):
        m = b.group(n) & b.group("scleras")
        c, r = fit_sphere(V[m])
        eye[s] = (c.astype(np.float32), float(r))
        J[b.joint_names.index(n)] = c
    rest_lids(V, eye, b=b)
    return Shape(V, J, eye)


def fit_sphere(P):
    A = np.concatenate([2 * P, np.ones((len(P), 1))], 1).astype(np.float64)
    x, *_ = np.linalg.lstsq(A, (P.astype(np.float64) ** 2).sum(1), rcond=None)
    c = x[:3]
    return c, np.sqrt(x[3] + c @ c)


def expression_delta(weights: dict, b: Base | None = None):
    b = b or base()
    w = np.zeros(len(b.expr_names), np.float32)
    for k, v in weights.items():
        w[b.expr_names.index(k)] = v
    return (b.expr @ w).reshape(-1, 3)


# ---------------------------------------------------------------- posing


def _twist_angle(R, axis):
    """Signed rotation of R about `axis` (swing-twist split)."""
    q = np.array([1 + R[0, 0] + R[1, 1] + R[2, 2], R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = np.linalg.norm(q)
    if n < 1e-9:
        return 0.0
    q /= n
    return 2 * np.arctan2(q[1:] @ axis, q[0])


def bone_axis(b: Base, J, j):
    """Unit vector along bone j toward its first child (falls back to the direction from the parent)."""
    kids = np.nonzero(b.joint_parents == j)[0]
    if len(kids):
        name = b.joint_names[j]
        k = kids[0]
        if name.endswith("_hand") and len(kids) > 1:
            k = [c for c in kids if "middle" in b.joint_names[c]][0]
        d = J[k] - J[j]
    else:
        d = J[j] - J[b.joint_parents[j]]
    return d / max(np.linalg.norm(d), 1e-9)


def skeleton(J):
    """The 88 bones that carry the skin (scene.Skeleton) of a body with these control joints"""
    from .scene import Skeleton

    b = base()
    J, out = np.asarray(J, np.float64), np.asarray(J)[b.deform_control].astype(np.float64)
    n, nc = len(b.deform_names), len(b.joint_names)  # the first nc bones are the controls, the rest are twist helpers inside a limb
    parents = np.concatenate([np.asarray(b.joint_parents), b.deform_control[nc:]]).astype(int)
    for i in range(nc, n):  # spread the helpers along the limb: turning about the limb is the same anywhere on its axis
        c = int(b.deform_control[i])
        k = int(np.nonzero(b.joint_parents == c)[0][0])
        out[i] = J[c] + float(b.deform_twist_fraction[i]) * (J[k] - J[c])
    rest = np.tile(np.eye(4), (n, 1, 1))
    rest[:, :3, 3] = out
    return Skeleton(list(b.deform_names), parents, rest)


def pose_transforms(J, rotations: dict, b: Base | None = None, root=(0, 0, 0)):
    """World matrices for control joints and the 88 deform joints.

    `rotations` maps joint name -> 3x3 matrix or axis-angle (radians), expressed in world axes of the rest pose
    and applied relative to the parent, which is easy to reason about: {"left_arm": [0, 0, 0.7]} lifts the left arm.
    """
    b = b or base()
    n = len(J)
    L = np.tile(np.eye(3), (n, 1, 1))
    for k, r in rotations.items():
        r = np.asarray(r, dtype=np.float64)
        L[b.joint_names.index(k)] = r if r.shape == (3, 3) else axis_angle(r)
    G = np.zeros((n, 4, 4))
    for j in range(n):
        p = b.joint_parents[j]
        M = np.eye(4)
        M[:3, :3] = L[j]
        if p < 0:
            M[:3, 3] = J[j] + np.asarray(root)
            G[j] = M
        else:
            M[:3, 3] = J[j] - J[p]
            G[j] = G[p] @ M
    nd = len(b.deform_names)
    D = np.zeros((nd, 4, 4))
    for d in range(nd):
        j = b.deform_control[d]
        drv = b.deform_twist_driver[d]
        R = G[j].copy()
        if drv >= 0:
            # remove or redistribute rotation about the bone so forearms and thighs do not wring like a towel
            ax = bone_axis(b, J, j)
            frac = b.deform_twist_fraction[d]
            if drv == j:
                t = _twist_angle(L[j], ax)
                R[:3, :3] = G[j][:3, :3] @ axis_angle(ax * (frac - 1) * t)
            else:
                t = _twist_angle(L[drv], ax)
                R[:3, :3] = G[j][:3, :3] @ axis_angle(ax * frac * t)
        D[d] = R
        D[d][:3, 3] = G[j][:3, 3] - R[:3, :3] @ J[j]
    return G, D


def skin(V, D, weights=None, b: Base | None = None):
    """Linear blend skinning. D are deform matrices that already include the inverse bind translation."""
    b = b or base()
    W = b.weights if weights is None else weights
    A = (W @ D.reshape(len(D), 16)).reshape(-1, 4, 4)
    return np.einsum("nij,nj->ni", A[:, :3, :3], V) + A[:, :3, 3]


POSES = {
    "a_pose": {},
    "t_pose": {"left_arm": [0, 0, 0.785], "right_arm": [0, 0, -0.785]},
    "relaxed": {
        "left_arm": [0.05, 0.10, -0.62], "right_arm": [0.05, -0.10, 0.62],
        "left_elbow": [-0.18, -0.15, -0.06], "right_elbow": [-0.18, 0.15, 0.06],
        "left_shoulder": [0, 0, -0.03], "right_shoulder": [0, 0, 0.03],
    },
}
for _s, _k in (("left", 1), ("right", -1)):
    for _f, _c in (("index", .22), ("middle", .30), ("ring", .36), ("pinky", .40)):
        POSES["relaxed"][f"{_s}_hand_{_f}_2"] = [0, 0, -_k * _c]
        POSES["relaxed"][f"{_s}_hand_{_f}_3"] = [0, 0, -_k * _c * 0.9]


def vertex_normals(V, b: Base | None = None):
    b = b or base()
    return geom.vertex_normals(V, b.F)
