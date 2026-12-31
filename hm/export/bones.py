"""The exported skeleton: names for every engine, joint directions, twist helpers, hair chains, A or T rest pose.

Every joint has +Y along the bone (toward its child), which is what Blender, Unity and Unreal retargeters like best. Inside the maker all
joints share the world axes; only this file knows about bone directions.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import scipy.sparse as sp

from .. import geom, model

STYLES = ("ours", "unity", "unreal", "godot", "vrm", "mixamo")

# our joint -> unity, unreal, godot, vrm, mixamo. {S} Left/Right, {s} l/r, {v} left/right
_BODY = {
    "hips": ("Hips", "pelvis", "Hips", "hips", "Hips"), "spine_1": ("Spine", "spine_01", "Spine", "spine", "Spine"), "spine_2": ("Chest", "spine_02", "Chest", "chest", "Spine1"),
    "spine_3": ("UpperChest", "spine_03", "UpperChest", "upperChest", "Spine2"), "neck": ("Neck", "neck_01", "Neck", "neck", "Neck"), "head": ("Head", "head", "Head", "head", "Head"),
}
_SIDE = {
    "eye": ("{S}Eye", "eye_{s}", "{S}Eye", "{v}Eye", "{S}Eye"), "shoulder": ("{S}Shoulder", "clavicle_{s}", "{S}Shoulder", "{v}Shoulder", "{S}Shoulder"),
    "arm": ("{S}UpperArm", "upperarm_{s}", "{S}UpperArm", "{v}UpperArm", "{S}Arm"), "elbow": ("{S}LowerArm", "lowerarm_{s}", "{S}LowerArm", "{v}LowerArm", "{S}ForeArm"),
    "hand": ("{S}Hand", "hand_{s}", "{S}Hand", "{v}Hand", "{S}Hand"), "leg": ("{S}UpperLeg", "thigh_{s}", "{S}UpperLeg", "{v}UpperLeg", "{S}UpLeg"),
    "knee": ("{S}LowerLeg", "calf_{s}", "{S}LowerLeg", "{v}LowerLeg", "{S}Leg"), "foot": ("{S}Foot", "foot_{s}", "{S}Foot", "{v}Foot", "{S}Foot"), "toe_base": ("{S}Toes", "ball_{s}", "{S}Toes", "{v}Toes", "{S}ToeBase"),
}
_THUMB = {1: ("Proximal", "Metacarpal"), 2: ("Intermediate", "Proximal"), 3: ("Distal", "Distal"), 4: ("Tip", "Tip")}  # Unity's words, Godot's and VRM's words
_FINGER = {1: "Proximal", 2: "Intermediate", 3: "Distal", 4: "Tip"}
MIXAMO = "mixamorig:"


def engine_names(joint):
    """All names of one of our joints: {"unity": ..., "unreal": ..., "godot": ..., "vrm": ..., "mixamo": ...}"""
    if joint == "root":
        r = ("Root", "root", "Root", "root", "Root")
    elif joint in _BODY:
        r = _BODY[joint]
    else:
        side, rest = joint.split("_", 1)
        w = dict(S=side.title(), s=side[0], v=side)
        tw = None
        if "_twist_" in rest:
            rest, tw = rest.split("_twist_")
        if rest in _SIDE:
            r = [x.format(**w) for x in _SIDE[rest]]
            if tw is not None:
                r = [r[0] + f"Twist{tw}", r[1][:-2] + f"_twist_{int(tw):02d}" + r[1][-2:], r[2] + f"Twist{tw}", r[3] + f"Twist{tw}", r[4] + f"Twist{tw}"]
        else:  # hand_index_1
            _, f, n = rest.split("_")
            n, F = int(n), {"pinky": "Little"}.get(f, f.title())
            a, b = _THUMB[n] if f == "thumb" else (_FINGER[n],) * 2
            r = (w["S"] + F + a, f"{f}_{n:02d}_{w['s']}", w["S"] + F + b, w["v"] + F + b, f"{w['S']}Hand{f.title()}{n}")
    return dict(zip(STYLES[1:], (*r[:4], MIXAMO + r[4])))


def styled(joint, style):
    if style in (None, "ours"):
        return joint
    if style not in STYLES:
        raise ValueError(f"unknown bone naming '{style}'. Choose one of: {', '.join(STYLES)}")
    return engine_names(joint)[style]


UNITY_HUMAN = {}  # Unity's HumanTrait names of the finger bones contain spaces
for _s in ("Left", "Right"):
    for _f in ("Thumb", "Index", "Middle", "Ring", "Little"):
        for _p in ("Proximal", "Intermediate", "Distal"):
            UNITY_HUMAN[f"{_s}{_f}{_p}"] = f"{_s} {_f} {_p}"


@dataclasses.dataclass
class Rig:
    names: list  # as written to the file
    source: list  # our own names
    kind: list  # root main twist tip chain
    parents: np.ndarray
    world: np.ndarray  # (n, 4, 4) rest pose, column vectors
    length: np.ndarray  # metres from the joint to the end of its bone
    to: sp.csr_matrix  # (88, n): weights on our bones @ to = weights on the exported joints
    repose: np.ndarray | None  # (88, 4, 4) moves the A-pose geometry into the exported rest pose; None = unchanged
    twist: list = dataclasses.field(default_factory=list)
    chains: list = dataclasses.field(default_factory=list)
    style: str = "ours"
    pose: str = "a"
    base: int = 0  # joints before the hair chains
    skull: np.ndarray | None = None  # points of the head that hair rests on
    lift: float = 0.0  # metres before the scale: shoes raise the points of a scene, and these joints with them. Points of ch.shape need it too

    def index(self, name):
        return self.source.index(name)

    def inverse_bind(self):
        return np.linalg.inv(self.world)

    def local(self):
        L = self.world.copy()
        for i, p in enumerate(self.parents):
            if p >= 0:
                L[i] = np.linalg.inv(self.world[p]) @ self.world[i]
        return L


def t_pose(J, b=None):
    """Rotations (world axes, relative to the parent) that lift the arms until shoulder, elbow, wrist and knuckles are level."""
    b = b or model.base()
    ix = b.joint_names.index
    rot = {}
    for s, k in (("left", 1.0), ("right", -1.0)):
        chain = [f"{s}_arm", f"{s}_elbow", f"{s}_hand", f"{s}_hand_middle_1"]
        up = np.eye(3)
        for a, c in zip(chain[:-1], chain[1:]):
            d = geom.normalize((J[ix(c)] - J[ix(a)]).astype(np.float64))
            R = _between(up @ d, np.array([k, 0, 0.0])) @ up  # world rotation of this bone
            rot[a] = up.T @ R
            up = R
    return rot


def _between(a, b):
    """Smallest rotation that turns unit vector a into b."""
    v, c = np.cross(a, b), float(a @ b)
    if c < -.999999:
        return np.diag([-1.0, 1, -1])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _frame(y, ref):
    """Right-handed axes (columns x, y, z) with y along the bone and z as close to ref as possible."""
    y = y / max(np.linalg.norm(y), 1e-12)
    z = ref - y * (ref @ y)
    if np.linalg.norm(z) < .05:
        ref = np.array([0, 1.0, 0]) if abs(y[1]) < .9 else np.array([0, 0, 1.0])
        z = ref - y * (ref @ y)
    z /= np.linalg.norm(z)
    return np.stack([np.cross(y, z), y, z], 1)


def build(J, style="ours", pose="a", twist=True, tips=True, root=True, scale=1.0, chains=()) -> Rig:
    """J: our 64 joint positions (ch.shape.J). chains: hair chains, see `read_chains`."""
    b = model.base()
    J = np.asarray(J, np.float64)
    nc = len(b.joint_names)
    repose = None
    if pose.lower().startswith("t"):
        G, repose = model.pose_transforms(J, t_pose(J, b), b)
        J = G[:, :3, 3]
    elif not pose.lower().startswith("a"):
        raise ValueError("pose must be 'a' or 't'")
    kids = {j: [int(k) for k in np.nonzero(b.joint_parents == j)[0]] for j in range(nc)}
    names, kind, parents, world, length, twists = [], [], [], [], [], []
    at = {}

    def add(name, k, parent, M, l):
        at[name] = len(names)
        names.append(name), kind.append(k), parents.append(parent), world.append(M), length.append(l)
        return at[name]

    if root:
        add("root", "root", -1, np.eye(4), .25)
    fwd, up = np.array([0, 0, 1.0]), np.array([0, 1.0, 0])
    main = {"hips": "spine_1", "spine_3": "neck"}
    for j, n in enumerate(b.joint_names):
        tip = n.endswith("_4")
        if tip and not tips:
            continue
        p = int(b.joint_parents[j])
        nxt = main.get(n) or (f"{n}_middle_1" if n.endswith("_hand") else b.joint_names[kids[j][0]] if kids[j] and n != "head" else None)
        ref = fwd
        if n.endswith("_eye"):
            d, l, ref = fwd, .03, up
        elif n == "head":
            d, l = up, .18
        elif n.endswith("_toe_base"):
            d, l, ref = fwd, .06, up
        elif nxt is None:  # fingertips carry on in the direction of the last bone
            d, l = J[j] - J[p], .012
        else:
            d = J[b.joint_names.index(nxt)] - J[j]
            l = float(np.linalg.norm(d))
        if n.endswith("_foot") or "_thumb_" in n:
            ref = up
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = _frame(d, ref), J[j]
        add(n, "tip" if tip else "main", at[b.joint_names[p]] if p >= 0 else (0 if root else -1), M, l)
    # twist helpers: children of their limb, spread along it
    to = np.zeros((len(b.deform_names), len(names) + (28 if twist else 0)))
    for d, n in enumerate(b.deform_names):
        j = int(b.deform_control[d])
        limb, drv, f = b.joint_names[j], int(b.deform_twist_driver[d]), float(b.deform_twist_fraction[d])
        if drv < 0 or not twist:
            to[d, at[n if n in at else limb if limb in at else limb[:-1] + "3"]] = 1  # left-out fingertips have no weight, any joint will do
            continue
        name = n if "_twist_" in n else n + "_twist_0"  # the start of upper arms and thighs must not roll with the limb
        k = kids[j][0]
        M = world[at[limb]].copy()
        M[:3, 3] = J[j] + f * (J[k] - J[j])
        i = add(name, "twist", at[limb], M, length[at[limb]] * .25)
        to[d, i] = 1
        own = drv == j
        twists.append(dict(bone=name, source=b.joint_names[drv], share=round(f - 1 if own else f, 3), about="own" if own else "parent"))
    base = len(names)
    out = []
    for c in chains:
        P = np.asarray(c["points"], np.float64)
        host = c.get("parent") or "head"
        if repose is not None:
            A = repose[b.deform_names.index(host if host in b.deform_names else "head")]
            P = P @ A[:3, :3].T + A[:3, 3]
        p, ids = at.get(host, at["head"]), []
        N = world[at["head"]][:3, 3] + [0, .06, .02]
        for i in range(len(P)):
            d = P[i + 1] - P[i] if i + 1 < len(P) else P[i] - P[i - 1]
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = _frame(d, P[i] - N), P[i]
            p = add(f"{c['name']}_{i + 1}", "chain", p, M, float(np.linalg.norm(d)))
            ids.append(p)
        out.append(dict(c, points=P, joints=ids))
    W = np.zeros((len(b.deform_names), len(names)))
    W[:, :min(to.shape[1], len(names))] = to[:, :len(names)]
    world = np.array(world)
    world[:, :3, 3] *= scale
    r = Rig([styled(n, style) if k != "chain" else n for n, k in zip(names, kind)], names, kind, np.array(parents, int), world, np.array(length) * scale, sp.csr_matrix(W), repose, twists, out, style, "t" if repose is not None else "a", base)
    if len(set(r.names)) != len(r.names):
        raise ValueError("two joints have the same name")
    return r


# ---------------------------------------------------------------- hair chains
def read_chains(meshes):
    """Collects spring chains from mesh.meta["chains"]. Accepted per chain: a dict with `points` (rest positions from root to tip) and optionally
    name, parent (one of our bones), stiffness, drag, gravity, radius, vertices (ids that belong to it), or just a list of points."""
    out, seen = [], set()
    for m in meshes:
        for i, c in enumerate(m.meta.get("chains") or ()):
            c = dict(c) if isinstance(c, dict) else {"points": c}
            pts = next((c.pop(k) for k in ("points", "P", "positions", "joints") if c.get(k) is not None), None)
            pts = np.asarray(pts, np.float64) if pts is not None else np.zeros((0, 3))
            if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2 or not np.isfinite(pts).all():
                continue
            c["parent"] = c.get("parent") or c.pop("bone", None) or c.pop("root", None) or "head"
            n = str(c.get("name") or f"{m.name}_{i + 1}").replace(" ", "_")
            while n in seen:
                n += "b"
            seen.add(n)
            out.append({"stiffness": .5, "drag": .4, "gravity": .3, "radius": .012} | c | dict(name=n, points=pts, mesh=m.name))
    return out


JOINTS = {1: 64, 2: 48, 3: 24, 4: 12, 5: 8}  # hair and cloth joints a tier can afford


def trim_chains(chains, V, tier=2, step=.045, most=None):
    """Keep what is worth simulating: the part of a chain that hangs, not the part that rests on the skull, in few joints, and no more chains
    than the tier can afford. V: all base points (ch.shape.V)."""
    from scipy.spatial import cKDTree

    skull, up = skull_points(V)
    tree, out = cKDTree(skull), []
    for c in chains:
        P = np.asarray(c["points"], np.float64)
        s = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]
        if s[-1] < .02:
            continue
        if not c.get("fixed"):  # `fixed`: joints that are already right, for example a tail or a skirt
            t = np.linspace(0, s[-1], 65)
            Q = np.stack([np.interp(t, s, P[:, k]) for k in range(3)], 1)
            d, i = tree.query(Q)
            lies = np.cumsum((d < .007) | ((d < .045) & (up[i] > .15))) > .8 * np.arange(1, 66)
            a = t[np.nonzero(lies)[0].max()] if lies.any() else 0.0
            if s[-1] - a < .035:
                continue
            n = int(np.clip(round((s[-1] - a) / step), 1, {1: 6, 2: 5, 3: 4}.get(tier, 3))) + 1
            t = np.linspace(a, s[-1], n)
            P = np.stack([np.interp(t, s, P[:, k]) for k in range(3)], 1)
        out.append(dict(c, points=P, free=float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())))
    left, keep = most or JOINTS.get(tier, 12), []
    if sum(len(c["points"]) for c in out) <= left:
        return out
    # longest first, then always the one furthest from those already chosen
    far, todo = np.full(len(out), 1.0), list(range(len(out)))
    while todo:
        i = max(todo, key=lambda k: (far[k] * out[k]["free"], -k))
        todo.remove(i)
        if len(out[i]["points"]) > left:
            continue
        left -= len(out[i]["points"])
        keep.append(i)
        far = np.minimum(far, [np.linalg.norm(c["points"][len(c["points"]) // 2] - out[i]["points"][len(out[i]["points"]) // 2]) + 1e-4 for c in out])
    return [out[i] for i in sorted(keep)]


def skull_points(V):
    """Base points that move with the head and their upward normals: what hair rests on."""
    b, V = model.base(), np.asarray(V, np.float64)
    k = np.nonzero(np.asarray(b.weights[:, b.deform_names.index("head")].todense()).ravel() > .5)[0]
    k = np.intersect1d(k, np.unique(b.F[b.faces_of("head", "body")]))
    return V[k], model.vertex_normals(V.astype(np.float32), b)[k, 1]


def chain_weights(V, W, rig: Rig, mesh_name, soft=.35):
    """Hand hair vertices over from the head to the chains hanging through them. V: rest points (already re-posed). W: (n, joints).

    Every point blends the two nearest chains, so hair between them stretches instead of tearing; what lies on the skull stays with the head."""
    chains = [c for c in rig.chains if c["mesh"] == mesh_name] or [c for c in rig.chains if c.get("family") and mesh_name.startswith(c["family"])]
    if not chains:
        return W
    n, m = len(V), len(chains)
    far, where = np.full((n, m), 1e9), np.zeros((n, m))  # distance to every chain, and the place along it in segments
    for ci, c in enumerate(chains):
        own = np.ones(n, bool)
        if c.get("vertices") is not None:
            own[:] = False
            own[np.asarray(c["vertices"], int)] = True
        P = c["points"]
        for i in range(len(P) - 1):
            a, d = P[i], P[i + 1] - P[i]
            t = np.clip((V - a) @ d / max(d @ d, 1e-12), 0 if i else -1, 1 if i < len(P) - 2 else 1.5)
            r = np.linalg.norm(V - a - t[:, None] * d, axis=1)
            k = own & (r < far[:, ci])
            far[k, ci], where[k, ci] = r[k], i + t[k]
    near = np.argsort(far, axis=1, kind="stable")[:, :3]
    d = np.maximum(np.take_along_axis(far, near, 1), 1e-4)
    share = 1 / d[:, :2] ** 2
    if m > 2:  # fades to nothing where the third chain takes over from the second
        share = np.maximum(1 / d[:, :2] - 1 / d[:, 2:], 0) ** 2
    share[d[:, :2] > 1e8] = 0
    total = share.sum(1, keepdims=True)
    share = np.where(total > 0, share / np.maximum(total, 1e-12), [[1.0] + [0.0] * (share.shape[1] - 1)]) * (d[:, :1] < 1e8)
    free = np.ones(n)
    if rig.skull is not None:
        from scipy.spatial import cKDTree

        t = np.clip((cKDTree(rig.skull).query(V)[0] - .010) / .025, 0, 1)
        free = t * t * (3 - 2 * t)
    rows, cols, vals = [], [], []
    keep = np.ones(n)
    for q in range(share.shape[1]):
        for ci, c in enumerate(chains):
            k = np.nonzero((near[:, q] == ci) & (share[:, q] > 1e-4))[0]
            if not len(k):
                continue
            s, last = where[k, ci], len(c["points"]) - 2  # joint i drives the hair from point i to i + 1
            w = share[k, q] * np.clip(s / (2 * soft), 0, 1) * free[k]  # where the chain begins, the hair still belongs to the head
            i = np.clip(np.floor(s), 0, last).astype(int)
            f = np.clip((s - i - (1 - soft)) / (2 * soft), 0, 1) * (i < last)
            b0 = np.clip((soft - (s - i)) / (2 * soft), 0, 1) * (i > 0)
            jt = np.asarray(c["joints"])
            for idx, u in ((i, 1 - f - b0), (np.minimum(i + 1, len(jt) - 1), f), (np.maximum(i - 1, 0), b0)):
                rows.append(k), cols.append(jt[idx]), vals.append(u * w)
            keep[k] -= w
    if not rows:
        return W
    X = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=W.shape)
    out = (sp.diags(np.maximum(keep, 0)) @ W + X).tocsr()
    return sp.diags(1 / np.maximum(np.asarray(out.sum(1)).ravel(), 1e-9)) @ out


# ---------------------------------------------------------------- maps for the info file
def bone_map(rig: Rig):
    """For each engine: its own bone name -> the joint name in this file."""
    out = {s: {} for s in STYLES[1:]}
    for n, src, k in zip(rig.names, rig.source, rig.kind):
        if k not in ("main", "root"):
            continue
        for s, e in engine_names(src).items():
            if k == "root" and s in ("unity", "vrm", "mixamo"):
                continue
            out[s][UNITY_HUMAN.get(e, e) if s == "unity" else e] = n
    return out
