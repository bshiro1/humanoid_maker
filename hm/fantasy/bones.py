"""Skeletons: bare bones instead of a person (cyber.body = skeleton), with the joints and the movements of everybody else.

    build(ch, tier)              a kit.Kit: every bone one piece that hangs on one joint of the figure, the jaw turns with jawOpen
    finish(ch, scene, tier, opts) called by machines.finish when nothing of the person is left: bones, their material, lights in the sockets

The bones are the CC0 skeleton of the Blender Studio "Human Base Meshes" bundle (tools/build_skeleton.py -> data/fantasy/skeleton.npz and bones_*.jpg):
every bone once, the left one of a pair, at four levels of detail and with one common picture. Here they are fitted to the figure: long bones run from joint
to joint, the hand is laid over the knuckles, ribs and pelvis into the trunk, the skull behind the face, the feet on the ground.
"""
from __future__ import annotations

import functools
import pathlib

import cv2
import numpy as np

from .. import geom
from ..registry import linear
from ..scene import Material

DATA = pathlib.Path(__file__).resolve().parents[2] / "data" / "fantasy"
SIZE = {1: 4096, 2: 2048, 3: 1024, 4: 512}
AGED = "#c4b08a"  # nobody chose a colour: bones that lay in the earth for a while


@functools.lru_cache(4)
def _parts(level):
    """{name: (points in centimetres, triangles, corner to point of the split mesh, texture points, jaw)}: points are split where the picture has a seam"""
    out = {}
    with np.load(DATA / "skeleton.npz") as z:
        for n in sorted({k.split("|")[0] for k in z.files}):
            V, F, U = z[f"{n}|{level}|V"] * 100.0, z[f"{n}|{level}|F"], z[f"{n}|{level}|U"]
            for name, on in ((("skull", ~z[f"{n}|{level}|J"]), ("jaw", z[f"{n}|{level}|J"])) if n == "skull" else ((n, np.ones(len(F), bool)),)):
                f, u = F[on], U[on]
                w, f = np.unique(f, return_inverse=True)
                f = f.reshape(-1, 3)
                q = np.round(u.reshape(-1, 2) * 16384).astype(np.int64)
                _, first, inv = np.unique(f.reshape(-1).astype(np.int64) * (1 << 32) + q[:, 0] * (1 << 16) + q[:, 1], return_index=True, return_inverse=True)
                out[name] = (V[w].astype(float), f, inv.reshape(-1, 3), f.reshape(-1)[first], u.reshape(-1, 2)[first].astype(np.float32))
    return out


@functools.lru_cache(1)
def _joints():
    """Where the bones of the source turn (centimetres)"""
    with np.load(DATA / "skeleton.npz") as z:
        return {k.split("|")[0]: z[k].astype(float) * 100 for k in z.files if k.endswith("|O")}


def _turn(a, b):
    """The smallest rotation from direction a to direction b"""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _along(s0, s1, t0, t1, wide, pre=np.eye(3)):
    """A long bone: from joint s0-s1 of the source to t0-t1 of the figure, as thick as `wide`"""
    a, b = pre @ (s1 - s0), t1 - t0
    k, R = np.linalg.norm(b) / np.linalg.norm(a), _turn(a, b) @ pre
    d = b / np.linalg.norm(b)

    def f(P):
        q = (P - s0) @ R.T
        return t0 + q * wide + np.outer(q @ d, d) * (k - wide)

    return f


def _rigid(S, T, pull=None):
    """Rotation, one scale and shift that bring the points S onto T"""
    w = np.ones(len(S)) if pull is None else np.asarray(pull, float)
    w = w / w.sum()
    ms, mt = w @ S, w @ T
    A, B = (S - ms) * np.sqrt(w)[:, None], (T - mt) * np.sqrt(w)[:, None]
    U, D, Vt = np.linalg.svd(A.T @ B)
    s = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ s @ U.T
    k = np.trace(np.diag(D) @ s) / (A * A).sum()
    return R, float(k), mt - k * R @ ms


def _skull(k):
    """The skull behind the average face (eyes 160.4 high, centimetres), then to the head of this person: crown, chin and brow stay a finger's skin below"""
    def f(P):
        return k.head(np.stack([P[:, 0] * 1.02, 148.7 + (P[:, 1] - 154.8) * 1.01, 13.5 + (P[:, 2] - 14.2) * .97], 1))

    return f


def _depth(V, y, half=20.0, tall=2.5):
    """Back, front and half the width of the trunk at a height, without the arms"""
    q = V[(np.abs(V[:, 1] - y) < tall) & (np.abs(V[:, 0]) < half)]
    m = q[np.abs(q[:, 0]) < 4]
    return float(np.percentile(m[:, 2], 2)), float(np.percentile(m[:, 2], 98)), float(np.percentile(np.abs(q[:, 0]), 98))


def places(ch, k, J, V):
    """{bone: function from the source to the figure}, {bone: [(joint, weight)]}. V: the skin of the person, which only gives the measures"""
    S = _joints()
    s = float(J["head"][1] - J["left_foot"][1]) / 154.4
    at, on = {}, {}
    skull = _skull(k)
    neck = skull(S["spine_cervical_c1"][None])[0]
    # trunk: one map per height, melted into each other
    chest, waist = .55 * J["left_arm"][1] + .45 * J["spine_2"][1], J["hips"][1]
    wide = min(float(abs(J["left_arm"][0])) - 1.5, 21.0)
    b, f, w = _depth(V, chest, wide)
    kz = float(np.clip((f - b - 2.4) / 21.4, .72 * s, 1.15 * s))
    kx = float(np.clip((w - 1.0) / 14.7, .85 * s, 1.12 * s))
    hip, arm, sh = S["leg_femur.L"], S["arm_humerus.L"], J["left_arm"]
    Y = np.array([hip[1] - 12, hip[1], 126.0, arm[1] - 6, S["spine_cervical_c7"][1], S["spine_cervical_c1"][1]])
    y_ = np.array([J["left_leg"][1] - 12 * s, J["left_leg"][1], 0, 0, 0, neck[1]])
    low, top = y_[1], sh[1] - 1.0 * s  # from the hips to the collarbones the heights are shared out evenly
    y_[2:4] = low + (Y[2:4] - hip[1]) * (top - low) / (arm[1] - hip[1])
    y_[4] = y_[3] + (neck[1] - y_[3]) * (Y[4] - Y[3]) / (Y[5] - Y[3])
    KX = np.array([J["left_leg"][0] / hip[0]] * 2 + [kx, kx, s, s])
    KZ = np.array([s, s, kz, kz, s, s])
    mid = .5 * (b + f) - .1
    ZS = np.array([hip[2], hip[2], 2.9, 2.9, S["spine_cervical_c7"][2], S["spine_cervical_c1"][2]])
    ZT = np.array([J["left_leg"][2]] * 2 + [mid, mid, 0, neck[2]])
    ZT[4] = .5 * (mid + (ZS[4] - 2.9) * kz) + .5 * (neck[2] - 1.0)

    def trunk(P):
        g = lambda t: np.interp(P[:, 1], Y, t)
        return np.stack([P[:, 0] * g(KX), np.interp(P[:, 1], Y, y_), g(ZT) + (P[:, 2] - g(ZS)) * g(KZ)], 1)

    miss = sh - trunk(arm[None])[0]

    def blade(P):  # collarbone and shoulder blade go along with the head of the arm
        w = np.clip((P[:, :1] - 1.5) / (arm[0] - 1.5 - 5.0), 0, 1)
        return trunk(P) + miss * w

    levels = np.array([J[n][1] for n in ("hips", "spine_1", "spine_2", "spine_3", "neck", "head")])
    names = ("hips", "spine_1", "spine_2", "spine_3", "neck", "head")

    def hang(y):
        i = float(np.interp(y, levels + 1.5, np.arange(6)))
        a = min(int(i), 4)
        x = np.clip((i - a - .55) / .45, 0, 1)
        return [(names[a], 1 - x), (names[a + 1], x)] if 0 < x < 1 else [(names[a + (x >= 1)], 1.0)]

    ribs = [("spine_2", .25), ("spine_3", .75)]
    for n in _parts(4):
        if n.startswith("spine_"):
            at[n], on[n] = trunk, ribs if "thoracic" in n else hang(trunk(S[n][None])[0][1])
    at |= {"ripcage": trunk, "hip": trunk, "sacral": trunk, "coccygeal": trunk, "skull": skull, "jaw": skull}
    on |= {"ripcage": ribs, "hip": [("hips", 1.0)], "sacral": [("hips", 1.0)], "coccygeal": [("hips", 1.0)], "skull": [("head", 1.0)], "jaw": [("head", 1.0)]}
    at["clavicle.L"] = at["shoulder_scapula.L"] = blade
    on["clavicle.L"] = on["shoulder_scapula.L"] = [("left_shoulder", 1.0)]

    def side(sd):
        """The bones of one side, for the left one; the right side comes mirrored"""
        m = np.array([1.0 if sd == "left" else -1.0, 1, 1])
        T = lambda n: J[f"{sd}_{n}"] * m
        A, O = {}, {}
        thick = s * 1.04
        A["leg_femur.L"] = _along(hip, S["leg_tibula.L"], T("leg"), T("knee"), thick)
        for n in ("leg_tibula", "leg_fibula", "leg_patella"):
            A[n + ".L"], O[n + ".L"] = _along(S["leg_tibula.L"], S["foot_talus.L"], T("knee"), T("foot"), thick), "knee"
        A["arm_humerus.L"] = _along(arm, S["arm_ulna.L"], T("arm"), T("elbow"), thick)
        for n in ("arm_ulna", "arm_radius"):
            A[n + ".L"], O[n + ".L"] = _along(S["arm_ulna.L"], S["hand_center.L"], T("elbow"), T("hand"), thick), "elbow"
        O["leg_femur.L"], O["arm_humerus.L"] = "leg", "arm"
        fingers = {"index": "index", "middle": "middle", "ring": "ring", "little": "pinky"}
        P0 = np.array([S["hand_center.L"]] + [S[f"proximal.{a}.L"] for a in fingers])
        P1 = np.array([T("hand")] + [T(f"hand_{b}_1") for b in fingers.values()])
        R, kh, o = _rigid(P0, P1, (3, 1, 1, 1, 1))
        o = o + (P1[0] - (kh * P0[0] @ R.T + o))
        hand = lambda P: kh * P @ R.T + o
        A["hand_center.L"], O["hand_center.L"] = hand, "hand"
        tips = _parts(1)
        for a, b in fingers.items():
            A[f"metacarpal.{a}.L"], O[f"metacarpal.{a}.L"] = _along(S[f"metacarpal.{a}.L"], S[f"proximal.{a}.L"], hand(S[f"metacarpal.{a}.L"][None])[0], T(f"hand_{b}_1"), kh, R), "hand"
            chain = [S[f"{q}.{a}.L"] for q in ("proximal", "middle", "distal")]
            v = tips[f"distal.{a}.L"][0]
            chain.append(v[np.argmax(np.linalg.norm(v - chain[2], axis=1))])
            for i, q in enumerate(("proximal", "middle", "distal")):
                t0, t1 = T(f"hand_{b}_{i + 1}"), T(f"hand_{b}_{i + 2}")
                A[f"{q}.{a}.L"], O[f"{q}.{a}.L"] = _along(chain[i], chain[i + 1], t0, t1 if i < 2 else t0 + .9 * (t1 - t0), kh, R), f"hand_{b}_{i + 1}"
        v = tips["distal.thumb.L"][0]
        chain = [S["metacarpal.thumb.L"], S["proximal.thumb.L"], S["distal.thumb.L"]]
        chain.append(v[np.argmax(np.linalg.norm(v - chain[2], axis=1))])
        for i, q in enumerate(("metacarpal", "proximal", "distal")):
            t0, t1 = T(f"hand_thumb_{i + 1}"), T(f"hand_thumb_{i + 2}")
            A[f"{q}.thumb.L"], O[f"{q}.thumb.L"] = _along(chain[i], chain[i + 1], t0, t1 if i < 2 else t0 + .9 * (t1 - t0), kh, R), f"hand_thumb_{i + 1}"
        a0, a1, t0, t1 = S["foot_talus.L"], S["proximal.2.L"], T("foot"), T("toe_base")
        g0, g1 = np.arctan2(a1[0] - a0[0], a1[2] - a0[2]), np.arctan2(t1[0] - t0[0], t1[2] - t0[2])
        c, d = np.cos(g1 - g0), np.sin(g1 - g0)
        kf = float(np.hypot(t1[0] - t0[0], t1[2] - t0[2]) / np.hypot(a1[0] - a0[0], a1[2] - a0[2]))
        ground = float(V[:, 1].min())
        ky = (t0[1] - ground) / (a0[1] - .45)

        def foot(P):
            q = (P - a0) * [kf, ky, kf]
            return t0 + np.stack([c * q[:, 0] + d * q[:, 2], q[:, 1], c * q[:, 2] - d * q[:, 0]], 1)

        for n in _parts(4):
            if n.startswith(("foot_", "metatarsal.")) or n[-3:-2].isdigit() and n.startswith(("proximal.", "middle.", "distal.")):
                A[n], O[n] = foot, "foot" if n.startswith(("foot_", "metatarsal.")) else "toe_base"
        return A, O

    both = {}
    for sd in ("left", "right"):
        A, O = side(sd)
        both[sd] = (A, {n: [(f"{sd}_{j}", 1.0)] for n, j in O.items()})
    return at, on, both


HIDE = {"ripcage": "chest", "hip": "hips", "sacral": "hips", "coccygeal": "hips"}


def build(ch, tier):
    from . import machines
    from .. import model

    b, sh = model.base(), ch.shape
    k = machines.start(ch, tier)
    k.xf = (.01, np.zeros(3))
    J = {n: sh.J[j].astype(float) * 100 for j, n in enumerate(b.joint_names)}
    at, on, both = places(ch, k, J, np.asarray(sh.V, float) * 100)
    k.hinge = _hinge_point(k)

    def put(name, fit, joints, mirror=False):
        V, F, G, src, uv = _parts(tier)[name]
        P = fit(V)
        if mirror:
            P, F, G = P * [-1, 1, 1], F[:, ::-1], G[:, ::-1]
        N = geom.vertex_normals(P, F)
        side = joints[0][0].split("_")[0]
        k.tag = "jaw" if name == "jaw" else "" if name == "skull" else "neck" if "cervical" in name else side + "_hand" if "_hand" in joints[0][0] else HIDE.get(name, "limb" if side in ("left", "right") else "spine")
        k.put(P[src], N[src], G, "bone", joints[0][0], uv=uv, W=[(j, np.full(len(src), w)) for j, w in joints])

    for n, f in at.items():
        put(n, f, on[n])
        if n.endswith(".L"):
            put(n, f, [(j.replace("left_", "right_"), w) for j, w in on[n]], True)
    for sd, (A, O) in both.items():
        for n, f in A.items():
            put(n, f, O[n], sd == "right")
    k.tag = ""
    if float(ch.values.get("eyes.glow") or 0) > 0:  # a light deep in the sockets
        X, T = _orb({1: 3, 2: 2, 3: 2, 4: 1}[tier])
        for x in (-3.15, 3.15):
            c = _skull(k)(np.array([[x, 165.7, 10.9]]))[0]
            k.put(c + X * .55, X, T, "mech_light", "head")
    return k


def _hinge_point(k):
    """The joint of the jaw in front of the ears, metres"""
    return _skull(k)(np.array([[0.0, 163.2, 5.2]]))[0] / 100


@functools.lru_cache(4)
def _orb(n):
    from .kit import _ico

    return _ico(n)


@functools.lru_cache(3)
def bite(k):
    """Two rows of teeth for the smallest figures: the sculpted ones get lost when a skull becomes a few planes, and the mouth would be a hole"""
    x, i = np.linspace(-1, 1, 6), np.arange(5)
    for back, rows, mat in ((0.0, (161.2, 159.15, 158.85, 156.9), "tooth"), (.5, (161.4, 156.7), "bone_dark")):
        P = np.concatenate([np.stack([2.75 * x, np.full(6, y), 12.9 - back - 3.6 * x ** 2], 1) for y in rows])
        F = np.concatenate([np.stack([a + i, a + 6 + i, a + 7 + i, a + 1 + i], 1) for a in range(0, len(P), 12)])
        k.put(_skull(k)(P), np.tile([0.0, 0.0, 1.0], (len(P), 1)), F, mat, "head")


def _pictures(S):
    out = {}
    for n in ("stain", "form", "ao", "normal"):
        im = cv2.cvtColor(cv2.imread(str(DATA / f"bones_{n}.jpg")), cv2.COLOR_BGR2RGB)
        out[n] = im if im.shape[0] == S else cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA)
    return out


def _step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def colours(ch, S, rows=slice(None), pictures=None, own=None):
    """Colour in linear light, roughness and shade of the bones, S x S (or only some rows of it: whole pictures of 4096 as numbers need 2 GB)"""
    v, p = ch.values, {n: a[rows] for n, a in (pictures or _pictures(S)).items()}
    f = lambda n, i: p[n][..., i].astype(np.float32) / 255
    blot, grain, pit, edge, tooth, wide, ao = f("stain", 0), f("stain", 1), f("stain", 2), f("form", 0), f("form", 1), f("form", 2), f("ao", 0)
    tone = np.array(own or linear(v["skin.color"] or AGED), np.float32)
    age = float(np.clip(.55 + .45 * float(v.get("fantasy.grave", 0) or 0), 0, 1))
    earth = np.array([.062, .036, .019], np.float32)
    lay = lambda A, B, w: A + (B - A) * w[..., None]
    C = tone[None, None] * (.92 + .42 * (blot - .5) + .16 * (grain - .5))[..., None]
    C = lay(C, C * np.array([.74, .55, .36], np.float32), age * .8 * _step(.50, .74, .55 * blot + .45 * wide))  # stained like by tea
    C = lay(C, C * np.array([1.12, 1.13, 1.12], np.float32) + .03, .5 * _step(.52, .30, wide) * _step(.45, .7, edge))  # bleached where the weather reached it
    C = lay(C, np.broadcast_to(earth, C.shape), np.clip(1.15 * age * _step(.80, .22, ao) + .35 * age * _step(.42, .16, edge), 0, .93))
    C = lay(C, np.broadcast_to(earth * .8, C.shape), np.clip(pit * .85 * (1 - tooth), 0, .85))
    enamel = np.array([.60, .50, .33], np.float32) * (.88 + .5 * (blot - .5))[..., None]
    enamel = lay(enamel, np.array([.16, .085, .035], np.float32)[None, None] * np.ones_like(enamel), np.clip(1.1 * _step(.62, .18, ao), 0, .9))
    C = lay(C, enamel, _step(.35, .65, tooth))
    R = .60 + .16 * (grain - .5) - .16 * _step(.55, .85, edge) + .14 * (1 - ao)
    R = R * (1 - tooth) + (.27 + .3 * (1 - ao)) * tooth
    return np.clip(C, 0, 1), np.clip(R, .1, 1), ao


def paint(ch, scene, tier, opts, own=None):
    """own: colour of the bones in linear light instead of skin.color"""
    from .machines import _srgb

    S = min(SIZE[tier], int(opts.get("texture_size") or SIZE[tier]))
    n8 = lambda x: np.uint8(np.clip(x, 0, 1) * 255 + .5)
    pictures, colour, orm, normal = _pictures(S), *(np.zeros((S, S, 3), np.uint8) for _ in range(3))
    smooth = .85 if tier <= 2 else .4  # enamel has no pores; further away the picture also carries the gaps between the teeth
    for i in range(0, S, 256):
        r = slice(i, i + 256)
        C, R, ao = colours(ch, S, r, pictures, own)
        colour[r], orm[r, :, 0], orm[r, :, 1] = n8(_srgb(C)), n8(.25 + .75 * ao), n8(R)
        tooth = pictures["form"][r][..., 1:2].astype(np.float32) / 255 * smooth
        normal[r] = np.uint8(pictures["normal"][r] * (1 - tooth) + np.array([128, 128, 255], np.float32) * tooth + .5)
        if i == S // 4 // 256 * 256:
            tone = tuple(float(x) for x in C[S // 4 - i, S // 4])
    m = Material("bone", "horn", tone, float(orm[..., 1].mean() / 255), params={"sss_weight": .30, "sss_radius": (2.4, 1.5, .8), "specular": .45})
    m.maps.update(base_color=scene.add_texture("bone_color", colour), orm=scene.add_texture("bone_orm", orm, "data"), normal=scene.add_texture("bone_normal", normal, "data"))
    scene.add_material(m)
    lit = float(ch.values.get("eyes.glow") or 0)
    if lit > 0:
        g = tuple(float(x) for x in linear(ch.values.get("eyes.glow_color") or "#7fd0ff"))
        scene.add_material(Material("mech_light", "plain", g, .5, params={"emission_color": g, "emission_strength": 3.0 * max(lit, .3)}))


def finish(ch, scene, tier, opts):
    from . import machines

    k = build(ch, tier)
    paint(ch, scene, tier, opts)
    hide = machines._covered(ch, scene, k.bits)
    bits = [q for i, q in enumerate(k.bits) if i not in hide]
    bone, light = [q for q in bits if q["mat"] == "bone"], [q for q in bits if q["mat"] != "bone"]
    scene.add_mesh(machines._mesh(ch, k, "skeleton", "body", bone, ["bone"]))
    if light:
        scene.add_mesh(machines._mesh(ch, k, "skeleton_lights", "accessory", light, ["mech_light"]))
    return True
