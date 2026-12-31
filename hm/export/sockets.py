"""Named places to hang things on: grips in the hands, holster, hat, camera of the eyes, breath, footsteps ...

Every socket is a point and a direction in the local space of one bone, so it moves with the character:
  held things (grip_*)      +Y runs along the handle toward the thumb, +Z points away from the fist, where a barrel would aim
  things on the body        +Z points away from the body, +Y is up
Places on the body lie on whatever the person wears there (a holster sits on the coat, not inside it).
"""
from __future__ import annotations

import numpy as np

from .. import geom, model

HANDLE = .016  # half the thickness of an ordinary handle, metres


def _quat(R):
    """Rotation matrix -> x y z w."""
    from scipy.spatial.transform import Rotation

    return [round(float(x), 5) for x in Rotation.from_matrix(R).as_quat()]


def _axes(z, up):
    z = z / np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def attachments(ch, rig, geos=()):
    """[{name, bone, position, rotation (x y z w), use}] in the exported rest pose. geos: meshes of the finest exported level."""
    b = model.base()
    V = ch.shape.V.astype(np.float64) + [0, rig.lift, 0]
    if rig.repose is not None:
        A = (b.weights @ rig.repose.reshape(len(rig.repose), 16)).reshape(-1, 4, 4)
        V = np.einsum("nij,nj->ni", A[:, :3, :3], V) + A[:, :3, 3]
    ix = b.joint_names.index
    k = float(np.linalg.norm(rig.world[rig.index("head"), :3, 3] - rig.world[rig.index("hips"), :3, 3]) / max(np.linalg.norm(ch.shape.J[ix("head")] - ch.shape.J[ix("hips")]), 1e-9))
    V = V * k  # export scale
    skin = geom.Surface(V, b.F[b.faces_of("head", "body")])
    worn = [g for g in geos if g.role in ("cloth", "outfit", "garment", "shoes", "accessory") or g.meta.get("slot")]
    over = None
    if worn:
        n, P, F = 0, [], []
        for g in worn:
            P.append(np.asarray(g.V, float))
            F.append(np.asarray(g.F) + n)
            n += len(g.V)
        over = geom.Surface(np.concatenate(P), np.concatenate(F))
    pos = lambda n: rig.world[rig.index(n), :3, 3]
    out, Y = [], np.array([0, 1.0, 0])

    def put(name, bone, p, R, use):
        m = rig.world[rig.index(bone)]
        S = m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0)
        out.append(dict(name=name, bone=rig.names[rig.index(bone)], position=[round(float(x), 4) for x in np.linalg.inv(m[:3, :3]) @ (p - m[:3, 3])], rotation=_quat(S.T @ R), use=use))

    def on_body(name, bone, start, d, use, up=Y, gap=.002):
        """From a point inside the body outward to the skin, and on through what is worn there."""
        d = np.asarray(d, float) / np.linalg.norm(d)
        t = _first(skin, start, d, .6 * k)
        p = start + d * t
        if over is not None:
            r = .10 * k
            q = _first(over, p + d * r, -d, r)
            if q < r:
                p = p + d * (r - q)
        put(name, bone, p + d * gap * k, _axes(d, up), use)

    for s, sg in (("left", 1.0), ("right", -1.0)):
        kn = np.array([pos(f"{s}_hand_{f}_1") for f in ("index", "middle", "ring", "pinky")])
        w = pos(f"{s}_hand")
        fwd = kn[1] - w
        fwd = fwd / np.linalg.norm(fwd)
        side = kn[0] - kn[3]
        side -= fwd * (side @ fwd)
        side /= np.linalg.norm(side)
        palm = np.cross(fwd, side) * sg
        c = kn.mean(0) * .80 + w * .20
        t = _first(skin, c, palm, .1 * k)
        R = np.stack([np.cross(side, fwd), side, fwd], 1)
        put(f"grip_{s}", f"{s}_hand", c + palm * (min(t, .035 * k) + HANDLE * k), R, "Whatever the hand holds: +Y along the handle toward the thumb, +Z where it points.")
        a, e = pos(f"{s}_elbow"), w
        put_arm = lambda n, q, use: on_body(f"{n}_{s}", f"{s}_elbow", a + (e - a) * q, -palm, use, up=(a - e) / np.linalg.norm(a - e))
        put_arm("wrist", .93, "Watch, bracelet, wrist computer.")
        put_arm("forearm", .5, "Shield, bracer, bandage.")
        a, e = pos(f"{s}_arm"), pos(f"{s}_elbow")
        u = (a - e) / np.linalg.norm(a - e)
        out_ = np.array([sg, 0, 0]) if abs(u[1]) > .8 else np.array([0, 1.0, 0])
        out_ = out_ - u * (out_ @ u)
        on_body(f"upper_arm_{s}", f"{s}_arm", a + (e - a) * .55, out_, "Arm band, patch, music player.", up=u)
        a, e = pos(f"{s}_leg"), pos(f"{s}_knee")
        on_body(f"thigh_{s}", f"{s}_leg", a + (e - a) * .42, np.array([sg, 0, 0.0]), "Thigh holster, knife, pouch.")
        a, e = pos(f"{s}_knee"), pos(f"{s}_foot")
        on_body(f"shin_{s}", f"{s}_knee", a + (e - a) * .35, np.array([0, 0, 1.0]), "Shin guard, ankle knife.")
        t = pos(f"{s}_toe_base")
        p = np.array([t[0], 0.0, t[2]])
        put(f"sole_{s}", f"{s}_foot", p, np.eye(3), "Footsteps: dust, prints, sounds. On the ground under the ball of the foot, +Y up, +Z forward.")
        x = V[np.unique(b.F[b.faces_of("head")])]
        eye = .5 * (pos("left_eye") + pos("right_eye")) if "left_eye" in rig.source else pos("head") + [0, .08 * k, .08 * k]
        E = x[(x[:, 0] * sg > 0) & (np.abs(x[:, 1] - eye[1] + .02 * k) < .035 * k)]
        put(f"ear_{s}", "head", E[np.argmax(E[:, 0] * sg)], _axes(np.array([sg, 0, 0.0]), Y), "Earring, headset, whispering sound.")
        h = pos("hips")
        on_body(f"hip_{s}", "hips", h + [0, .045 * k, 0], np.array([sg, 0, 0.0]), "Holster, scabbard, pouch on the belt.")
        c3 = pos("spine_3")
        on_body(f"shoulder_blade_{s}", "spine_3", c3 + [sg * .085 * k, .02 * k, 0], np.array([0, 0, -1.0]), "Sword, rifle, quiver or wing on this side of the back.")
        on_body(f"shoulder_{s}", f"{s}_shoulder", .5 * (pos(f"{s}_shoulder") + pos(f"{s}_arm")), Y, "Parrot, shoulder plate, bag strap.", up=np.array([0, 0, 1.0]))
        on_body(f"chest_{s}", "spine_3", c3 + [sg * .075 * k, .035 * k, 0], np.array([0, 0, 1.0]), "Badge, medal, microphone.")
    c3, h = pos("spine_3"), pos("hips")
    on_body("back", "spine_3", c3 + [0, .01 * k, 0], np.array([0, 0, -1.0]), "Backpack, cape, jet pack, shield.")
    on_body("chest", "spine_3", c3 + [0, .035 * k, 0], np.array([0, 0, 1.0]), "Amulet, camera, target point for aiming at the body.")
    on_body("belt_front", "hips", h + [0, .045 * k, 0], np.array([0, 0, 1.0]), "Buckle, pouch.")
    on_body("belt_back", "hips", h + [0, .045 * k, 0], np.array([0, 0, -1.0]), "Knife, radio, tail.")
    H = V[np.unique(b.F[b.faces_of("head")])]
    top = H[np.argmax(H[:, 1])]
    put("head_top", "head", np.array([0, top[1], top[2]]), np.eye(3), "Hat, crown, name plate above the head, target point for head shots.")
    put("face", "head", np.array([0, eye[1], H[(np.abs(H[:, 0]) < .004 * k) & (np.abs(H[:, 1] - eye[1]) < .006 * k), 2].max(initial=eye[2])]), np.eye(3), "Glasses, mask, visor: on the bridge of the nose, +Z looks forward.")
    put("eyes", "head", eye + [0, 0, .012 * k], np.eye(3), "First-person camera, where the character looks from.")
    L = b.landmarks(V)
    m = .5 * (L[62] + L[66]) if len(L) > 66 else L[-1]
    put("mouth", "head", m + [0, 0, .008 * k], np.eye(3), "Voice, breath in the cold, cigarette, bubbles.")
    return out


def _first(surface, p, d, far):
    t, tri = surface.raycast(np.asarray(p, float)[None], np.asarray(d, float)[None], 1e-6, far)
    return float(t[0]) if tri[0] >= 0 else far
