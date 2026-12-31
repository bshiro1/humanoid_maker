"""Things in the hand: where they sit in the fist, and how an arm carries them when the pose leaves it free.

item.json of such a thing has
  hand    shape of the fingers around it, a name of hm.poses.HANDS; a bag that hangs from the shoulder has none, only carry = "beside": the arm hangs outside of it
  carry   how it is carried, a name of CARRY below
  tip     metres from the middle of the fist to the end that stands on the floor or comes nearest to it (staff, cane, sword)
  as      the plain prop of a pose it takes the place of: sword, bow, pistol, rifle, cup, book, phone, hammer, box
  stance  the pose people take with it when none was asked for (a rifle needs both hands)
Everything is made for the template's hand (tools/outfit_handheld.py) in the frame of its fist: x to the knuckles, y to the thumb, z out of the palm."""
from __future__ import annotations

import functools
import math

import numpy as np

from .. import model

ALONG, OUT = .078, .030  # from the wrist to the middle of a fist, along the hand and out of the palm (the same numbers as hm.poses.Rig.grip)
FREE = ("relaxed", "limp", "loose_fist")
_n = lambda v: np.asarray(v, float) / max(float(np.linalg.norm(v)), 1e-9)


@functools.lru_cache(maxsize=2)
def fist(side):
    """(middle, 3x3 with the axes x y z as columns) of the template's closed hand in the rest pose."""
    from ..poses import Rig

    b = model.base()
    r = Rig(b.joints, b.V)
    K, N, _ = r.hand_axes(side)
    k = _n(K)
    n = _n(N - k * (N @ k))
    return r.j(side + "_hand") + (k * ALONG + n * OUT) * r.ua, np.stack([k, np.cross(n, k) * r.k(side), n], 1)


@functools.lru_cache(maxsize=2)
def _palm(side):
    b = model.base()
    w = np.asarray(b.weights[:, b.deform_names.index(side + "_hand")].todense()).ravel()
    ids = np.nonzero(w > .5)[0]
    return ids, b.V[ids].astype(np.float64)


def seat(V, side):
    """(turn, middle of the fist, size): the hand of a body with skin points V compared with the template's."""
    ids, P = _palm(side)
    Q = np.asarray(V, np.float64)[ids]
    p, q = P.mean(0), Q.mean(0)
    u, _, vt = np.linalg.svd((P - p).T @ (Q - q))
    R = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    k = math.sqrt(((Q - q) ** 2).sum() / ((P - p) ** 2).sum())
    return R, q + k * R @ (fist(side)[0] - p), min(max(k, .88), 1.12)


def side_of(item):
    return "left" if item.info.get("bone", "").startswith("left") else "right"


def put(item, V, P=None):
    """The thing's points (or P) in the hand of a body in the rest pose. It keeps its shape: a sword does not get wider with the hand."""
    s = side_of(item)
    R, c, k = seat(V, s)
    return c + k * ((item.V if P is None else P).astype(np.float64) - fist(s)[0]) @ R.T


def held(ch):
    """[item] of everything a person holds that knows how it is held."""
    from . import wear

    return [it for it, _ in wear.chosen(ch) if it.info.get("hand") or it.info.get("carry") == "beside"]


# ---------------------------------------------------------------- how it is carried
# every rule: rig, side, item, size of the hand, height of the floor -> dict for Rig.grip. x counts outward; heights are metres above the soles.

def _shoulder(r, side):
    p = r.world(side + "_arm")[1]
    return np.array([p[0] * r.k(side), p[1], p[2]])


def _low(r, side, out=.05, front=.03, bend=.985):
    """Middle of the fist of an arm that hangs."""
    p = _shoulder(r, side)
    return p + [out, -(r.arm_len * bend + ALONG * r.ua), front]


def _cane(r, side, it, k, floor):
    p = _shoulder(r, side)
    return dict(at=(p[0] + .075, floor + it.info["tip"] * k, p[2] + .15), axis=(-.10, 0, 1), knuckles=(.45, -.83, .10), pole=(.45, -.3, -1))


def _crutch(r, side, it, k, floor):
    p = _shoulder(r, side)
    return dict(at=(p[0] + .085, floor + it.info["tip"] * k, p[2] + .06), axis=(-.05, 0, 1), knuckles=(.10, -.99, .06), pole=(.35, -.2, -1))


def _staff(r, side, it, k, floor):
    p, a = _shoulder(r, side), _n((.045, 1, .05))
    return dict(at=(p[0] + .13, floor + it.info["tip"] * k * a[1], p[2] + .25), axis=a, knuckles=(-.28, 0, 1), pole=(.55, -1, -.25))


def _hang(r, side, it, k, floor):
    p = _low(r, side)
    p[1] = max(p[1], floor + (it.info.get("tip", 0) + .045) * k)  # a big suitcase on a short person
    return dict(at=p, axis=(-.06, .0, 1), knuckles=(.06, -1, .02), pole=(.25, 0, -1))


def _down(r, side, it, k, floor):
    """A blade points forward and down beside the leg, its end clear of the floor."""
    p = _low(r, side, .075, .06, .965)
    drop = min(max((p[1] - floor - .05) / max(it.info["tip"] * k, .05), .20), .80)
    a = np.array([.10, -drop, math.sqrt(1 - drop * drop)])
    return dict(at=p, axis=a, knuckles=(.05, -a[2], -drop), pole=(.3, 0, -1))


def _raise(r, side, it, k, floor):
    p = _shoulder(r, side)
    return dict(at=p + [.10, -.13 * r.u, .33 * r.u], axis=(.12, 1, .22), knuckles=(-.12, -.10, 1), pole=(.6, -1, -.2))


def _umbrella(r, side, it, k, floor):
    """Upright, close to the shoulder, leaning over the head"""
    p = _shoulder(r, side)
    return dict(at=p + [.03, -.18 * r.u, .25 * r.u], axis=(-.16, 1, -.10), knuckles=(-.12, .10, 1), pole=(.6, -1, -.3))


def _lantern(r, side, it, k, floor):
    p = _shoulder(r, side)
    return dict(at=p + [.05, -.19 * r.u, .36 * r.u], axis=(-1, .0, .22), knuckles=(.2, -.22, 1), pole=(.6, -1, -.2))


def _cup(r, side, it, k, floor):
    p = _shoulder(r, side)
    return dict(at=p + [-.03, -.27 * r.u, .29 * r.u], axis=(0, 1, .03), knuckles=(-.42, .03, 1), pole=(.6, -1, -.35))


def _front(r, side, it, k, floor):
    p = _shoulder(r, side)
    return dict(at=p + [-.07, -.27 * r.u, .27 * r.u], axis=(.10, .92, .38), knuckles=(-.90, .04, .40), pole=(.8, -1, -.35))


def _cradle(r, side, it, k, floor):
    p = _shoulder(r, side)
    return dict(at=p + [-.02, -.33 * r.u, .29 * r.u], axis=(.62, .05, .78), knuckles=(-.72, .16, .66), pole=(.7, -1, -.4))


def _gun(r, side, it, k, floor):
    p = _low(r, side, .06, .10, .955)
    return dict(at=p, axis=(-.02, .42, .90), knuckles=(.02, -.90, .42), pole=(.25, 0, -1))


def _bow(r, side, it, k, floor):
    p = _low(r, side, .09, .17, .93)
    return dict(at=p, axis=(.10, .88, .46), knuckles=(.10, -.46, .88), pole=(.45, -.2, -1))


def _shield(r, side, it, k, floor):
    p = _shoulder(r, side)
    return dict(at=p + [.03, -.30 * r.u, .27 * r.u], axis=(-.05, 1, .10), knuckles=(-.74, .06, .66), pole=(.8, -1, -.45))


def _rod(r, side, it, k, floor):
    p = _shoulder(r, side)
    return dict(at=p + [.07, -.36 * r.u, .26 * r.u], axis=(-.06, .72, .70), knuckles=(-.10, -.66, .74), pole=(.35, -.6, -1))


def _phone(r, side, it, k, floor):
    p = _shoulder(r, side)
    return dict(at=p + [-.11, -.25 * r.u, .31 * r.u], axis=(.726, .664, .055), knuckles=(-.55, .55, .62), pole=(.8, -1, -.2))


CARRY = {"umbrella": _umbrella, "phone": _phone, "cane": _cane, "crutch": _crutch, "staff": _staff, "hang": _hang, "down": _down, "raise": _raise, "lantern": _lantern, "cup": _cup, "front": _front, "cradle": _cradle, "gun": _gun, "bow": _bow, "shield": _shield, "rod": _rod}


def _where(r, item, X):
    """Points X of the resting body's hand in the pose so far."""
    D = np.asarray(r.matrices()[r.b.deform_names.index(side_of(item) + "_hand")], float)
    return X @ D[:3, :3].T + D[:3, 3]


def carry(r, item, floor=0.0):
    """Moves the free arm of a Rig so that it carries the thing: its tip on the floor or clear of it, nothing through legs, coat or belly."""
    s, i = side_of(item), item.info
    rule = CARRY.get(i.get("carry"))
    if rule is None or r.V is None:
        return r.hand(s, i["hand"])
    k = seat(r.V, s)[2]
    X = put(item, r.V, item.V[np.linspace(0, len(item.V) - 1, min(len(item.V), 500)).astype(int)])
    g, more = rule(r, s, item, k, r.sole + floor), np.zeros(3)
    tree, Q, N = r._blocked()
    stands = i["carry"] in ("cane", "crutch", "staff")
    for _ in range(7):
        r.grip(s, tuple((np.asarray(g["at"]) + more) / r.u), g["axis"], g["knuckles"], g["pole"], of="floor", shape=i["hand"], free=False)
        P = _where(r, item, X)
        low = P[:, 1].min() - (r.sole + floor)
        up = -low if stands else max(.012 - low, 0)
        d, j = tree.query(P)
        h = np.einsum("nd,nd->n", P - Q[j], N[j])
        bad = np.where((d < .10) | (h < 0), .014 - h, 0)
        bad[(d > .16) & (h < 0)] = 0
        out = float(np.clip(bad.max(), 0, .06))
        if out < .003 and abs(up) < .002:
            break
        w = np.maximum(bad, 0)
        way = (N[j] * w[:, None]).sum(0) / max(w.sum(), 1e-9) * r.o(s, (1, 1, 1))  # away from what it touches, never down and never into the body
        way = np.array([max(way[0], .15), 0, max(way[2], 0)]) if out >= .003 else np.zeros(3)
        more += _n(way) * out * 1.05 + [0, np.clip(up, -.08, .08), 0]


def beside(r, side):
    """The arm hangs outside of a bag at the hip instead of going through it."""
    from ..poses import _skin

    if r.V is None:
        return
    V, p, L = r.V[_skin()["body"]], _shoulder(r, side), r.arm_len * .97 + ALONG * r.ua
    hip = r.b.joint_names.index("hips")
    out = float(np.abs(V[np.abs(V[:, 1] - r.J[hip, 1]) < .06, 0]).max()) + .125 - p[0]
    out = min(max(out, .05), .6 * L)
    r.grip(side, tuple((p + [out, -math.sqrt(L * L - out * out), .05]) / r.u), (-.06, 0, 1), (.6 * out / L, -1, .04), (.25, 0, -1), of="floor", shape="relaxed", free=False)


def _aim(r, item):
    """A long gun lies in both hands: the hand at the grip turns until the barrel runs through the other one."""
    s, o = ("right", "left") if side_of(item) == "right" else ("left", "right")
    b = r.b.joint_names.index
    P, F = fist(s)
    along, up = F @ np.asarray(item.info["points"], float), F @ np.array([0, 1.0, 0])
    P2, F2 = fist(o)
    for _ in range(3):
        D, E = (np.asarray(r.matrices()[r.b.deform_names.index(q + "_hand")], float) for q in (s, o))
        A, B = seat(r.V, s), seat(r.V, o)
        c, d = D[:3, :3] @ A[1] + D[:3, 3], _n(D[:3, :3] @ A[0] @ along)
        h = _n(D[:3, :3] @ A[0] @ up)
        q = E[:3, :3] @ (B[1] + B[0] @ F2 @ np.array([0, 0, -.004])) + E[:3, 3]
        want = _n(q + np.array([0, .012, 0]) - (c + h * .060 * A[2]))
        w = np.cross(d, want)
        a = math.asin(min(np.linalg.norm(w), 1.0))
        if a < .01:
            break
        from ..poses import _aa

        R = r.world(s + "_hand")[0]
        G = r.world(s + "_elbow")[0]
        r.rot[s + "_hand"] = G.T @ _aa(_n(w) * min(a, .5)) @ R
        r._D = None


def into_hands(r, pose, things, floor=0.0):
    """After a pose was struck: every thing that is held is gripped, and carried where the pose has nothing else for that arm."""
    busy = {s: r.hand_shape.get(s) not in FREE for s in ("left", "right")}
    for it in things:
        s, i = side_of(it), it.info
        if i.get("carry") == "beside":
            if pose["group"] in ("standing", "idle") or pose["group"] in ("moving", "model", "gestures") and not busy[s]:
                beside(r, s)
            continue
        if pose.get("needs") and pose["needs"] == i.get("as"):  # the pose was made for it
            if i.get("points"):
                _aim(r, it)
            continue
        if pose["group"] in ("standing", "idle") or pose["group"] in ("moving", "model", "gestures") and not busy[s]:
            carry(r, it, floor)
        elif pose["group"] != "reference":
            r.hand(s, i["hand"])


def swap(pose, r_shapes, things):
    """True when somebody who holds a thing in the hand that waves, points or salutes had better do it with the other one."""
    if pose["group"] not in ("gestures", "model") or pose.get("needs") or len(things) != 1 or not things[0].info.get("hand"):
        return False
    s = side_of(things[0])
    return r_shapes.get(s) not in FREE and r_shapes.get("left" if s == "right" else "right") in FREE


def grip(L, ch, calm=False):
    """The turns of a clip (T, joints, 3, 3) with the fingers closed around what the person holds. calm: walking, standing: the arm that carries something does not swing, a cane stays upright and a sword clear of the leg."""
    things = held(ch)
    if not things:
        return L
    from .. import poses
    from ..motion import core
    from . import wear

    at, L = core.bones()[1], L.copy()

    def arms():
        r = poses.pose(dict(ch.values) | {"pose.name": "relaxed", "pose.hands": "auto", "pose.left_hand": "auto", "pose.right_hand": "auto", "held": things, "sole": wear.lift(ch)[0]}, ch.shape.J, ch.clad(ch_thick(ch)))
        return dict(r)

    rot = ch.cached("carried_arms", arms, [(it.id, it.slot) for it in things], float(np.abs(ch.shape.V[::37]).sum()))
    for it in things:
        for s in ("left", "right") if calm and it.info.get("points") else (side_of(it),):  # a long gun lies in both hands
            arm = tuple(f"{s}_{k}" for k in ("shoulder", "arm", "elbow", "hand")) if calm and (it.info.get("carry") or it.info.get("points")) else ()
            for n, R in rot.items():
                if n in at and (n.startswith(s + "_hand_") or n in arm):
                    L[:, at[n]] = np.asarray(R, float)[:3, :3]
    return L


def ch_thick(ch):
    from . import clothed

    return clothed(ch)[1]
