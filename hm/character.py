"""A character: a spec turned into geometry, and on demand into a full scene for any quality tier.

    ch = Character({"name": "Mara", "params": {"identity.sex": "female", "nose.width": -0.2}})
    ch.shape            unposed body (hm.model.Shape)
    ch.scene(tier=2)    hm.scene.Scene with skin, eyes, hair, clothes ... for that tier

Feature modules (skin, eyes, hair, outfit) plug in through one function each:
    apply(ch: Character, scene: Scene, tier: int, opts: dict) -> None
which adds its meshes, strands, materials and textures to the scene. They read their controls from `ch.values`.
"""
from __future__ import annotations

import functools
import hashlib
import importlib
import importlib.util
import json
import pathlib
import re

import numpy as np
import scipy.sparse as sp

from . import geom, model, registry
from .scene import Material, Mesh, Scene, Skeleton

ANCESTRY = ("middle_eastern", "asian", "white", "black")  # order of the scan groups
ANCESTRY_MIX = {  # control -> weights over the scan groups
    "identity.middle_eastern": (1, 0, 0, 0), "identity.asian": (0, 1, 0, 0), "identity.european": (0, 0, 1, 0), "identity.african": (0, 0, 0, 1),
    "identity.south_asian": (.68, .05, .17, .10), "identity.latin": (.33, .16, .42, .09),  # with more of the East Asian scans a classifier took every second one for Chinese
}
MEAN_HEIGHT = (163.5, 176.5)  # cm, women and men
FACE_SPREAD = 1.5  # how far faces of one group lie apart, in units of the scans' own spread; hm/traits.py adds the features
MUSCLE_BMI = ((-0.38, 1.87), (-1.08, 2.61))  # measured: BMI units that full muscle / no muscle add per sex; fat makes up the difference
AGE_SHAPE = {  # Film pictures of men of 65 (24 December, 13:00) were gargoyles: hollow and gaunt press the same furrow from the cheekbone to the mouth, together three millimetres deep
    # what 60 years do to a face, in units of the sculpted controls (at age 85). (amount, power): with a power above 1 it comes late in life.
    # Judged by a classifier of ages (people of 60 were taken for 45) and by eye: folds beside the nose and bags first, jowls and hollow cheeks after fifty
    "cheeks.smile_line": (1.05, .95), "cheeks.jowls": (1.40, 1.35), "cheeks.hollow": (.42, 2.0), "cheeks.fullness": -.25, "under_eyes.bags": (1.15, .90), "under_eyes.trough": (.85, .85), "eyelids.hood": (.65, 1.0), "eyelids.outer_hood": (1.15, .95), "eyelids.lower_height": -.30,
    "lips.fullness": (-.55, .95), "lips.edge": -.45, "lips.roll": -.06, "philtrum.length": .35, "nose.tip_height": -.40, "nose.length": .15, "nose.size": .10, "ears.size": .35, "ears.lobe": .45, "temples.fullness": (-.80, 1.3), "mouth.corners": -.22, "mouth.corner_depth": .40, "mouth.corner_height": (-.30, 1.0),
    "eyes.opening": -.28, "eyes.size": -.12, "eyes.depth": -.18, "jaw.definition": (-.75, 1.1), "brow_ridge.outer": (-.65, .90), "chin.double": (.36, 1.0), "face.gaunt": (.16, 1.6), "eyes.socket": (.30, 1.3), "neck.muscles": .40, "neck.fullness": (.08, 1.2), "chin.crease": .25,
}


def age_shape(old) -> dict:
    """{sculpted control: amount} for the ageing 0 (25 years) .. 1 (85 years)."""
    return {k: (q[0] * old ** q[1] if isinstance(q, tuple) else q * old) for k, q in AGE_SHAPE.items()} if old > 0 else {}


FANTASY = (pathlib.Path(__file__).parent / "fantasy" / "__init__.py").exists()  # peoples and beings beyond humans
FEATURES = ("skin", "eyes", "mouth", "nails", "fantasy", "outfit", "hair")  # hair comes last, so it can make room for a hat


@functools.lru_cache(maxsize=1)
def _data():
    b = model.base()
    z = np.load(b.dir / "shapes.npz")
    M = sp.csc_matrix((z["data"], z["indices"], z["indptr"]), shape=(b.nv * 3, len(z["joints"])))
    mac = np.load(b.dir / "macros.npz")
    br = np.load(b.dir / "mh_bridge.npz")
    neck = np.clip((b.V[:, 1] - 1.40) / 0.07, 0, 1)  # 1 on the head, 0 on the body
    return dict(at={str(s): i for i, s in enumerate(z["ids"])}, plus=z["plus"], minus=z["minus"], M=M, SJ=z["joints"], repair=z["repair"], dV=mac["dV"], dJ=mac["dJ"], heights=mac["heights"], bmis=mac["bmis"], neck=(neck * neck * (3 - 2 * neck)).astype(np.float32)[:, None],
                muscle={(s, k): br[f"muscle_{k}_{n}"] for s, n in ((0, "female"), (1, "male")) for k in ("max", "min")}, old={0: br["old_female"], 1: br["old_male"]})


@functools.lru_cache(maxsize=1)
def _skin_ids():
    b = model.base()
    return np.unique(b.F[b.faces_of("head", "body")])


def rng(*key):
    """Random generator that depends only on the given values."""
    h = hashlib.sha256(repr(key).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def _grid(ax, v):
    v = float(np.clip(v, ax[0], ax[-1]))
    i = int(np.clip(np.searchsorted(ax, v) - 1, 0, len(ax) - 2))
    t = (v - ax[i]) / (ax[i + 1] - ax[i])
    return (i, 1 - t), (i + 1, t)


def root_motion(V0, V1, N0, N1, tri, bary):
    """(S, 3, 4) rigid motion of points on the skin between two states of the same mesh."""

    def frame(V, N):
        A, B = V[tri[:, 0]].astype(np.float64), V[tri[:, 1]].astype(np.float64)
        o = np.einsum("nk,nkd->nd", bary, V[tri].astype(np.float64))
        n = geom.normalize(np.einsum("nk,nkd->nd", bary, N[tri].astype(np.float64)))
        t = B - A
        t = geom.normalize(t - n * np.einsum("nd,nd->n", t, n)[:, None])
        return o, np.stack([t, np.cross(n, t), n], 2)

    o0, F0 = frame(V0, N0)
    o1, F1 = frame(V1, N1)
    R = F1 @ F0.transpose(0, 2, 1)
    return np.concatenate([R, (o1 - np.einsum("nij,nj->ni", R, o0))[:, :, None]], 2).astype(np.float32)


class Character:
    def __init__(self, spec: dict | None = None, values: dict | None = None):
        spec = dict(spec or {})
        self.name = str(spec.get("name") or "Humanoid")
        self.seed = int(spec.get("seed") or 0)
        if values is None:
            values, self.notes = registry.resolve(spec)
        else:
            self.notes = registry.Notes()
        self.values = values
        self._cache = {}

    # ---- small helpers
    def __getitem__(self, key):
        return self.values[key]

    def group(self, prefix):
        """All values under a prefix, without the prefix: ch.group("skin") -> {"tone": ...}"""
        n = len(prefix) + 1
        return {k[n:]: v for k, v in self.values.items() if k.startswith(prefix + ".")}

    def spec(self):
        return {"humanoid": 1, "name": self.name, "seed": self.seed, "params": registry.compact(self.values)}

    def rng(self, *key):
        return rng(self.face_seed, *key)

    def cached(self, key, fn, *deps):
        """Keep an expensive product until one of its inputs changes."""
        d = json.dumps(deps, sort_keys=True, default=str)
        hit = self._cache.get(key)
        if hit is None or hit[0] != d:
            hit = self._cache[key] = (d, fn())
        return hit[1]

    @property
    def face_seed(self):
        return int(self.values["identity.face_seed"]) or self.seed

    @property
    def face_sources(self):
        """[(seed, weight)]: whose features this person has. More than one after mixing two people ("812:0.6, 45:0.4")."""
        out = []
        for part in re.split(r"[,;]", str(self.values.get("identity.face_mix") or "")):
            m = re.fullmatch(r"\s*(\d+)\s*(?::\s*([0-9.]+))?\s*", part)
            if m and float(m[2] or 1) > 0:
                out.append((int(m[1]), float(m[2] or 1)))
        return out or [(self.face_seed, 1.0)]

    @property
    def sex(self):
        return float(self.values["identity.sex"])

    @property
    def face_sex(self):
        """0 female - 1 male for the face alone; beyond both ends for extra feminine or masculine faces."""
        return float(np.clip(self.sex + self.values.get("face.masculine", 0), -.9, 1.9)) if self.values.get("face.masculine") else self.sex

    @property
    def body_sex(self):
        return float(np.clip(self.sex + self.values.get("body.masculine", 0), 0, 1))

    @property
    def body_beyond(self):
        """How far the wish for a feminine (below 0) or masculine (above 0) body goes beyond the average woman and man."""
        return float(np.clip(self.sex + self.values.get("body.masculine", 0), -1, 2)) - self.body_sex

    @property
    def age(self):
        return float(self.values["identity.age"])

    @property
    def aging(self):
        """0 at 25, .21 at 38, .43 at 45, .54 at 50, .65 at 60, .76 at 70, 1 at 85. The years between 38 and 55 leave the first clear marks on a face:
        with one smooth curve people of 45 looked 30."""
        return float(np.clip((self.age - 25) / 60, 0, 1.2) ** 1.45 + .27 * np.sin(np.pi * np.interp(self.age, [30, 50, 85], [0, .5, 1])) ** 2)

    @property
    def height_cm(self):
        h = float(self.values["body.height"])
        return float(np.clip(h, 140, 215)) if h > 100 else MEAN_HEIGHT[0] * (1 - self.sex) + MEAN_HEIGHT[1] * self.sex

    @property
    def ancestry(self):
        """Weights over the scan groups (middle_eastern, asian, white, black), summing to 1."""
        w = sum(self.values[k] * np.array(m, float) for k, m in ANCESTRY_MIX.items())
        return w / w.sum() if w.sum() > 1e-6 else np.full(4, .25)

    # ---- shape
    @property
    def shape(self) -> model.Shape:
        keys = [k for k, p in registry.params().items() if "shape" in p.affects]
        return self.cached("shape", self._shape, self.seed, [self.values[k] for k in keys], self._heel())

    def head_coefficients(self):
        b = model.base()
        S = b.semantic
        s, w = self.face_sex, self.ancestry
        mean = np.tensordot(w, (1 - s) * S["means"][0] + s * S["means"][1], 1)
        z, tz = np.zeros(173), np.zeros(24)
        src = self.face_sources
        n = np.sqrt(sum(q * q for _, q in src))
        for seed, q in src:  # one face, or a mix of several: children look like both parents
            z += q / n * rng(seed, "face").standard_normal(173)
            tz += q / n * rng(seed, "teeth").standard_normal(24)
        z = np.clip(z, -2.2, 2.2)
        k = FACE_SPREAD * self.values["identity.distinct"] * (1 - .34 * self.values["identity.attractive"])
        h = mean + self._own_side(k * (S["within_vecs"] @ (z * np.sqrt(np.maximum(S["within_vals"], 0)))))
        t = np.tensordot(w, (1 - s) * S["teeth_means"][0] + s * S["teeth_means"][1], 1) + .45 * tz
        return h.astype(np.float32), t.astype(np.float32)

    def _own_side(self, dev):
        """The faces of one sex lie so far apart that many random women had the bones of a man. Of the way toward the average face of the other sex a person
        keeps a third, and women lie further on their own side (that makes the head smaller as well: traits.WOMEN gives the size back). Measured on the skin, not in the numbers of the model. People in between keep all."""
        S, A = model.base().semantic, model.base().id_head
        c = float(np.clip(self.face_sex, 0, 1))
        sure = abs(2 * c - 1)
        if sure < 1e-3:
            return dev
        D = np.tensordot(self.ancestry, S["means"][1] - S["means"][0], 1)
        a = D.astype(np.float32) @ A
        far = float((dev.astype(np.float32) @ A) @ a) / float(a @ a)
        return dev + sure * (-.65 * far + (-.46 if c < .5 else .10)) * D

    @property
    def beyond_human(self):
        """True when any control of the Fantasy section is used."""
        return FANTASY and any(self.values[k] != p.default for k, p in registry.params().items() if p.section == "Fantasy")

    def _shape(self):
        from . import sculpt, traits

        b, d, v = model.base(), _data(), self.values
        s = self.body_sex
        bmi, m = v["body.bmi"], v["body.muscle"]
        dV = np.zeros((b.nv, 3), np.float32)
        dJ = np.zeros((len(b.joints), 3), np.float32)
        old = self.aging
        for sex, ws in ((0, 1 - s), (1, s)):
            if ws < 1e-3:
                continue
            lean = np.clip(bmi - MUSCLE_BMI[sex][0 if m > 0 else 1] * abs(m), d["bmis"][0], d["bmis"][-1])
            for hi, wh in _grid(d["heights"], self.height_cm / 100):
                for bi, wb in _grid(d["bmis"], lean):
                    k = ws * wh * wb
                    if k > 1e-4:
                        dV += np.float32(k) * d["dV"][sex, hi, bi]
                        dJ += np.float32(k) * d["dJ"][sex, hi, bi]
            if m:
                veil = 1 - .55 * np.clip((bmi - 27) / 9, 0, 1)  # fat softens muscle
                dV += np.float32(ws * abs(m) * (veil if m > 0 else 1)) * sculpt.calm_muscle((sex, m > 0), d["muscle"][sex, "max" if m > 0 else "min"])
            if old > 0:
                k = d["neck"] * v["face.age_effect"] * 1.05 + (1 - d["neck"]) * v["body.age_effect"] * .8
                dV += np.float32(ws * old) * k * d["old"][sex]
        # sliders, and everything that adds to them
        cols, amt = [], []
        for sid, x in traits.sliders(self).items():
            i = d["at"][sid]
            if d["plus"][i] < 0:  # sculpted below
                continue
            if x < 0 and d["minus"][i] >= 0:
                cols.append(d["minus"][i])
                amt.append(-x)
            else:
                cols.append(d["plus"][i])
                amt.append(x)
        if cols:
            amt = np.array(amt, np.float32)
            dV += (d["M"][:, cols] @ amt).reshape(-1, 3)
            dJ += np.tensordot(amt, d["SJ"][cols], 1).astype(np.float32)
        # face
        sf = min(max(self.face_sex, 0), 1)
        dV += np.float32(1 - sf) * d["repair"][0] + np.float32(sf) * d["repair"][1] + np.float32(traits.slim_nose(self)) * d["repair"][2]
        h, t = self.head_coefficients()
        H = (h @ b.id_head).reshape(-1, 3)
        a = v["identity.asymmetry"] * (1 - .5 * v["identity.attractive"])
        if abs(a - 1) > 1e-3:
            Hs = .5 * (H + H[b.mirror] * np.array([-1, 1, 1], np.float32))
            H = Hs + np.float32(a) * (H - Hs)
        try:
            from . import nails

            dV += nails.skin_delta(self)  # knuckles, tendons, nail beds and real toes
        except (ImportError, FileNotFoundError):
            pass
        more = None
        if self.beyond_human:
            from . import fantasy

            more = fantasy.shape(self)  # (nv, 3) metres on the average body, or None for ordinary people
            if more is not None:
                dV += np.asarray(more, np.float32)
        out = model.evaluate(None, None, t, dV + H, dJ, b)
        # head shapes, leg and neck sliders change the height by a few centimetres: scale the whole person to what was asked for
        k = np.float32(np.clip(self.height_cm / 100 / float(np.ptp(out.V[_skin_ids(), 1])), .85, 1.15))
        out = model.Shape(out.V * k, out.J * k, {s: (np.asarray(c) * k, r * k) for s, (c, r) in out.eye.items()})
        # what averaging the scans wiped out: crisp edges and the fold of the eyelids
        out.V = sculpt.crisp(out.V, .55 + .55 * traits.sliders(self).get("face.definition", 0) + .25 * old)
        out.V = sculpt.ease_hollow(out.V, float(np.clip(1 - .7 * old - 1.2 * max(traits.sliders(self).get("under_eyes.trough", 0), 0), 0, 1)))
        out.V = sculpt.ease_cheekbone(out.V, .9 - .35 * old)
        out.V = sculpt.crisp_body(out.V, float(np.clip(.95 + .55 * max(m, 0) + .35 * m * (m < 0) - .085 * max(traits.dry_bmi(self) - 24, 0) + .04 * max(23 - bmi, 0) + .2 * old, .1, 1.6)))
        sculpt.soften_mouth(out.V, float(k))
        sculpt.seal_lips(out.V)
        sculpt.calm_lids(out.V, out.eye, self._asked_lids(more), old)
        sl = traits.sliders(self)
        sculpt.ease_roll(out.V, float(np.clip(1 - .7 * old - 1.2 * max(sl.get("under_eyes.trough", 0), sl.get("under_eyes.bags", 0), 0), 0, 1)))
        out.V, unfold = sculpt.lay(out.V, out.eye, traits.lids(self))
        model.rest_lids(out.V, out.eye, b=b)
        sculpt.tuck(out.V, out.eye)
        self._cache["unfold"] = "", unfold  # how the fold opens when the eye closes, see sculpt.closing
        h = self._heel()
        return out if h < .004 else self._tiptoe(out, h)

    def _asked_lids(self, more=None):
        """What the controls (and the face of a creature) want of the opening of the eyes, as a move of the skin in metres; None for nothing."""
        d, x = _data(), {k: self.values[k] for k in ("eyes.opening", "eyelids.lower_height", "eyes.size", "eyes.roundness", "uneven.eye_opening", "eyelids.lower_curve", "eyelids.upper_shape")}
        years = age_shape(self.aging * self.values["face.age_effect"])
        for k in ("eyes.opening", "eyelids.lower_height"):
            x[k] += years.get(k, 0)
        cols, amt = [], []
        for k, a in x.items():
            i = d["at"].get(k, -1)
            if a and i >= 0 and d["plus"][i] >= 0:
                neg = a < 0 and d["minus"][i] >= 0
                cols.append(d["minus"][i] if neg else d["plus"][i])
                amt.append(-a if neg else a)
        out = (d["M"][:, cols] @ np.array(amt, np.float32)).reshape(-1, 3) if cols else None
        return more if out is None else out if more is None else out + np.asarray(more, np.float32)

    def _heel(self):
        """How much higher the heels stand than the toes, from the shoes (metres)."""
        try:
            from .outfit import wear
        except ImportError:
            return 0.0
        return wear.lift(self)[1]

    @staticmethod
    def _tiptoe(sh, h):
        """Feet stretched for a heel of height h, toes flat on the ground. This becomes the rest pose, as games expect."""
        b = model.base()
        rot = {}
        for s in ("left", "right"):
            f, t = b.joint_names.index(s + "_foot"), b.joint_names.index(s + "_toe_base")
            back = .055  # the heel lies behind the ankle, the ball of the foot in front of it
            a = np.arcsin(np.clip(h / (sh.J[t][2] - sh.J[f][2] + back), 0, .92))
            rot[s + "_foot"], rot[s + "_toe_base"] = [a, 0, 0], [-a, 0, 0]
        D = model.pose_transforms(sh.J, rot)[1]
        from .scene import skin_points

        V = skin_points(sh.V.astype(np.float64), b.weights, D).astype(np.float32)
        J = sh.J.astype(np.float64).copy()
        n = len(b.joint_names)
        J = np.einsum("nij,nj->ni", D[:n, :3, :3], J) + D[:n, :3, 3]
        return model.Shape(V, J.astype(sh.J.dtype), sh.eye)

    def measure(self):
        """Tape measurements in centimetres and weight in kilograms."""
        from . import measure

        return self.cached("measure", lambda: measure.measure_all(self.shape.V), id(self.shape))

    def lid_moves(self):
        """{expression: (vertex ids, move)}: what the stored face shapes lack on this person, see closing in hm/sculpt.py."""
        from . import sculpt

        sh = self.shape
        return self.cached("lid_moves", lambda: sculpt.closing(sh.V, sh.eye, self._cache["unfold"][1]), id(sh))

    # ---- pose and expression
    def expression(self) -> dict:
        from . import poses

        out = dict(poses.mood(self.values["expression.mood"], self.values["expression.strength"]))
        for n in model.base().expr_names:
            x = self.values.get("expression." + n, 0)
            if x:
                out[n] = min(out.get(n, 0) + x, 1.0)
        for k, w in poses.gaze_lids(self.values["pose.look_x"], self.values["pose.look_y"]).items():
            out[k] = min(out.get(k, 0) + w, 1.0)
        if out.get("mouthClose"):  # this shape brings the lips together over an open jaw; on a closed one it would push them through each other
            out["mouthClose"] = min(out["mouthClose"], out.get("jawOpen", 0) + .12)
        return {k: round(float(x), 4) for k, x in out.items() if x}

    def skinning(self, thick=None):
        """(88, 4, 4) matrices for the chosen pose. thick: see `posing`."""
        rot = self.posing(thick)
        return model.pose_transforms(self.shape.J, rot, root=rot.root)[1]

    def posing(self, thick=None):
        """Joint rotations, travel of the hips and the seat of the chosen pose (hm.poses.Pose). thick: metres of cloth on every skin vertex (Scene.thick), so that hands rest on the clothes."""
        from . import poses

        from .outfit import hold, wear

        sh, v = self.shape, {k: x for k, x in self.values.items() if k.startswith("pose.")}
        things = hold.held(self)
        more = {"held": things, "sole": wear.lift(self)[0]} if things else {}
        return self.cached("pose" if thick is None else "pose_clothed", lambda: poses.pose(dict(self.values) | more, sh.J, self.clad(thick)), v, [(it.id, it.slot) for it in things], more.get("sole", 0), self.values["identity.face_seed"], float(np.abs(sh.J).sum()), float(np.abs(sh.V[::37]).sum()), 0 if thick is None else float(np.sum(thick)))

    def clad(self, thick=None):
        """The skin's points (nv, 3), moved out onto the clothes."""
        V = self.shape.V
        return V if thick is None else V + geom.vertex_normals(V, model.base().F) * np.asarray(thick)[:, None]

    def skeleton(self) -> Skeleton:
        return model.skeleton(self.shape.J)

    # ---- scene
    def scene(self, tier=2, features=FEATURES, **opts) -> Scene:
        """Everything for one tier. opts: posed (bool), subdiv (0-2, tier 1 only), skin_size, ..."""
        from . import room

        room.polite()
        need, patience = {1: (6, 90), 2: (3, 60), 3: (1.5, 30)}.get(int(tier), (1, 15))  # GB, seconds
        with room.turn("build", 3 if int(tier) <= 2 else 4):  # the computer is shared: never push it out of memory
            room.wait(need, seconds=patience)
            return self._scene(tier, features, **opts)

    def _scene(self, tier, features, **opts) -> Scene:
        from . import tiers

        sc = Scene(self.name, int(tier), self.skeleton(), meta={"spec": self.spec(), "height_cm": round(self.height_cm, 1)})
        own = int(tier) == 5 and importlib.util.find_spec("hm.stylized") is not None
        if own:  # a design of its own: body, clothes, hair and face in one simple mesh
            importlib.import_module("hm.stylized").build(self, sc, opts)
            features = ()
        else:
            tiers.add_body(self, sc, tier, opts)
        for f in features:
            if f == "fantasy" and not self.beyond_human:
                continue
            try:
                mod = importlib.import_module(f"hm.{f}")
            except ModuleNotFoundError as e:
                if e.name != f"hm.{f}":
                    raise
                continue
            mod.apply(self, sc, int(tier), opts)
        if "fantasy" in features and self.beyond_human:
            from . import fantasy

            fantasy.finish(self, sc, int(tier), opts)
        if not own:
            tiers.finish(self, sc, int(tier), opts)
        for m in sc.meshes:  # no mesh may point at a material nobody made
            for n in m.materials:
                if n not in sc.materials:
                    sc.add_material(Material(n, "skin" if n.startswith("skin") else "plain", (0.45, 0.29, 0.22) if n.startswith("skin") else (.6, .6, .6)))
        if opts.get("posed", True):
            sc.pose = self.skinning(sc.thick)
            sc.expression = self.expression()
            self._follow_expression(sc)
        sc.anchors = self.anchors(sc.pose)
        self._stand(sc)
        if opts.get("posed", True) and opts.get("seat", True):
            from . import poses

            if tier <= 4 and opts.get("drape", True):
                from . import drape

                drape.apply(self, sc)
            poses.add_seat(self, sc)
        return sc

    @staticmethod
    def _stand(sc):
        """Shoes lift a person: move everything up until the soles rest on the ground (y = 0)."""
        shoes = [m for m in sc.meshes if m.meta.get("slot") in ("shoes", "socks", "legwear")]
        low = min([float(np.asarray(m.V)[:, 1].min()) for m in shoes], default=0.0)
        if low > -1e-4:
            return
        d = np.array([0, -low, 0])
        for m in sc.meshes:
            m.V = (np.asarray(m.V) + d).astype(np.float32)
        for s in sc.strands:
            s.P = (np.asarray(s.P) + d).astype(np.float32)
            if s.xform is not None:
                s.xform = s.xform.copy()
                s.xform[:, :, 3] += (d - s.xform[:, :, :3] @ d).astype(np.float32)
        sc.skeleton.rest[:, :3, 3] += d
        if sc.pose is not None:
            up, back = np.eye(4), np.eye(4)
            up[:3, 3], back[:3, 3] = d, -d
            sc.pose = up @ np.asarray(sc.pose, np.float64) @ back
        sc.anchors = {k: np.asarray(p) + d for k, p in sc.anchors.items()}
        sc.meta["lift"] = float(-low)

    def _follow_expression(self, sc):
        """Close the gap a sum of face shapes leaves: lids slide on the eyeball instead of cutting through it. Hair roots follow."""
        from . import sculpt

        b, sh = model.base(), self.shape
        X, Y = sculpt.face_points(self, sc.expression, self.gaze())
        fix = np.asarray(Y, np.float64) - X
        moved = np.abs(fix).max(1) > 2e-6
        if moved.any():
            sc.expression["_fix"] = 1.0
            for m in sc.meshes:
                if m.bind is not None:
                    d = m.bind @ fix
                    i = np.nonzero(np.abs(d).max(1) > 2e-6)[0]
                    m.morphs["_fix"] = (i.astype(np.int32), d[i].astype(np.float32))
        if sc.expression and sc.strands:
            N0, N1 = model.vertex_normals(sh.V, b), model.vertex_normals(Y, b)
            for s in sc.strands:
                if s.surface is not None:
                    s.xform = root_motion(sh.V, Y, N0, N1, *s.surface)

    def gaze(self):
        """Unit vector each eye looks along, relative to the head."""
        from . import poses

        x, y = self.values["pose.look_x"], self.values["pose.look_y"]
        g = model.axis_angle(np.array([[-poses.GAZE_Y * y, poses.GAZE_X * x, 0.0]]))[0] @ np.array([0, 0, 1.0])
        return {"l": g, "r": g}

    def anchors(self, D=None):
        b, sh = model.base(), self.shape
        L = b.landmarks(sh.V)
        P = {"eye_l": sh.eye["l"][0], "eye_r": sh.eye["r"][0], "eyes": .5 * (sh.eye["l"][0] + sh.eye["r"][0]), "nose": L[30], "mouth": .5 * (L[60] + L[64]), "chin": L[8], "head_top": sh.V[np.argmax(sh.V[:, 1])]}
        ears = b.group("ears")
        for s, side in (("l", 1), ("r", -1)):
            e = sh.V[ears & (b.V[:, 0] * side > 0)]
            P["ear_" + s] = .5 * (e.min(0) + e.max(0))
        for n in ("hips", "spine_2", "neck", "head", "left_hand", "right_hand", "left_foot", "right_foot"):
            P[n] = sh.J[b.joint_names.index(n)]
        out = {}
        for k, p in P.items():
            p = np.asarray(p, float)
            if D is not None:
                j = k if k in b.deform_names else "head"
                M = D[b.deform_names.index(j)]
                p = M[:3, :3] @ p + M[:3, 3]
            out[k] = p
        return out
