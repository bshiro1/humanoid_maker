"""No dead controls: every control has to change something a player could see.

python tests/check_controls.py shape            one area: shape pose eyes mouth nails hair outfit fantasy stylized
python tests/check_controls.py hair 0/4         the first of four parts, to run them side by side
Skin, make-up and marks have their own check: tests/test_skin.py controls
A control counts as alive as soon as it changes something in one of the situations listed in SITUATIONS.
"""
import hashlib
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from hm import registry  # noqa: E402
from hm.character import Character  # noqa: E402

SITUATIONS = {
    "shape": [{}, {"identity.sex": 1, "identity.age": 60}, {"body.type": "athletic", "face.shape": "square", "nose.shape": "aquiline", "eyes.shape": "hooded", "lips.shape": "full", "jaw.shape": "square"}],
    "pose": [{}, {"expression.mood": "happy"}],
    "eyes": [{}, {"identity.age": 70}],
    "mouth": [{"expression.jawOpen": .5}, {"identity.age": 70}],
    "nails": [{}, {"nails.length": .8, "nails.polish": 1}, {"nails.color": "#b01020"}],
    "hair": [{"hair.style": "long_wavy", "hair.streaks": .5}, {"identity.sex": 1, "beard.style": "full", "hair.style": "short_textured"}, {"identity.age": 72}, {"hair.color": "custom"}],
    "outfit": [{}],
    "fantasy": [{}],
    "stylized": [{}],
}


def values(p):
    """One or two settings far away from the default."""
    if p.kind in ("slider", "int"):
        return [x for x in (p.max, p.min) if x != p.default]
    if p.kind == "toggle":
        return [not p.default]
    if p.kind == "color":
        return ["#20c040"]
    if p.kind == "choice":
        return [c for c in p.choice_ids if c != p.default][:4]
    return []


def digest(sc):
    h = {}
    put = lambda k, a: h.__setitem__(k, hashlib.blake2b(np.ascontiguousarray(a).tobytes(), digest_size=8).hexdigest())
    for m in sc.meshes:
        put("m " + m.name, np.asarray(m.V, np.float32).round(6))
        put("u " + m.name, np.asarray(m.uv, np.float32))
    for s in sc.strands:
        put("s " + s.name, np.asarray(s.P, np.float32))
        put("r " + s.name, np.asarray(s.radius, np.float32))
    for n, t in sc.textures.items():
        put("t " + n, np.asarray(t.data))
    for n, m in sc.materials.items():
        h["p " + n] = json.dumps([m.kind, m.base_color, m.roughness, m.params], default=str)
    return h


def seen(area, spec):
    """What this area looks like for a spec, in a form that can be compared."""
    ch = Character({"seed": 11, "params": spec})
    bad = [str(e) for e in ch.notes.errors]
    if bad:
        raise ValueError("; ".join(bad))
    if area == "shape":
        return ch.shape.V.astype(np.float64)
    if area == "pose":
        return {"e": json.dumps(ch.expression(), sort_keys=True), "s": np.round(ch.skinning(), 5).tobytes(), "g": repr(ch.gaze())}
    if area == "stylized":
        return digest(ch.scene(5, posed=False))
    return digest(ch.scene(3, (area,), posed=False, texture_size=256))


def differs(area, a, b):
    if area == "shape":
        return float(np.linalg.norm(a - b, axis=1).max() * 1000) > .25  # millimetres
    return a != b


def main():
    area = sys.argv[1] if len(sys.argv) > 1 else "shape"
    i, n = (int(x) for x in sys.argv[2].split("/")) if len(sys.argv) > 2 else (0, 1)
    P = registry.params()
    known = {k for k in P}
    S = [{k: v for k, v in s.items() if k in known and (P[k].kind != "choice" or v in P[k].choice_ids)} for s in SITUATIONS[area]]
    ids = [p for p in P.values() if (p.affects[0] == area if area not in ("skin",) else area in p.affects)][i::n]
    base, dead, broken, skipped, t0 = {}, [], [], [], time.time()
    for p in ids:
        vals = values(p)
        if not vals:
            skipped.append(p.id)
            continue
        alive = False
        for si, s in enumerate(S):
            if p.id in s:
                s = {k: v for k, v in s.items() if k != p.id}
            key = repr(sorted(s.items()))
            if key not in base:
                base[key] = seen(area, s)
            for v in vals:
                try:
                    alive = differs(area, base[key], seen(area, {**s, p.id: v}))
                except Exception as e:
                    broken.append(f"{p.id}={v}: {type(e).__name__} {str(e)[:120]}")
                    alive = True
                if alive:
                    break
            if alive:
                break
        if not alive:
            dead.append(p.id)
    print(f"{area} {i}/{n}: {len(ids)} controls in {time.time() - t0:.0f} s; without effect ({len(dead)}): {', '.join(dead) or 'none'}")
    for b in broken:
        print("  broken:", b)
    if skipped:
        print("  not tested (text or list):", ", ".join(skipped))
    return bool(dead or broken)


if __name__ == "__main__":
    sys.exit(main())
