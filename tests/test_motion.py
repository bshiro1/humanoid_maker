"""Animations: every clip on three bodies (feet, loops, pops, joints, skin), names, faces, speech and what exporters get."""
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hm import motion, poses  # noqa: E402
from hm.character import Character  # noqa: E402
from hm.motion import adapt, core  # noqa: E402

BODIES = {"woman": {"identity.sex": 0.0, "body.masculine": -.6}, "heavy man": {"identity.sex": 1.0, "body.masculine": .8, "body.bmi": 39}, "tall thin man": {"identity.sex": 1.0, "body.masculine": .7, "body.height": 201, "body.bmi": 18}}
NAMES, AT, _ = core.bones()


def points(J, c):
    G, X = core.fk(J, c["L"], c["root"])
    out = []
    for s in ("left", "right"):
        f = AT[s + "_foot"]
        out.append([X[:, f] + core.dot(G[:, f], q - J[f]) for q in adapt.sole(J, s)])
    return G, X, out


def slide(c, P, down):
    """Longest way (mm) that the point carrying the weight moves over the floor during one step"""
    worst = 0.0
    for k, (h, b) in enumerate(P):
        d = down[:, k]
        run = 0.0
        for t in range(1, len(d)):
            if not (d[t] and d[t - 1]):
                run = 0.0
                continue
            q = h if h[t, 1] + h[t - 1, 1] < b[t, 1] + b[t - 1, 1] - .020 else b if b[t, 1] + b[t - 1, 1] < h[t, 1] + h[t - 1, 1] - .020 else None
            a = min(np.hypot(*(p[t] - p[t - 1])[[0, 2]]) for p in ((h, b) if q is None else (q,)))
            run += a
            worst = max(worst, run)
    return worst * 1000


def measure(ch, id):
    J = core.template()[0] if ch is None else np.asarray(ch.shape.J, float)
    c = motion.clip(id, ch, root_motion=True)
    G, X, P = points(J, c)
    raw = motion.raw(id)
    r = {"slide": slide(c, P, c["down"]) if raw.get("lock", True) and not raw.get("ground") else 0.0}
    r["under"] = -1000 * min(min(p[:, 1].min() for p in f) for f in P) if raw.get("lock", True) and not raw.get("ground") else 0.0
    L = c["L"]
    r["loop"] = float(np.degrees(np.abs(core.vec(np.swapaxes(L[0], -1, -2) @ L[-1])).max())) if c["loop"] else 0.0
    v = np.degrees(np.linalg.norm(core.vec(np.swapaxes(L[:-1], -1, -2) @ L[1:]), axis=-1))
    main = [i for i, n in enumerate(NAMES) if "_hand_" not in n]
    r["turn"] = float(v[:, main].max())  # degrees in one frame
    a = np.abs(np.diff(v[:, main], axis=0))
    r["pop"] = float(a.max()) if len(a) else 0.0
    knee = min((core.unit(X[:, AT[s + "_foot"]] - X[:, AT[s + "_knee"]]) * core.dot(G[:, AT[s + "_leg"]], [0, 0, -1.0])).sum(1).min() for s in ("left", "right"))
    r["knee"] = float(knee)  # shins must not point forward of the thigh
    r["leg"] = max(abs(np.linalg.norm(X[:, AT[s + "_foot"]] - X[:, AT[s + "_knee"]], axis=1) - np.linalg.norm(J[AT[s + "_foot"]] - J[AT[s + "_knee"]])).max() for s in ("left", "right"))
    return r


def test_library():
    t = motion.catalogue()
    assert len(t) >= 60, len(t)
    for g in motion.GROUPS.values():
        assert any(v["group"] == g for v in t.values()), g
    assert (motion.DATA / "clips.npz").stat().st_size < 25e6
    for a, b in (("run", "jog"), ("Sword attack", "sword_slash"), ("sit", "sit_idle"), ("limp", "walk_injured"), ("climb ladder", "climb_ladder"), ("zombie", "walk_zombie")):
        assert motion.find(a) == b, (a, motion.find(a))
    for a, words in (("qwertyuiop", ("none like it", "Fighting: ", "Dancing: ")), ("sword fight on a moving train at night", ("Closest", "sword"))):  # nothing alike: what there is, by kind; something alike: the nearest
        try:
            motion.find(a)
            raise AssertionError("unknown names must raise")
        except ValueError as e:
            assert all(w in str(e) for w in words) and "find_options" in str(e), str(e)
    for a in ("idle", "walk", "wave", "death", "pistol_reload"):
        assert a in t


def test_bodies(show=False):
    bad = []
    for who, v in BODIES.items():
        ch = Character({"params": v})
        t0 = time.time()
        ids = motion.names() if who == "heavy man" or "--all" in sys.argv else motion.names()[::4]
        for id in ids:
            r = measure(ch, id)
            lim = {"slide": 5, "under": 8, "loop": .5, "turn": 65, "pop": 45, "leg": 1e-6}
            lim["slide"] = 12 if id == "walk_zombie" else 5.5 if id == "carry_walk" else 5  # the dead drag their feet
            bad += [f"{who} {id} {k} {r[k]:.1f}" for k, m in lim.items() if r[k] > m]
            if r["knee"] < -.35:
                bad.append(f"{who} {id} knee {r['knee']:.2f}")
        if show:
            print(who, f"{time.time() - t0:.1f}s for {len(ids)} clips, height {ch.height_cm:.0f}")
    if show:
        print("\n".join(bad))
    assert not bad, bad[:12]


def depth(ch, c, frames=5):
    """How deep (mm) the skin of hands and lower arms sits inside trunk, head and legs"""
    from scipy.spatial import cKDTree

    from hm import model

    J, V, b, q = np.asarray(ch.shape.J, float), np.asarray(ch.shape.V, float), model.base(), poses._skin()
    M0, ids, worst = model.vertex_normals(V.astype(np.float32), b).astype(float), q["body"], 0.0
    for t in np.linspace(0, len(c["L"]) - 1, frames).astype(int):
        D = model.pose_transforms(J, {n: c["L"][t, i] for i, n in enumerate(NAMES)}, b, c["root"][t])[1]
        A = (b.weights @ D.reshape(len(D), 16)).reshape(-1, 4, 4)
        P, M = np.einsum("nij,nj->ni", A[:, :3, :3], V) + A[:, :3, 3], np.einsum("nij,nj->ni", A[:, :3, :3], M0)
        for s in ("left", "right"):
            a = q["limb"][s][q["limb_joint"][s] != AT[s + "_arm"]]
            d, i = cKDTree(P[ids]).query(P[a])
            worst = max(worst, float(np.where(d < .06, ((P[ids][i] - P[a]) * M[ids][i]).sum(1), 0).max()))
    return worst * 1000


def test_hands_stay_out(show=False):
    """Hands and lower arms do not sink into the body of anybody"""
    bad = []
    for who in BODIES:
        ch = Character({"params": BODIES[who]})
        for id in motion.names() if show else ("idle", "idle_woman", "walk", "jog", "talk_1", "sit_idle", "pistol_idle", "carry_walk", "wave", "fight_idle"):
            d = depth(ch, motion.clip(id, ch))
            if d > 12:
                bad.append((who, id, round(d)))
    assert not bad, bad


def test_same_as_the_core():
    """The fast skinning here gives the same matrices as hm.model"""
    from hm import model

    c = motion.clip("kick_front")
    J = core.template()[0]
    G, X = core.fk(J, c["L"], c["root"])
    D = core.deform(J, c["L"], G, X)
    for t in (0, 12, 20):
        assert np.abs(D[t] - model.pose_transforms(J, {n: c["L"][t, i] for i, n in enumerate(NAMES)}, None, c["root"][t])[1]).max() < 1e-6


def test_sample():
    ch = Character({"params": BODIES["woman"]})
    out = motion.sample(ch, "idle, walk, talk_1")
    assert [c["name"] for c in out] == ["idle", "walk", "talk_1"]
    for c in out:
        T = len(c["joints"])
        assert c["joints"].shape == (T, 64, 4) and c["root"].shape == (T, 3) and np.allclose(np.linalg.norm(c["joints"], axis=-1), 1, atol=1e-5)
        assert all(len(v) == T and 0 <= v.min() and v.max() <= 1 for v in c["morphs"].values())
        assert np.abs(c["joints"][0] - c["joints"][-1]).max() < .01, c["name"]
        assert np.abs(c["root"][0] - c["root"][-1]).max() < 2e-3
    assert out[1]["speed"] > .8 and out[2]["morphs"]["jawOpen"].max() > .15
    assert len(motion.sample(ch, "starter")) == len(motion.STARTER)
    a, b, c = motion.sample(ch, "sword_slash, idle, sit_idle")
    assert .3 < np.linalg.norm(a["moves"]) < 3 and not np.any(b.get("moves") or 0), "a lunge says how far it goes"
    assert .3 < c["seat"]["top"] < .55, c["seat"]
    assert [e["licence"] for e in motion.sources(["sprint"])] == ["CC0 1.0"] and motion.sources(["walk"])[0]["licence"] == "CC BY 3.0"


def test_speech():
    names = set(__import__("hm.model", fromlist=["base"]).base().expr_names)
    s = motion.speak("Hello! My name is Maya. Would you please open the door?", mood="friendly")
    m, T = s["morphs"], len(s["morphs"]["jawOpen"])
    assert set(m) <= names and 2.5 < s["seconds"] < 6.5
    assert .2 < m["jawOpen"].max() < .75 and max(np.abs(np.diff(v)).max() for k, v in m.items() if not k.startswith("eye")) < .5
    for n, a, b in s["sounds"]:  # lips meet on p, b, m
        if n == "PP":
            i = int(round((a + b) / 2 * 30))
            assert m["jawOpen"][max(i - 1, 0):i + 2].min() < .06
    assert abs(motion.speak("A short line.", seconds=4)["seconds"] - 4) < .1
    q = motion.speak([("HH", 0, .1), ("AA1", .1, .3), ("m", .3, .4), ("sil", .4, .6)])
    assert q["morphs"]["jawOpen"].max() > .2
    assert motion.speak("Same")["morphs"]["jawOpen"].tolist() == motion.speak("Same")["morphs"]["jawOpen"].tolist()
    a = motion.alive(30, 3)["morphs"]["eyeBlinkLeft"]
    n = int(((a[1:] > .5) & (a[:-1] <= .5)).sum())
    assert 5 <= n <= 14, n
    k = motion.moods([(0, "neutral"), (1, "happy")], 3)["morphs"]
    assert k["mouthSmileLeft"][0] < .05 < .5 < k["mouthSmileLeft"][-1]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            t0 = time.time()
            f(**({"show": True} if n == "test_bodies" else {}))
            print(f"ok {n} {time.time() - t0:.1f}s")
