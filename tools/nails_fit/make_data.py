"""Pack what the fits produced into the project: data/base/toes.npz and data/nails/nails.npz."""
import sys, pickle, os; sys.path.insert(0, __import__('os').environ['HM_NAILS_WORK'] + '/')
from view import *
P = __import__('os').getcwd() + '/data/'
h = np.load(S + "hand_s2.npz"); sel = h["sel"]
D = {s: np.zeros((b.nv, 3), np.float32) for s in ("female", "male")}
mir = np.array([-1, 1, 1], np.float32)
def put(ids, d, s):
    D[s][ids] = d; D[s][b.mirror[ids]] = d * mir
for s in D: put(sel, h["D_" + s], s)
if os.path.exists(S + "foot_delta.npz"):
    f = np.load(S + "foot_delta.npz")
    for s in D: put(f["sel"], f["D_" + s], s)
np.savez_compressed(P + "base/toes.npz", delta=.5 * (D["female"] + D["male"]), female=D["female"], male=D["male"])
N = pickle.load(open(S + "nails_final.pkl", "rb"))
names = ["thumb", "index", "middle", "ring", "pinky"]
if os.path.exists(S + "nails_toes.pkl"):
    N |= pickle.load(open(S + "nails_toes.pkl", "rb")); names += [f"toe{i}" for i in range(1, 6)]
get = lambda f: np.stack([np.stack([f(N[n, s]) for n in names]) for s in ("female", "male")]).astype(np.float32)
np.savez_compressed(P + "nails/nails.npz", c=get(lambda e: e["c"]), axes=get(lambda e: np.stack([e["x"], e["y"], e["n"]])), p=get(lambda e: np.asarray(e["p"])), poly=get(lambda e: e["poly"]))
print({k: v.shape for k, v in np.load(P + "nails/nails.npz").items()}, os.path.getsize(P + "base/toes.npz"), [np.abs(v).max() for v in D.values()])
