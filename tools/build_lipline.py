"""data/skin/lipline.npz: for every point of the lip border the column of base vertices that crosses it, from the skin outside to the inside of the
lip. hm/skin/lipline.py measures on them where a person's lip rolls over. Run again only when the base mesh changes:  python tools/build_lipline.py"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import build_skin_fields as fields  # noqa: E402

REACH = 6  # vertices on each side of the border


def main():
    b = fields.b
    path, inside = fields.lip_border()
    F, path = b.F, [int(v) for v in path]
    near = {}
    for q in F:
        for i in range(4):
            p, c = int(q[i]), int(q[(i + 1) % 4])
            near.setdefault(p, set()).add(c)
            near.setdefault(c, set()).add(p)
    quads, at = [set(map(int, q)) for q in F], {}
    for i, q in enumerate(F):
        for v in q:
            at.setdefault(int(v), []).append(i)
    inner = set(F[inside].ravel().tolist()) - set(path)

    def walk(p, c):
        out = [p, c]
        while len(out) <= REACH:
            p, c = out[-2:]
            side = set(x for i in at[c] if p in quads[i] for x in quads[i])
            on = [x for x in near[c] if x not in side]
            if len(on) != 1:  # an irregular point of the mesh: stay there
                on = [c]
            out.append(on[0])
        return out[1:]

    X = b.V.astype(float)
    half, corner = np.abs(X[path, 0]).max(), X[path[int(np.argmax(X[path, 0]))], 1]
    cols, u, up = [], [], []
    for v in path:
        o = [x for x in near[v] if x not in path]
        i, e = [x for x in o if x in inner], [x for x in o if x not in inner]
        if len(i) == len(e) == 1:
            cols.append(walk(v, e[0])[::-1] + [v] + walk(v, i[0]))
            u.append(X[v, 0] / half)
            up.append(X[v, 1] > corner)
    np.savez(ROOT / "data" / "skin" / "lipline.npz", col=np.array(cols, np.int32), u=np.array(u, np.float32), up=np.array(up))
    print(len(cols), "columns of", len(path), "border points")


if __name__ == "__main__":
    main()
