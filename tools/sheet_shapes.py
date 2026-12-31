"""Contact sheets of every geometric slider at its two extremes. Usage: sheet_shapes.py outdir [id-prefix ...]"""
import pathlib, sys, time
import numpy as np, scipy.sparse as sp
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from hm import model, softrender as sr
from hm.shape_defs import SLIDERS

b = model.base(); z = np.load(b.dir / "shapes.npz"); M = sp.csc_matrix((z["data"], z["indices"], z["indptr"]), shape=(b.nv * 3, len(z["joints"])))
mac = np.load(b.dir / "macros.npz"); S = b.semantic
keep = np.isin(b.part, [b.part_names.index(p) for p in ("head", "body", "mouth", "teeth", "gums", "tongue", "eye_l", "eye_r")])
F = b.F[keep]; part = b.part[keep]
col = np.array([(.47, .30, .235)] * 2 + [(.35, .08, .08), (.8, .76, .66), (.55, .2, .2), (.55, .22, .22)] + [(.75, .73, .7)] * 4)
fc = col[part]
g = lambda n: b.group(n)[F].all(1)
fc[g("irises")] = (.12, .2, .26); fc[g("pupils")] = (.01, .01, .01)
VIEW = {"head": "front"}
SIDE = {"face.profile", "forehead.slope", "forehead.bulge", "brow_ridge.size", "glabella.depth", "eyes.depth", "nose.projection", "nose.bridge_height", "nose.bridge_curve", "nose.root", "nose.tip_height",
        "nose.tip_projection", "nose.length", "nose.size", "nose.septum", "mouth.protrusion", "lips.upper_projection", "lips.lower_projection", "jaw.projection", "chin.projection", "chin.double", "head.depth", "head.crown",
        "neck.adams_apple", "ears.size", "ears.position", "ears.tilt", "ears.lobe", "ears.top_width", "ears.height", "chest.depth", "chest.pecs", "chest.bust", "chest.bust_height", "back.arch", "back.hunch", "waist.depth",
        "belly.size", "belly.sag", "belly.pregnant", "glutes.size", "glutes.height", "legs.calf_muscle", "neck.trapezius_"}
TQ = {"face.gaunt", "face.fullness", "cheekbones.prominence", "cheeks.fullness", "cheeks.hollow", "cheeks.apple", "cheeks.smile_line", "cheeks.jowls", "jaw.angle", "jaw.height", "jaw.definition", "nose.broken", "under_eyes.bags",
      "under_eyes.trough", "eyelids.hood", "ears.pointed", "ears.elf_length", "philtrum.depth", "lips.fullness", "lips.edge", "chin.crease", "teeth.projection"}
def base_shape(sex):
    h = S["means"][sex].mean(0); r = np.random.default_rng(5 + sex)
    h = h + (S["within_vecs"][:, :60] @ (r.standard_normal(60) * np.sqrt(S["within_vals"][:60]))) * .9
    return h, mac["dV"][sex, 2 if sex else 1, 2].astype(np.float32), mac["dJ"][sex, 2 if sex else 1, 2]
def main():
    out = pathlib.Path(sys.argv[1]); pre = tuple(sys.argv[2:]); t0 = time.time(); groups = {}
    for i, s in enumerate(SLIDERS):
        if pre and not s["id"].startswith(pre): continue
        head = s["space"] == "head" or s["id"].startswith("neck."); sex = (i % 2)
        h, dV, dJ = base_shape(sex); cells = []
        for v in (-1, 0, 1):
            if v < 0 and s["min"] == 0: v = .5
            c = z["plus"][i] if v >= 0 or z["minus"][i] < 0 else z["minus"][i]; k = v if (v >= 0 or z["minus"][i] < 0) else -v
            D = dV + (M[:, c].toarray().reshape(-1, 3) * k).astype(np.float32); extra = 0
            if s["id"].startswith("teeth."): extra = model.expression_delta({"jawOpen": .3, "mouthUpperUpLeft": .8, "mouthUpperUpRight": .8, "mouthLowerDownLeft": .6, "mouthLowerDownRight": .6})
            sh = model.evaluate(None, h, None, D + extra, dJ + z["joints"][c] * k)
            view = "side" if s["id"] in SIDE else "three_quarter" if s["id"] in TQ else "back" if s["id"].startswith("back.lats") else "front"
            if head:
                e = 0.5 * (sh.eye["l"][0] + sh.eye["r"][0]); hh, cen = .30, e + [0, -.02, -.02]
                if s["id"].startswith(("eye", "under_eyes")): hh, cen = .085, e + [0.012, -.004, 0]
                if s["id"].startswith(("nose", "lips", "mouth", "philtrum", "teeth")): hh, cen = .135, e + [0, -.052, 0]
                if s["id"].startswith("neck"): hh, cen = .46, e + [0, -.13, -.02]
                im = sr.head_view(sh.V, F, view, (190, 210), center=cen, height=hh, face_color=fc)
            else:
                G, Dm = model.pose_transforms(sh.J, model.POSES["relaxed"]); P = model.skin(sh.V, Dm); im = sr.body_view(P, F, view, (150, 330), face_color=fc)
            cells.append(sr.label(im, f"{v:+g}", (6, im.shape[0] - 8), .36))
        t = np.concatenate(cells, 1); sr.label(t, s["id"], (6, 14), .42); groups.setdefault("head" if head else "body", []).append(t)
    for n, ims in groups.items():
        per = 24 if n == "head" else 12
        for k in range(0, len(ims), per): sr.save(out / f"{n}_{k//per}.png", sr.sheet(ims[k:k + per], 4 if n == "head" else 4))
    print({k: len(v) for k, v in groups.items()}, round(time.time() - t0, 1), "s")
main()
