"""Makes the cloth library (data/fabrics).

    build_fabrics.py scans <_sources folder> [id ...]    from CC0 scans (Poly Haven, ambientCG)
    build_fabrics.py made [id ...]                       from the recipes in fabric_made.py, drawn thread by thread
    build_fabrics.py heights [id ...]                    adds height.jpg to scans (from their normal map)
    build_fabrics.py extras                              creases and loose fibres that all fabrics share

Every fabric is a seamless rectangle of known size: albedo.jpg, normal.jpg (OpenGL), rough.jpg, height.jpg and, where needed, metal.jpg and
alpha.jpg, plus an entry in fabrics.json."""
import json
import pathlib
import sys
import time

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "fabrics"
INDEX = OUT / "fabrics.json"

# id: (label, scan, kind). kind sets how light behaves (hm/outfit/fabric.py KINDS)
TABLE = {
    "jersey_slub": ("Slub jersey", "cotton_jersey", "cotton"), "melange": ("Grey-flecked sweat cloth", "jogging_melange", "cotton"), "poplin": ("Shirt poplin", "stretch_poplin", "cotton"), "linen": ("Linen", "rough_linen", "linen"),
    "denim": ("Denim", "denim_fabric_04", "denim"), "denim_dark": ("Heavy denim", "denim_fabric_06", "denim"), "twill": ("Smooth twill", "terlenka", "cotton"), "stretch": ("Stretch suiting", "bi_stretch", "wool"), "herringbone": ("Herringbone wool", "poly_wool_herringbone", "wool"),
    "coat_wool": ("Coat wool", "caban", "wool"), "boucle": ("Boucle wool", "wool_boucle", "wool"), "corduroy": ("Corduroy", "ribbed_corduroy", "velvet"), "velvet": ("Velvet", "velour_velvet", "velvet"), "satin": ("Satin", "crepe_satin", "satin"),
    "georgette": ("Crepe georgette", "crepe_georgette", "silk"), "fleece": ("Polar fleece", "polar_fleece", "fleece"), "teddy": ("Teddy fur", "curly_teddy_natural", "fleece"), "terry": ("Terry towel", "terry_cloth", "fleece"), "waffle": ("Waffle pique", "waffle_pique_cotton", "cotton"),
    "suede": ("Suede", "scuba_suede", "suede"), "burlap": ("Burlap", "hessian_230", "linen"), "gingham": ("Woven gingham", "gingham_check", "cotton"), "floral_jacquard": ("Floral jacquard", "floral_jacquard", "satin"), "quatrefoil": ("Quatrefoil jacquard", "quatrefoil_jacquard_fabric", "satin"),
}
# scans from ambientCG: id: (label, scan, kind, width of the square in metres)
MORE = {
    "chainmail": ("Chainmail", "Chainmail004", "metal", .12), "carbon": ("Carbon fibre", "Fabric004", "coated", .04), "quilted_fur": ("Quilted fur", "Fabric048", "fleece", .60), "chunky_knit": ("Chunky knit", "Fabric068", "knit", .22), 
    "madras": ("Madras check", "Fabric080", "cotton", .30), "moss_knit": ("Moss stitch knit", "Fabric085", "knit", .30), "leather_croc": ("Crocodile leather", "Leather008", "leather", .30), "leather_worn": ("Worn leather", "Leather033C", "leather", .35), "leather": ("Smooth leather", "Leather034D", "leather", .25),
    "leather_grain": ("Grained leather", "Leather037", "leather", .20), "nubuck": ("Nubuck", "Leather039", "suede", .25), "steel": ("Brushed steel", "Metal009", "metal", .30), "gold": ("Gold", "Metal042A", "metal", .30), "rusty": ("Rusty painted metal", "Metal053C", "metal", .50), "rubber": ("Rubber", "Rubber004", "rubber", .20),
}
BULGE = ("puffer", "quilted_diamond", "quilted_onion", "padded_leather", "quilted_fur", "cable_knit")  # `bulge` in hm/outfit/fabric.py
one = lambda x: x if x.ndim == 2 else x[..., 1]
half = lambda x: cv2.resize(x, (x.shape[1] // 2, x.shape[0] // 2), interpolation=cv2.INTER_AREA) if x.shape[1] > 1100 else x


def write(d, name, img, quality, full=False):
    cv2.imwrite(str(d / name), img, [cv2.IMWRITE_JPEG_QUALITY, quality] + ([cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444] if full else []))


def mean_hex(albedo):
    c = ((albedo[..., ::-1] / 255.0) ** 2.2).mean((0, 1)) ** (1 / 2.2)
    return "#%02x%02x%02x" % tuple(int(x * 255 + .5) for x in c)


def integrate(slope, px, longest=None):
    """Height (metres) of a repeating surface from its slopes. slope (H, W, 2): dh/dx, dh/dy with y upwards. longest: waves longer than this are left out."""
    H, W = slope.shape[:2]
    fx, fy = np.fft.rfftfreq(W)[None] * 2 * np.pi, np.fft.fftfreq(H)[:, None] * 2 * np.pi
    p, q = np.fft.rfft2(slope[..., 0]), np.fft.rfft2(-slope[..., 1])
    k = fx * fx + fy * fy
    k[0, 0] = 1
    z = (-1j * fx * p - 1j * fy * q) / k
    z[0, 0] = 0
    if longest:
        z *= 1 - np.exp(-(np.sqrt(k) / px * longest / (2 * np.pi)) ** 4)
    return (np.fft.irfft2(z, (H, W)) * px).astype(np.float32)


def save_height(d, h):
    """height.jpg (or a 16 bit height.png where the relief becomes real shape): black to white is `relief` metres (returned)."""
    lo, hi = np.percentile(h, [.05, 99.95])
    if d.name in BULGE:
        small = cv2.resize(h, (1024, round(1024 * h.shape[0] / h.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(d / "height.png"), (np.clip((small - lo) / (hi - lo), 0, 1) * 65535 + .5).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 9])
        (d / "height.jpg").unlink(missing_ok=True)
        return round(float(hi - lo), 6)
    write(d, "height.jpg", half((np.clip((h - lo) / max(hi - lo, 1e-9), 0, 1) * 255 + .5).astype(np.uint8)), 93)
    return round(float(hi - lo), 6)


def scans(src, only, index):
    man = {m["id"]: m for m in json.loads((src / "polyhaven-textures/manifest.json").read_text(encoding="utf8"))}
    acg = {m["id"]: m for m in json.loads((src / "ambientcg/manifest.json").read_text(encoding="utf8"))}
    for k, (label, scan, kind, *size) in (TABLE | MORE).items():
        if only and k not in only:
            continue
        d = OUT / k
        d.mkdir(parents=True, exist_ok=True)
        if k in TABLE:
            m = man[scan]
            rd = lambda s: cv2.imread(str(src / "polyhaven-textures" / scan / m["maps"][s]["file"]), cv2.IMREAD_UNCHANGED)
            a, n, r, mt = rd("diff"), rd("nor_gl"), rd("rough"), None
            size = round(float(np.mean(m["dimensions_mm"])) / 1000, 5)
            who = {"title": m["name"], "author": ", ".join(m["authors"]), "licence": m["licence"], "url": m["page"], "changes": "resized, recompressed"}
        else:
            g, size = src / "ambientcg" / scan, size[0]
            rd = lambda s: cv2.imread(str(next(g.glob(f"*_{s}.jpg"))), cv2.IMREAD_UNCHANGED) if list(g.glob(f"*_{s}.jpg")) else None
            a, n, r, mt = rd("Color"), rd("NormalGL"), rd("Roughness"), rd("Metalness")
            who = {"title": scan, "author": "ambientCG (Lennart Demes)", "licence": "CC0-1.0", "url": acg[scan]["page"], "changes": "resized, recompressed"}
        write(d, "albedo.jpg", a, 88), write(d, "normal.jpg", n, 90), write(d, "rough.jpg", cv2.resize(one(r), (1024, 1024), interpolation=cv2.INTER_AREA), 88)
        index[k] = {"label": label, "kind": kind, "size": size, "color": mean_hex(a), "rough": round(float(one(r).mean()) / 255, 3), "source": who}
        if mt is not None and one(mt).max() > 60:
            write(d, "metal.jpg", cv2.resize(one(mt), (1024, 1024), interpolation=cv2.INTER_AREA), 88)
            index[k]["metal"] = round(float(one(mt).mean()) / 255, 3)
        print(k, index[k]["size"], index[k]["color"], index[k]["rough"], index[k].get("metal"), a.shape, flush=True)
        heights([k], index)


def heights(only, index):
    """Relief of the scans from their own normal maps, so that both always agree. Waves longer than 5 cm are lighting, not cloth."""
    for k in only or [*TABLE, *MORE]:
        d, f = OUT / k, index[k]
        n = cv2.imread(str(d / "normal.jpg"))[..., ::-1].astype(np.float32) / 127.5 - 1
        s = -n[..., :2] / np.maximum(n[..., 2:], .2)
        f["relief"] = save_height(d, integrate(s - s.mean((0, 1)), f["size"] / n.shape[1], .05))
        print(k, "relief %.2f mm" % (f["relief"] * 1000), flush=True)


def made(only, index):
    import fabric_made

    for k, (label, kind, color, fn) in fabric_made.MADE.items():
        if only and k not in only:
            continue
        t = time.perf_counter()
        m = fn()
        d = OUT / k
        d.mkdir(parents=True, exist_ok=True)
        srgb = lambda x: (np.where(x <= .0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-8), 1 / 2.4) - .055) * 255 + .5).clip(0, 255).astype(np.uint8)
        u8 = lambda x: (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)
        a = srgb(m["albedo"])[..., ::-1]
        write(d, "albedo.jpg", a, 88), write(d, "normal.jpg", u8(m["normal"] * .5 + .5)[..., ::-1], 91, True), write(d, "rough.jpg", half(u8(m["rough"])), 88)
        w = m["size"]
        h = w * m["rough"].shape[0] / m["rough"].shape[1]
        f = index[k] = {"label": label, "kind": kind, "size": round(float(w), 5), "color": color or mean_hex(a), "rough": round(float(m["rough"].mean()), 3), "relief": save_height(d, m["height"])}
        if abs(h / w - 1) > 1e-4:
            f["tall"] = round(float(h), 5)
        for s in ("metal", "alpha"):
            if s in m:
                write(d, s + ".jpg", half(u8(m[s])) if s == "metal" else u8(m[s]), 90)
                f[s] = round(float(m[s].mean()), 3)
        f["source"] = {"title": label, "author": "Humanoid Maker", "licence": "Apache-2.0", "url": "", "changes": "generated by tools/fabric_made.py"}
        INDEX.write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf8")  # keep what is done
        print("%-16s %4.1fs size %.4f relief %.2f mm rough %.2f %s %s" % (k, time.perf_counter() - t, f["size"], f["relief"] * 1000, f["rough"], f["color"], {s: f[s] for s in ("metal", "alpha", "tall") if s in f}), flush=True)


def extras():
    """Helpers every cloth shares: a crumpled sheet (creases) and tiny loose fibres (macro shots)."""
    from fabric_yarn import Cloth, blur, field

    n = (512, 512)
    wx, wy = field(n, 150, seed=1), field(n, 150, seed=2)
    y, x = np.mgrid[:512, :512].astype(np.float32)
    h = 0
    for k, (long, short, ang, w) in enumerate(((120, 46, 18, 1.0), (90, 40, -32, .8), (60, 26, 60, .45), (46, 17, 5, .30), (26, 11, -50, .14))):
        f = field(n, long, short, 10 + k, ang)
        f = cv2.remap(np.tile(f, (3, 3)), x + 512 + 14 * wx, y + 512 + 14 * wy, cv2.INTER_LINEAR)
        h = h - w * np.sqrt(f * f + .035) * (long * short) ** .5 / 60  # sharp crests, soft valleys
    h = blur(h.astype(np.float32), 1.2)
    lo, hi = h.min(), h.max()
    cv2.imwrite(str(OUT / "crumple.png"), ((h - lo) / (hi - lo) * 65535 + .5).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    c = Cloth(1024, .016, seed=70)
    f = c.hairs(210, (.0012, .0075), .000022, 1.6, strength=(.35, 1.0), steps=14)
    g = np.maximum(f, .6 * c.hairs(420, (.0005, .003), .000014, 1.8, strength=(.2, .8), steps=10))
    z = blur(g, 1.4)
    fit = lambda q: cv2.resize(q, (1024, 1024), interpolation=cv2.INTER_AREA)
    sx, sy = fit(np.roll(z, -1, 1) - np.roll(z, 1, 1)), fit(np.roll(z, 1, 0) - np.roll(z, -1, 0))
    k = .5 / max(np.abs(sx).max(), np.abs(sy).max())
    write(OUT, "lint.jpg", (np.dstack([fit(g), .5 + k * sy, .5 + k * sx]).clip(0, 1) * 255 + .5).astype(np.uint8), 90, True)  # red, green: slope, blue: coverage
    # finger marks, wiping streaks and specks for metal, plastic, glass and leather: red = how much duller
    n = (1024, 1024)
    y, x = np.mgrid[:1024, :1024].astype(np.float32)
    s = .35 * np.clip(field(n, 260, 5, 80, 24), 0, 3) * np.clip(field(n, 220, seed=81) - .1, 0, 1) + .30 * np.clip(field(n, 200, 3, 82, -40) - .4, 0, 3) * np.clip(field(n, 180, seed=83) - .3, 0, 1)
    s = s + .5 * np.clip(field(n, 4, seed=84) - 2.6, 0, 1)
    rng = np.random.default_rng(85)
    px = .16 / 1024
    for _ in range(26):  # ridges of a finger tip lie .45 mm apart
        cx, cy, a = rng.uniform(0, 1024), rng.uniform(0, 1024), rng.uniform(0, 6.28)
        dx, dy = ((x - cx + 512) % 1024 - 512) * px, ((y - cy + 512) % 1024 - 512) * px
        u, v = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        r = np.hypot(u / rng.uniform(.0065, .0085), v / rng.uniform(.0095, .0125))
        w = np.hypot(u * 1.25, (v - .002) * .85) + .0009 * np.sin(u * 420 + 1) + .0007 * np.sin(v * 330)
        s = np.maximum(s, np.clip((1 - r) * 4, 0, 1) * (.55 + .45 * np.sin(w / .00046 * 2 * np.pi)) * np.clip(.75 + .55 * field(n, 60, seed=int(rng.integers(1e6)))[0, 0] + .5 * np.sin(u * 300) * np.sin(v * 260), 0, 1) * rng.uniform(.35, .9))
    write(OUT, "smudge.jpg", np.repeat((np.clip(s, 0, 1) * 255 + .5).astype(np.uint8)[..., None], 3, 2), 90)


if __name__ == "__main__":
    what, args = sys.argv[1], sys.argv[2:]
    index = json.loads(INDEX.read_text(encoding="utf8")) if INDEX.exists() else {}
    if what == "scans":
        scans(pathlib.Path(args[0]), args[1:], index)
    elif what == "extras":
        extras()
    else:
        {"made": made, "heights": heights}[what](args, index)
    INDEX.write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf8")
