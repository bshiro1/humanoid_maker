"""Matt war leather: calms the scan "leather_worn", whose pale crackle covered every piece of armour with one even net and shone like varnish.
Reads the untouched pictures from the folder given, writes data/fabrics/leather_worn. python tools/retouch_leather.py <folder with the original albedo.jpg rough.jpg height.jpg>"""
import json, os, pathlib, sys

import cv2
import numpy as np

SRC, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(__file__).resolve().parents[1] / "data/fabrics/leather_worn"


def blur(a, s):  # the picture repeats
    p = int(4 * s)
    return cv2.GaussianBlur(cv2.copyMakeBorder(a, p, p, p, p, cv2.BORDER_WRAP), (0, 0), s)[p:-p, p:-p]


def save(name, a, q):
    ok, b = cv2.imencode(".jpg", np.uint8(np.clip(a, 0, 255) + .5), [cv2.IMWRITE_JPEG_QUALITY, q])
    t = OUT / (name + ".tmp")
    t.write_bytes(b.tobytes())
    os.replace(t, OUT / name)


a = cv2.imread(str(SRC / "albedo.jpg")).astype(np.float32)
S = a.shape[0]
wide, mid = blur(a, S / 24), blur(a, S / 170)
net = blur(np.abs(a - mid).mean(2), S / 40)
where = np.clip((net - np.percentile(net, 55)) / (np.percentile(net, 95) - np.percentile(net, 55)), 0, 1)[..., None]  # cracks only where the leather was bent often
mean = a.mean((0, 1))
save("albedo.jpg", mean + (wide - mean) * .60 + (mid - wide) * .34 + (a - mid) * (.14 + .22 * where), 90)
r = cv2.imread(str(SRC / "rough.jpg"), 0).astype(np.float32) / 255
k = cv2.resize(where[..., 0], r.shape[::-1], interpolation=cv2.INTER_AREA)
r = .78 + (r - r.mean()) * .8 + .05 * (k - k.mean())
save("rough.jpg", r * 255, 90)
h = cv2.imread(str(SRC / "height.jpg"), 0).astype(np.float32)
low, k = blur(h, h.shape[0] / 60), cv2.resize(where[..., 0], h.shape[::-1], interpolation=cv2.INTER_AREA)
save("height.jpg", h.mean() + (low - h.mean()) * .6 + (h - low) * (.26 + .22 * k), 90)
f = OUT.parent / "fabrics.json"
d = json.loads(f.read_text(encoding="utf8"))
d["leather_worn"]["rough"] = round(float(r.mean()), 3)
d["leather_worn"]["source"]["changes"] = "resized, recompressed, crackle calmed, made matt"
t = f.with_name("fabrics.json.tmp")
t.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf8")
os.replace(t, f)
