"""Writes data/film/agx.npz: the film look of Blender (AgX, "Medium High Contrast") as a table, so that the quick pictures (hm/quick.py) have the colours of the finished ones.
Run:  python tools/build_film_look.py [other file]      Needs Blender, takes a few seconds. Only needed again when Blender changes its look.
table: 40 x 40 x 40 x 3, 16 bit sRGB; the axes are red, green and blue in linear light: 0 and 39 steps from 2**-11 to 2**5.
AgX was designed by Troy Sobotka; the table holds what Blender's version of it answers."""
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
N, LOW, HIGH = 40, -11.0, 5.0  # stops around 1.0
INSIDE = """
import bpy, sys, numpy as np
out, N, lo, hi = sys.argv[-4], int(sys.argv[-3]), float(sys.argv[-2]), float(sys.argv[-1])
g = np.concatenate([[0.0], 2.0 ** np.linspace(lo, hi, N - 1)])
r, gg, b = np.meshgrid(g, g, g, indexing="ij")
px = np.stack([r, gg, b, np.ones_like(r)], -1).reshape(N * N, N, 4).astype(np.float32)
im = bpy.data.images.new("lut", N, N * N, alpha=False, float_buffer=True)
im.colorspace_settings.name = "Linear Rec.709"
im.pixels.foreach_set(px.ravel()); im.update()
s = bpy.context.scene
s.view_settings.view_transform, s.view_settings.look, s.view_settings.exposure, s.view_settings.gamma = "AgX", "AgX - Medium High Contrast", 0, 1
s.display_settings.display_device = "sRGB"
f = s.render.image_settings
f.file_format, f.color_mode, f.color_depth, s.render.dither_intensity = "PNG", "RGB", "16", 0
im.save_render(out, scene=s)
"""


def main():
    sys.path.insert(0, str(ROOT))
    import cv2
    from hm import render

    to = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/film/agx.npz"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "inside.py").write_text(INSIDE, encoding="utf-8")
        subprocess.run([str(render.find_blender()), "-b", "--factory-startup", "-P", str(tmp / "inside.py"), "--", str(tmp / "lut.png"), str(N), str(LOW), str(HIGH)], check=True, stdout=subprocess.DEVNULL)
        t = cv2.imread(str(tmp / "lut.png"), cv2.IMREAD_UNCHANGED)[::-1, :, ::-1]  # Blender counts rows from below, OpenCV has blue first
    table = t.reshape(N, N, N, 3).astype(np.uint16)
    to.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(to, table=table)
    print(to, table.shape, "black", table[0, 0, 0], "white", table[-1, -1, -1])


if __name__ == "__main__":
    main()
