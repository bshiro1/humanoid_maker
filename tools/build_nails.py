"""Data of the hands and feet.

    python tools/build_nails.py          writes "old" (how hands and feet waste with age) into data/base/toes.npz

data/base/toes.npz (female, male: offsets of the base vertices), data/nails/nails.npz (nail beds) and data/nails/feet.npz (real toes) were
fitted once to the hands and feet of Blender Studio's CC0 human base meshes. The scripts of that fit are in tools/nails_fit; run them from
the project folder with HM_NAILS_WORK = a working folder, in this order: crop (in Blender, writes ref.npz), fit_hand, nrr_hand, refnails,
nailfit, stage2 (hands); foot_fit, toefit, foot_mesh, foot_front, bl_unwrap (in Blender), make_data, make_feet, finish_gap, finish_webs --write.
"""
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hm import model  # noqa: E402
from hm.nails import details  # noqa: E402

if __name__ == "__main__":
    p = model.base().dir / "toes.npz"
    with np.load(p) as z:
        data = {k: z[k] for k in z.files}
    data["old"] = details.hollows().astype(np.float32)
    t = p.with_name("toes.tmp.npz")
    np.savez_compressed(t, **data)
    os.replace(t, p)
    print(p, {k: v.shape for k, v in data.items()}, f"deepest {np.abs(data['old']).max() * 1000:.2f} mm")
