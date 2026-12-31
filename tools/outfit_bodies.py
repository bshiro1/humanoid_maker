"""Saves the reference bodies garments are cut on (data/outfit/bodies.npz). Run once: garments depend on these exact shapes."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hm.character import Character  # noqa: E402
from hm.outfit import library  # noqa: E402

f = library.DATA / "bodies.npz"
if f.exists() and "--force" not in sys.argv:
    sys.exit(f"{f} exists; garments were made on it. Use --force only before rebuilding all of them.")
quiet = {"identity.distinct": 0, "identity.asymmetry": 0, "identity.age": 26, "identity.european": 1, "identity.african": 1, "identity.asian": 1, "identity.middle_eastern": 1}
out = {k: Character({"params": quiet | p}).shape.V.astype(np.float32) for k, p in {
    "female": {"identity.sex": 0, "body.height": 168, "body.bmi": 21.0}, "male": {"identity.sex": 1, "body.height": 180, "body.bmi": 23.5, "body.muscle": .15}}.items()}
f.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(f, **out)
print({k: (v.shape, float(v[:, 1].max())) for k, v in out.items()})
