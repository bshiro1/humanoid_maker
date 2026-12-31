"""The sewing room: turns garment recipes into items of the wardrobe. See docs/SEWING.md."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
