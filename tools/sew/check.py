"""Sewn garments on several bodies, without Blender: tools/dress.py with the rule of follow.py. usage: check.py out.jpg tshirt+jeans [hoodie+jeans ...] --bodies woman,man,heavy_woman,strong_man"""
import pathlib
import runpy
import sys

T = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(T.parent), str(T)]
from sew import follow  # noqa: E402

if __name__ == "__main__":
    print("follow rule", "added here" if follow.install() else "is part of fit.py")
    runpy.run_path(str(T / "dress.py"), run_name="__main__")
