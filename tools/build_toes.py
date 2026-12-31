"""The toes are built together with the nails: see tools/build_nails.py."""
import runpy
import pathlib

if __name__ == "__main__":
    runpy.run_path(str(pathlib.Path(__file__).with_name("build_nails.py")), run_name="__main__")
