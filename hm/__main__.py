"""python -m hm ... : the command line. See hm/cli.py"""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
