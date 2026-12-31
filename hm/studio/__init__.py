"""The studio: a local page with every control, a live 3D view, film pictures and exports. Start it with `python -m hm studio`.

live.py     the warm character: what follows a slider at once, and what a worker makes again behind it
server.py   the web server (standard library, this computer only, needs the token in the link)
job.py      film pictures and exports in a process of their own
lights.py   surroundings and lamps for the page        regions.py   which controls belong to which place on the body
web/        the page: plain ES modules and three.js (MIT, web/vendor)"""


def main(argv=None):
    from .server import main as run

    return run(argv)
