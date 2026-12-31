# Interface for AIs: state of the work

Files: hm/registry.py (controls, resolve, search), hm/words.py (plain-word aliases and macros), hm/api.py (create change describe find control picture export ...),
hm/cli.py + hm/__main__.py (python -m hm ...), hm/mcp.py (MCP server, stdio, standard library), humanoid.bat, humanoid.sh, README.md, AGENTS.md,
docs/AI_GUIDE.md, examples/*.json, .mcp.json.example, tests/test_api.py test_words.py test_mcp.py

Rules that others rely on: the signatures in hm/api.py never change; hm.people, hm.studio, hm.motion are imported inside functions, with a plain error when missing.

How it is built
* api.py is the one door: the command line, the MCP server and the studio call nothing else. A new ability comes there first, then a line in cli.py, a field in mcp.py, a sentence in docs/AI_GUIDE.md (at most 250 lines: an AI reads all of it) and a test.
* registry.py: every control with label, range, group, words; `resolve(spec)` makes numbers of them. words.py and its neighbours turn sentences into controls (docs/notes/words.md).
* quick.py draws on the processor from a tier 2-5 scene, 0.4-2 s at 700 x 875 once compiled (first picture after a change of the file: 25-40 s of compiling). Same cameras and lights as Blender; tier 1 pictures come from Blender (hm/blender).
* mcp.py is the MCP server over standard input and output, only the standard library. Its answers carry small pictures, plain notes ("Nothing says where ...") and the next step. Nothing is written to standard output but the protocol.

Pictures for the game itself (24 December)
* `transparent=True` in `api.picture` and `api.film`: no background, a PNG with a real edge. quick.py `_cut_out` takes the colour at the edge from the nearest covered pixels, or a dark outline would show on a light background. Blender uses its own transparent film.
* Several views, or the moments of a clip, land in cells of the same size (`api.cells`), the answer tells `cell`, `columns`, `rows`, `frames`. The camera of a film stands still for the whole clip, so nobody jumps from cell to cell.
* In the MCP server the picture file is transparent, the small picture an AI sees stands on grey (`small_jpeg`).

How to test: .venv/Scripts/python.exe tests/test_words.py (and test_api, test_mcp, test_requests, test_hear); python -m hm doctor
