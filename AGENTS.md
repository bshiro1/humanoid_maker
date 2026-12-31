# For AIs that open this folder

Humanoid Maker makes realistic adult humans for games. You describe a person, look at pictures, fix details and export files for an engine.

**To use it**, read [docs/AI_GUIDE.md](docs/AI_GUIDE.md) (5 minutes; recipes included). Shortest way that works, from this folder:

```
./humanoid.bat make "tall old fisherman, weathered face, grey beard, navy sweater" --name Fisherman --json
./humanoid.bat look Fisherman --views portrait:20 full:20 --quick --json
./humanoid.bat make Fisherman --set nose="wider and crooked" --set age=70 --json
./humanoid.bat export Fisherman --engine unity --json
```

This form works in PowerShell and in Git Bash; in cmd leave out the `./`; on macOS and Linux it is `sh humanoid.sh ...`. With MCP there are eleven tools (`create_humanoid`, `view_humanoid`, `edit_humanoid`, `find_options` ...): see `.mcp.json.example`; `./humanoid.bat doctor` prints the block with the right paths.

**To make people while you work on a game in another folder**, copy [docs/skill/humanoid-maker](docs/skill/humanoid-maker/SKILL.md) into the skills of your agent (Claude Code: `.claude/skills/` of the game; others: paste the text into the rules or the AGENTS.md of the game) and put in the path of this folder.

**To use the result in a game** (Godot, Unity, Unreal, three.js, Roblox: import, clips, faces, speech), read [docs/ENGINES.md](docs/ENGINES.md).

**To change the program**, read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) first and the note of the module in `docs/notes/`. Run Python as `.venv/Scripts/python.exe -P` (Windows) or `.venv/bin/python -P`, with the environment variable `PYTHONPATH` set to this folder: without it `-P` answers "No module named hm" (`humanoid.bat` and `humanoid.sh` set it by themselves; the scripts in `tests` need neither). Tests are plain scripts: `.venv/Scripts/python.exe tests/test_api.py`, `tests/test_words.py`, `tests/test_mcp.py`.

Rules that always hold: every person is an adult (18 or older) and wears at least underwear; no likenesses of real people, no existing fictional characters, no brands.
