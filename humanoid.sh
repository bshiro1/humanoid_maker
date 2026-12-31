#!/bin/sh
# Humanoid Maker from any folder: ./humanoid.sh make ... / look / export / find / studio / mcp / doctor
here=$0
while [ -L "$here" ]; do
  to=$(readlink "$here")
  case $to in /*) here=$to ;; *) here=$(dirname "$here")/$to ;; esac
done
root=$(CDPATH= cd -- "$(dirname -- "$here")" && pwd)
sep=:
for py in "$root/.venv/bin/python" "$root/.venv/Scripts/python.exe" python3 python; do
  if command -v "$py" >/dev/null 2>&1; then
    case $py in *.exe) sep=';'; command -v cygpath >/dev/null 2>&1 && root=$(cygpath -m "$root") ;; esac
    PYTHONPATH="$root${PYTHONPATH:+$sep$PYTHONPATH}" exec "$py" -P -m hm "$@"
  fi
done
echo "Python 3.11 or newer was not found. See README.md" >&2
exit 1
