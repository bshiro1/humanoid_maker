#!/bin/sh
# Opens the studio, a page in your browser with every control and a live 3D view:   sh start_studio.sh
cd "$(dirname "$0")" || exit 1
ROOT=$(pwd)
OWN="${XDG_DATA_HOME:-$HOME/.local/share}/humanoid-maker/env"
new_enough() { "$1" -P -c "import sys; sys.exit(sys.version_info < (3, 11))" >/dev/null 2>&1; }
complete() { "$1" -P -c "import sys, importlib.util as u; sys.exit(any(u.find_spec(m) is None for m in ('numpy', 'scipy', 'numba', 'PIL', 'cv2')))" >/dev/null 2>&1; }
BARE=
for p in "$ROOT/.venv/bin/python" "$ROOT/.venv/Scripts/python.exe" "$OWN/bin/python" python3.13 python3.12 python3.11 python3 python; do
  new_enough "$p" || continue
  [ -n "$BARE" ] || BARE=$p
  complete "$p" && PYTHONPATH="$ROOT" exec "$p" -P -m hm.studio "$@"
done
if [ -z "$BARE" ]; then
  echo "Humanoid Maker needs Python 3.11 or newer, and none was found. Get it from https://www.python.org/downloads/ and start this again."
  exit 1
fi
echo "This copy came without the free Python packages it needs (numpy, scipy, numba, pillow, opencv)."
printf "Install them now, once, only for this program, into %s (about 500 MB)? [y/N] " "$OWN"
read -r a || a=n
case "$a" in y* | Y*) ;; *) exit 1 ;; esac
"$BARE" -m venv "$OWN" && "$OWN/bin/python" -m pip install --quiet --disable-pip-version-check numpy scipy numba pillow opencv-python-headless || exit 1
PYTHONPATH="$ROOT" exec "$OWN/bin/python" -P -m hm.studio "$@"
