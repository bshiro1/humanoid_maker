"""Complete outfits. A look names an item for each slot and, if wanted, its style. Any single control still overrules the look.

LOOKS: id -> {"label", "tags", "for": any | female | male, "wear": {slot: item id or {"item": ..., "color": ..., "fabric": ...}}}
More looks come from data/outfit/looks/*.json (same format, one dictionary per file)."""
from __future__ import annotations

import functools
import json

from .library import DATA, catalogue

LOOKS = {
    "underwear": {"label": "Underwear only", "tags": ["base"], "wear": {}},
}


@functools.lru_cache(maxsize=1)
def table():
    out = {k: {"for": "any", "tags": []} | v for k, v in LOOKS.items()}
    have = catalogue()
    for f in sorted((DATA / "looks").glob("*.json")) if (DATA / "looks").exists() else []:
        for k, v in json.loads(f.read_text(encoding="utf8")).items():
            wear = {s: ({"item": w} if isinstance(w, str) else dict(w)) for s, w in v["wear"].items()}
            if all(w.get("item") in have for w in wear.values()):  # a look whose clothes are missing is left out
                out[k] = {"for": "any", "tags": []} | v | {"wear": wear}
    return out
