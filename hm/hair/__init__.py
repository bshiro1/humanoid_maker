"""Hair of every kind: scalp, brows, lashes, beard, body hair and peach fuzz, as strands (tier 1) or cards (tiers 2 to 4).

    apply(ch, scene, tier, opts)     called by Character.scene
    skin_masks(ch)                   {"scalp", "brow", "beard", "brow_paint"}: arrays 0..1 per base vertex, for the skin module
    shade(ch)                        linear RGB of the hair as it looks lying on skin ({"scalp", "brow", "beard"} with shade(ch, all=True))
    envelope(ch)                     closed coarse surface around the hairstyle, for stylised solid hair

Imports are lazy, because the list of controls reads the style tables without needing the engine."""


def apply(ch, scene, tier, opts=None):
    from .build import apply as f

    f(ch, scene, int(tier), dict(opts or {}))


def skin_masks(ch):
    from .masks import skin_masks as f

    return f(ch)


def shade(ch, all=False):
    from .masks import shade as f

    return f(ch, all)


def envelope(ch, faces=600):
    from .shell import envelope as f

    return f(ch, faces)
