"""Optional revisit and user-new reranking within the base model's slots."""
import numpy as np


def rerank(base, history, *, revisit_order=None, discovery_order=None, depth=20):
    """Keep rank one and assign each remaining slot to its original visit type.

    Optional orders provide preferences for one group each. Unlisted items
    fall back to their original order. The result retains unique POI IDs.
    """
    if revisit_order is None and discovery_order is None:
        return base.copy()
    if not 1 <= depth <= len(base):
        raise ValueError('depth must be within the base ranking')
    visited = set(history)
    result = base.copy()
    anchor = base[0]
    top = base[:depth]
    for is_revisit, order in ((True, revisit_order), (False, discovery_order)):
        if order is None:
            continue
        slots = [i for i, poi in enumerate(top) if i and (poi in visited) == is_revisit]
        candidates = dict.fromkeys(poi for source in (order, base) for poi in source
                                   if poi != anchor and (poi in visited) == is_revisit)
        result[slots] = list(candidates)[:len(slots)]
    selected = set(result[:depth])
    remainder = [poi for poi in base if poi not in selected]
    result[depth:] = remainder[:len(base) - depth]
    return result
