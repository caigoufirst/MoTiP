"""Column access adapter for the frozen independent deduplication replay.

The matching priority, mutable component ownership, same-tile conflicts and
representative rule are the original v16_3p.verification.replay_dedup steps.
Only repeated pandas row/subframe construction is replaced by access to the
same source columns. Geometry and candidates must still come from the
independent verifier, never from the production deduplication result.
"""
import numpy as np


def replay_dedup(raw, rows, polygons):
    """Return the original ordered mapping/rejected/joined with column reads."""
    ids = raw.raw_id.astype(str).tolist()
    # Separate read-only views do not change the frame or coerce scalar values.
    # Keep float(...) at the original point of representative comparison.
    tiles = raw.tile_id.to_numpy(copy=False).view()
    probabilities = raw.type_prob.to_numpy(copy=False).view()
    tiles.flags.writeable = False
    probabilities.flags.writeable = False
    groups = {i: {i} for i in range(len(raw))}
    owner = np.arange(len(raw))
    matches = [r for r in rows if r[4] or r[5]]
    matches.sort(key=lambda r: (not (r[4] and r[5]), not r[5],
                               -r[3], r[2], ids[r[0]], ids[r[1]]))
    rejected, joined = [], []
    for a, b, *_ in matches:
        ga, gb = int(owner[a]), int(owner[b])
        if ga == gb:
            continue
        ta = set(tiles[list(groups[ga])])
        tb = set(tiles[list(groups[gb])])
        if ta & tb:
            rejected.append((ids[a], ids[b]))
            continue
        combined = groups.pop(ga) | groups.pop(gb)
        root = min(combined)
        groups[root] = combined
        owner[list(combined)] = root
        joined.append((ids[a], ids[b]))
    mapping = {}
    for members in groups.values():
        representative = min(members, key=lambda i: (
            -float(probabilities[i]), -float(polygons[i].area), ids[i]))
        for i in members:
            mapping[ids[i]] = ids[representative]
    return mapping, rejected, joined
