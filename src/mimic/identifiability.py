"""Anchor recovery diagnostics for decoded synthetic rows."""

import numpy as np
from scipy.spatial.distance import cdist


REPORT_COLUMNS = (
    "generation_iteration", "n_samples", "mean_ancestor_rank", "ancestor_nearest_pct",
)


def ancestor_ranks(generated, original, ancestors, *, query_block_size=128, reference_block_size=4096):
    """1 + count of original rows strictly closer than the known ancestor.

    Use exact squared Euclidean distances in the fitted space, not an
    approximate neighbor search or a top-k cutoff. Distances equal within
    floating-point roundoff share the best rank. Chunk both axes to bound
    memory even for large datasets.
    """
    generated = np.asarray(generated, dtype=np.float64)
    original = np.asarray(original, dtype=np.float64)
    ancestors = np.asarray(ancestors, dtype=np.intp)
    ranks = np.ones(len(generated), dtype=np.int64)
    eps = 8 * np.finfo(np.float64).eps * max(1, original.shape[1])
    for q0 in range(0, len(generated), query_block_size):
        q1 = q0 + query_block_size
        queries = generated[q0:q1]
        delta = queries - original[ancestors[q0:q1]]
        threshold = np.einsum("ij,ij->i", delta, delta)
        threshold *= 1 - eps
        for r0 in range(0, len(original), reference_block_size):
            reference = original[r0:r0 + reference_block_size]
            distances = cdist(queries, reference, metric="sqeuclidean")
            ranks[q0:q1] += np.count_nonzero(distances < threshold[:, None], axis=1)
    return ranks
