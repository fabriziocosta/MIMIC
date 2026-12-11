"""Exact mixed-type nearest-neighbour distances on decoded feature rows."""

from numbers import Real
import operator

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


class MixedRecordDistance:
    """Training-standardized Euclidean RMS plus categorical mismatch fraction."""

    def __init__(self, original, numeric_columns, discrete_columns, numeric_weight=0.5):
        if (isinstance(numeric_weight, (bool, np.bool_)) or not isinstance(numeric_weight, Real)
                or not 0 <= numeric_weight <= 1):
            raise ValueError("distance_numeric_weight must be between 0 and 1")
        self.numeric = list(numeric_columns)
        self.discrete = list(discrete_columns)
        if not self.numeric and not self.discrete:
            raise ValueError("Distance filtering requires at least one modeled column")
        self.weight = float(numeric_weight) if self.numeric and self.discrete else float(bool(self.numeric))
        original_numeric = self._numeric(original)
        if self.numeric:
            self.medians = np.nanmedian(original_numeric, axis=0)
            self.medians = np.where(np.isfinite(self.medians), self.medians, 0.0)
            filled = np.where(np.isnan(original_numeric), self.medians, original_numeric)
            self.center = filled.mean(axis=0)
            scale = filled.std(axis=0)
            self.scale = np.where(scale > 0, scale, 1.0)
        self.levels = [pd.Index(original[c].dropna().unique()) for c in self.discrete]
        self.reference = self._encode(original)

    def _numeric(self, frame):
        values = frame[self.numeric].to_numpy(dtype=np.float64, na_value=np.nan)
        if np.isinf(values).any():
            raise ValueError("Distance filtering requires finite numeric values or missing values")
        return values

    def _encode(self, frame):
        numeric = self._numeric(frame)
        if self.numeric:
            filled = np.where(np.isnan(numeric), self.medians, numeric)
            numeric = (filled - self.center) / self.scale
        discrete = np.empty((len(frame), len(self.discrete)), dtype=np.float64)
        for i, (column, levels) in enumerate(zip(self.discrete, self.levels)):
            values = frame[column]
            codes = levels.get_indexer(values)
            # Unseen values and missing values are both distinct from known levels,
            # but they must not accidentally compare equal to each other.
            discrete[:, i] = np.where(values.isna(), -2, codes)
        return numeric, discrete

    def _distance(self, q, r):
        if self.weight:
            d = cdist(q[0], r[0], "euclidean") * (self.weight / np.sqrt(len(self.numeric)))
        else:
            d = np.zeros((len(q[0]), len(r[0])), dtype=np.float64)
        if self.weight < 1:
            # Hamming equals Manhattan on per-column one-hot vectors, divided
            # by twice the number of categorical columns.
            d += (1 - self.weight) * cdist(q[1], r[1], "hamming")
        return d

    def nearest(self, frame, *, query_block_size=128, reference_block_size=2048):
        encoded = self._encode(frame)
        distances = np.full(len(frame), np.inf)
        for q0 in range(0, len(frame), query_block_size):
            q1 = min(q0 + query_block_size, len(frame))
            q = tuple(x[q0:q1] for x in encoded)
            nearest = distances[q0:q1]
            for r0 in range(0, len(self.reference[0]), reference_block_size):
                r = tuple(x[r0:r0+reference_block_size] for x in self.reference)
                np.minimum(nearest, self._distance(q, r).min(axis=1), out=nearest)
        return distances

    def kth_distance_floor(self, k, *, query_block_size=128, reference_block_size=2048):
        """Mean distance to each original row's kth other original, exactly."""
        n = len(self.reference[0])
        try:
            if isinstance(k, (bool, np.bool_)):
                raise TypeError
            k = operator.index(k)
        except TypeError as exc:
            raise ValueError("min_distance_k must be an integer from 1 to n_training - 1") from exc
        if not 1 <= k < n:
            raise ValueError("min_distance_k must be an integer from 1 to n_training - 1")
        kth = np.empty(n)
        for q0 in range(0, n, query_block_size):
            q1 = min(q0 + query_block_size, n)
            q = tuple(x[q0:q1] for x in self.reference)
            smallest = np.full((q1-q0, k), np.inf)
            for r0 in range(0, n, reference_block_size):
                r1 = min(r0 + reference_block_size, n)
                r = tuple(x[r0:r1] for x in self.reference)
                dist = self._distance(q, r)
                overlap = np.arange(max(q0, r0), min(q1, r1))
                dist[overlap-q0, overlap-r0] = np.inf
                candidates = np.concatenate((smallest, dist), axis=1)
                smallest = np.partition(candidates, k-1, axis=1)[:, :k]
            kth[q0:q1] = smallest.max(axis=1)
        floor = float(kth.mean())
        if not np.isfinite(floor) or floor <= 0:
            raise ValueError("The calibrated distance floor is not positive; choose a larger K or a positive explicit floor")
        return floor
