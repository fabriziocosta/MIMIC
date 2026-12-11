import numpy as np
import pandas as pd
import pytest

from mimic import GenerationPolicy, MIMIC, mimic_data
from mimic.cli import main
from mimic.distances import MixedRecordDistance


def test_exact_mixed_calibration_and_nearest_matches_dense_definition():
    originals = pd.DataFrame({"x": [-1., 0., 1., 4.], "c": ["a", "a", "b", "b"]})
    metric = MixedRecordDistance(originals, ["x"], ["c"])
    z = originals.x.to_numpy() / originals.x.to_numpy().std()
    c = originals.c.to_numpy()
    dense = .5 * np.abs(z[:, None] - z) + .5 * (c[:, None] != c)
    np.fill_diagonal(dense, np.inf)
    for k in (1, 2, 3):
        assert metric.kth_distance_floor(k, query_block_size=2, reference_block_size=2) == pytest.approx(
            np.sort(dense, axis=1)[:, k-1].mean()
        )
    queries = pd.DataFrame({"x": [0., 0., 4., 2.], "c": ["a", "new", "b", "a"]})
    q = queries.x.to_numpy() / originals.x.to_numpy().std()
    expected = (.5 * np.abs(q[:, None]-z) + .5*(queries.c.to_numpy()[:, None]!=c)).min(axis=1)
    np.testing.assert_allclose(metric.nearest(queries, query_block_size=2, reference_block_size=2), expected)
    for k in (0, 4, True, 1.0):
        with pytest.raises(ValueError, match="min_distance_k"):
            metric.kth_distance_floor(k)


def test_missing_and_unseen_categories_are_distinct_and_zero_calibration_is_explicit():
    original = pd.DataFrame({"c": [None, "a", "a"]})
    metric = MixedRecordDistance(original, [], ["c"], numeric_weight=1)
    assert metric.nearest(pd.DataFrame({"c": [None, "unseen"]})).tolist() == [0., 1.]
    repeated = MixedRecordDistance(pd.DataFrame({"x": [1., 1., 1.]}), ["x"], [])
    with pytest.raises(ValueError, match="floor is not positive"):
        repeated.kth_distance_floor(1)


@pytest.fixture
def mixed_model():
    rng = np.random.default_rng(44)
    x = rng.normal(size=40)
    training = pd.DataFrame({"x": x, "y": x*x + rng.normal(0, .2, 40), "c": ["a", "b"] * 20})
    return MIMIC(
        columns={"regression": ["x", "y"], "classification": ["c"]},
        mode="identity", policy=GenerationPolicy(method="displacement"),
        random_state=42, show_progress=False,
    ).fit(training)


def test_joint_filters_share_refill_and_count_overlapping_failures(mixed_model, monkeypatch):
    monkeypatch.setattr("mimic.mimic.ancestor_ranks", lambda *_: next(rank_batches))
    # First draw retains only row 2, so the retry draws three new candidates.
    rank_batches = iter([np.array([1, 1, 3, 3]), np.array([3, 3, 3])])
    distance_batches = iter([np.array([.1, .7, .7, .0]), np.array([.5, .8, .9])])
    monkeypatch.setattr(MixedRecordDistance, "nearest", lambda *_: next(distance_batches))
    output, trace, report = mixed_model.sample(
        4, exclude_ancestor_top_k=2, min_neighbor_distance=.5, ancestor_max_retries=1,
        return_trace=True, return_identifiability=True,
    )
    assert len(output) == 4
    summary = report.iloc[-1]
    assert summary.n_candidates == 7 and summary.n_rejected == 3 and summary.n_retry_rounds == 1
    assert summary.n_rejected_by_distance == 2 and summary.n_rejected_by_ancestor == 2
    assert summary.distance_floor == summary.closest_original_distance_min == .5
    assert trace.final_filters_accepted.tolist() == [False, False, True, False, True, True, True]
    assert trace.loc[trace.final_filters_accepted, "output_index"].tolist() == [0, 1, 2, 3]


def test_distance_floor_applies_to_final_rows_and_cli(mixed_model, tmp_path):
    result, report = mixed_model.sample(12, n_iterations=3, min_distance_k=1,
                                         return_identifiability=True, ancestor_max_retries=80)
    metric = MixedRecordDistance(mixed_model.train_X_, ["x","y"], ["c"])
    assert len(result) == 12
    assert np.all(metric.nearest(result) >= metric.kth_distance_floor(1))
    assert report.iloc[-1].n_generated_total == report.iloc[-1].n_candidates + 24
    assert report.iloc[-1].closest_original_distance_min == pytest.approx(metric.nearest(result).min())
    with pytest.raises(ValueError, match="not both"):
        mixed_model.sample(4, min_distance_k=1, min_neighbor_distance=.2)
    with pytest.raises(ValueError, match="positive and finite"):
        mixed_model.sample(4, min_neighbor_distance=float("nan"))
    with pytest.raises(ValueError, match="numeric_weight"):
        mixed_model.sample(4, min_neighbor_distance=.2, distance_numeric_weight=1.1)
    with pytest.raises(ValueError, match="Distance filter kept 0 of 4.*4 final candidates"):
        mixed_model.sample(4, min_neighbor_distance=1e4, ancestor_max_retries=0)

    table, output, csv, artefact = [tmp_path / f for f in ["input.csv", "out.csv", "ranks.csv", "model.joblib"]]
    mixed_model.train_X_.to_csv(table, index=False)
    mixed_model.save(artefact)
    assert main([str(table), "-o", str(output), "--load-model", str(artefact),
                 "--min-neighbor-distance", ".05", "--distance-numeric-weight", ".75",
                 "--identifiability-report", str(csv), "--ancestor-max-retries", "80"]) == 0
    expected = mimic_data(mixed_model.train_X_, load_model=artefact, min_neighbor_distance=.05,
                          distance_numeric_weight=.75, ancestor_max_retries=80)
    pd.testing.assert_frame_equal(pd.read_csv(output), expected, check_dtype=False)
    assert pd.read_csv(csv).iloc[-1].closest_original_distance_min >= .05
