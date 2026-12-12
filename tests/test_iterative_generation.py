"""Regression coverage for repeatedly sampling from a fixed MIMIC model."""
import numpy as np
import pandas as pd
import pytest

from mimic import MIMIC, mimic_data
from mimic.cli import main


@pytest.fixture
def model():
    x = np.linspace(0.0, 2.0, 16)
    frame = pd.DataFrame({"x": x, "y": x**2, "group": ["a", "b"] * 8})
    frame.index = [f"original-{i}" for i in range(len(frame))]
    roles = {"regression": ["x", "y"], "classification": ["group"]}
    return MIMIC(mode="identity", columns=roles, random_state=42).fit(frame)


@pytest.mark.parametrize("include_original", [False, True])
def test_iterative_pool_does_not_accumulate(model, include_original, monkeypatch):
    counts = []
    original_fit_neighbours = MIMIC._fit_neighbours

    def track_index(self, embeddings):
        counts.append(len(embeddings))
        return original_fit_neighbours(self, embeddings)

    monkeypatch.setattr(MIMIC, "_fit_neighbours", track_index)
    original_frame = model.train_X_.copy()
    original_index = model.neighbour_index_
    legacy = model.sample(5, condition={"group": "a"})
    once, once_trace = model.sample(5, condition={"group": "a"}, return_trace=True,
                                    n_iterations=1, include_original=include_original)
    pd.testing.assert_frame_equal(once, legacy)
    assert "generation_iteration" not in once_trace

    kwargs = dict(n_iterations=4, include_original=include_original,
                  return_trace=True, condition={"group": "a"})
    result, trace = model.sample(5, **kwargs)
    expected_pool = 5 + (len(original_frame) if include_original else 0)
    assert counts == [expected_pool] * 3
    assert len(result) == 5
    assert result.group.eq("a").all()
    assert trace.groupby("generation_iteration").size().to_dict() == {1: 5, 2: 5, 3: 5, 4: 5}
    assert trace.groupby("generation_iteration").source_pool_size.first().tolist() == [
        len(original_frame), expected_pool, expected_pool, expected_pool,
    ]
    for generation, row in zip(trace.generation_iteration, trace.anchor_index):
        if isinstance(row, tuple):
            assert row[:2] == ("synthetic", generation - 1)
        else:
            assert generation == 1 or include_original
            assert row in original_frame.index
    repeated, repeated_trace = model.sample(5, **kwargs)
    pd.testing.assert_frame_equal(result, repeated)
    pd.testing.assert_frame_equal(trace, repeated_trace)
    pd.testing.assert_frame_equal(model.train_X_, original_frame)
    assert model.neighbour_index_ is original_index


def test_iteration_keeps_original_privacy_reference(model, monkeypatch):
    seen = []

    def accept(self, embedding, source_positions, config):
        seen.append((self, set(source_positions)))
        return True, {}

    monkeypatch.setattr(MIMIC, "_candidate_passes_privacy_filter", accept)
    model.sample(5, n_iterations=3, privacy_filter=True)
    assert len(seen) == 15
    assert all(reference is model for reference, _ in seen)
    assert all(sources for _, sources in seen[:5])
    assert all(not sources for _, sources in seen[5:])


def test_iterative_empty_singleton_and_validation(model):
    empty, trace = model.sample(0, n_iterations=3, return_trace=True)
    assert empty.empty and trace.empty
    assert len(model.sample(1, n_iterations=3)) == 1
    for bad in (True, 0, -1, 2.0):
        with pytest.raises(ValueError, match="n_iterations"):
            model.sample(5, n_iterations=bad)
    with pytest.raises(ValueError, match="include_original"):
        model.sample(5, include_original="yes")


def test_iterative_convenience_function_and_cli(model, tmp_path):
    frame = model.train_X_
    model_path = tmp_path / "fitted.joblib"
    model.save(model_path)
    actual = mimic_data(frame, n_samples=5, load_model=model_path,
                        n_iterations=3, include_original=True)
    pd.testing.assert_frame_equal(actual, model.sample(5, n_iterations=3, include_original=True))

    source, output = tmp_path / "input.csv", tmp_path / "output.csv"
    frame.to_csv(source, index=False)
    assert main([str(source), "-o", str(output), "--load-model", str(model_path),
                 "--n-iterations", "3", "--include-original"]) == 0
    expected = model.sample(len(frame), n_iterations=3, include_original=True)
    pd.testing.assert_frame_equal(pd.read_csv(output), expected, check_dtype=False)


@pytest.mark.parametrize("include_original", [False, True])
@pytest.mark.parametrize("method", ["smote", "displacement"])
def test_ancestor_lineage_and_report_recover_from_decoded_rows(model, include_original, method):
    # Deliberately duplicate display labels: ancestry must use row positions.
    model.train_index_ = pd.Index(["same"] * len(model.train_X_))
    model.train_X_.index = model.train_index_
    model.policy_.method = method
    original = np.asarray(model.train_embeddings_)
    n = len(original)
    kwargs = dict(include_original=include_original, return_trace=True, return_identifiability=True)
    final, trace, report = model.sample(12, n_iterations=3, **kwargs)
    assert report.generation_iteration.tolist() == [1, 2, 3]
    assert report.n_samples.tolist() == [12, 12, 12]
    assert (trace.ancestor_index == "same").all()
    lineage = np.arange(n)
    for iteration, phase in trace.groupby("generation_iteration"):
        anchors = phase.anchor_position.to_numpy(dtype=int)
        ancestors = lineage[anchors]
        np.testing.assert_array_equal(phase.ancestor_position.astype(int), ancestors)
        batch = final if iteration == 3 else model.sample(
            12, n_iterations=iteration, include_original=include_original,
        )
        distance = np.linalg.norm(model.transform(batch)[:, None, :] - original, axis=2)
        ancestor_dist = distance[np.arange(len(ancestors)), ancestors]
        expected = 1 + ((distance < ancestor_dist[:, None]) &
                        ~np.isclose(distance, ancestor_dist[:, None], rtol=1e-12, atol=0)).sum(axis=1)
        np.testing.assert_array_equal(phase.ancestor_rank.astype(int), expected)
        assert report.iloc[iteration - 1].mean_ancestor_rank == pytest.approx(expected.mean())
        assert report.iloc[iteration - 1].ancestor_nearest_pct == pytest.approx(100 * (expected == 1).mean())
        lineage = np.r_[np.arange(n), ancestors] if include_original else ancestors


def test_exact_ancestor_rank_counts_ties_and_all_reference_blocks():
    from mimic.identifiability import ancestor_ranks

    original = np.array([[0.0], [2.0], [2.0], [5.0], [100.0]])
    rows = np.array([[2.0], [1.0], [2.0], [0.0]])
    np.testing.assert_array_equal(
        ancestor_ranks(rows, original, [2, 0, 0, 4], query_block_size=2, reference_block_size=2),
        [1, 1, 3, 5],
    )


def test_report_only_cli_and_empty_result(model, tmp_path):
    source, output, report_path = [tmp_path / name for name in ("input.csv", "output.csv", "ranks.csv")]
    model_path = tmp_path / "model.joblib"
    model.train_X_.to_csv(source, index=False)
    model.save(model_path)
    args = [str(source), "-o", str(output), "--load-model", str(model_path), "--n-iterations", "2"]
    assert main(args + ["--identifiability-report", str(report_path)]) == 0
    expected, report = model.sample(len(model.train_X_), n_iterations=2, return_identifiability=True)
    pd.testing.assert_frame_equal(pd.read_csv(report_path), report, check_dtype=False)
    pd.testing.assert_frame_equal(pd.read_csv(output), expected, check_dtype=False)
    assert "ancestor_index" not in pd.read_csv(report_path)
    with pytest.raises(SystemExit):
        main(args + ["--identifiability-report", str(output)])
    empty, empty_report = model.sample(0, return_identifiability=True, n_iterations=3)
    assert empty.empty and empty_report.empty
    assert list(empty_report) == list(report)


@pytest.mark.parametrize("n_iterations", [1, 3])
@pytest.mark.parametrize("include_original", [False, True])
def test_filter_refills_only_the_final_batch(model, n_iterations, include_original, monkeypatch):
    opts = dict(n_iterations=n_iterations, include_original=include_original,
                return_trace=True, return_identifiability=True, condition={"group": "a"})
    calls, draw_sizes = [], []
    original_draw = MIMIC._sample_once

    def draw(self, size, condition, return_trace, privacy_filter):
        draw_sizes.append((size, self.random_state, self.train_index_.copy()))
        return original_draw(self, size, condition, return_trace, privacy_filter)

    def rank(query, reference, ancestors):
        assert reference is model.train_embeddings_
        calls.append(len(query))
        if len(calls) < n_iterations:
            return np.ones(len(query), dtype=int)
        if len(calls) == n_iterations:
            # K=2 rejects ranks one and two, including the cutoff itself.
            return np.r_[np.ones(4, dtype=int), np.full(3, 2), np.full(5, 3)]
        return np.full(len(query), 3)

    monkeypatch.setattr(MIMIC, "_sample_once", draw)
    monkeypatch.setattr("mimic.mimic.ancestor_ranks", rank)
    got, trace, report = model.sample(12, **opts, exclude_ancestor_top_k=2, ancestor_max_retries=1)
    final = trace[trace.generation_iteration.eq(n_iterations)] if n_iterations > 1 else trace
    assert len(got) == 12 and got.group.eq("a").all()
    assert calls == [12] * n_iterations + [7]
    assert [size for size, _, _ in draw_sizes] == calls
    assert draw_sizes[-2][1] != draw_sizes[-1][1]
    assert draw_sizes[-2][2].equals(draw_sizes[-1][2])
    assert model.random_state == 42
    assert len(final) == 19 and final.sample_index.nunique() == 19
    assert final.ancestor_filter_retry.tolist() == [0] * 12 + [1] * 7
    assert final.ancestor_filter_accepted.tolist() == [False] * 7 + [True] * 12
    assert final.loc[final.ancestor_filter_accepted, "output_index"].tolist() == list(range(12))
    assert final.loc[~final.ancestor_filter_accepted, "output_index"].isna().all()
    last = report.iloc[-1]
    assert last.n_candidates == 19 and last.n_rejected == 7 and last.n_retry_rounds == 1
    assert last.n_samples == 12 and last.n_generated_total == 12 * (n_iterations - 1) + 19
    assert last.mean_ancestor_rank == 3 and last.ancestor_nearest_pct == 0
    if n_iterations > 1:
        assert trace[trace.generation_iteration.lt(n_iterations)].ancestor_filter_accepted.isna().all()


def test_filter_retry_budget_exhaustion_is_explicit(model, monkeypatch):
    calls = []

    def rank(query, *args):
        calls.append(len(query))
        return np.ones(len(query), dtype=int)

    monkeypatch.setattr("mimic.mimic.ancestor_ranks", rank)
    with pytest.raises(ValueError, match="kept 0 of 4.*12 final candidates.*2 retry rounds"):
        model.sample(4, exclude_ancestor_top_k=1, ancestor_max_retries=2)
    assert calls == [4, 4, 4]
    with pytest.raises(ValueError, match="kept 0 of 4.*4 final candidates.*0 retry rounds"):
        model.sample(4, exclude_ancestor_top_k=1, ancestor_max_retries=0)
    with pytest.raises(ValueError, match="rejects every possible rank"):
        model.sample(4, exclude_ancestor_top_k=len(model.train_X_))
    for invalid in (-1, True, 2.0):
        with pytest.raises(ValueError, match="ancestor_max_retries"):
            model.sample(4, exclude_ancestor_top_k=1, ancestor_max_retries=invalid)


def test_ancestor_exclusion_accepts_none_rejects_invalid_k(model):
    pd.testing.assert_frame_equal(model.sample(5), model.sample(5, exclude_ancestor_top_k=None))
    for bad in [True, np.bool_(False), 0, -1, 1.0, "2"]:
        with pytest.raises(ValueError, match="exclude_ancestor_top_k"):
            model.sample(3, exclude_ancestor_top_k=bad)
    empty, report = model.sample(0, return_identifiability=True, exclude_ancestor_top_k=1)
    assert empty.empty and report.empty and "n_rejected" in report


def test_ancestor_filter_cli_and_wrapper(model, tmp_path):
    source, output, report_path, model_path = [
        tmp_path / name for name in ("input.csv", "output.csv", "ranks.csv", "model.joblib")
    ]
    model.train_X_.to_csv(source, index=False)
    model.save(model_path)
    args = [str(source), "-o", str(output), "--load-model", str(model_path), "--n-iterations", "2",
            "--exclude-ancestor-top-k", "1", "--ancestor-max-retries", "100",
            "--identifiability-report", str(report_path)]
    assert main(args) == 0
    expected, report = model.sample(len(model.train_X_), n_iterations=2, return_identifiability=True,
                                    exclude_ancestor_top_k=1, ancestor_max_retries=100)
    actual = mimic_data(model.train_X_, load_model=model_path, n_iterations=2,
                        exclude_ancestor_top_k=1, ancestor_max_retries=100)
    pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_frame_equal(pd.read_csv(output), expected.reset_index(drop=True), check_dtype=False)
    pd.testing.assert_frame_equal(pd.read_csv(report_path), report, check_dtype=False)
