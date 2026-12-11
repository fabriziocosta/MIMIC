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
