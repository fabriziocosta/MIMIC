"""Compare MIMIC target-specific neighborhoods with original-space baselines.

Run from the checkout: PYTHONPATH=src python experiments/latent_conditional_errors.py
Public UCI data are downloaded to a temporary directory unless --data-dir is set.
"""
from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from mimic import RandomForestPathEncoder


K = 15
REPEATS = 5
SYNTHETIC_TARGET = "measurement"


def synthetic(seed, nuisance):
    """A conditional sensor with a mode switch and independent unused channels."""
    rng = np.random.default_rng(5000 + seed)
    n = 1800
    settings = rng.uniform(-2, 2, size=(n, 3))
    mode = rng.choice(["eco", "normal", "boost"], n)
    x0, x1, x2 = settings.T
    gain = np.select([mode == "eco", mode == "boost"], [-1.3, 1.9], default=.65)
    scale = np.where(x2 > .4, 1.1, .16)
    y = 3 * np.sin(1.7 * x0) + gain * x1 + 1.5 * (x2 > .4) + rng.normal(0, scale)
    X = pd.DataFrame(settings, columns=["setting_1", "setting_2", "setting_3"])
    X["mode"] = mode
    if nuisance:
        noise = pd.DataFrame(rng.normal(size=(n, nuisance)), columns=[f"noise_{i}" for i in range(nuisance)])
        X = pd.concat([X, noise], axis=1)
    X[SYNTHETIC_TARGET] = y
    return X, SYNTHETIC_TARGET


def cached_download(directory, file, url):
    path = directory / file
    if not path.exists():
        with urlopen(url, timeout=25) as response:
            path.write_bytes(response.read())
    return path


def energy(directory):
    path = cached_download(directory, "energy.zip",
                           "https://archive.ics.uci.edu/static/public/242/energy+efficiency.zip")
    with ZipFile(path) as source:
        member = next(name for name in source.namelist() if name.endswith(".xlsx"))
        data = pd.read_excel(BytesIO(source.read(member)))
    data = data.loc[:, [f"X{i}" for i in range(1,9)] + ["Y1"]].dropna()
    for c in ("X6", "X8"):
        data[c] = data[c].astype(int).astype(str)
    return data, "Y1"


def auto_mpg(directory):
    path = cached_download(directory, "auto-mpg.data",
                           "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data")
    names = ["mpg", "cylinders", "displacement", "horsepower", "weight",
             "acceleration", "model_year", "origin", "car_name"]
    data = pd.read_csv(path, sep=r"\s+", header=None, names=names, na_values="?").drop(columns=["car_name"]).dropna()
    for c in ("cylinders", "origin"):
        data[c] = data[c].astype(int).astype(str)
    return data, "mpg"


def split_rows(n, seed):
    # Four disjoint sets: train the metric, retrieve actual donors, calibrate, then test.
    training, held = train_test_split(np.arange(n), test_size=.55, random_state=seed)
    reference, held = train_test_split(held, test_size=6/11, random_state=seed+100)
    calibration, test = train_test_split(held, test_size=2/3, random_state=seed+200)
    return training, reference, calibration, test


def preprocess(X, train):
    categories = list(X.select_dtypes(exclude="number").columns)
    numeric = [col for col in X.columns if col not in categories]
    transformer = ColumnTransformer([
        ("numeric", RobustScaler(), numeric),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories)
    ])
    value = transformer.fit(X.iloc[train]).transform(X)
    return value


def stats_from_neighborhood(referenceX, X, yref, metric):
    fitted = NearestNeighbors(n_neighbors=min(K, len(yref)), algorithm="brute", metric=metric).fit(referenceX)
    dist, idx = fitted.kneighbors(X)
    donors = yref[idx]
    center = np.median(donors, axis=1)
    scale = 1.4826 * np.median(np.abs(donors - center[:, None]), axis=1)
    return center, scale, dist[:, -1]


def shuffled_cells(y, seed):
    """Exactly preserve the test marginal. Drop pairs with tied/unchanged values."""
    order = np.random.default_rng(seed).permutation(len(y))
    donor = np.empty_like(order)
    donor[order] = np.roll(order, 1)
    corrupted = y[donor]
    changed = corrupted != y
    return corrupted, changed


def discrimination(clean_cal, clean_test, corrupt_test):
    threshold = np.quantile(clean_cal, .95)
    label = np.r_[np.zeros(len(clean_test)), np.ones(len(corrupt_test))]
    score = np.r_[clean_test, corrupt_test]
    fpr, tpr, _ = roc_curve(label, score)
    return {"auc": roc_auc_score(label, score),
            "recall_at_test_roc_5_fpr": np.interp(.05, fpr, tpr),
            "ap": average_precision_score(label, score),
            "recall_at_calibrated_5_fpr": np.mean(corrupt_test > threshold),
            "test_fpr": np.mean(clean_test > threshold)}


def imputation_audit(error_cal, error_test, risk_test):
    # Define bad as above the independently calibrated 80th percentile of error
    # for a single imputation method; only the *risk score* varies.
    bad = error_test > np.quantile(error_cal, .8)
    if not bad.any() or bad.all():
        return float("nan")
    keep = np.argsort(-risk_test)[:max(1, int(np.ceil(.2 * len(bad))))]
    return float(np.mean(bad[keep]) / np.mean(bad))


def evaluate(data, target, seed):
    X, y = data.drop(columns=target), data[target].to_numpy(float)
    train, ref, cal, test = split_rows(len(data), seed)
    x = preprocess(X, train)
    model = RandomForestPathEncoder(
        task="regression", embedding="leaf", n_estimators=64, max_depth=8,
        random_state=seed+400, n_jobs=2,
    ).fit(x[train], y[train])
    latent = model.transform(x)
    pca = PCA(n_components=.9, svd_solver="full").fit(x[train]).transform(x)
    cover = np.std(y[train])
    floor = max(cover * .05, 1e-8)
    models = {
        "Raw L1 neighbors": stats_from_neighborhood(x[ref], x, y[ref], "manhattan"),
        "Raw L2 neighbors": stats_from_neighborhood(x[ref], x, y[ref], "euclidean"),
        "PCA L2 neighbors": stats_from_neighborhood(pca[ref], pca, y[ref], "euclidean"),
        "MIMIC leaf neighbors": stats_from_neighborhood(latent[ref], latent, y[ref], "euclidean"),
    }
    conditional = []
    for name, (center, scale, _) in models.items():
        conditional.append((name, center, np.maximum(scale, floor)))
    # Same trees as the latent encoder, but use their prediction directly.
    rf = model.forest_.predict(x)
    raw_rf_error = np.abs(y[ref] - rf[ref])
    xf = RandomForestRegressor(n_estimators=64, max_depth=5, min_samples_leaf=8, n_jobs=2,
                              random_state=seed+500).fit(x[ref], raw_rf_error)
    rf_scale = np.maximum(xf.predict(x), floor)
    conditional += [("Direct forest", rf, np.ones(len(y))), ("Direct forest + learned error scale", rf, rf_scale)]
    ridge = Ridge().fit(x[train], y[train]).predict(x)
    conditional += [("Direct ridge", ridge, np.ones(len(y)))]
    constant = np.full(len(y), np.median(y[ref]))
    conditional += [("Marginal target", constant, np.ones(len(y)))]

    corruption, changed = shuffled_cells(y[test], seed+700)
    rows = []
    for name, center, scale in conditional:
        error = np.abs(y-center)
        clean_score = error/scale
        swap_score = np.abs(corruption - center[test])/scale[test]
        scores = discrimination(clean_score[cal], clean_score[test][changed], swap_score[changed])
        rows.append({"method":name, **scores, "mae":float(error[test].mean()/cover)})
    # Audit a fixed direct-forest imputer; target values never enter the risk features.
    audit = {}
    for name, (_, spread, distance) in models.items():
        audit[f"{name} disagreement"] = imputation_audit(np.abs(y[cal]-rf[cal]), np.abs(y[test]-rf[test]), spread[test])
        audit[f"{name} distance"] = imputation_audit(np.abs(y[cal]-rf[cal]), np.abs(y[test]-rf[test]), distance[test])
    audit["Direct forest learned error scale"] = imputation_audit(np.abs(y[cal]-rf[cal]), np.abs(y[test]-rf[test]), rf_scale[test])
    return rows, audit, len(test), int(changed.sum())


def support_scenario(seed):
    """Two valid modes per context; different contexts have different modes."""
    rng = np.random.default_rng(8000 + seed)
    n = 2200
    x = rng.normal(size=(n, 20))
    wide = (x[:, 0] * x[:, 1] > 0)
    gain = np.where(wide, 4.0, 1.0) + .35 * np.tanh(x[:, 2])
    y = rng.choice([-1., 1.], n) * gain + rng.normal(0, .10, n)
    return x, y, wide


def support_benchmark(seed, data=None, target=None):
    """Is a candidate value supported by a neighborhood, including both modes?"""
    if data is None:
        x, y, wide = support_scenario(seed)
        x = pd.DataFrame(x)
    else:
        x, y, wide = data.drop(columns=target), data[target].to_numpy(float), None
    train, ref, cal, test = split_rows(len(y), seed)
    z = preprocess(x, train)
    # Supervise neighborhood learning on four target quantile bins, not the mean.
    edges = np.unique(np.quantile(y[train], [.25, .5, .75]))
    bins = np.digitize(y, edges)
    distribution = RandomForestPathEncoder(
        task="classification", embedding="leaf", n_estimators=80, max_depth=9,
        random_state=seed+910, n_jobs=2,
    ).fit(z[train], bins[train])
    mean = RandomForestPathEncoder(
        task="regression", embedding="leaf", n_estimators=80, max_depth=9,
        random_state=seed+910, n_jobs=2,
    ).fit(z[train], y[train])
    mean_pred = mean.forest_.predict(z)
    mean_err = RandomForestRegressor(n_estimators=64, max_depth=6, min_samples_leaf=8,
                                    random_state=seed+950, n_jobs=2).fit(z[ref], np.abs(y[ref]-mean_pred[ref]))
    mean_scale = np.maximum(mean_err.predict(z), .05*np.std(y[train]))
    scores = {}

    def from_donors(space, metric):
        fitted = NearestNeighbors(n_neighbors=K, algorithm="brute", metric=metric).fit(space[ref])
        idx = fitted.kneighbors(space, return_distance=False)
        fixed = y[ref][idx]
        # Second nearest donor in value, so one stray point cannot establish support.
        return lambda rows, values: np.partition(np.abs(fixed[rows]-values[:, None]), 1, axis=1)[:, 1]

    scores["Raw L1 donor support"] = from_donors(z, "manhattan")
    scores["Mean-trained latent donor support"] = from_donors(mean.transform(z), "euclidean")
    scores["Distribution-trained latent donor support"] = from_donors(distribution.transform(z), "euclidean")
    scores["Direct forest + error scale"] = lambda rows, values: np.abs(values-mean_pred[rows])/mean_scale[rows]
    probabilities = distribution.forest_.predict_proba(z)
    scores["Direct forest bin probabilities"] = lambda rows, values: -np.log(
        np.maximum(probabilities[rows, np.digitize(values, edges)], 1e-12))

    swapped, changed = shuffled_cells(y[test], seed+970)
    if wide is not None:
        crossed_in = wide[test] & (np.abs(swapped) < 2.5)
        crossed_out = ~wide[test] & (np.abs(swapped) > 2.5)
    results = []
    for name, score in scores.items():
        clean_cal, clean_test = score(cal, y[cal]), score(test, y[test])
        corrupt_test = score(test, swapped)
        threshold = np.quantile(clean_cal, .95)
        row = discrimination(clean_cal, clean_test[changed], corrupt_test[changed])
        row.update(method=name, seed=seed)
        if wide is not None:
            row.update(inward_recall=np.mean(corrupt_test[crossed_in] > threshold),
                       outward_recall=np.mean(corrupt_test[crossed_out] > threshold))
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--support-only", action="store_true")
    args = parser.parse_args()
    measurements, audits, sizes = [], [], {}
    support = [{"dataset":"Bimodal sensor", **row}
               for seed in range(args.repeats) for row in support_benchmark(seed)]
    with tempfile.TemporaryDirectory(prefix="mimic-latent-") as temp:
        directory = args.data_dir or Path(temp)
        directory.mkdir(parents=True, exist_ok=True)
        datasets = {"Sensor (0 nuisance)": lambda seed: synthetic(seed,0),
                    "Sensor (24 nuisance)": lambda seed: synthetic(seed,24),
                    "UCI Energy": lambda _: energy(directory),
                    "UCI Auto MPG": lambda _: auto_mpg(directory)}
        for name, loader in (() if args.support_only else datasets.items()):
            for seed in range(args.repeats):
                data,target = loader(seed)
                rows,audit,n_test,n_changed = evaluate(data,target,seed)
                sizes[name] = [len(data), n_test, n_changed]
                measurements += [{"dataset":name,"seed":seed,**r} for r in rows]
                audits += [{"dataset":name,"seed":seed,"method":m,"lift":score} for m,score in audit.items()]
            print(f"Finished {name}: {args.repeats} splits",flush=True)
        if not args.support_only:
            public_support = {"UCI Energy": energy(directory), "UCI Auto MPG": auto_mpg(directory)}
            full, target = public_support["UCI Energy"]
            public_support["UCI Energy without glazing context"] = (full.drop(columns=["X7","X8"]), target)
            for name, (data, target) in public_support.items():
                support.extend({"dataset":name, **row} for seed in range(args.repeats)
                               for row in support_benchmark(seed,data,target))
    if args.output:
        args.output.write_text(json.dumps({"sizes":sizes,"measurements":measurements,"audits":audits,"support":support},indent=2))
    print(pd.DataFrame(support).groupby(["dataset","method"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
    if args.support_only:
        return
    print(pd.DataFrame(measurements).groupby(["dataset","method"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
    print(pd.DataFrame(audits).groupby(["dataset","method"])["lift"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
