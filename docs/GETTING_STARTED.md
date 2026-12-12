# Getting started with MIMIC

This guide takes you from an installed checkout to your first generated table.
For contributors, see [Development](DEVELOPMENT.md). For deeper API and design
notes, see [Implementation](IMPLEMENTATION.md).

## 1. Install MIMIC

MIMIC requires Python 3.10 or newer. Install the published package with:

```bash
python -m pip install mimic-tabular
```

The PyPI distribution is named `mimic-tabular`; import it in Python as
`mimic`. If you are developing from a source checkout, install the checkout
instead with `python -m pip install -e ".[dev]"` from the repository root.

The default neural modes use PyTorch, which is installed as a package dependency.
To check the installed package version:

```bash
mimic-data --version
```

## 2. Generate a small example

Start with a dataframe and declare each column's role. This example uses the
identity mode as a lightweight baseline:

```python
import pandas as pd
from mimic import MIMIC

df = pd.DataFrame(
    {
        "age": [24, 31, 37, 42, 51, 28, 46, 34],
        "monthly_spend": [35.0, 62.0, 48.0, 91.0, 74.0, 39.0, 83.0, 57.0],
        "plan": ["basic", "plus", "basic", "plus", "plus", "basic", "plus", "basic"],
    }
)

columns = {
    "regression": ["age", "monthly_spend"],
    "classification": ["plan"],
    "ignore": [],
}

model = MIMIC(
    columns=columns,
    mode="identity",
    random_state=0,
    show_progress=False,
)
synthetic = model.fit(df).sample(5)
print(synthetic)
```

`sample(5)` returns five generated rows. The `identity` preset is useful as a
transparent baseline. For neural feature models and factorised decoding, use
`mode="factorised"` and set `capacity` between `0` and `1`:

```python
model = MIMIC(
    columns=columns,
    mode="factorised",
    capacity=0.25,
    random_state=0,
    show_progress=False,
).fit(df)
synthetic = model.sample(100)
```

Higher capacity uses larger neural models and more training work. Start small,
then increase it if model quality warrants the additional compute.

### Repeat generation

Use `n_iterations` to feed each generated batch into the next pass without
refitting the model:

```python
synthetic_only = model.sample(100, n_iterations=4)
mixed = model.sample(100, n_iterations=4, include_original=True)
```

Both calls start from the original training rows and return only the last
100 generated rows. On later passes, the source pool is the previous 100 rows
alone, or those 100 plus the original training rows with `include_original=True`.
Earlier generated batches are never added to the pool. The count defaults to
one; the switch defaults to off.

The same options work in `mimic_data`, or at the command line:

```bash
mimic-data input.csv --n-iterations 4 --include-original
```

### Measure ancestor identifiability

```python
synthetic, report = model.sample(
    100, n_iterations=4, include_original=True, return_identifiability=True
)
print(report)
```

```bash
mimic-data input.csv --n-iterations 4 --include-original --identifiability-report ranks.csv
```

Each generated row follows its anchor A back to an original row. Choosing
an original anchor starts that lineage at the original row. A displacement's
other two sources do not change the anchor's ancestry.

The diagnostic re-encodes the decoded rows at each pass and measures
Euclidean distance to every original row in the fitted embedding space.
Ancestor rank is one plus the number of original rows strictly closer;
ties share the best rank. The report gives the mean rank and percentage
whose ancestor ranks first for each pass. This exact scan can be expensive
for large tables, so it is opt-in and uses bounded-size distance blocks.

For internal debugging, enable both flags to receive
`(synthetic, trace, report)`. The trace includes original ancestor row
positions and index labels and, if requested, individual ranks. Keep the
trace and the fitted model private; they can contain original record
identifiers or data. This report measures only anchor recovery under one
distance metric, not anonymity or recovery of all source rows. It is separate
from the optional nearest-neighbor generation filter.

### Reject generated rows with nearby anchors

```python
samples, report = model.sample(
    100, n_iterations=4, exclude_ancestor_top_k=3, ancestor_max_retries=32,
    return_identifiability=True
)
```

`exclude_ancestor_top_k=None` is the default (off). With `3`, a candidate
is discarded if its tracked original anchor ranks first, second, or third
among all originals, counting ties at the cutoff as rejected. The check is
on decoded rows after the final pass only, using their re-encoded distances.
Rejected slots are redrawn from the same final-round source pool. The
retry limit counts additional draws of the remaining slots; zero means only
the initial batch is tried. If the limit is exhausted, the call raises an
error with the counts instead of returning a short batch. The report shows
final candidates, rejections, retry rounds, and the total decoded row count
across all passes (not internal latent proposals). A trace keeps rejected
attempts and maps accepted candidates to their output rows. This is separate
from `privacy_filter`; neither alone guarantees privacy.

```bash
mimic-data input.csv --n-iterations 4 --exclude-ancestor-top-k 3 --ancestor-max-retries 32 --identifiability-report ranks.csv
```

### Require a minimum distance from every original

```python
samples, report = model.sample(
    100, n_iterations=4, exclude_ancestor_top_k=3,
    min_distance_k=2, distance_numeric_weight=0.5, return_identifiability=True,
)
```

`min_distance_k=2` calibrates the floor to the mean distance from each
original row to its second-nearest **other** original row. Each decoded
candidate must be at least that far from **its closest original**, not just
its second-nearest original or its known ancestor. Alternatively set
`min_neighbor_distance` to a positive absolute floor in the same units.
Both options default to off and are mutually exclusive.

The distance combines root-mean-square Euclidean distance after standardizing
regression columns using the training data, and the fraction of classification
columns that differ (normalized Manhattan distance on one-hot columns).
The default is half of each, or full weight on the available block if the
other is absent. Numeric missing values use the training median; categorical
missing values are treated as their own level. This is a separate metric
from the fitted-space ancestor ranks. Both active checks must pass within
one shared refill budget. The report includes the floor, achieved minimum
distance, and rejection counts by filter, which can overlap. Exact
calibration compares training rows pairwise; it can be expensive for large
tables. The result is a distance guarantee in this metric, not anonymity.

```bash
mimic-data input.csv --n-iterations 4 --exclude-ancestor-top-k 3 --min-distance-k 2 --identifiability-report ranks.csv
```

## 3. Choose column roles

Every input column must be assigned to exactly one role:

- `regression`: numerical values treated as continuous;
- `classification`: labels and categories;
- `ignore`: columns excluded from modelling, such as row IDs.

For a first run, explicit roles make the modelling choices clear. You can also
use `columns="auto"` for heuristic role detection, then inspect the inferred
roles before relying on them. See the README's mode guide for preset details.

## 4. Use the fitted model

The fitted estimator supports generation and other feature-wise tasks:

```python
embedding = model.transform(df)
imputed = model.impute(df)
confidence = model.confidence(df)
```

`impute` fills missing modelled values. `confidence` returns per-row,
per-column prediction and uncertainty details. A classification target can be
left as a normal column and predicted by masking the values you want to fill:

```python
incomplete = df.copy()
incomplete.loc[0, "plan"] = pd.NA
imputed = model.impute(incomplete, columns=["plan"])
```

To generate conditioned rows, require values seen in the training data:

```python
minority_rows = model.sample(100, condition={"plan": "basic"})
```

Generated rows contain modelled columns. Ignored columns do not participate in
generation and are not included in the sampled output.

## 5. Save and reload a fitted model

```python
model.save("mimic-model.joblib")
loaded = MIMIC.load("mimic-model.joblib")
more_rows = loaded.sample(100)
```

Only load model files from a trusted source. Joblib model files use Python
serialization and are not safe to load when untrusted.

## Privacy filter note

The optional nearest-neighbor privacy filter rejects some candidates that are
too close to training examples. It can reduce attribution risk, but it is not a
differential privacy guarantee. Strict settings may need more candidate
attempts or may reject too many candidates to fill the requested sample count.

## Use the command line

For a CSV file, the command-line interface can fit and generate in one step:

```bash
mimic-data data.csv --mode identity --random-state 0
```

By default it writes `data_mimic.csv` next to the input. Use
`mimic-data --help` to see column-role, output-path, and saved-model options.
Parquet and Excel support may require installing a pandas I/O engine such as
`pyarrow` or `openpyxl`.

## Continue learning

- [Notebook 01: basic usage](https://github.com/fabriziocosta/MIMIC/blob/master/notebooks/01_basic_usage.ipynb)
- [Notebook 02: classification and regression](https://github.com/fabriziocosta/MIMIC/blob/master/notebooks/02_classification_and_regression.ipynb)
- [Notebook 03: generation and traceability](https://github.com/fabriziocosta/MIMIC/blob/master/notebooks/03_generation_oversampling_traceability.ipynb)
- [Notebook 04: operating modes and shared ResNet](https://github.com/fabriziocosta/MIMIC/blob/master/notebooks/04_dataset_operating_modes_resnet.ipynb)
- [Notebook 05: dataset sampling](https://github.com/fabriziocosta/MIMIC/blob/master/notebooks/05_simplified_dataset_sampling.ipynb)
- [White paper](WHITEPAPER.md) for the research motivation and [implementation notes](IMPLEMENTATION.md) for the API and internal design.
