# When does MIMIC's learned space help?

## Result

**The strongest case is checking conditional support, not decoding a row.**
If an observed value should belong to one of several plausible bands, distance
from the predicted mean is the wrong test. Learn which contexts have similar
conditional distributions, retrieve comparable rows there, and test the
candidate against their observed values in its original units.

In a controlled bimodal sensor, valid readings are near ±1 in one regime and
±4 in another; both regimes have a mean near zero. Swapping readings between
rows preserves the target's marginal distribution. In particular, a reading
near +1 can be too close to zero to be plausible in the ±4 regime. A mean
residual treats it as reassuring rather than suspicious.

| Bimodal sensor, five repeats | AUROC | Recall at 5% test ROC FPR | Recall at independently calibrated threshold | Observed test FPR |
|---|---:|---:|---:|---:|
| Direct forest + learned error scale | .515 | 10.6% | 11.9% | 5.6% |
| Direct probabilities from a forest predicting target bins | .612 | 12.2% | 13.5% | 5.5% |
| Raw L1 donor support | .633 | 7.9% | 11.0% | 5.8% |
| Mean-trained latent donor support | .689 | 21.1% | 14.0% | 4.0% |
| Distribution-trained latent donor support | **.706** | **21.6%** | **24.1%** | 5.8% |

The distribution-trained donor method beat the raw donor and direct bin
probability methods on AUROC in all five repeats. For wrong-band substitutions
**toward** zero, mean residual with learned scale found **0%** at its calibrated
threshold; latent donor support found **35.5%**. That comparison is specific
to the controlled setup, not an estimate of performance on real data.

## What did not generalize

For single-target conditional errors, target-trained latent neighborhoods
improved over raw distances when irrelevant context dominated, but a direct
forest plus a separately trained error scale did better than either. AUROC:

| Data | Best of raw L1/L2 neighborhood scores | Mean-trained MIMIC leaf neighborhood | Direct forest + learned scale |
|---|---:|---:|---:|
| Sensor, no nuisance columns | .748 | .740 | .784 |
| Same sensor, 24 independent nuisance columns | .573 | .720 | .736 |
| UCI Auto MPG | .804 | .823 | .865 |
| UCI Energy Efficiency | .826 | .853 | .962 |

The direct error-scale model also gave the highest top-quintile lift when
auditing the same forest's point imputations. Its lift was 1.82–2.74× across
these four setups. There is no evidence here to recommend latent distance as
the default confidence score for point imputations.

The distribution-trained donor score also did not beat the direct scaled
residual on either public dataset. On Energy Efficiency with glazing context
withheld, they reached .805 and .820 AUROC, respectively. The missing-context
case did not replicate the synthetic win relative to the strongest direct
baseline.

## Protocol and reproduction

- Five seeded splits with disjoint sets: 45% metric/model training, 25% donor
  reference, 10% clean threshold calibration, 20% test. Repeat seeds regenerate
  the controlled sensors but only re-split the public data.
- Score observed and corrupted values against the same held-out contexts.
  Circularly permute the test targets in random order; discard unchanged pairs
  from the two-class evaluation. The observed target is excluded from
  the context. Energy and Auto MPG use row splits, not new-building or
  new-vehicle-family splits.
- Donor scores use 15 neighbors and original target values. Single-value
  conditional errors use median and MAD. The support experiment uses distance
  to the second-closest donor value so one donor cannot establish support.
  Raw L1/L2 use robust-scaled numeric features and one-hot categories.
  The forest leaf encoder is MIMIC's existing implementation; classification
  into four fitted quantile bins is the experimental change. The direct bin
  baseline uses the same trained classifier's probabilities, not its geometry.
- The 5% ROC value is a descriptive matched-FPR comparison. The independently
  calibrated threshold is applied without looking at test labels; actual FPRs
  differ slightly. These are small exploratory experiments with synthetic cell
  swaps. They do not establish a gain for natural errors or generation.

```sh
python -m pip install -e . openpyxl
PYTHONPATH=src python experiments/latent_conditional_errors.py --output /tmp/mimic-latent.json
```

Sources: [UCI Auto MPG](https://archive.ics.uci.edu/dataset/9/auto+mpg) and
[UCI Energy Efficiency](https://archive.ics.uci.edu/dataset/242/energy+efficiency).
