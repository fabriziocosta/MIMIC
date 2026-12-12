# Energy-score joint decoding

## Status

This document specifies a **proposed fifth MIMIC mode**, `mode="energy_joint"`.
It is a design target, not part of the current public API. The existing
`identity`, `direct`, `factorised`, and `joint` presets remain the
implemented modes until the components described here are added and tested.

The purpose of `energy_joint` is to preserve MIMIC's feature-wise conditional
representation and traceable latent-space generation while giving the final
decoder an explicitly stochastic, multivariate objective. In particular, it
addresses the main limitation of `factorised` generation: independently fitted
feature conditionals need not define one compatible joint distribution.

## Motivation

MIMIC separates three concerns:

1. learn what the rest of a row says about each target feature;
2. generate a new point in the resulting conditional-prediction geometry;
3. decode that point back to a mixed-type row.

For target (j), the neural presets form a target-excluded representation

```text
h_j = E_j(phi_-j(x, m))
```

and concatenate the feature blocks into

```text
H = [h_1 || ... || h_p].
```

The generation policy then produces a synthetic representation (H^*), for
example by displacement,

```text
H* = H(A) + lambda (H(C) - H(B)).
```

The current `factorised` decoder samples each feature from a fitted conditional
sampler while keeping (H^*) fixed. This is useful and modular, but those
feature-wise conditionals are not required to be compatible with a single joint
law. The current `joint` decoder shares a neural trunk across outputs, but it
is deterministic and is trained with an average of per-target losses.

The proposed mode keeps the first two MIMIC stages unchanged and replaces only
the final decoding stage with a stochastic row generator trained by a proper
multivariate scoring rule.

## Proposed model

### Conditional evidence

As in the current `joint` mode, construct one evidence block for every target:

```text
e_j = c_j(H*_-j)
e*  = [e_1 || ... || e_p].
```

For a categorical target, (e_j) contains class probabilities. For a numerical
target, it may contain mixture weights, means, and scales from the conditional
sampler. This keeps the final row generator grounded in MIMIC's target-excluded
conditional predictions rather than replacing the MIMIC representation with an
unrelated latent code.

### Shared stochastic generator

Let (epsilon) be shared row-level noise. A neural generator maps the
conditional evidence and noise to a latent output vector:

```text
z = G_omega(e*, epsilon).
```

The same (epsilon) is available to all output heads. This is important:
cross-feature dependence can be represented through shared stochastic variation
instead of independent feature draws.

Optionally, the generator may also predict a non-negative perturbation scale
(sigma(e^*)) and use independent auxiliary noise (eta):

```text
z_tilde = G_omega(e*, epsilon) + sigma(e*) * eta.
```

The auxiliary perturbation is primarily useful when discrete output links make
the sample map discontinuous. It should be configurable rather than assumed to
be necessary for every implementation.

### Mixed-type output links

Each feature receives a type-appropriate link (T_j):

```text
x*_j = T_j(z_tilde_j).
```

The initial implementation should support the same two task families as MIMIC:

- **regression:** identity or an invertible target scaling followed by identity;
- **classification:** logits mapped to a categorical draw.

The generator therefore emits one complete stochastic row per noise draw. A
future extension may add ordinal or other constrained links, but those types
should not be documented as supported until MIMIC's schema exposes them.

Conditioned columns passed through `sample(condition=...)` must remain fixed at
their requested values. Their values should be supplied as conditioning
information to the generator where practical and overwritten after decoding as
a final invariant check.

## Training objective

For a training row (x_i), construct its MIMIC conditional evidence (e_i).
Draw two independent generator noises and produce

```text
X_hat  ~ Q_omega(. | e_i)
X_hat' ~ Q_omega(. | e_i).
```

Train with the sample energy score

```text
L_ES = mean_i [
    d(x_i, X_hat_i)
    - 0.5 * d(X_hat_i, X_hat'_i)
].
```

The first term rewards generated rows that resemble the observed row. The
second term rewards an appropriate amount of distributional spread and prevents
the objective from reducing to point prediction.

### Distance for mixed tabular rows

A raw Euclidean norm is inappropriate when columns have different units and
categorical encodings. The mode therefore needs an explicit mixed-type distance
(d).

The default proposal is to compute the score in a normalized output space:

- standardize numerical targets using fitted training statistics;
- represent a categorical observation by its one-hot vector;
- represent a generated categorical sample by its one-hot draw;
- concatenate all normalized blocks;
- scale each original feature block so that a high-cardinality categorical
  feature does not receive weight merely because its one-hot block is wider.

The resulting Euclidean distance gives one contribution scale per original
feature. Feature weights should be exposed later only if experiments show a
clear need; the first implementation should keep equal feature weighting.

This choice is part of the model definition and must be stored in fitted state
so training, evaluation, persistence, and reproducibility use the same metric.

### More than two generated samples

Two draws are sufficient for the basic unbiased pairwise estimator used above.
An implementation may support (K > 2) samples per row and average the
observation-to-sample and sample-to-sample terms. The default should remain
small because generator memory grows with batch size times (K).

## Relationship to the existing modes

| Mode | Generated representation | Final decoding | Stochastic | Joint distributional objective |
| --- | --- | --- | --- | --- |
| `identity` | preprocessed feature space | identity coordinates | no | no |
| `direct` | MIMIC conditional embedding | target-specific point heads | no | no |
| `factorised` | MIMIC conditional embedding | feature-wise conditional sampling | yes | no |
| `joint` | MIMIC conditional embedding | shared deterministic row decoder | no | no |
| **`energy_joint` (proposed)** | MIMIC conditional embedding | shared stochastic row generator | **yes** | **yes** |

The fifth mode is not intended to replace `factorised`. Factorised decoding is
simpler, supports independently replaceable conditional samplers, and can be
easier to inspect feature by feature. `energy_joint` trades some of that
simplicity for coherent multivariate stochastic training.

## Generation

The latent generation policy remains independent of the decoder. The normal
MIMIC sampling path therefore becomes:

```text
training rows
    |
target-excluded feature encoders
    |
MIMIC embedding H
    |
SMOTE / displacement / future policy
    |
synthetic embedding H*
    |
conditional evidence e*
    |
G_omega(e*, epsilon)
    |
mixed-type links
    |
synthetic row
```

This separation is deliberate. Random noise is not asked to invent a row from
scratch; it resolves uncertainty around a synthetic point already chosen in
MIMIC's learned conditional geometry.

For `n_samples=N`, each accepted synthetic embedding receives a fresh
row-level noise draw. Repeated decoding of the same (H^*) should also be
possible internally for diagnostics of conditional spread.

## Missing data and fitting rows

The feature-wise MIMIC encoders keep their existing missing-data behavior.
Training the final energy-score generator initially should use complete
modelled rows, matching the current `joint` decoder. This gives an unambiguous
observed vector for the multivariate score.

A later implementation may mask unobserved target blocks out of the distance,
but that changes the scoring objective and requires dedicated validation.
It should not be silently introduced as equivalent to complete-row training.

## Conditioning

`sample(condition={"column": value})` must preserve the current MIMIC
contract. Conditioning affects anchor selection and latent generation as it does
for the other modes. For the stochastic decoder:

1. encode requested conditions in the decoder context when supported;
2. generate all unconditioned output blocks jointly;
3. force conditioned output columns back to the requested values;
4. record the condition in the trace.

A stronger future design could train the row generator with random output masks
so arbitrary observed subsets become native conditioning inputs. That would
bring the final joint decoder closer to MIMIC's symmetric imputation semantics,
but it is outside the minimum fifth-mode implementation.

## Traceability

`return_trace=True` should retain the existing embedding trace
(`A`, `B`, `C`, `lambda`, neighbour policy, and conditions) and add a
decoder-level trace record containing at least:

- `decoder_mode="energy_joint"`;
- a reproducible noise seed or generator-state identifier;
- generator sample index;
- conditioned columns;
- model/version metadata needed to reproduce the decode.

The trace should not store a large raw noise vector by default. A seeded,
deterministic generator is preferable.

Unlike factorised cell traces, an energy-joint row is one correlated draw.
Per-cell source-row attribution is therefore not meaningful and should not be
invented.

## Diagnostics

A fifth mode needs distributional diagnostics in addition to the existing
feature-wise reports. Minimum evaluation should include:

- held-out energy score using the same fitted mixed-type metric;
- univariate numeric and categorical fidelity, to catch failures hidden by an
  aggregate score;
- pairwise dependence comparisons between held-out and synthetic rows;
- repeated-decode variance at fixed (H^*);
- nearest-neighbour and privacy-filter diagnostics already used by MIMIC.

Comparisons against `factorised` and deterministic `joint` should use the
same train/test splits and the same latent generation policy so that the decoder
is the controlled variable.

## Proposed API

The public preset should eventually be:

```python
model = MIMIC(
    mode="energy_joint",
    capacity=0.25,
    random_state=0,
)
```

The preset should select the normal neural MIMIC encoders and conditional
evidence components plus a new stochastic joint decoder. Advanced constructor
arguments may later expose:

```python
EnergyJointDecoder(
    hidden_dim=...,
    n_layers=...,
    noise_dim=...,
    score_samples=2,
    auxiliary_noise=True,
)
```

Exact parameter names should be finalized with the implementation rather than
added prematurely to `MIMIC.__init__`.

## Implementation sketch

A minimal implementation can be staged without changing the existing modes:

1. add an `EnergyJointDecoder` that consumes the same evidence matrix used by
   the current neural joint decoder;
2. add mixed-output sample links and a normalized mixed-type score transform;
3. train the decoder on complete rows with two generated samples per row;
4. add `energy_joint` to the preset resolver and generation decode dispatch;
5. preserve conditioned columns and add decoder-level trace metadata;
6. add persistence and deterministic seeded sampling tests;
7. benchmark held-out energy score and pairwise dependence against
   `factorised` and `joint`;
8. only then promote this document from proposed design to implemented mode.

## Acceptance criteria

The mode should not be considered implemented until tests demonstrate that:

- the same seed reproduces the same generated rows;
- different seeds can produce different rows at fixed (H^*);
- categorical outputs are always valid fitted classes;
- numerical outputs are returned on original scales;
- conditions are preserved exactly;
- one generated row is produced by one shared stochastic draw, not independent
  per-feature calls;
- the energy-score loss backpropagates through all trainable continuous paths;
- save/load preserves generation behavior;
- existing four modes are unchanged;
- held-out experiments report distributional metrics rather than only
  reconstruction error.

## Research provenance

The design is motivated by the generalized-engression formulation in
**"Generalized Engression Models" (arXiv:2610.01823)**, particularly its use of
a shared stochastic generator, mixed response links, and the energy score as a
proper multivariate distributional objective.

MIMIC's proposed mode is not a reimplementation of that model. It retains
MIMIC's symmetric target-excluded feature representations, explicit
latent-neighbour geometry, displacement/interpolation policies, conditioning
contract, and generation provenance. The energy-score decoder is the final
stage of that existing pipeline.

Reference:

- *Generalized Engression Models*, arXiv:2610.01823,
  <https://arxiv.org/abs/2610.01823>
