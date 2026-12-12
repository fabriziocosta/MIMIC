# Changelog

Notable user-facing changes are recorded here. GitHub Releases are generated
from the section matching the package version and release tag.

## [Unreleased]

## [0.2.11] - 2026-12-12

- Render the energy-joint design equations as Markdown math and refresh the
  Adult utility and energy-score experiment notebook outputs.

## [0.2.10] - 2026-12-12

- Renumber the Energy Score notebook to 07 and repair its cell line breaks.

## [0.2.9] - 2026-12-12

### Added

- Combine energy-score joint decoding with iterative synthesis and its optional
  ancestor and mixed-distance rejection filters.
- Allow latent-selected displacements to be applied directly to observed
  features with the optional ambient displacement policy.

## [0.2.8] - 2026-12-11

### Added

- Reject final rows too close to any original using an exact mixed-type
  distance and a calibrated or explicit floor. All enabled filters share
  the same retry budget.

## [0.2.7] - 2026-12-11

### Added

- Benchmark matched-size top-2, top-3, and top-4 ancestor exclusion with
  refill, recovery metrics, and utility comparisons on the Adult holdout.

## [0.2.6] - 2026-12-11

### Changed

- Refill final rows rejected by the optional ancestor filter until the requested
  size is reached or the retry budget is exhausted. Report both the number of
  decoded final candidates and the total across all passes.

## [0.2.5] - 2026-12-11

### Added

- Optionally reject final synthetic records whose original anchor ranks
  among their K nearest training records, with counts and no automatic refill.

## [0.2.4] - 2026-12-11

### Added

- Compare synthetic-only and real-only training at matched sizes in the Adult
  benchmark, with a separate replacement-gap plot and CSV columns.

## [0.2.3] - 2026-12-11

### Added

- Add an Adult notebook comparing extra real and synthetic training data, with
  smoke and full profiles and plots of utility versus ancestor recovery.

## [0.2.2] - 2026-12-11

### Added

- Follow the anchor's original ancestor across generation passes and optionally
  report exact mean ancestor rank and nearest-ancestor percentage per pass.

## [0.2.1] - 2026-12-11

### Added

- Iterative generation via `MIMIC.sample`, `mimic_data`, and the CLI. Each iteration
  draws from only the preceding batch, optionally mixed with the original rows.

## [0.2.0] - 2026-11-23

### Added

- Add per-feature categorical-aware displacement as the default displacement
  treatment, with `categorical_displacement=False` available for legacy output.
- Accelerate larger embedding-space nearest-neighbor searches with RINND and
  PyNNDescent, retaining exact scikit-learn search for small datasets and as a
  fallback.

### Changed

- Declare RINND and PyNNDescent as direct runtime dependencies.

## [0.1.5] - 2026-11-22

### Added

- Add the MIMIC logo to the README and documentation home page.

### Changed

- Set MIMIC's default IMSTE plots to 32 MST iterations, gravity strength 0.1,
  and zero mean-shift iterations.
- Add IMSTE layouts and thin gray marker edges to the notebook visualization
  helpers while retaining classical MDS as an option.

## [0.1.4] - 2026-11-22

### Added

- Use IMSTE by default for 2D layouts in `MIMIC.plot`, retaining classical MDS
  through `method="mds"`.

### Changed

- Require IMSTE 0.8.10 or later for the default plotting method.

## [0.1.3] - 2026-11-22

### Changed

- Prepare the `mimic-tabular` PyPI distribution while keeping the Python import name `mimic`.
- Add package metadata and a manually dispatched Trusted Publishing workflow.
- Rename the documentation branding and canonical Read the Docs URL to MIMIC Tabular.

## [0.1.2] - 2026-11-22

### Changed

- Keep manuscript materials local to the maintainer and exclude them from the repository.
- Clarify the repository layout, notebook locations, and generated-data conventions.

## [0.1.1] - 2026-11-22

### Added

- Add an MIT license and configure software archiving metadata for Zenodo.

## [0.1.0] - 2026-11-22

Initial public release of MIMIC.

### Added

- Feature-wise mixed-tabular modelling for embeddings, imputation, confidence
  diagnostics, and synthetic data generation.
- Identity, direct, factorised, and joint generation modes with configurable
  encoders, decoders, and generation policies.
- Shared numerical feature groups, traceable sampling, optional nearest-neighbor
  privacy filtering, dataset helpers, and a command-line interface.
- User and developer onboarding guides, version metadata, and Read the Docs
  build configuration.

### Fixed

- Reuse the fitted neighbor index during privacy filtering.
- Validate sample counts and return a typed empty frame for zero requested rows.
- Preserve PyTorch RNG state during seeded neural model fitting.
