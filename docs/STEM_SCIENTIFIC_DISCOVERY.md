# Scientific equation candidates from noisy, incomplete measurements

This opt-in experiment extends the earlier bounded equation engine. It
generates sparse expressions from elementary atoms, products and rational
denominators rather than receiving a complete equation to solve. The
discovery engine is classical numerical symbolic regression; recovered
exact rational structures can additionally be evaluated by the existing
trained quantum-hybrid and classical carry/product networks. It is not
a physical quantum computer, a new theory, or an autonomous proof of
arbitrary scientific laws.

## Discovery and evidence protocol

- Generated candidate library includes powers, interactions, trigonometric
  terms, exponential, log, square root, and reciprocal atoms. Candidate
  forms select one to three numerator terms and zero or one denominator
  term, with fitted real coefficients. The real one-variable study uses
  up to two numerator atoms and a range of exponential initial rates.
  A selected single exponential rate can be refined.
- Fit candidate linearization on training points only; retain a bounded
  shortlist per parameter count; nonlinear refit in original response
  units with either ordinary squared residuals or robust soft-L1 loss.
  Validation chooses the expression, with a complexity penalty. Independent
  held-out test values are never used to fit or select an expression.
  Reject unstable denominators at evaluated points and explicitly abstain
  on insufficient evidence. No global domain pole guarantee.
- The initial synthetic study has eight hidden laws, held-out coefficients
  and independent response values. 90/30/40 train/validation/test measured
  locations; missing scenarios retain 60 training observations. Gaussian
  response noise SD 1.5% of the clean training response variation, plus
  the outlier condition corrupts 15% of train and 4/30 validation rows by
  ±60% of the same scale. Synthetic true test responses are noise-free.
  These are controlled synthetic laws, not new physical discoveries.
- Strong controls: ordinary least squares over the same searched library
  and dense ridge selected on validation. A second fresh contamination
  experiment adds train-only 85% trimmed candidate screening with Cauchy
  loss; new coefficients and points, same eight support families. It also
  records a different near-scoring structure. Score-gap ≤0.01 is a
  conservative heuristic for ambiguity, not a confidence guarantee.

## Initial synthetic outcomes

Relative RMSE is held-out RMSE divided by the clean training response SD.
Structural recovery means exact feature support and denominator atom, not
coefficient equality under noise.

| Observations | Robust exact support | OLS exact support | Robust median relative RMSE | OLS median | Ridge median |
|---|---:|---:|---:|---:|---:|
| Clean | 8/8 | 8/8 | <1e-12 | <1e-12 | 0.006665 |
| Noisy and missing | 6/8 | 6/8 | 0.003895 | 0.003934 | 0.016641 |
| Severe outliers and missing | 3/8 | 1/8 | 0.022260 | 0.090897 | 0.121999 |

The robust arm is not uniformly better: two difficult outlier worlds have
higher held-out error than OLS, one with relative RMSE 0.4634. It does not
establish unique structure when validation data admit alternatives.
All six high-frequency out-of-library controls were rejected, and the
undersampled control abstained.

Three clean polynomial/rational discoveries were independently rationalized
and evaluated by the actual trained carry/product networks:

- (y=2+3z^2-xz)
- (y=(3+3x-xz)/(1+x/5))
- (y=(-2x+3z+3xz)/(1+z^2/2))

All 48 held-out integer-coordinate predictions per model/seed matched
independent exact Fraction evaluation. Both architecture pairs and both
seeds passed. This uses learned digits and deterministic composition; no
built-in truth function is supplied to inference. Nonrational candidates
are not asserted to have exact coefficients and are not covered by this
certificate. The synthetic equations are recovered examples, not claims
of newly established laws of nature.

## Fresh, independent outlier experiment

| Method | Exact supports /8 | Median relative RMSE | Mean relative RMSE | Marked structurally ambiguous |
|---|---:|---:|---:|---:|
| Soft-L1 robust | 4 | 0.013579 | 0.028166 | 7/8 |
| Trimmed Cauchy | 4 | 0.006219 | 0.013824 | 8/8 |
| OLS | 2 | 0.071632 | 0.073013 | 8/8 |

Trimmed Cauchy reduces median error 54.2% versus soft-L1, 91.3% versus OLS
on this fresh panel. It does **not** improve exact support recovery over
soft-L1, and all eight cases remain structurally ambiguous under the
predeclared score-gap heuristic. Treat them as plausible predictive models,
not unique scientific laws.

## Real scientific observations

NIST Statistical Reference Datasets (StRD):
- [Misra1a, monomolecular adsorption, 14 observations](https://itl.nist.gov/div898/strd/nls/data/misra1a.shtml)
  ([source data](https://itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Misra1a.dat)),
  raw SHA256 9d3194d537d9a6bbf92eb819504070923a1885d0191f40b6b3aaeedd130b98e2.
- [Chwirut1, ultrasonic reference block, 214 observations](https://itl.nist.gov/div898/strd/nls/data/chwirut1.shtml)
  ([source data](https://itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Chwirut1.dat)),
  raw SHA256 d9a055dfe5af71a8754c00f073ef00f8fed2e3fd1c6fd20cea8fd62d7cc3ed84.

Only measured x/y pairs are stored locally; certified coefficients and
published equation forms are not inputs to generated search. Train,
validation, and test are grouped by distinct x values: 8/3/3 observations
for Misra1a, 140/23/51 for Chwirut1. x is normalized using maximum training
x; fitted coefficients express that dimensionless variable. The published
family is fit separately on training observations only as a strong
known-structure comparator, without certified coefficients.

Selected trimmed-Cauchy candidates:

- Adsorption: (y=91.183905t/(1+0.209835t)), (t=x/689.1).
- Ultrasonic: (y=9.498241e^{-0.4t}+108.722427e^{-5t}), (t=x/5.25).

| Data | Trimmed candidate test RMSE | Published family train-fit RMSE | Dense ridge test RMSE |
|---|---:|---:|---:|
| Misra1a | 0.063097 | 0.091768 | **0.029359** |
| Chwirut1 | 3.258195 | 3.455410 | **3.155631** |

Both generated candidates beat the train-fitted published family on this
small split, but dense ridge predicts better. Both are structurally
ambiguous, and their equations differ from the documented physical
regression forms. They are empirical alternatives, **not rediscoveries or
new validated physical laws**. Misra1a has only three held-out readings.

### Prospective discrimination

A separate group-bootstrap audit of the fitted alternatives (60 resamples
each) selects the largest nominal separation within the observed input
range. Misra1a maximum at x=760: difference 0.1038 response units, assumed
training residual RMS 0.0891; Chwirut1 at x=6: difference 2.2547, RMS 3.4935.
Under fixed known models and hypothetical independent Gaussian repeat noise,
3 and 7 repeats respectively could reach an 80% model-classification
probability. These are exploratory point-model calculations, not a
calibrated measurement plan or guaranteed power; model misspecification,
parameter uncertainty, sensor limits and correlated readings may change
the result.

## Reproduce

Linux CPU with NumPy 2.3.5, SciPy 1.17.0, optional PyTorch 2.10.0+cpu:

```sh
OPENBLAS_NUM_THREADS=1 python benchmarks/stem_scientific_discovery.py \
  --out /tmp/science.json
OPENBLAS_NUM_THREADS=1 python benchmarks/stem_scientific_robust_followup.py \
  --receipt /tmp/science.json --out /tmp/robust.json
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python benchmarks/stem_scientific_certificate.py \
  --receipt /tmp/science.json --out /tmp/certificate.json
OPENBLAS_NUM_THREADS=1 python benchmarks/stem_scientific_discrimination.py \
  --receipt /tmp/science.json --followup /tmp/robust.json --out /tmp/discriminate.json
```

Receipts retain every fitted expression, all test metrics and control
outcomes. The initial pilot predates the optional trimming and ambiguity
audit fields; default fitting/selection is unchanged. Subsequent independent
test uses the new fields. No previous model checkpoints, benchmark contracts
or native QEC binaries were changed. Next research requirements include
unit-aware feature construction, higher-complexity grammar search,
measurement-error/replicate covariance calibration, and independent
laboratory-domain review.
