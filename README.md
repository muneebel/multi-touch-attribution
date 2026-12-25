# Multi-Touch Attribution (MTA) Model

Cookie-level multi-touch attribution built from `attribution_data.csv`
(~582k touchpoints / ~110k journeys, 6 channels: Paid Search, Facebook,
Instagram, Online Display, Online Video, + organic/none), with train/test
validation.

## How to run
```
pip install pandas numpy scikit-learn matplotlib joblib
python mtat_pipeline.py
```
Reads `attribution_data.csv` from the same directory and writes all outputs
to `attribution_results/`.

## Models included
1. Rule-based: First Touch, Last Touch, Linear, Time-Decay, Position-Based (40/20/40)
2. Markov chain removal effect (channel-wise conversion removal on a
   first-order channel transition matrix)
3. Supervised touchpoint models: Logistic Regression and Gradient Boosting
   (predict P(convert) per touchpoint row; credit attributed proportionally)
   - Variants: full-feature and impression-only control

## Validation (train/test)
- 80/20 split at COOKIE level (no journey leakage)
- Supervised: hit@1 / MRR of converting touchpoint on held-out journeys
  (full-feature: 1.0000 / 1.0000; impression-only control ~ chance)
- Markov: held-out path log-likelihood vs shuffled-path and iid-volume
  controls (real chain wins: -4.662 vs -4.798 / -4.840); test CR 0.0736 vs
  actual 0.0735; attribution share stability corr 0.9946, identical rank order
- Revenue conservation: every method sums to total revenue exactly

## Files
- `mtat_pipeline.py`          full reproducible pipeline
- `mtat_run.log`              complete run output
- `attribution_data.csv`      raw source data
- `attribution_results/`
  - `model_metrics.csv`                    all model validation metrics
  - `channel_attribution_summary.csv`      final credit per method (full data)
  - `channel_attribution_testset.csv`      final credit per method (test set)
  - `logistic_coefficients.csv`            LR feature coefficients
  - `markov_share_stability.csv`           train-vs-test share comparison
  - `markov_transition_matrix(_train).csv` transition matrices
  - `journey_predictions_test.csv`         per-journey test predictions
  - `*.joblib`                             saved models
  - `*.png`                                validation & comparison plots

## Headline result
Paid Search (~29-31%) and Facebook (~29-33%) dominate under every method;
Online Video ~19-21%, Instagram ~12-13%, Online Display ~12-13%.
