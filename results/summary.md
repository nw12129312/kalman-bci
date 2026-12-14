# Results: indy_20160407_02.mat

## Data

- 13.6 min of reaching, 562 target changes, 16355 bins of 50 ms
- 90 of 96 M1 channels kept (≥ 0.5 Hz in training data); 0 kinematic bins needed interpolation
- Chronological split: 11448 train / 1635 validation / 3272 test bins

## Settings chosen on the validation set

- Transform: raw · lag: 50 ms · smoothing: Exp a=0.7 · noise model: full Q · PCA: none
- Wiener filter: 10 bins of history, ridge 10000.0
- LSTM: 128 hidden units, 10 bins of history, 7 epochs

## Test-set results (velocity)

| Model | R² (mean) | R² x | R² y | CC (mean) | RMSE x (mm/s) | RMSE y (mm/s) | ms / bin |
|---|---|---|---|---|---|---|---|
| Kalman (untuned: raw counts, no lag) | 0.458 | 0.453 | 0.463 | 0.693 | 52.9 | 25.5 | 0.065 |
| Kalman (tuned) | 0.475 | 0.471 | 0.478 | 0.713 | 52.0 | 25.2 | 0.072 |
| Kalman (tuned, steady-state gain) | 0.475 | 0.473 | 0.477 | 0.713 | 52.0 | 25.2 | 0.002 |
| Wiener filter | 0.484 | 0.468 | 0.499 | 0.699 | 52.2 | 24.6 | 0.004 |
| LSTM | 0.686 | 0.684 | 0.689 | 0.830 | 40.2 | 19.4 | 0.167 |

Tuned Kalman position decoding: R² = 0.509, CC = 0.780

## Diagnostics (tuned Kalman, test set)

- innovations_ljungbox_lag10_frac_p_below_0.05: 1.000
- innovations_lag1_autocorr_median: 0.544
- NIS_mean: 101.035
- NIS_expected_if_model_correct: 90
- standardized_innov_skew_median: 1.413
- standardized_innov_excess_kurtosis_median: 2.679
- velocity_error_vx_ljungbox_lag10_p: 0.000
- velocity_error_vx_lag1_autocorr: 0.878
- unsmoothed_innovations_lag1_autocorr_median: 0.245
- unsmoothed_innovations_ljungbox_frac_p_below_0.05: 0.989

## Descriptive

- rate_hz_median: 14.195
- rate_hz_iqr: [9.82, 20.45]
- speed_mm_s_median: 11.76
- speed_mm_s_p95: 184.363
- adf_pvalue_vx: 0.0
- adf_pvalue_vy: 0.0
- adf_pvalue_px: 0.0
- neural_lead_ms_peak_xcorr: 150.0
- velocity_tuning_R2_median: 0.017
- velocity_tuning_R2_max: 0.181
