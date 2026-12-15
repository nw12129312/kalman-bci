# Decoding Reach Velocity from Motor Cortex with a Kalman Filter

DSCC 275 final project (Fall 2026), Nikith Wawlagala.

A Kalman filter decoder (Wu et al., 2006) estimates cursor velocity from monkey
motor cortex activity. It is compared against a Wiener filter and an LSTM
(Glaser et al., 2020) on the open-access O'Doherty et al. reaching dataset.

## Results on `indy_20160407_02` (13.6 min, 562 reaches, 90 active M1 channels)

Chronological split: 70% train / 10% validation (all tuning) / 20% test. Bins are 50 ms.

| Model (test set) | Velocity R² | Corr. | Decode time per bin |
|---|---|---|---|
| Kalman, untuned (raw counts, no lag) | 0.458 | 0.693 | 0.065 ms |
| **Kalman, tuned** (50 ms lag, exp. smoothing α = 0.7, full Q) | **0.475** | **0.713** | 0.072 ms |
| Kalman, tuned, steady-state gain | 0.475 | 0.713 | 0.002 ms |
| Wiener filter (500 ms history, ridge) | 0.484 | 0.699 | 0.004 ms |
| LSTM (128 units, 500 ms history) | 0.686 | 0.830 | 0.167 ms |

Full numbers: `results/summary.md` and `results/results.json`.

### Findings

1. **The Kalman filter decodes velocity moderately well.** Test R² is 0.475 for velocity and 0.509 for position.
   Tuning on the validation set added only about 0.02 R² on test.
2. **Neural lag.** Pairing activity with movement 50 ms later works best. Accuracy collapses beyond about 150 ms (Fig 2).
   Raw firing-speed cross-correlation peaks at a 150 ms neural lead (Fig 5).
3. **Correlated noise matters.** Ignoring correlations between channels (diagonal Q) made the decoder
   worse than predicting the mean (validation R² −0.71 vs 0.51). This agrees with Wu et al.
   Raw counts beat square-root counts, which differs from Wu et al.'s choice.
   Reducing to 10–40 principal components cost accuracy.
4. **Kalman ≈ Wiener < LSTM.** The LSTM explains about 40% more variance, matching Glaser et al. (2020).
   The steady-state Kalman filter is about 35× faster than the full filter with identical accuracy.
   Every decoder runs far within the 50 ms real-time budget.
5. **The model's assumptions are violated** (Fig 4):
   - Innovations are autocorrelated in all 90 channels. Lag-1 autocorrelation is 0.24 even without input smoothing.
   - Innovations are right-skewed (skew 1.4), as expected for Poisson-like spike counts.
   - Normalized innovations (NIS) average 101 against 90 expected, so uncertainty is only mildly underestimated.
   - Decoding errors are strongly autocorrelated (lag-1 0.88): the filter under-shoots fast movements rather than adding white noise (Fig 1).
6. **Information is distributed.** Single channels are weakly velocity-tuned (median R² 0.017, max 0.18),
   but together they decode R² ≈ 0.48.
7. **A fixed decoder decays across days; 2 minutes of recalibration recovers most of it** (Fig 7).
   Trained on 2016-04-07 and tested on six later sessions up to 299 days later (below).
8. **The LSTM drifts as badly as the Kalman filter, but recovers best** (Fig 8). Left unchanged, all three
   decoders fall to R² ≈ 0.0–0.1 after 8–10 months, and the LSTM loses its whole day-0 advantage by day 78.
   Fine-tuned on 2 minutes of new data, the LSTM returns to 0.52–0.70, while Kalman and Wiener return to 0.35–0.54.

### Across days (`results_crossday/`)

The day-0 decoder (same 50 ms bins, 50 ms lag, α = 0.7) was trained on the first 70% of
`indy_20160407_02` and applied to later sessions. All 96 M1 electrodes are present in every session,
so electrodes are matched by name; units are summed per electrode (multi-unit), and the 90 electrodes
active on day 0 are used. In each later session the first 2 minutes are the calibration block
and everything after it is scored, for every method.

| Session | Days later | Fixed | Re-centered (spikes only) | Recalibrated H, Q (2 min) |
|---|---|---|---|---|
| 2016-04-07 (day-0 test split) | 0 | 0.475 | – | – |
| 2016-04-11 | 4 | 0.244 | 0.467 | 0.544 |
| 2016-04-19 | 12 | 0.326 | 0.339 | 0.403 |
| 2016-06-24 | 78 | 0.276 | 0.322 | 0.492 |
| 2016-09-27 | 173 | 0.125 | 0.166 | 0.410 |
| 2016-12-07 | 244 | 0.121 | 0.120 | 0.345 |
| 2017-01-31 | 299 | 0.057 | 0.144 | 0.375 |

- **Fixed:** velocity R² falls from 0.475 to about 0.25–0.33 within weeks, and to about 0.06–0.13 after 6–10 months.
- **Re-centered:** shifting each channel's baseline to its new mean rate needs no movement data. It helps
  most a few days out (0.24 → 0.47 at day 4), when the change is mostly in firing-rate offsets, but adds little
  after months, when the tuning itself has changed.
- **Recalibrated:** refitting the neural model (H, Q) on 2 minutes of new data, while keeping the day-0
  movement model (A, W), restores R² to 0.35–0.54 at every gap. Even 1 minute gets most of the way
  (see `results_crossday/cross_day.md` for 0.5, 1 and 2 minutes).
- **All three decoders** (`cross_day_models.py`, Fig 8, full tables in `results_crossday/cross_day_models.md`).
  Wiener (10 bins, ridge 1e4) and LSTM (128 units, 10 bins, 3 seeds) use the day-0 hyperparameters from `results.json`.
  Re-centering replaces their input-normalization means with the new day's means (spikes only).
  Recalibration refits the Wiener weights on the 2-minute block, and fine-tunes the day-0 LSTM on it
  (last 25% of the block for early stopping). The LSTM recalibration changes every weight,
  while the Kalman one refits only H and Q, so it is the most flexible update of the three.

  | Days later | Kalman fixed | Wiener fixed | LSTM fixed | Kalman recal. | Wiener recal. | LSTM recal. |
  |---|---|---|---|---|---|---|
  | 0 (test split) | 0.475 | 0.484 | 0.690 | – | – | – |
  | 4 | 0.244 | 0.362 | 0.475 | 0.544 | 0.425 | 0.696 |
  | 12 | 0.326 | 0.319 | 0.478 | 0.403 | 0.373 | 0.675 |
  | 78 | 0.276 | 0.226 | 0.194 | 0.492 | 0.425 | 0.591 |
  | 173 | 0.125 | 0.047 | 0.098 | 0.410 | 0.396 | 0.660 |
  | 244 | 0.121 | 0.106 | 0.020 | 0.345 | 0.377 | 0.623 |
  | 299 | 0.057 | 0.105 | 0.021 | 0.375 | 0.383 | 0.518 |

  LSTM values are means over 3 seeds; the seed SD is at most 0.07 (fixed, day 4) and at most 0.02 elsewhere.
- Caveat: one recording per date, so differences between nearby days (e.g. day 4 vs day 12) reflect
  session-to-session variability as much as elapsed time. The later sessions are shorter (6.5–13.6 min),
  so their scored segments are 4.5–11.6 min.

### Limitations

- Model comparison and diagnostics come from one session. The across-day test uses seven sessions, one per date.
- The main LSTM result uses one random seed (the cross-day comparison uses three).
- Sorted units were summed per electrode (multi-unit activity) to keep channels comparable across days.

## How to run

**Everything in one notebook.** `kalman_bci.ipynb` runs the single-session analysis, the Kalman
cross-day analysis and the three-model cross-day comparison in order, with a section per step.
It is self-contained (it does not need `src/` or the scripts), downloads any missing session file from
Zenodo into `data/`, and writes the same files to `results/` and `results_crossday/` as the scripts below. Set `RUN_LSTM = False` in the
setup cell to skip the LSTM parts (no PyTorch needed).

```bash
pip install -r requirements.txt jupyter
jupyter lab kalman_bci.ipynb
```

**Or run the scripts separately:**

```bash
pip install -r requirements.txt
python tests/test_kalman.py                                  # known-answer checks
python run_experiments.py data/indy_20160407_02.mat          # everything else -> results/
python run_experiments.py data/<file>.mat --no-lstm          # skip the LSTM (no PyTorch needed)
```

Download session files from https://zenodo.org/records/583331 into `data/`
(the .mat files are not included here because they are large).

**Across-day analysis.** Download these sessions into `data/` (about 2 GB in total), then run:
```bash
python cross_day.py data/indy_20160407_02.mat data/indy_20160411_01.mat data/indy_20160419_01.mat \
    data/indy_20160624_03.mat data/indy_20160927_04.mat data/indy_20161207_02.mat data/indy_20170131_02.mat
```
This trains on the earliest session and tests every later one (about 30 s), writing
`results_crossday/cross_day.json`, `cross_day.md` and `fig7_cross_day.png`.
`python cross_day_models.py <same files>` adds the Wiener filter and LSTM (needs PyTorch, about 3 min on 4 CPU cores)
and writes `cross_day_models.json`, `cross_day_models.md` and `fig8_cross_day_models.png`.

## Files

| Path | What it does |
|---|---|
| `kalman_bci.ipynb` | The whole project in one notebook (Parts 1–3 below, same results) |
| `src/data.py` | Loads MATLAB v7.3 files; 50 ms binning, channel filtering, causal smoothing, lag |
| `src/kalman.py` | Kalman decoder: least-squares fit, predict/update, steady-state version |
| `src/baselines.py` | Wiener filter, LSTM (PyTorch), metrics (R², RMSE, correlation) |
| `src/figures.py` | Figures 1–6 and `summary.md` |
| `run_experiments.py` | Descriptive analysis, validation tuning, test comparison, diagnostics |
| `cross_day.py` | Across-day stability of the Kalman filter: fixed, re-centered, recalibrated |
| `cross_day_models.py` | The same comparison for Kalman, Wiener filter and LSTM |
| `report/` | IEEE-format lab report (LaTeX source, PDF, figures) |
| `tests/test_kalman.py` | Simulates from a known model and checks parameter recovery, oracle accuracy, steady-state equivalence, NIS |

## References

- O'Doherty, Cardoso, Makin & Sabes (2017). *Nonhuman Primate Reaching with Multichannel Sensorimotor Cortex Electrophysiology*. Zenodo. doi:10.5281/zenodo.583331
- Wu, Gao, Bienenstock, Donoghue & Black (2006). Bayesian population decoding of motor cortical activity using a Kalman filter. *Neural Computation* 18(1), 80–118.
- Glaser et al. (2020). Machine learning for neural decoding. *eNeuro* 7(4).
- Packages: NumPy, SciPy, statsmodels, scikit-learn, h5py, PyTorch, matplotlib.

Generative AI (Claude) was used to help write this code and README.
