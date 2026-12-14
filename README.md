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

### Limitations

- Results come from one session. Across-day drift (proposal question 3) needs more sessions; see below.
- The LSTM uses one random seed. Repeat with several seeds to report variability.
- Sorted units were summed per electrode (multi-unit activity) to keep channels comparable across days.

## How to run

```bash
pip install -r requirements.txt
python tests/test_kalman.py                                  # known-answer checks
python run_experiments.py data/indy_20160407_02.mat          # everything else -> results/
python run_experiments.py data/<file>.mat --no-lstm          # skip the LSTM (no PyTorch needed)
```

Download session files from https://zenodo.org/records/583331 into `data/`
(the .mat files are not included here because they are large).

**Across-day analysis.** Download more Indy sessions from different dates, then run:
```bash
python cross_day.py data/indy_20160407_02.mat data/indy_2016MMDD_NN.mat ...
```
This trains on the earliest session and tests every later one. It compares the unchanged
decoder against one recalibrated on 2 minutes of the new day. The script has only been
checked mechanically, because only one session was available here.

## Files

| Path | What it does |
|---|---|
| `src/data.py` | Loads MATLAB v7.3 files; 50 ms binning, channel filtering, causal smoothing, lag |
| `src/kalman.py` | Kalman decoder: least-squares fit, predict/update, steady-state version |
| `src/baselines.py` | Wiener filter, LSTM (PyTorch), metrics (R², RMSE, correlation) |
| `src/figures.py` | Figures 1–6 and `summary.md` |
| `run_experiments.py` | Descriptive analysis, validation tuning, test comparison, diagnostics |
| `cross_day.py` | Across-day stability with and without recalibration |
| `tests/test_kalman.py` | Simulates from a known model and checks parameter recovery, oracle accuracy, steady-state equivalence, NIS |

## References

- O'Doherty, Cardoso, Makin & Sabes (2017). *Nonhuman Primate Reaching with Multichannel Sensorimotor Cortex Electrophysiology*. Zenodo. doi:10.5281/zenodo.583331
- Wu, Gao, Bienenstock, Donoghue & Black (2006). Bayesian population decoding of motor cortical activity using a Kalman filter. *Neural Computation* 18(1), 80–118.
- Glaser et al. (2020). Machine learning for neural decoding. *eNeuro* 7(4).
- Packages: NumPy, SciPy, statsmodels, scikit-learn, h5py, PyTorch, matplotlib.

Generative AI (Claude) was used to help write this code and README.
