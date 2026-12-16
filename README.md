# Decoding Reach Velocity from Motor Cortex with a Kalman Filter

DSCC 275 final project (Fall 2026), Nikith Wawlagala.

A Kalman filter (Wu et al., 2006) decodes monkey cursor velocity from motor cortex spikes. It is compared
with a Wiener filter and an LSTM (Glaser et al., 2020), and tested on sessions recorded up to 10 months later.
Data: O'Doherty et al. reaching dataset (monkey Indy). Full results and discussion are in the report.

## Main results

Single session (`indy_20160407_02`), test-set velocity R²:

| Kalman (tuned) | Wiener filter | LSTM |
|---|---|---|
| 0.475 | 0.484 | 0.686 |

Across days, a fixed decoder drops to R² ≈ 0.06–0.13 after 6–10 months. Recalibrating on 2 minutes
of new data brings it back to 0.35–0.54 (Kalman, Wiener) and 0.52–0.70 (LSTM).

## How to run

```bash
pip install -r requirements.txt
python tests/test_kalman.py                          # sanity checks on simulated data
python run_experiments.py data/indy_20160407_02.mat  # single session -> results/
python cross_day.py data/indy_*.mat                  # Kalman across days -> results_crossday/
python cross_day_models.py data/indy_*.mat           # all three models across days -> results_crossday/
```

Download the session files from https://zenodo.org/records/583331 into `data/`. The single-session run needs
`indy_20160407_02.mat`. The cross-day runs also need `indy_20160411_01`, `indy_20160419_01`, `indy_20160624_03`,
`indy_20160927_04`, `indy_20161207_02` and `indy_20170131_02` (about 2 GB in total).
Add `--no-lstm` to `run_experiments.py` to skip the LSTM (no PyTorch needed).
Run time is a few minutes per script on a laptop CPU.

## Files

| Path | What it does |
|---|---|
| `run_experiments.py` | Single session: descriptive analysis, Kalman tuning, model comparison, diagnostics (Figs 1–6) |
| `cross_day.py` | Kalman filter on later days: fixed, re-centered, recalibrated (Fig 7) |
| `cross_day_models.py` | Same comparison for Kalman, Wiener and LSTM (Fig 8) |
| `src/data.py` | Loading, binning, smoothing |
| `src/kalman.py` | Kalman filter |
| `src/baselines.py` | Wiener filter, LSTM, metrics |
| `src/figures.py` | Figures 1–6 and `summary.md` |
| `tests/test_kalman.py` | Checks the Kalman filter on simulated data |

## References

- O'Doherty, Cardoso, Makin & Sabes (2017). *Nonhuman Primate Reaching with Multichannel Sensorimotor Cortex Electrophysiology*. Zenodo. doi:10.5281/zenodo.583331
- Wu, Gao, Bienenstock, Donoghue & Black (2006). Bayesian population decoding of motor cortical activity using a Kalman filter. *Neural Computation* 18(1), 80–118.
- Glaser et al. (2020). Machine learning for neural decoding. *eNeuro* 7(4).
- Packages: NumPy, SciPy, statsmodels, scikit-learn, h5py, PyTorch, matplotlib.

Generative AI (Claude) was used to help write this code and README.
