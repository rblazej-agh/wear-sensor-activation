# When Are Additional Wearable Sensors Worth Activating?

Pipeline and analysis code for the paper *"When Are Additional Wearable
Sensors Worth Activating? A Cross-User Evaluation of Uncertainty and Expected
Recognition Gain"* (submitted to *MDPI Sensors*, special issue "Wearable
Sensors and HAR in Health Research").

## Research question

When is activating an additional body-worn sensor worth its energy cost and
failure risk? We evaluate sensor subsets cross-user (leave-one-subject-out) on
the WEAR dataset, quantify marginal and expected recognition gain per body
location, study predictive uncertainty under injected sensor faults, and
derive a failure-aware activation rule.

## Repository layout

```
harpipe/            pipeline package (data adapters, windowing, faults, models, training, runner)
configs/            experiment configs (default.yaml + configs/experiments/*.yaml)
scripts/            run scripts, analysis scripts, figure-generation scripts
results/            result summaries (CSV) for the LOSO experiments
results_testset/    result summaries for the held-out test subjects
requirements.txt    python dependencies
```

## Quick start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   Tested with Python 3.10, torch 2.7+cu128, `transformers < 5`.
   `momentfm` is needed only for the MOMENT foundation-model configs.

2. **Obtain the WEAR dataset** (Bock et al., 2024, doi:10.1145/3699776)
   and set the `HARPIPE_DATA_ROOT` environment variable to its location:
   ```bash
   export HARPIPE_DATA_ROOT=/path/to/WEAR
   ```
   Only `raw/inertial/50hz` and `annotations/{30,60}fps` are needed.

3. **Obtain the WHAR Models library** (python package `whar-models`,
   imported as `whar_models`) from its upstream repository:
   **https://github.com/teco-kit/whar-models**

   Either install it:
   ```bash
   pip install "git+https://github.com/teco-kit/whar-models.git"
   ```
   or place a checkout at `third_party/whar-models/` (the loader adds
   `third_party/whar-models/src` to `sys.path` when present, and falls back
   to the installed package otherwise). It is **not** vendored in this
   repository because upstream currently ships no license file. The
   `whar:*` model configs (TINYHAR, TINIERHAR, LITEWAY, DEEPCONV_LSTM)
   require it.

4. **Run an experiment grid:**
   ```bash
   python3 -m harpipe.run --config configs/experiments/wear_main.yaml
   ```
   Completed runs are skipped automatically, so grids are safe to re-run.

## Evaluation splits

- **LOSO**: the 18 official `wear_split_N.json` splits (sbj_0–sbj_17, all
  unique participants). The test fold is the split's designated validation
  subject; the validation fold is a rotating training subject.
- **Test set**: train on sbj_1–17, validate on sbj_0, test on held-out
  recordings sbj_18–23. The primary result uses sbj_20–23 only (4 genuinely
  unseen participants); sbj_18/sbj_19 are second recording sessions of
  sbj_0/sbj_14 and are reported separately.

## Sensor locations

| Code | Location |
|------|----------|
| `ra` | right arm (wrist) |
| `rl` | right leg (thigh) |
| `ll` | left leg (thigh) |
| `la` | left arm (wrist) |

## Reproducing the paper's analyses

All reported numbers derive from `results/summary.csv` (the run registry).
Key analysis scripts:

| Script | Output | Description |
|--------|--------|-------------|
| `scripts/gain_stats_clean.py` | `results/expected_gain_clean.csv`, `results/paired_stats.csv`, `results/marginal_gain_clean.csv`, `results/location_interaction.csv` | Paired gain statistics: expected gain vs best single sensor, Wilcoxon/t-tests, bootstrap CIs, win rates, per-location interaction gains |
| `scripts/sbj9_exclusion.py` | `results/*_excl_sbj9.csv`, `results/sbj9_per_config_means.csv` | Robustness variant excluding fold loso_10 (sbj_9, a strong outlier for left-leg configurations) from ll-involving statistics |
| `scripts/paired_additive.py` | `results/paired_additive.csv` | Additive activation-step gains (ra→ra+rl, ra+rl→ra+rl+la, ra+rl+la→all4) |
| `scripts/failure_aware_eg_v2.py` | `results/failure_aware_activation_v2.csv` | Failure-aware activation rule: expected gain under independent per-sensor failures |
| `scripts/testset_by_subject.py` | `results_testset/testset_by_subject.csv`, `results_testset/testset_primary.csv` | Per-subject re-scoring of the held-out test set from stored predictions |
| `scripts/fault_detection_deep.py` | `results/fault_detection_deep.csv` | Per-window fault detection AUROC from predictive entropy |
| `scripts/failure_detection.py` | `results/failure_detection.csv` | Failure detection analysis |
| `scripts/entropy_benefit_prototype.py` | `results/entropy_benefit_*.csv` | Window-level entropy vs third-sensor benefit |
| `scripts/entropy_benefit_general.py` | `results/entropy_benefit_general_*.csv` | Entropy-benefit generalization across cardinalities (1→2, 2→3, 3→4) |
| `scripts/analyze_moment_fewshot.py` | `results/moment_vs_small.csv` | MOMENT foundation model vs task-specific models |
| `scripts/data_integrity_audit.py` | `results/audit_report.txt` | Full audit: recompute all metrics from stored predictions |

Figure-generation scripts (`scripts/make_combined.py`,
`scripts/make_extra_figures.py`, `scripts/make_diminishing_returns.py`,
`scripts/make_sbj9_figure.py`) write publication figures to
`results/figures_pub/`. Figure PDFs/PNGs are not included in this repository;
regenerate them with the scripts above.

## Key results (LOSO, 18 folds, clean data, 50 Hz)

- **Best sensor subset**: ra+rl+la (right arm + right leg + left arm),
  macro-F1 0.82–0.84 depending on model. Adding the left leg (all four
  locations) gives no significant further improvement — three and four
  locations are statistically tied.
- **Single sensors** reach macro-F1 0.51–0.69; the left arm is the best
  single location for most models.
- **Sampling rate** (10/25/50 Hz) has no measurable effect on macro-F1.
- **Injected sensor faults** (mapped to the ACQUIRE taxonomy where a
  corresponding mode exists): channel swap −0.74 F1, 50% dropout −0.26.
  Predictive entropy rises under faults and supports fault-window detection
  (AUROC 0.79–0.81 for dropout, 0.61–0.65 for gap).
- **Failure-aware activation rule**: the expected gain of adding a sensor
  decreases with the per-sensor failure probability; activation is
  worthwhile only below a threshold p* ≈ 0.26–0.48 depending on model.
- **Held-out test subjects** (sbj_20–23) score 0.03–0.06 below the LOSO
  means but preserve the same sensor-subset ordering.

## Data availability

The WEAR dataset is publicly available from its authors (Bock et al., 2024,
doi:10.1145/3699776). Model checkpoints and per-window predictions
(`results/runs/`, ~173 GB) are not included in this repository due to size;
they are regenerated by running the pipeline. All summary statistics needed
to verify the paper's claims are in `results/*.csv`.

## License

This code is released under the MIT License. See `LICENSE` for details.
The WEAR dataset and the WHAR Models library are separate works with their
own terms; see their respective sources.
