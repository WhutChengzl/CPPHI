# CPPHI wind-farm underperformance screening

Reproducibility code for a condition-referenced SCADA measurement framework that distinguishes absolute low output from persistent wind-farm underperformance.

## Scope

This repository supports **retrospective candidate-window screening** from unlabeled wind-farm SCADA data. It does not diagnose specific faults, and the healthy-reference shortfall is a ranking proxy rather than field-confirmed energy loss.

## Public data

The wind-farm SCADA dataset is publicly available from Figshare:

- [Wind data and code](https://figshare.com/articles/dataset/Wind_data/32251977)

Raw data are not duplicated in this repository. After preparing the method-consistent full-year table, place it at:

```text
work/full_year_cpphi_results_existing.csv
```

The analysis expects at least the time, power, healthy-reference power, wind-speed, CPPHI-component, CPPHI, and shortfall-proxy columns used by the scripts.

## Environment

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Python 3.10 or later is recommended.

## Main analyses

Run the unified component, ablation, baseline, threshold, weight-sensitivity, and moving-block-bootstrap analyses:

```bash
python supplement_experiments.py
```

Run minimum-duration sensitivity under the same corrected screening protocol:

```bash
python run_minimum_duration_sensitivity.py
```

Reproduce the 3%, 5%, and 7% lower-tail threshold analysis:

```bash
python calculate_method_consistent_threshold_sensitivity.py
```

Generated tables and figures are written to `outputs/`.

## Prespecified screening protocol

- 15-minute sampling interval (`dt = 0.25 h`)
- active regime: hub-height wind speed >= 4.5 m/s, healthy-reference power >= 5 MW, and actual power >= 5 MW
- lower-tail threshold derived from active refined-reference samples
- default threshold quantile: 5%
- minimum duration: four consecutive samples (1 h)
- retained-window adverse-direction condition: mean(actual power - healthy-reference power) < 0

## Reproducibility notes

- Sample identities are retained during reference refinement to avoid index-reset ambiguity.
- Randomized analyses use fixed seeds defined in the scripts.
- Threshold sensitivity is interpreted as a nested screening hierarchy, not threshold invariance.
- The study is retrospective and single-site; prospective deployment and cross-site transfer require separate validation and recalibration.

## Repository contents

- `supplement_experiments.py`: unified comparisons, sensitivity analyses, bootstrap uncertainty, and publication outputs
- `run_minimum_duration_sensitivity.py`: duration-constraint sensitivity
- `calculate_method_consistent_threshold_sensitivity.py`: 3%/5%/7% threshold nesting
- `requirements.txt`: Python dependencies
- `results_*.csv`: compact summary tables generated for the manuscript

## Citation

If you use this code, please cite the associated manuscript after publication and the Figshare dataset linked above.

## License

No open-source license has yet been assigned. The repository is publicly readable, but reuse permissions remain reserved until a license is added.
