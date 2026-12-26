# CPPHI

Condition-Aware Power Performance Health Index for wind-farm SCADA data.

This repository contains the paper-aligned core calculation path. It turns a time-indexed SCADA table into environmental and inflow descriptors, constructs a healthy operating reference, calculates three complementary health indices, fuses them into CPPHI, and identifies continuous low-performance windows.

## Included method

1. Atmospheric density, wind-shear, veer, turbulence and calendar features.
2. Two-stage healthy-reference selection.
3. Quarter-aware healthy power and conversion references.
4. A residual reference for complex inflow conditions.
5. `HI<sub>B</sub>`, `HI<sub>E</sub>`, `HI<sub>I</sub>` and weighted CPPHI.
6. Valid-generation filtering, lower-tail thresholding, minimum duration and negative mean power-deviation checks.

The public core has no absolute local paths, no SCADA records, no saved models and no paper result constants. The archived project retains the full notebooks, figures and historical versions.

## Input columns

The loader accepts the Chinese column names used by the project and normalizes them internally. Required measurements are timestamp, hub-height wind speed and direction, four mast wind-speed and direction levels, temperature, pressure and actual power. `rh` is optional for this core implementation.

## Example

```python
from cpphi_core import (load_scada, engineer_features, select_healthy_reference,
                        build_reference_models, compute_cpphi,
                        identify_low_performance)

df = engineer_features(load_scada("your_scada.csv"))
stage1, reference = select_healthy_reference(df)
models = build_reference_models(reference)
scored = compute_cpphi(df, models)
point, windows, threshold = identify_low_performance(scored, reference.index)
```

The implementation is intended for method inspection and adaptation. It does not claim to reproduce a paper-level result without the study data and the exact project configuration.

## Environment

```sh
python -m pip install -r requirements.txt
```

No license is selected for this repository.
