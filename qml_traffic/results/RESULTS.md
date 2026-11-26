# QML traffic reliability — experimental results

Dataset: Kaggle `olaidegabriel/traffic-dataset` (5000 rows used; α=0.10, tail = waiting time > q0.90).

## Signal gate (permutation test on quantum kernel-target alignment)

| target | observed alignment | p-value | gate decision |
|---|---:|---:|---|
| Kaggle `waiting_time` | +0.0364 | 0.567 | OFF (no signal) |
| synthetic nonlinear control | +2.3254 | 0.002 | ON |

## Conformal prediction on the Kaggle target

| model | coverage | mean width (s) | MAE (s) | R² | tail AUC |
|---|---:|---:|---:|---:|---:|
| quantum_kernel | 0.896 | 68.08 | 23.09 | -0.0006 | 0.514 |
| classical_ridge | 0.896 | 68.33 | 23.12 | -0.0004 | 0.526 |
| marginal_conformal | 0.884 | 84.79 | 22.67 | +0.0000 | 0.500 |

## Positive control (nonlinear target constructed from the same X)

| model | coverage | mean width (s) | R² | tail AUC |
|---|---:|---:|---:|---:|
| quantum_kernel | 0.873 | 37.48 | +0.2202 | 0.832 |
| classical_ridge | 0.894 | 44.38 | -0.0033 | 0.521 |
| marginal_conformal | 0.889 | 44.31 | +0.0000 | 0.500 |

## Quantum resource / energy accounting

- Circuit evaluations for feature extraction: 5000 (2500 train + 1250 calibration + 1250 test).
- Assumption: ε = 1.0e-03 J per circuit evaluation (illustrative, not a hardware measurement).
- One-off study cost: 5.00 J (~1.39e-06 kWh).
- Deployment QPU calls on this dataset: 0 (gate rejects the quantum model; marginal conformal predictor is used).

Interpretation: the Kaggle features are statistically decoupled from waiting time, so no feature map — quantum or classical — can produce informative alerts. The correct solution is to detect the decoupling, guarantee coverage with a marginal conformal predictor, and avoid paying the QPU energy cost. The positive control shows the same pipeline activates and improves intervals when a genuine nonlinear dependency is present.
