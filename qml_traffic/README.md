# Quantum conformal traffic reliability with an abstention gate

This folder contains a complete, reproducible experiment that turns the
Kaggle dataset [`olaidegabriel/traffic-dataset`](https://www.kaggle.com/datasets/olaidegabriel/traffic-dataset)
into a **novel, honestly solvable QML problem** for the survey project.

---

## 1. Dataset audit (why a naive QML predictor would be misleading)

The dataset has 10,000 rows and 7 columns:

`vehicle_count`, `average_speed`, `lane_occupancy`, `flow_rate`,
`time_of_day`, `waiting_time` (plus an unnamed index).

An initial audit on all 10,000 rows gives:

| Check | Result |
|---|---|
| Missing values | 0 |
| Pearson `r` between each numeric feature and `waiting_time` | `0.006, 0.015, -0.014, -0.014` |
| Mutual information with `waiting_time` | `0, 0, 0, 0.0044` |
| 5-fold CV `R²` (ridge / random forest / HGB) | `-0.001 / -0.074 / -0.051` |
| 5-fold CV AUC for `waiting_time > q90` (logreg / RF) | `0.508 / 0.498` |
| Mean `waiting_time` by `time_of_day` | 28.9–30.2 s (no regime effect) |

**Conclusion:** the published `waiting_time` target is statistically
decoupled from the published features in this version of the dataset. Any
paper claiming high-accuracy (quantum or classical) traffic prediction on
it would be reporting noise fitting. This audit is itself a contribution:
the survey's Chapter 7 warning about weak baselines and unsubstantiated
quantum advantage is demonstrated concretely.

---

## 2. Novel problem statement

> **Signal-checked quantum conformal prediction of intersection waiting-time
> tail risk.** Given traffic telemetry
> `z = (vehicle_count, average_speed, lane_occupancy, flow_rate, time_of_day)`,
> construct a hybrid quantum–classical predictor that
>
> 1. emits a **distribution-free prediction interval** for the waiting time
>    `W` and a high-waiting-time alert `A = 1[W > q₀.₉₀]` (an excess-idling /
>    CO₂ proxy), with finite-sample coverage `≥ 1 − α`;
> 2. uses a **data-re-uploading quantum feature map** as its nonlinear
>    encoder, with a classical ridge head and conformal calibration;
> 3. runs a **permutation test on quantum kernel–target alignment** before
>    deployment; if the telemetry carries no detectable signal, the gate
>    **switches the QPU off** and issues a marginal conformal predictor
>    instead, so that no quantum energy is spent for zero sustainability
>    benefit;
> 4. reports **circuit counts / energy** alongside accuracy, closing the
>    net-energy accounting gap identified in the survey.

Formally, for target `W` and calibrated score `s(z, W)`, the predictor is

```
Cα(z) = { w : s(z, w) ≤ q̂_{1−α} },      P(W ∈ Cα(Z)) ≥ 1 − α
```

where the score is the absolute residual of the quantum-kernel ridge model
and `q̂` is the finite-sample conformal quantile from a held-out calibration
split. The gate is `p = P(align(K_Q, y_perm) ≥ align(K_Q, y))`; the QPU is
deployed only when `p ≤ 0.05`.

**Positioning (corrected after a prior-art check):** relative to the reference
list of the accompanying survey, this combination is not covered: the listed
QML traffic papers report point-prediction accuracy. However, **outside that
list** there is prior art that must be cited: quantum conformal prediction
(Park & Simeone, *IEEE TQE* 2023; adaptive QCP, 2025/2026), quantum-enhanced
traffic forecasting with conformal calibration (*IEEE Access* 2026), and
data-re-uploading QNNs for traffic forecasting (arXiv:2501.12776). We therefore
**do not claim a new algorithm or the first QML+conformal traffic paper**.
Our contribution is an *application and audit study*: a permutation-gated
QML pipeline with marginal conformal fallback, explicit zero-QPU-deployment
energy accounting, and an honest negative result on a public tabular traffic
benchmark.

---

## 3. Method implemented

1. **Split** 5,000 rows into train / calibration / test = 50% / 25% / 25%.
2. **Encode** 4 standardised numeric features as `RY` angles in `[-π, π]`
   plus a 2-bit one-hot encoding of `time_of_day` on two further qubits.
3. **Quantum map:** 6 qubits, 2 data-re-uploading layers of
   `RY → CNOT ring → RZ → CNOT ring`; read out 6 single-qubit `⟨Zᵢ⟩` and 6
   pairwise `⟨ZᵢZᵢ₊₁⟩` observables → 12 quantum features per sample.
4. **Head:** ridge regression on `[quantum features | 1]` predicting `W`.
5. **Conformal layer:** split-conformal absolute-residual intervals
   (`α = 0.10`); marginal quantile interval as fallback.
6. **Signal gate:** 500 label permutations of centred kernel–target
   alignment on the training quantum Gram matrix.
7. **Baselines:** classical ridge on raw standardised features with the same
   conformal wrapper; marginal conformal predictor.
8. **Positive control:** a nonlinear parity-style target built from the
   *same* telemetry, `y = 40 + 30 cos(q₀)cos(q₁) + 20 cos(q₂)cos(q₃) + ε`,
   to verify that the gate activates and the quantum head helps when a
   genuine nonlinear dependency exists.
9. **Energy:** count circuit evaluations; multiply by an illustrative
   `ε = 10⁻³ J` per circuit (parameter is a CLI flag, not a measurement).

---

## 4. Results (5,000 rows, α = 0.10, 500 permutations)

### Signal gate

| Target | Alignment | p-value | Decision |
|---|---:|---:|---|
| Kaggle `waiting_time` | +0.036 | 0.567 | **QPU OFF** — marginal fallback |
| Nonlinear positive control | +2.325 | 0.002 | QPU ON |

### Conformal prediction on the Kaggle target

| Model | Coverage | Mean width | MAE | R² | Tail AUC |
|---|---:|---:|---:|---:|---:|
| Quantum-kernel ridge | 0.896 | 68.08 s | 23.09 s | -0.0006 | 0.514 |
| Classical ridge | 0.896 | 68.33 s | 23.12 s | -0.0004 | 0.526 |
| Marginal conformal | 0.884 | 84.79 s | 22.67 s | 0.000 | 0.500 |

The quantum and classical models are indistinguishable from chance, exactly
as the audit predicts. Conformal prediction still delivers ≈90% coverage,
but the intervals are only informative through the marginal distribution.

### Positive control (same X, constructed nonlinear target)

| Model | Coverage | Mean width | R² | Tail AUC |
|---|---:|---:|---:|---:|
| Quantum-kernel ridge | 0.873 | **37.48 s** | **+0.220** | **0.832** |
| Classical ridge | 0.894 | 44.38 s | -0.003 | 0.521 |
| Marginal conformal | 0.889 | 44.31 s | 0.000 | 0.500 |

Here the quantum encoder exploits pairwise structure the linear classical
head cannot represent: narrower intervals, positive `R²`, and useful tail
alerts. The gate correctly turns the QPU on.

### Resource accounting

- 5,000 circuit evaluations for the study (2,500 train + 1,250 cal + 1,250 test).
- Illustrative one-off cost: 5 J ≈ 1.4×10⁻⁶ kWh at ε = 10⁻³ J/circuit.
- **Deployment QPU calls on this dataset: 0** — the gate rejects the quantum
  model, so the quantum solution has zero operational energy overhead and
  zero claimed sustainability benefit. This is the honest answer.

Full machine-readable results: `results/metrics.json`; generated report:
`results/RESULTS.md`; figures: `results/signal_gate.png`,
`results/conformal_summary.png`, `results/positive_control_width.png`.

---

## 5. How to run

```bash
cd qml_traffic
./run.sh                       # uses defaults: n=5000, 500 permutations
./run.sh --n 10000 --permutations 1000
```

`run.sh` creates `.venv` with `uv` if needed. The extra `LD_LIBRARY_PATH`
handling in the script is only required on this Nix host (NumPy needs
`libstdc++.so.6`); it is harmless elsewhere.

Requirements are in `requirements.txt`; dataset copy is in `data/`.

### Live visual demo

```bash
cd qml_traffic
./demo/run_demo.sh          # opens http://localhost:8501
```

The Streamlit UI lets you move sliders for `vehicle_count`, `average_speed`,
`lane_occupancy`, `flow_rate`, and `time_of_day`. Each change runs one
6-qubit circuit on the simulator and shows the quantum readout, conformal
intervals, tail alert, signal-gate histogram, result tables, and dataset
audit. It loads the precomputed `results/demo_artifacts.npz` exported by
`run.sh`, so startup is instant. Dependencies for the UI are in
`requirements-demo.txt`.

---

## 6. Connection to the survey report

This experiment operationalises four open challenges from Chapters 7–8 of
*Towards Sustainable Intelligent Transportation Systems through Quantum
Computing: A Survey*:

- **Benchmarking** — classical and quantum models are compared on identical
  splits with a formal null test rather than a weak baseline.
- **QML reliability** — distribution-free conformal coverage replaces
  unaudited point-accuracy claims.
- **Hybrid architecture** — classical gate + classical head wrap the quantum
  subroutine, matching the reference architecture of Figure 4.2.
- **Sustainability accounting** — circuit counts and an explicit `E_QC`
  parameter are reported; the quantum subroutine is switched off when its
  expected benefit is zero.
