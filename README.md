# Handoff README for agents writing the LaTeX paper

**Read this before writing `main.tex`.** It is the single source of truth for
the paper that extends the survey *Towards Sustainable Intelligent
Transportation Systems through Quantum Computing: A Survey* with a concrete
quantum-machine-learning experiment on the Kaggle
[`olaidegabriel/traffic-dataset`](https://www.kaggle.com/datasets/olaidegabriel/traffic-dataset).

---

## 0. TL;DR for agents

- Write a **4–6 page short paper** titled something like:

  > **Signal-Checked Quantum Conformal Prediction of Intersection
  > Waiting-Time Tail Risk: A Dataset Audit, Reliability Gate, and Energy
  > Accounting Study**

- The central finding is **honest and negative on the real dataset**:
  the published `waiting_time` target is statistically decoupled from the
  published features, so a QML predictor cannot beat chance. The correct
  contribution is a **pipeline that detects this, guarantees 90% conformal
  coverage, switches the QPU off, and spends zero deployment quantum energy**.
- A **synthetic nonlinear positive control on the same telemetry** shows the
  same pipeline turns the QPU on and the quantum encoder outperforms a
  classical linear baseline (`R² = 0.220` vs `−0.003`, tail AUC `0.833` vs
  `0.521`, interval width `37.5 s` vs `44.4 s`).
- **Never claim quantum advantage on the Kaggle target.** All quantum runs
  were on a **simulator**, not hardware. The energy number is an
  **illustrative parameter**, not a measurement.

---

## 1. Source of truth and file map

All experiment files live in `qml_traffic/`:

```
qml_traffic/
├── README.md                 # experiment-level explanation (already written)
├── requirements.txt
├── run.sh                    # one-command reproduction
├── data/traffic_dataset.csv  # exact Kaggle CSV used
├── src/solution.py           # full experiment; hyperparameter source of truth
├── results/
│   ├── metrics.json          # MACHINE-READABLE SOURCE OF TRUTH for all numbers
│   ├── RESULTS.md            # human-readable generated results
│   ├── signal_gate.png
│   ├── conformal_summary.png
│   ├── positive_control_width.png
│   └── demo_artifacts.npz    # scaler / fitted head / thresholds for the UI
└── demo/
    ├── app.py                # live Streamlit UI (sliders + visuals)
    └── run_demo.sh           # launch at http://localhost:8501
```

Recommended paper location:

```
paper/
├── main.tex
├── references.bib
└── (figures included from ../qml_traffic/results/)
```

Rules:

- **Do not edit** `src/solution.py`, `results/metrics.json`, or the CSV.
- Take every numeric claim from `results/metrics.json` / `results/RESULTS.md`.
- If a number is not in those files, do not put it in the paper.

Regenerate with:

```bash
cd qml_traffic
./run.sh
```

`run.sh` creates `.venv` via `uv` if needed and fixes the Nix-host
`libstdc++.so.6` path automatically.

---

## 2. Dataset audit — include in the paper (Motivation / Data)

Dataset: 10,000 rows, 7 columns
(`vehicle_count`, `average_speed`, `lane_occupancy`, `flow_rate`,
`time_of_day`, `waiting_time`, plus an index).

Audit results on all 10,000 rows:

| Check | Value |
|---|---|
| Missing values | 0 |
| `corr(feature, waiting_time)` | `0.006, 0.015, −0.014, −0.014` |
| Mutual information with `waiting_time` | `0, 0, 0, 0.0044` |
| 5-fold CV `R²` (ridge / random forest / HGB) | `−0.001 / −0.074 / −0.051` |
| 5-fold CV AUC for `waiting_time > q90` (logreg / RF) | `0.508 / 0.498` |
| Mean waiting time by `time_of_day` | `28.9–30.2 s` |

Suggested sentence:

> A preliminary audit reveals that, in the distributed version of the
> dataset, all pairwise feature–target correlations are below `0.02` in
> magnitude, mutual information is negligible, and classical five-fold
> cross-validated `R²` is non-positive. The dataset therefore functions as a
> **null benchmark** for testing whether a QML pipeline can avoid making
> false discoveries.

### 2.1 Prior-art check — read before claiming novelty

A targeted literature check found that several individual components are
**not novel**:

| Prior work | What it already does |
|---|---|
| Park & Simeone, *IEEE Trans. Quantum Engineering* (2023), arXiv:2304.03398 | **Quantum conformal prediction (QCP)**: finite-sample coverage for QML models, with shot/noise-aware scores, tested on simulators and hardware. |
| Adaptive QCP (arXiv:2511.18225, 2025/2026) | Conformal coverage under non-stationary quantum hardware noise via adaptive recalibration. |
| *IEEE Access* (2026), "Four-Phase Spatio-Temporal and Quantum-Enhanced Framework for Traffic Speed Forecasting With Calibrated Uncertainty" | **Quantum + conformal + traffic** on METR-LA, with 92.8% interval coverage. |
| arXiv:2501.12776 (2025) | **Data re-uploading QNNs for traffic forecasting** (Athens dataset). |
| Qmes (arXiv:2609.04652, 2026) / fail-closed audit (arXiv:2609.02781, 2026) | Filtering "no-signal" datasets and permutation-controlled, fail-closed QML audits with explicit "no quantum advantage" conclusions. |

**Consequence for the paper:** do **not** write "first", "novel algorithm", or
"none of the prior QML traffic work provides conformal coverage". The honest
positioning is:

> We present an *application and audit study* that combines a permutation
> signal gate, split-conformal fallback, and explicit quantum-energy
> accounting on a public tabular traffic benchmark, and report a negative
> result. The individual ingredients exist; the specific integrated protocol
> and the null-dataset audit are our contribution.

---

## 3. Problem statement and equations to typeset

Use the following notation and equations verbatim where possible.

### 3.1 Formal problem

Let `z = (v, s, o, f, t)` denote telemetry: vehicle count, average speed,
lane occupancy, flow rate, and time-of-day category. Let `W ∈ ℝ₊` be the
waiting time and define the sustainability-relevant tail event
`A = 1[W > τ]` with `τ = q₀.₉₀(W_train) = 69.23 s` in the experiment.

The predictor must output a conformal set `C_α(z)` with marginal coverage

```latex
\mathbb{P}\big(W \in C_\alpha(Z)\big) \ge 1-\alpha, \qquad \alpha = 0.1 .
```

### 3.2 Quantum feature map (6 qubits, 2 re-uploading layers)

Standardised numeric features are clipped to `[-3,3]` and mapped to angles
`π x_i / 3`; `time_of_day` is encoded as two binary angles `0` or `π`. One
layer is

```latex
U_\ell(x) =
\Big(\prod_{i=0}^{5}\mathrm{CNOT}_{(i+1)\bmod 6 \to i}\Big)
\Big(\prod_{i=0}^{5} RZ_i\!\big(\tfrac12 x_{(i+1)\bmod 6}\big)\Big)
\Big(\prod_{i=0}^{5}\mathrm{CNOT}_{i \to (i+1)\bmod 6}\Big)
\Big(\prod_{i=0}^{5} RY_i(x_i)\Big),
```

and the full circuit is `U(x) = U_2(x) U_1(x)`. The 12-dimensional quantum
feature vector is

```latex
\phi(x) = \big(\langle Z_i\rangle_{i=0}^{5},\;
                \langle Z_i Z_{(i+1)\bmod 6}\rangle_{i=0}^{5}\big).
```

### 3.3 Classical head

Ridge regression on the quantum features with appended intercept:

```latex
\hat\beta = \arg\min_\beta \|\mathbf{y} - \Phi\beta\|_2^2 + \lambda\|\beta\|_2^2,
\qquad \lambda = 10^{-3},
\qquad \hat W = \phi(x)^\top\hat\beta + \hat\beta_0 .
```

The classical baseline uses the identical head on raw standardised features
plus one-hot `time_of_day`.

### 3.4 Split conformal calibration

On a held-out calibration set of size `n = 1250`, scores are
`s_i = |W_i - \hat W_i|` and the conformal quantile is the
`k`-th order statistic with

```latex
k = \big\lceil (n+1)(1-\alpha)\big\rceil .
```

The interval is

```latex
C_\alpha(x) =
\big[\max(0,\hat W - \hat q_{1-\alpha}),\;
     \hat W + \hat q_{1-\alpha}\big].
```

The marginal fallback uses the `α/2` and `1−α/2` quantiles of the
calibration waiting times.

### 3.5 Quantum signal gate

Let `K_Q = \Phi_train \Phi_train^\top` and let `K_c` be its doubly centred
version. With standardised training targets `y_c`, kernel–target alignment is

```latex
\mathcal{A} = \frac{y_c^\top K_c y_c}{\|y_c\|_2\,\|K_c\|_F}.
```

The gate p-value from `B = 500` label permutations is

```latex
p = \frac{1 + \#\{b : \mathcal{A}_b \ge \mathcal{A}_{obs}\}}{B+1}.
```

The QPU is deployed only if `p ≤ 0.05`; otherwise the marginal conformal
predictor is used and `E_QC^deploy = 0`.

### 3.6 Energy accounting

```latex
E_{\mathrm{QC}} = N_{\mathrm{circ}} \epsilon,
\qquad
\Delta E_{\mathrm{net}} = \Delta E_{\mathrm{traffic}} - E_{\mathrm{QC}},
```

with `N_circ = 5000` study circuits and illustrative `ε = 10⁻³ J/circuit`
(give `E_study = 5 J ≈ 1.39×10⁻⁶ kWh`). State explicitly that `ε` is a
parameter, not measured hardware power.

---

## 4. Exact experimental setup

| Item | Value |
|---|---|
| Rows used | 5,000 of 10,000 |
| Split | 2,500 train / 1,250 calibration / 1,250 test |
| Seed | 7 |
| `α` | 0.10 |
| Tail threshold `τ` | 69.23 s (`q₀.₉₀` of training targets) |
| Qubits / layers / readouts | 6 / 2 / 12 |
| Ridge `λ` | `1e−3` |
| Permutations | 500 |
| Gate level | 0.05 |
| Simulator | PennyLane `lightning.qubit` |
| Simulator wall time | 53.1 s for all 5,000 circuits |

---

## 5. Results — reproduce these tables with `booktabs`

### 5.1 Signal gate

| Target | Observed alignment | p-value | Decision |
|---|---:|---:|---|
| Kaggle `waiting_time` | `+0.036` | `0.567` | QPU **OFF**, marginal fallback |
| Synthetic nonlinear control | `+2.325` | `0.002` | QPU **ON** |

### 5.2 Conformal prediction on the Kaggle target

| Model | Coverage | Mean width (s) | MAE (s) | `R²` | Tail AUC |
|---|---:|---:|---:|---:|---:|
| Quantum-kernel ridge | 0.896 | 68.08 | 23.09 | −0.0006 | 0.514 |
| Classical ridge | 0.896 | 68.33 | 23.12 | −0.0004 | 0.526 |
| Marginal conformal | 0.884 | 84.79 | 22.67 | 0.000 | 0.500 |

Interpretation to write:

> Quantum and classical heads are statistically indistinguishable from
> chance on the real target. Conformal coverage is close to the nominal
> 90%, but interval widths are essentially distributional. The gate avoids
> deploying a quantum model that cannot improve sustainability outcomes.

### 5.3 Positive control (synthetic target from the same `X`)

Target: `y = 40 + 30 cos(q₀)cos(q₁) + 20 cos(q₂)cos(q₃) + ε`, `ε ~ N(0,4²)`,
where `q_i` are the encoded angles. **Label this clearly as synthetic.**

| Model | Coverage | Mean width (s) | `R²` | Tail AUC |
|---|---:|---:|---:|---:|
| Quantum-kernel ridge | 0.873 | **37.48** | **+0.220** | **0.832** |
| Classical ridge | 0.894 | 44.38 | −0.003 | 0.521 |
| Marginal conformal | 0.889 | 44.31 | 0.000 | 0.500 |

### 5.4 Resource accounting

- Study circuits: 5,000 (2,500 + 1,250 + 1,250).
- Illustrative study energy: 5.00 J ≈ `1.39×10⁻⁶ kWh`.
- Deployment QPU calls on the Kaggle target: **0**.

---

## 6. Figures and suggested captions

Include from `../qml_traffic/results/`.

1. `signal_gate.png` — **recommended, high priority.**
   > *Permutation null distribution of centred kernel–target alignment. The
   > vertical red line is the Kaggle target (`p = 0.567`); the green dashed
   > line is the nonlinear positive control (`p = 0.002`). Only the latter
   > clears the 0.05 gate.*

2. `conformal_summary.png` — **recommended.**
   > *Conformal interval width (left) and empirical coverage (right) for
   > the Kaggle waiting-time target. The dotted line marks the nominal
   > 90% coverage level.*

3. `positive_control_width.png` — optional if page-limited.
   > *Conformal interval widths on the synthetic nonlinear control. The
   > quantum encoder yields narrower intervals than both the classical head
   > and the marginal baseline.*

If only two figures fit, use `signal_gate.png` and `conformal_summary.png`.

---

## 7. Suggested LaTeX section outline

1. **Introduction** (~½ page)
   - Sustainability motivation from the survey; ITS optimisation/prediction.
   - QML promise and the benchmarking problem (`Bowles et al.`).
   - Contributions: audit, conformal QML gate, energy accounting, positive control.

2. **Related Work** (~½ page)
   - QNN / QGNN traffic forecasting: Valdés, Kumar, Wang, Schetakis.
   - Survey of QC–ITS: Zhuang et al.
   - NISQ / variational limits: Preskill, Cerezo et al.
   - Benchmarking QML: Bowles et al.; QOPTLib.

3. **Data and Audit** (~½ page)
   - Dataset description + audit table from §2.
   - Explicit statement that this is a null benchmark.

4. **Method** (~1 page)
   - Equations from §3, split protocol and hyperparameters from §4.

5. **Results** (~1 page)
   - Gate table, conformal table, positive-control table, figures.

6. **Discussion and Sustainability Accounting** (~½ page)
   - No quantum advantage on real target; why abstention is the correct result.
   - `E_QC` and `ΔE_net`; future work with real signal data and hardware.

7. **Conclusion** (~¼ page)

Abstract draft (polish, do not copy verbatim):

> Quantum machine learning is increasingly proposed for intelligent
> transportation, but most studies report point-prediction accuracy without
> distribution-free reliability guarantees, formal checks for informative
> telemetry, or accounting of quantum computation energy. We formulate a
> signal-checked quantum conformal prediction problem for intersection
> waiting-time tail risk and evaluate it on the public Kaggle Traffic
> Dataset. A six-qubit data-re-uploading feature map feeds a classical ridge
> head wrapped in split-conformal prediction, while a permutation test on
> quantum kernel–target alignment gates deployment. An audit shows the
> published features are statistically decoupled from waiting time
> (`|r| < 0.02`, mutual information ≈ 0); the gate returns `p = 0.567`,
> correctly disables the QPU, and a marginal conformal predictor achieves
> 89.6% coverage with zero deployment quantum energy. A synthetic nonlinear
> control on the same telemetry activates the gate (`p = 0.002`) and shows
> the quantum encoder achieving `R² = 0.220`, tail AUC `0.832`, and 15%
> narrower intervals than a classical ridge baseline. The study demonstrates
> that reliability gating and energy accounting are prerequisites for
> credible claims of quantum sustainability benefit.

---

## 8. Citation map (survey reference numbers → BibTeX keys)

Create `references.bib` with these keys. The bracketed numbers are the
survey's reference numbers; the final block contains **essential prior art
not in the survey** and must be cited to avoid overclaiming novelty.

| Survey ref | Work | Suggested BibTeX key |
|---|---|---|
| [4] | Zhuang et al., QC in ITS survey | `zhuang2024qits` |
| [8] | Preskill, NISQ era | `preskill2018nisq` |
| [9] | Valdés et al., QNN traffic forecasting | `valdes2025qnn` |
| [10] | Kumar et al., hyperbolic QGNN | `kumar2025qgnn` |
| [11] | Wang et al., spatiotemporal QGNN | `wang2023stqgnn` |
| [41] | Schetakis et al., QNN congestion | `schetakis2025qnn` |
| [53] | Cerezo et al., variational quantum algorithms | `cerezo2021vqa` |
| [56] | Bowles et al., benchmarking QML | `bowles2024benchmark` |
| [58] | Osaba et al., QOPTLib | `osaba2024qoptlib` |
| [62] | USDOT quantum transportation workshop | `usdot2024workshop` |
| — | Park & Simeone, Quantum Conformal Prediction, *IEEE TQE* (2023) | `park2023qcp` |
| — | Adaptive Quantum Conformal Prediction (2025/2026) | `adaptiveqcp2026` |
| — | Four-phase quantum-enhanced traffic forecasting with conformal calibration, *IEEE Access* (2026) | `ieeeaccess2026trafficqcp` |
| — | Data re-uploading QML for traffic forecasting, arXiv:2501.12776 | `reuploading2025traffic` |
| — | Qmes / no-signal dataset filtering (2026) | `qmes2026` |
| — | Fail-closed quantum classifier audit with permutation controls (2026) | `failclosed2026` |

Use `\usepackage{amsmath,booktabs,graphicx,hyperref}` and a standard
`\bibliographystyle{plain}` or `IEEEtran` if available.

---

## 9. Claims policy — do NOT write these

- ❌ “The quantum model improves traffic prediction on the Kaggle dataset.”
- ❌ “We demonstrate quantum advantage.”
- ❌ “We ran on D-Wave / IBM hardware.” (It was a **simulator**.)
- ❌ “The energy measurements show quantum is more efficient.” (`ε` is an assumption.)
- ❌ “Coverage is exactly 90% on every split.” (It is a **marginal** guarantee; positive-control empirical coverage is 0.873.)

Always say:

- ✅ “On this dataset, the quantum and classical heads are at chance level;
  the gate correctly abstains.”
- ✅ “The positive control is synthetic and demonstrates pipeline behaviour
  under a known nonlinear law.”
- ✅ “Simulator-based study; energy is parameterised.”

---

## 10. Agent workflow checklist

1. Read this README and `qml_traffic/README.md`.
2. Open `qml_traffic/results/metrics.json` and verify every number you type.
3. Create `paper/main.tex` and `paper/references.bib`.
4. Use the tables and captions in §5–§6; do not recompute or invent numbers.
5. Compile with `pdflatex → bibtex → pdflatex → pdflatex`.
6. Sanity-check: every claimed percentage appears in `metrics.json`; no
   quantum-advantage claim; simulator and synthetic-control caveats present.

*End of handoff.*
