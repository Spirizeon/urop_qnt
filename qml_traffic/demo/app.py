#!/usr/bin/env python3
"""Live Streamlit demo for signal-checked quantum conformal traffic prediction.

Run from the project root with ./demo/run_demo.sh (or see README.md).
Every slider change evaluates one 6-qubit circuit on a simulator and renders
the quantum features, conformal intervals, tail alert, and gate status.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pennylane as qml
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from solution import NUMERIC, TIME_CODE, TIME_LEVELS, _qfeature  # noqa: E402

ARTIFACTS = ROOT / "results" / "demo_artifacts.npz"
METRICS = ROOT / "results" / "metrics.json"
DATA = ROOT / "data" / "traffic_dataset.csv"

st.set_page_config(
    page_title="Quantum Traffic Reliability Demo",
    page_icon="🚦",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_bundle():
    z = np.load(ARTIFACTS)
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    return {
        "mean": z["scaler_mean"],
        "scale": z["scaler_scale"],
        "coef": z["ridge_coef"],
        "tau": float(z["tau"]),
        "half": float(z["conformal_half"]),
        "m_lo": float(z["marginal_lo"]),
        "m_hi": float(z["marginal_hi"]),
        "gate_p": float(z["gate_p"]),
        "gate_alignment": float(z["gate_alignment"]),
        "gate_null": z["gate_null"],
        "names": [str(x) for x in z["feature_names"]],
        "alpha": float(z["alpha"]),
        "ex_num": z["example_num"],
        "ex_time": z["example_time"],
        "metrics": metrics,
    }


B = load_bundle()


def encode_and_predict(raw: np.ndarray, time_code: int):
    """Encode one traffic state, run the QNode, and return all predictions."""
    scaled = np.clip((raw - B["mean"]) / B["scale"], -3.0, 3.0)
    bits = np.array([(time_code >> 1) & 1, time_code & 1], dtype=float)
    angles = np.hstack([scaled * (np.pi / 3.0), bits * np.pi])
    phi = np.asarray(_qfeature(angles), dtype=float)
    yhat = float(phi @ B["coef"][:-1] + B["coef"][-1])
    q_lo, q_hi = max(0.0, yhat - B["half"]), yhat + B["half"]
    return angles, phi, yhat, q_lo, q_hi


def number_line(yhat, q_lo, q_hi, m_lo, m_hi, tau):
    fig, ax = plt.subplots(figsize=(11, 2.4))
    xmax = max(tau, q_hi, m_hi, yhat) + 25.0
    ax.hlines(0, 0, xmax, color="#888888", lw=1)

    ax.hlines(0.28, m_lo, m_hi, color="#888888", lw=12, alpha=0.45,
              label="marginal conformal (deployed)")
    ax.hlines(-0.28, q_lo, q_hi, color="#1f77b4", lw=12, alpha=0.65,
              label="quantum kernel (what-if)")
    ax.plot(yhat, 0, marker="o", ms=10, color="#d62728",
            label="quantum point prediction")
    ax.axvline(tau, color="black", ls="--", lw=1.2)
    ax.text(tau, 0.62, f"tail threshold τ = {tau:.1f} s",
            ha="center", fontsize=9)

    ax.set_yticks([])
    ax.set_ylim(-0.7, 0.85)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("waiting time (seconds)")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    return fig


def gate_plot():
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.hist(B["gate_null"], bins=30, color="#6baed6", alpha=0.75,
            edgecolor="white", label="permutation null (B=500)")
    ax.axvline(B["gate_alignment"], color="#d62728", lw=2,
               label=f"observed (p = {B['gate_p']:.3f})")
    ax.set_xlabel("centred kernel–target alignment")
    ax.set_ylabel("frequency")
    ax.set_title("Quantum signal gate on the Kaggle waiting-time target")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Sidebar: live inputs
# --------------------------------------------------------------------------- #
st.sidebar.header("Live intersection state")
examples = ["Custom"] + [f"Example row {i + 1}" for i in range(len(B["ex_num"]))]
choice = st.sidebar.selectbox("Quick examples", examples)
suffix = choice.replace(" ", "_").replace("-", "_")

if choice == "Custom":
    defaults = dict(vc=80.0, sp=50.0, occ=50.0, fr=995.0, tod="evening")
else:
    i = int(choice.split()[-1]) - 1
    defaults = dict(
        vc=float(B["ex_num"][i, 0]),
        sp=float(B["ex_num"][i, 1]),
        occ=float(B["ex_num"][i, 2]),
        fr=float(B["ex_num"][i, 3]),
        tod=TIME_LEVELS[int(B["ex_time"][i])],
    )

vehicle_count = st.sidebar.slider("vehicle_count", 13.0, 144.0,
                                  defaults["vc"], 1.0, key=f"vc_{suffix}")
average_speed = st.sidebar.slider("average_speed (km/h)", 0.0, 120.0,
                                  defaults["sp"], 0.5, key=f"sp_{suffix}")
lane_occupancy = st.sidebar.slider("lane_occupancy (%)", 0.0, 100.0,
                                   defaults["occ"], 0.5, key=f"occ_{suffix}")
flow_rate = st.sidebar.slider("flow_rate (veh/h)", 430.0, 1559.0,
                              defaults["fr"], 1.0, key=f"fr_{suffix}")
time_of_day = st.sidebar.selectbox("time_of_day", TIME_LEVELS,
                                   index=TIME_LEVELS.index(defaults["tod"]),
                                   key=f"tod_{suffix}")

raw = np.array([vehicle_count, average_speed, lane_occupancy, flow_rate])
angles, phi, yhat, q_lo, q_hi = encode_and_predict(raw, TIME_CODE[time_of_day])

# --------------------------------------------------------------------------- #
# Main area
# --------------------------------------------------------------------------- #
st.title("🚦 Signal-checked quantum conformal traffic prediction")
st.caption(
    "Live 6-qubit simulator demo · change any input in the sidebar · "
    "one circuit evaluation per update"
)

if B["gate_p"] > 0.05:
    st.warning(
        f"**Deployment gate: QPU OFF** — permutation p = {B['gate_p']:.3f} > 0.05. "
        "The audited telemetry carries no detectable signal, so the deployed "
        "predictor is the **marginal conformal interval** (grey band). All "
        "quantum outputs below are explicitly labelled *what-if* counterfactuals."
    )
else:
    st.success(f"**Deployment gate: QPU ON** — permutation p = {B['gate_p']:.3f}.")

c1, c2, c3 = st.columns(3)
c1.metric("Deployed interval (marginal)",
          f"{B['m_lo']:.0f}–{B['m_hi']:.0f} s",
          help="Distribution-free ≈90% conformal coverage; chosen by the gate.")
c2.metric("Quantum what-if interval",
          f"{q_lo:.0f}–{q_hi:.0f} s",
          help="Counterfactual: split-conformal interval of the quantum ridge head.")
c3.metric("Quantum point prediction", f"{yhat:.1f} s",
          delta=f"{yhat - B['tau']:+.1f} s vs tail τ")

st.pyplot(number_line(yhat, q_lo, q_hi, B["m_lo"], B["m_hi"], B["tau"]))

deployed_alert = B["m_hi"] > B["tau"]
quantum_alert = q_hi > B["tau"]
a1, a2 = st.columns(2)
a1.write(
    f"**Deployed tail alert:** {'🔴 TRIGGERED' if deployed_alert else '🟢 clear'} "
    f"(upper bound {B['m_hi']:.1f} s vs τ = {B['tau']:.1f} s)"
)
a2.write(
    f"**Quantum what-if alert:** {'🔴 TRIGGERED' if quantum_alert else '🟢 clear'} "
    f"(upper bound {q_hi:.1f} s)"
)

tabs = st.tabs(["Quantum state", "Signal gate", "Results", "Method", "About"])

with tabs[0]:
    st.subheader("Quantum feature map readout")
    st.caption(
        "Twelve expectation values from a 6-qubit, two-layer data-re-uploading "
        "circuit. These are the features fed to the ridge head."
    )
    st.bar_chart(pd.Series(phi, index=B["names"]), height=320)
    with st.expander("Encoded angles and circuit diagram"):
        st.code(
            "angles = [" + ", ".join(f"{a:.3f}" for a in angles) + "]",
            language="text",
        )
        try:
            st.code(qml.draw(_qfeature)(angles), language="text")
        except Exception as exc:  # pragma: no cover - depends on PennyLane version
            st.caption(f"Circuit drawing unavailable: {exc}")

with tabs[1]:
    st.subheader("Why the QPU is switched off")
    st.pyplot(gate_plot())
    st.markdown(
        f"Observed alignment **{B['gate_alignment']:+.3f}**, "
        f"p = **{B['gate_p']:.3f}** over 500 label permutations. "
        "The observed statistic sits inside the null distribution: the "
        "published features do not predict `waiting_time`. The positive "
        "control (synthetic nonlinear target on the same telemetry) gives "
        "p = 0.002 and activates the gate."
    )

with tabs[2]:
    st.subheader("Conformal results on the Kaggle target")
    real = B["metrics"]["real_data"]["models"]
    rows = [
        {
            "Model": name,
            "Coverage": f"{m['coverage']:.3f}",
            "Mean width (s)": f"{m['mean_width']:.2f}",
            "MAE (s)": f"{m['mae']:.2f}",
            "R²": f"{m['r2']:+.4f}",
            "Tail AUC": f"{m['tail_auc']:.3f}",
        }
        for name, m in real.items()
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("Positive control (synthetic target on the same X)")
    syn = B["metrics"]["positive_control"]["models"]
    rows = [
        {
            "Model": name,
            "Coverage": f"{m['coverage']:.3f}",
            "Mean width (s)": f"{m['mean_width']:.2f}",
            "R²": f"{m['r2']:+.4f}",
            "Tail AUC": f"{m['tail_auc']:.3f}",
        }
        for name, m in syn.items()
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("Dataset audit")
    df = pd.read_csv(DATA, index_col=0)
    corr = df[NUMERIC].corrwith(df["waiting_time"])
    st.bar_chart(corr, height=260)
    st.caption("Feature–target Pearson correlations on all 10,000 rows (|r| < 0.02).")

with tabs[3]:
    st.subheader("Method")
    st.markdown(
        "**Encoding.** Four standardised numeric features are clipped to "
        "`[-3, 3]` and mapped to `RY` angles in `[-π, π]`; `time_of_day` is "
        "encoded as two binary angles on two further qubits."
    )
    st.latex(r"U_\ell(x)=\prod_{\mathrm{CNOT}}\prod_i RZ_i(x_{i+1})\prod_{\mathrm{CNOT}}\prod_i RY_i(x_i)")
    st.markdown(
        "**Readout.** 12 expectation values form the quantum feature vector:"
    )
    st.latex(r"\phi(x)=\big(\langle Z_i\rangle_{i=0}^{5},\;\langle Z_i Z_{i+1}\rangle_{i=0}^{5}\big)")
    st.markdown(
        "**Head and conformal layer.** Ridge regression on `[φ(x), 1]` "
        "predicts waiting time; held-out absolute residuals give the "
        "finite-sample conformal half-width."
    )
    st.latex(r"C_\alpha(x)=\big[\max(0,\hat W-\hat q_{1-\alpha}),\;\hat W+\hat q_{1-\alpha}\big],\quad \mathbb{P}(W\in C_\alpha)\ge 1-\alpha")
    st.markdown(
        "**Gate.** Centred kernel–target alignment is compared against 500 "
        "label permutations; the quantum subroutine is deployed only when "
        "`p ≤ 0.05`."
    )
    st.latex(r"p=\frac{1+\#\{b:\mathcal{A}_b\ge\mathcal{A}_{\mathrm{obs}}\}}{B+1}")

with tabs[4]:
    st.subheader("About this demo")
    st.markdown(
        """
        This UI is an interactive front-end for the experiment in
        `qml_traffic/`. It loads precomputed scaler, ridge, conformal, and
        gate artifacts from `results/demo_artifacts.npz`; each slider change
        runs **one** 6-qubit circuit on the PennyLane Lightning simulator.

        - Source code: `qml_traffic/src/solution.py`
        - Full numbers: `qml_traffic/results/metrics.json`
        - Paper handoff: `README.md` at the repository root
        - Repository: `https://github.com/Spirizeon/urop_qnt`

        **Honesty note:** no quantum advantage is claimed on the Kaggle
        target. The gate abstains, and the quantum trace is a counterfactual
        illustration only. The positive control is synthetic, not Kaggle data.
        """
    )
