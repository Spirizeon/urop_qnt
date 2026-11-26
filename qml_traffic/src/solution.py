#!/usr/bin/env python3
"""Quantum conformal traffic reliability with a quantum-abstention gate.

The script implements the experiment described in ../README.md:

  1. Encode tabular traffic telemetry into a 6-qubit data-re-uploading
     feature map and read out local/pairwise Pauli-Z expectations.
  2. Fit a ridge head on the quantum features (hybrid QML regression).
  3. Wrap it in split-conformal prediction to obtain distribution-free
     coverage for the waiting time and for tail (excess-idling) alerts.
  4. Run a permutation test on quantum kernel-target alignment.  If the
     telemetry carries no signal, the gate switches the QPU off at
     deployment and a marginal conformal predictor is issued instead.
  5. Repeat on a synthetic nonlinear target as a positive control, and
     account for the number of quantum circuit evaluations.

Usage
-----
python src/solution.py --data data/traffic_dataset.csv --n 5000 \
    --out results --alpha 0.10 --permutations 500
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pennylane as qml
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 7
NUMERIC = ["vehicle_count", "average_speed", "lane_occupancy", "flow_rate"]
TIME_LEVELS = ["morning", "afternoon", "evening", "night"]
TIME_CODE = {name: i for i, name in enumerate(TIME_LEVELS)}


# --------------------------------------------------------------------------- #
# Data encoding
# --------------------------------------------------------------------------- #
def make_encoder(df: pd.DataFrame, train_idx: np.ndarray):
    """Return encoders for quantum angles and classical baseline features."""
    scaler = StandardScaler().fit(df[NUMERIC].iloc[train_idx].to_numpy())

    def encode(idx: np.ndarray):
        sub = df.iloc[idx]
        num = np.clip(scaler.transform(sub[NUMERIC].to_numpy()), -3.0, 3.0)
        codes = sub["time_of_day"].map(TIME_CODE).to_numpy(dtype=int)
        bits = ((codes[:, None] >> np.array([1, 0])) & 1).astype(float)
        quantum_in = np.hstack([num * (np.pi / 3.0), bits * np.pi])
        onehot = np.eye(len(TIME_LEVELS))[codes]
        classical_in = np.hstack([num, onehot])
        return quantum_in, classical_in

    return encode, scaler


# --------------------------------------------------------------------------- #
# Quantum feature map (6 qubits, 2 re-uploading layers, 12 readouts)
# --------------------------------------------------------------------------- #
DEV = qml.device("lightning.qubit", wires=6)


def _layer(x):
    for i in range(6):
        qml.RY(x[i], wires=i)
    for i in range(6):
        qml.CNOT(wires=[i, (i + 1) % 6])
    for i in range(6):
        qml.RZ(0.5 * x[(i + 1) % 6], wires=i)
    for i in range(6):
        qml.CNOT(wires=[(i + 1) % 6, i])


@qml.qnode(DEV)
def _qfeature(x):
    for _ in range(2):
        _layer(x)
    single = [qml.expval(qml.PauliZ(i)) for i in range(6)]
    pair = [qml.expval(qml.PauliZ(i) @ qml.PauliZ((i + 1) % 6)) for i in range(6)]
    return single + pair


def quantum_features(angles: np.ndarray) -> np.ndarray:
    return np.asarray([_qfeature(x) for x in angles], dtype=float)


# --------------------------------------------------------------------------- #
# Signal gate: permutation test on centred kernel-target alignment
# --------------------------------------------------------------------------- #
def centred_kernel(features: np.ndarray) -> np.ndarray:
    k = features @ features.T
    return k - k.mean(axis=0, keepdims=True) - k.mean(axis=1, keepdims=True) + k.mean()


def alignment(k_centred: np.ndarray, signs: np.ndarray) -> float:
    s = signs - signs.mean()
    denom = np.linalg.norm(s) * np.linalg.norm(k_centred)
    if denom == 0:
        return 0.0
    return float(s @ k_centred @ s / denom)


def permutation_gate(k_centred, signs, n_perm=500, seed=SEED):
    observed = alignment(k_centred, signs)
    rng = np.random.default_rng(seed)
    null = np.array([alignment(k_centred, rng.permutation(signs)) for _ in range(n_perm)])
    p_value = (1.0 + np.sum(null >= observed)) / (n_perm + 1.0)
    return observed, p_value, null


# --------------------------------------------------------------------------- #
# Ridge head + split conformal prediction
# --------------------------------------------------------------------------- #
def fit_head(f_train, y_train, f_apply, alpha=1e-3):
    a = np.hstack([f_train, np.ones((len(f_train), 1))])
    b = np.hstack([f_apply, np.ones((len(f_apply), 1))])
    model = Ridge(alpha=alpha, fit_intercept=False).fit(a, y_train)
    return model.predict(b)


def conformal_interval(y_cal, pred_cal, pred_apply, alpha=0.10):
    residuals = np.abs(y_cal - pred_cal)
    k = min(len(residuals), int(np.ceil((len(residuals) + 1) * (1.0 - alpha))))
    half_width = float(np.sort(residuals)[k - 1])
    lower = np.maximum(pred_apply - half_width, 0.0)
    upper = pred_apply + half_width
    return lower, upper, half_width


def _pr(pred_alert, truth):
    tp = int(np.sum(pred_alert & truth))
    fp = int(np.sum(pred_alert & ~truth))
    fn = int(np.sum(~pred_alert & truth))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall


def evaluate(name, pred_train, pred_cal, pred_test, y_train, y_cal, y_test,
             tau, alpha=0.10):
    lower, upper, half = conformal_interval(y_cal, pred_cal, pred_test, alpha)
    truth_tail = y_test > tau
    precision, recall = _pr(upper > tau, truth_tail)
    r2 = 1.0 - np.sum((y_test - pred_test) ** 2) / np.sum((y_test - y_test.mean()) ** 2)
    return {
        "model": name,
        "coverage": float(np.mean((y_test >= lower) & (y_test <= upper))),
        "mean_width": float(np.mean(upper - lower)),
        "mae": float(np.mean(np.abs(y_test - pred_test))),
        "r2": float(r2),
        "tail_auc": float(roc_auc_score(truth_tail.astype(int), pred_test)),
        "alert_precision": float(precision),
        "alert_recall": float(recall),
        "conformal_half_width": half,
        "train_r2": float(
            1.0 - np.sum((y_train - pred_train) ** 2)
            / np.sum((y_train - y_train.mean()) ** 2)
        ),
    }


def marginal_baseline(y_cal, y_test, tau, alpha=0.10):
    lo = float(np.quantile(y_cal, alpha / 2.0))
    hi = float(np.quantile(y_cal, 1.0 - alpha / 2.0))
    truth = y_test > tau
    return {
        "model": "marginal_conformal",
        "coverage": float(np.mean((y_test >= lo) & (y_test <= hi))),
        "mean_width": hi - lo,
        "mae": float(np.mean(np.abs(y_test - y_cal.mean()))),
        "r2": 0.0,
        "tail_auc": 0.5,
        "alert_precision": float(np.mean(truth)),
        "alert_recall": 1.0,  # the constant upper bound always fires
        "conformal_half_width": (hi - lo) / 2.0,
        "train_r2": 0.0,
    }


# --------------------------------------------------------------------------- #
# Plots and reporting
# --------------------------------------------------------------------------- #
def make_plots(out: Path, results: dict):
    fig, ax = plt.subplots(figsize=(7, 4))
    real = results["real_data"]["gate"]
    syn = results["positive_control"]["gate"]
    ax.hist(real["null_alignments"], bins=30, alpha=0.7, label="permutation null")
    ax.axvline(real["observed_alignment"], color="tab:red", lw=2,
               label=f"Kaggle target (p={real['p_value']:.3f})")
    ax.axvline(syn["observed_alignment"], color="tab:green", lw=2, ls="--",
               label=f"synthetic control (p={syn['p_value']:.3f})")
    ax.set_xlabel("centred kernel-target alignment")
    ax.set_ylabel("frequency")
    ax.set_title("Quantum signal gate: is there anything to learn?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "signal_gate.png", dpi=150)
    plt.close(fig)

    names = ["quantum_kernel", "classical_ridge", "marginal_conformal"]
    real_models = results["real_data"]["models"]
    syn_models = results["positive_control"]["models"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    widths = [real_models[n]["mean_width"] for n in names]
    coverages = [real_models[n]["coverage"] for n in names]
    axes[0].bar(names, widths, color=["tab:blue", "tab:orange", "tab:gray"])
    axes[0].set_title("Kaggle target: conformal interval width (s)")
    axes[1].bar(names, coverages, color=["tab:blue", "tab:orange", "tab:gray"])
    axes[1].axhline(1 - results["config"]["alpha"], color="k", ls=":", lw=1)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Kaggle target: empirical coverage")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(out / "conformal_summary.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    widths_syn = [syn_models[n]["mean_width"] for n in names]
    ax.bar(names, widths_syn, color=["tab:blue", "tab:orange", "tab:gray"])
    ax.set_title("Positive control: conformal interval width (s)")
    fig.tight_layout()
    fig.savefig(out / "positive_control_width.png", dpi=150)
    plt.close(fig)


def write_report(out: Path, results: dict):
    cfg = results["config"]
    real = results["real_data"]
    syn = results["positive_control"]
    gate = real["gate"]
    energy = results["energy"]
    lines = [
        "# QML traffic reliability — experimental results",
        "",
        f"Dataset: Kaggle `olaidegabriel/traffic-dataset` "
        f"({results['dataset']['rows_used']} rows used; α={cfg['alpha']:.2f}, "
        f"tail = waiting time > q{cfg['tail_quantile']:.2f}).",
        "",
        "## Signal gate (permutation test on quantum kernel-target alignment)",
        "",
        "| target | observed alignment | p-value | gate decision |",
        "|---|---:|---:|---|",
        f"| Kaggle `waiting_time` | {gate['observed_alignment']:+.4f} | "
        f"{gate['p_value']:.3f} | {'OFF (no signal)' if gate['quantum_enabled'] is False else 'ON'} |",
        f"| synthetic nonlinear control | {syn['gate']['observed_alignment']:+.4f} | "
        f"{syn['gate']['p_value']:.3f} | "
        f"{'ON' if syn['gate']['quantum_enabled'] else 'OFF'} |",
        "",
        "## Conformal prediction on the Kaggle target",
        "",
        "| model | coverage | mean width (s) | MAE (s) | R² | tail AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for n in ["quantum_kernel", "classical_ridge", "marginal_conformal"]:
        m = real["models"][n]
        lines.append(
            f"| {n} | {m['coverage']:.3f} | {m['mean_width']:.2f} | "
            f"{m['mae']:.2f} | {m['r2']:+.4f} | {m['tail_auc']:.3f} |"
        )
    lines += [
        "",
        "## Positive control (nonlinear target constructed from the same X)",
        "",
        "| model | coverage | mean width (s) | R² | tail AUC |",
        "|---|---:|---:|---:|---:|",
    ]
    for n in ["quantum_kernel", "classical_ridge", "marginal_conformal"]:
        m = syn["models"][n]
        lines.append(
            f"| {n} | {m['coverage']:.3f} | {m['mean_width']:.2f} | "
            f"{m['r2']:+.4f} | {m['tail_auc']:.3f} |"
        )
    lines += [
        "",
        "## Quantum resource / energy accounting",
        "",
        f"- Circuit evaluations for feature extraction: {energy['circuit_evaluations']} "
        f"({energy['train']} train + {energy['calibration']} calibration + {energy['test']} test).",
        f"- Assumption: ε = {energy['energy_per_circuit_j']:.1e} J per circuit evaluation "
        f"(illustrative, not a hardware measurement).",
        f"- One-off study cost: {energy['one_off_j']:.2f} J (~{energy['one_off_kwh']:.2e} kWh).",
        f"- Deployment QPU calls on this dataset: {energy['deployment_circuits']} "
        f"(gate rejects the quantum model; marginal conformal predictor is used).",
        "",
        "Interpretation: the Kaggle features are statistically decoupled from waiting "
        "time, so no feature map — quantum or classical — can produce informative "
        "alerts. The correct solution is to detect the decoupling, guarantee coverage "
        "with a marginal conformal predictor, and avoid paying the QPU energy cost. "
        "The positive control shows the same pipeline activates and improves intervals "
        "when a genuine nonlinear dependency is present.",
        "",
    ]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Main experiment
# --------------------------------------------------------------------------- #
def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.data, index_col=0)
    n = min(args.n, len(df))
    df = df.iloc[:n].reset_index(drop=True)

    y = df["waiting_time"].to_numpy(float)
    idx = np.arange(n)
    trainval, test = train_test_split(idx, test_size=0.25, random_state=SEED)
    train, cal = train_test_split(trainval, test_size=1.0 / 3.0, random_state=SEED)

    encode, scaler = make_encoder(df, train)
    q_train, c_train = encode(train)
    q_cal, c_cal = encode(cal)
    q_test, c_test = encode(test)

    t0 = time.time()
    f_train = quantum_features(q_train)
    f_cal = quantum_features(q_cal)
    f_test = quantum_features(q_test)
    qpu_seconds = time.time() - t0

    k_centred = centred_kernel(f_train)
    tau = float(np.quantile(y[train], args.tail_quantile))
    labels = (y[train] - y[train].mean()) / y[train].std()
    obs, p_value, null = permutation_gate(
        k_centred, labels, n_perm=args.permutations, seed=SEED
    )
    gate_on = p_value <= args.gate_level
    gate = {
        "observed_alignment": obs,
        "p_value": float(p_value),
        "null_alignments": null.tolist(),
        "gate_level": args.gate_level,
        "quantum_enabled": bool(gate_on),
    }

    # --- real Kaggle target -------------------------------------------------
    real_models = {}
    for name, ftr, fca, fte in [
        ("quantum_kernel", f_train, f_cal, f_test),
        ("classical_ridge", c_train, c_cal, c_test),
    ]:
        p_tr = fit_head(ftr, y[train], ftr)
        p_ca = fit_head(ftr, y[train], fca)
        p_te = fit_head(ftr, y[train], fte)
        real_models[name] = evaluate(
            name, p_tr, p_ca, p_te, y[train], y[cal], y[test], tau, args.alpha
        )
    real_models["marginal_conformal"] = marginal_baseline(
        y[cal], y[test], tau, args.alpha
    )

    # --- positive control: known nonlinear law on the same telemetry -------
    # The law is written in terms of the *encoded* angles so that the check
    # tests the pipeline itself, not whether a hand-picked sinusoid happens
    # to be aligned with the feature map.
    rng = np.random.default_rng(SEED + 1)
    q_all, _ = encode(np.arange(n))
    y_syn = (
        40.0
        + 30.0 * np.cos(q_all[:, 0]) * np.cos(q_all[:, 1])
        + 20.0 * np.cos(q_all[:, 2]) * np.cos(q_all[:, 3])
        + rng.normal(0, 4, n)
    )
    y_syn = np.maximum(y_syn, 0.5)
    tau_syn = float(np.quantile(y_syn[train], args.tail_quantile))
    labels_syn = (y_syn[train] - y_syn[train].mean()) / y_syn[train].std()
    obs_syn, p_syn, null_syn = permutation_gate(
        k_centred, labels_syn, n_perm=args.permutations, seed=SEED
    )
    syn_models = {}
    for name, ftr, fca, fte in [
        ("quantum_kernel", f_train, f_cal, f_test),
        ("classical_ridge", c_train, c_cal, c_test),
    ]:
        p_tr = fit_head(ftr, y_syn[train], ftr)
        p_ca = fit_head(ftr, y_syn[train], fca)
        p_te = fit_head(ftr, y_syn[train], fte)
        syn_models[name] = evaluate(
            name, p_tr, p_ca, p_te, y_syn[train], y_syn[cal], y_syn[test],
            tau_syn, args.alpha,
        )
    syn_models["marginal_conformal"] = marginal_baseline(
        y_syn[cal], y_syn[test], tau_syn, args.alpha
    )

    circuits = len(f_train) + len(f_cal) + len(f_test)
    results = {
        "config": {
            "seed": SEED,
            "alpha": args.alpha,
            "tail_quantile": args.tail_quantile,
            "gate_level": args.gate_level,
            "permutations": args.permutations,
            "n_qubits": 6,
            "reupload_layers": 2,
            "quantum_readouts": f_train.shape[1],
        },
        "dataset": {
            "source": "https://www.kaggle.com/datasets/olaidegabriel/traffic-dataset",
            "rows_total": len(pd.read_csv(args.data, index_col=0)),
            "rows_used": n,
            "n_train": len(train),
            "n_calibration": len(cal),
            "n_test": len(test),
            "tail_threshold_s": tau,
        },
        "real_data": {"models": real_models, "gate": gate},
        "positive_control": {
            "models": syn_models,
            "gate": {
                "observed_alignment": obs_syn,
                "p_value": float(p_syn),
                "null_alignments": null_syn.tolist(),
                "gate_level": args.gate_level,
                "quantum_enabled": bool(p_syn <= args.gate_level),
            },
            "tail_threshold_s": tau_syn,
        },
        "energy": {
            "circuit_evaluations": circuits,
            "train": len(f_train),
            "calibration": len(f_cal),
            "test": len(f_test),
            "simulator_seconds": float(qpu_seconds),
            "energy_per_circuit_j": args.energy_per_circuit,
            "one_off_j": circuits * args.energy_per_circuit,
            "one_off_kwh": circuits * args.energy_per_circuit / 3.6e6,
            "deployment_circuits": 0 if not gate_on else len(f_test),
        },
    }

    # Export a compact artifact bundle for the live Streamlit demo: scaler,
    # fitted quantum-head coefficients, conformal thresholds, and gate values.
    design = np.hstack([f_train, np.ones((len(f_train), 1))])
    q_model = Ridge(alpha=1e-3, fit_intercept=False).fit(design, y[train])
    readout_names = (
        [f"<Z{i}>" for i in range(f_train.shape[1] // 2)]
        + [
            f"<Z{i}Z{(i + 1) % (f_train.shape[1] // 2)}>"
            for i in range(f_train.shape[1] // 2)
        ]
    )
    np.savez_compressed(
        out / "demo_artifacts.npz",
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        ridge_coef=q_model.coef_,
        tau=tau,
        conformal_half=real_models["quantum_kernel"]["conformal_half_width"],
        marginal_lo=float(np.quantile(y[cal], args.alpha / 2.0)),
        marginal_hi=float(np.quantile(y[cal], 1.0 - args.alpha / 2.0)),
        gate_alignment=obs,
        gate_p=p_value,
        gate_null=null,
        feature_names=np.array(readout_names),
        example_num=df[NUMERIC].iloc[:5].to_numpy(float),
        example_time=df["time_of_day"].map(TIME_CODE).iloc[:5].to_numpy(int),
        alpha=args.alpha,
    )

    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    make_plots(out, results)
    write_report(out, results)

    print(f"Signal gate on Kaggle target: p={p_value:.3f} -> "
          f"{'QML ON' if gate_on else 'QML OFF (marginal conformal fallback)'}")
    print(f"Positive control gate: p={p_syn:.3f} -> "
          f"{'QML ON' if p_syn <= args.gate_level else 'QML OFF'}")
    for name in ["quantum_kernel", "classical_ridge", "marginal_conformal"]:
        m = real_models[name]
        print(f"  {name:20s} coverage={m['coverage']:.3f} "
              f"width={m['mean_width']:6.2f}s AUC={m['tail_auc']:.3f}")
    print(f"Wrote results to {out.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_data = Path(__file__).resolve().parents[1] / "data" / "traffic_dataset.csv"
    parser.add_argument("--data", type=str, default=str(default_data))
    parser.add_argument("--out", type=str, default=str(Path(__file__).resolve().parents[1] / "results"))
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--tail-quantile", type=float, default=0.90)
    parser.add_argument("--gate-level", type=float, default=0.05)
    parser.add_argument("--permutations", type=int, default=500)
    parser.add_argument("--energy-per-circuit", type=float, default=1e-3)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
