"""Compare sensor and feature variants and estimate paired gains."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest
from sklearn.metrics import confusion_matrix

from .artifacts import save_figure, save_table
from .constants import LABELS, SEED
from .evaluation import metrics


def f1_from_matrices(matrices):
    tp = matrices.diagonal(axis1=-2, axis2=-1)
    denom = matrices.sum(axis=-1) + matrices.sum(axis=-2)
    return np.divide(2 * tp, denom, out=np.zeros_like(denom, dtype=float), where=denom != 0).mean(axis=-1)


def analyze_contributions(x, y, subjects, variants, main, predictions, out, figures):
    rows = []
    for name, (model, columns, cv_value) in variants.items():
        predictions[name] = predictions[main] if name == "all_features" else model.predict(x[columns])
        reducer = model.named_steps.get("reduce")
        n_features = len(columns)
        if isinstance(reducer, PCA):
            n_features = int(reducer.n_components_)
        elif isinstance(reducer, SelectKBest):
            n_features = int(reducer.k)
        rows.append({"features": name, "input_columns": len(columns), "model_dimensions": n_features,
                     "cv_macro_f1": cv_value, **metrics(y, predictions[name])})
    save_table(pd.DataFrame(rows), out / "feature_ablation.csv")
    ablation_columns = ["test_row_zero_based", "subject", "actual", *variants]
    save_table(predictions[ablation_columns], out / "ablation_predictions.csv")
    people = sorted(subjects.unique())
    person_matrices = {}
    for name in ("acceleration", "gyroscope", "inertial_no_angles", "all_features"):
        person_matrices[name] = np.stack([
            confusion_matrix(y[subjects == person], predictions.loc[subjects == person, name], labels=LABELS)
            for person in people
        ])
    draws = np.random.default_rng(SEED).integers(len(people), size=(2000, len(people)))
    interval_rows = []
    for base in ("acceleration", "gyroscope"):
        fusion = person_matrices["inertial_no_angles"]
        baseline = person_matrices[base]
        differences = f1_from_matrices(fusion[draws].sum(axis=1)) - f1_from_matrices(baseline[draws].sum(axis=1))
        lo, hi = np.percentile(differences, [2.5, 97.5])
        interval_rows.append({
            "contrast": f"inertial_no_angles_minus_{base}",
            "macro_f1_difference": f1_from_matrices(fusion.sum(axis=0)) - f1_from_matrices(baseline.sum(axis=0)),
            "percentile_2_5": lo, "percentile_97_5": hi, "subject_bootstrap_draws": len(draws),
        })
    save_table(pd.DataFrame(interval_rows), out / "sensor_gain_bootstrap.csv")
    main_matrices = person_matrices["all_features"]
    save_table(pd.DataFrame({
        "subject": people, "windows": main_matrices.sum(axis=(1, 2)),
        "accuracy": main_matrices.trace(axis1=1, axis2=2) / main_matrices.sum(axis=(1, 2)),
        "macro_f1": f1_from_matrices(main_matrices),
    }), out / "subject_metrics.csv")

    display = {
        "acceleration": "Accelerometer", "gyroscope": "Gyroscope",
        "inertial_no_angles": "Both sensors, no angles", "all_features": "All features",
        "time": "Time domain", "frequency": "Frequency domain",
    }
    summary = pd.DataFrame(rows).set_index("features").loc[list(display)].iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.8, 3.25), layout="constrained")
    ax.barh([display[name] for name in summary.index], summary["macro_f1"], color="#587b96")
    for i, value in enumerate(summary["macro_f1"]):
        ax.text(value + 0.012, i, f"{value:.2%}", va="center", fontsize=8)
    ax.set(xlim=(0, 1.10), xticks=np.arange(0, 1.01, 0.2), xlabel="Test macro-F1")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)
    save_figure(fig, figures / "sensor_comparison.png")
