"""Evaluate classifiers on the held-out subjects and record their errors."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from .artifacts import save_figure, save_table
from .constants import LABELS, SHORT


def metrics(y, pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, labels=LABELS, average="macro", zero_division=0,
    )
    return {"accuracy": accuracy_score(y, pred), "macro_precision": precision,
            "macro_recall": recall, "macro_f1": f1}


def evaluate_models(x, y, subjects, models, main, out, figures):
    rows, classes = [], []
    predictions = pd.DataFrame({"test_row_zero_based": np.arange(len(y)), "subject": subjects, "actual": y})
    for name, model in models.items():
        pred = model.predict(x)
        predictions[name] = pred
        rows.append({"model": name, **metrics(y, pred)})
        report = classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0)
        classes.extend({"model": name, "activity": label, **report[label]} for label in LABELS)
    save_table(pd.DataFrame(rows).sort_values("macro_f1", ascending=False), out / "test_metrics.csv")
    save_table(pd.DataFrame(classes), out / "class_metrics.csv")
    save_table(predictions, out / "test_predictions.csv")
    matrix = confusion_matrix(y, predictions[main], labels=LABELS)
    norms = matrix / matrix.sum(axis=1, keepdims=True)
    save_table(pd.DataFrame(matrix, index=pd.Index(LABELS, name="actual"), columns=LABELS),
               out / "confusion_matrix.csv", index=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.55), layout="constrained")
    im = ax.imshow(norms, cmap="Blues", vmin=0, vmax=1)
    for ix, row in enumerate(matrix):
        for jx, count in enumerate(row):
            ax.text(jx, ix, f"{count}\n{norms[ix, jx]:.1%}", ha="center", va="center",
                    fontsize=8, color="white" if norms[ix, jx] > 0.52 else "#172d40")
    ax.set(xticks=range(6), yticks=range(6), xticklabels=SHORT, yticklabels=SHORT,
           xlabel="Predicted activity", ylabel="Actual activity")
    ax.tick_params(axis="x", labelrotation=25)
    fig.colorbar(im, ax=ax, fraction=0.047, pad=0.045, label="Within-class proportion")
    save_figure(fig, figures / "confusion_matrix.png")
    errors = pd.DataFrame([
        {"actual": actual, "predicted": predicted, "count": matrix[i, j], "within_actual": norms[i, j]}
        for i, actual in enumerate(LABELS) for j, predicted in enumerate(LABELS) if i != j and matrix[i, j]
    ]).sort_values("count", ascending=False)
    save_table(errors, out / "error_pairs.csv")
    return predictions
