"""Describe activity features, sensor groups, correlations, and PCA."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler

from .artifacts import save_figure, save_json, save_table
from .constants import LABELS, SHORT


REPRESENTATIVES = {
    "tBodyAccMag-std()": "Body acceleration magnitude SD",
    "tBodyGyroMag-std()": "Angular velocity magnitude SD",
    "tGravityAcc-mean()-X": "Mean gravity acceleration on X",
    "fBodyAccMag-energy()": "Body acceleration magnitude spectrum energy",
    "fBodyBodyGyroMag-energy()": "Angular velocity magnitude spectrum energy",
    "fBodyAccMag-meanFreq()": "Body acceleration magnitude weighted frequency",
}


def activity_profiles(x, y, out, figures):
    records = []
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), layout="constrained")
    for (feature, title), ax in zip(REPRESENTATIVES.items(), axes.flat):
        samples = [x.loc[y == label, feature].to_numpy() for label in LABELS]
        boxes = ax.boxplot(samples, tick_labels=SHORT, showfliers=False, patch_artist=True)
        for box, color in zip(boxes["boxes"], ["#a7bbca"] * 3 + ["#e2d2b2"] * 3):
            box.set_facecolor(color)
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="x", labelrotation=28, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="y", alpha=0.2)
        for label, values in zip(LABELS, samples):
            q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            records.append({
                "feature": feature, "activity": label, "n": len(values),
                "mean": values.mean(), "q1": q1, "median": median, "q3": q3,
            })
    fig.supylabel("Normalized feature value", fontsize=9)
    save_figure(fig, figures / "activity_profiles.png")
    save_table(pd.DataFrame(records), out / "activity_profiles.csv")


def feature_groups(columns):
    time = [name for name in columns if name.startswith("t")]
    freq = [name for name in columns if name.startswith("f")]
    groups = {"time": time, "frequency": freq, "inertial_no_angles": time + freq}
    groups["acceleration"] = [name for name in groups["inertial_no_angles"] if "Acc" in name]
    groups["gyroscope"] = [name for name in groups["inertial_no_angles"] if "Gyro" in name]
    groups["all_features"] = list(columns)
    assigned = set(groups["acceleration"]) | set(groups["gyroscope"])
    if assigned != set(groups["inertial_no_angles"]) or set(groups["acceleration"]) & set(groups["gyroscope"]):
        raise ValueError("Unrecognized or ambiguous inertial column")
    return groups


def feature_structure(x, y, groups, out, figures):
    corr = x.corr()
    a, b = np.triu_indices(len(corr.columns), k=1)
    pairs = pd.DataFrame({
        "feature_a": corr.columns[a], "feature_b": corr.columns[b],
        "r": corr.to_numpy()[a, b],
    })
    pairs["abs_r"] = pairs["r"].abs()
    pairs = pairs.sort_values(["abs_r", "feature_a", "feature_b"], ascending=[False, True, True])
    save_table(pairs.head(30), out / "top_correlations.csv")
    cross = corr.loc[groups["acceleration"], groups["gyroscope"]].stack()
    cross.index = cross.index.set_names(["acceleration", "gyroscope"])
    cross = cross.rename("r").reset_index()
    cross["abs_r"] = cross["r"].abs()
    cross = cross.sort_values(["abs_r", "acceleration", "gyroscope"], ascending=[False, True, True])
    save_table(cross.head(30), out / "cross_sensor_correlations.csv")
    scores = SelectKBest(f_classif, k="all").fit(x, y).scores_
    ranking = pd.DataFrame({"feature": x.columns, "anova_f": scores}).sort_values("anova_f", ascending=False)
    save_table(ranking, out / "anova_ranking.csv")

    z = StandardScaler().fit_transform(x)
    pca = PCA(svd_solver="full").fit(z)
    ratios = pca.explained_variance_ratio_
    cumulative = ratios.cumsum()
    components = np.arange(1, len(ratios) + 1)
    save_table(pd.DataFrame({"component": components, "ratio": ratios, "cumulative": cumulative}),
               out / "pca_variance.csv")
    summary = {
        "pairs_abs_r_ge_0_90": int(pairs["abs_r"].ge(0.90).sum()),
        "correlation_pairs": int(pairs["r"].notna().sum()),
        "cross_pairs_abs_r_ge_0_90": int(cross["abs_r"].ge(0.90).sum()),
        "cross_pairs": len(cross),
        "pca_components": {str(p): int(np.searchsorted(cumulative, p) + 1) for p in (0.8, 0.9, 0.95, 0.99)},
        "pc1_ratio": float(ratios[0]), "pc2_ratio": float(ratios[1]),
    }
    save_json(out / "feature_structure.json", summary)
    pcs = pca.transform(z)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 3.6), layout="constrained")
    for label, short in zip(LABELS, SHORT):
        selected = y == label
        ax.scatter(pcs[selected, 0], pcs[selected, 1], s=4, alpha=0.32, label=short, rasterized=True)
    ax.set(xlabel=f"PC1 ({ratios[0]:.1%})", ylabel=f"PC2 ({ratios[1]:.1%})")
    ax.legend(markerscale=2.7, framealpha=0.92, fontsize=7, ncol=2, loc="lower right")
    bx.plot(components, cumulative, color="#304f68")
    for threshold, style in [(0.9, ":"), (0.95, "--")]:
        n = summary["pca_components"][str(threshold)]
        bx.axhline(threshold, color="#777777", linestyle=style, linewidth=0.8)
        bx.scatter(n, cumulative[n - 1], color="#304f68", s=16)
        bx.annotate(f"{threshold:.0%}: {n}", (n, threshold), xytext=(7, -10), textcoords="offset points", fontsize=8)
    bx.set(xlabel="Number of components", ylabel="Cumulative explained variance", xlim=(0, 160), ylim=(0, 1.03))
    bx.grid(alpha=0.18)
    save_figure(fig, figures / "pca.png")
