"""Fit classifiers and feature variants using subject-grouped validation."""

import json

import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .artifacts import save_json, save_table
from .constants import LABELS, SEED


def model_candidates(jobs):
    return {
        "majority_baseline": (Pipeline([("model", DummyClassifier(strategy="most_frequent"))]), {}),
        "logistic_regression": (
            Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=2000))]),
            {"model__C": [0.1, 1, 10]},
        ),
        "rbf_svm": (
            Pipeline([("scale", StandardScaler()), ("model", SVC(kernel="rbf"))]),
            {"model__C": [1, 10, 30], "model__gamma": ["scale", 0.001, 0.003]},
        ),
        "random_forest": (
            Pipeline([("model", RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=jobs))]),
            {"model__max_features": ["sqrt", 0.12], "model__min_samples_leaf": [1, 3]},
        ),
    }


def train_models(x, y, subject, groups, out, jobs):
    cv = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(x, y, subject))
    partitions = []
    for i, (fit, val) in enumerate(cv, 1):
        train_people, val_people = set(subject.iloc[fit]), set(subject.iloc[val])
        if train_people & val_people or set(y.iloc[fit]) != set(LABELS) or set(y.iloc[val]) != set(LABELS):
            raise ValueError(f"Invalid group split in fold {i}")
        partitions.append({"fold": i, "train_subjects": sorted(map(int, train_people)),
                           "validation_subjects": sorted(map(int, val_people)),
                           "train_windows": len(fit), "validation_windows": len(val)})
    save_json(out / "cv_partitions.json", partitions)

    def fit_search(name, model, params, columns):
        print(f"  Fitting {name}", flush=True)
        search = GridSearchCV(model, params, cv=cv, scoring="f1_macro", error_score="raise")
        search.fit(x[columns], y)
        results = pd.DataFrame(search.cv_results_)
        keys = ["params", "rank_test_score", "mean_test_score", "std_test_score"]
        keys.extend(f"split{i}_test_score" for i in range(len(cv)))
        results = results[keys].sort_values("rank_test_score")
        results.insert(0, "experiment", name)
        row = {
            "model": name, "cv_macro_f1": search.best_score_,
            "cv_sd": search.cv_results_["std_test_score"][search.best_index_],
            "parameters": json.dumps(search.best_params_),
        }
        return search.best_estimator_, row, results

    models, validation, grid = {}, [], []
    for name, (model, params) in model_candidates(jobs).items():
        models[name], row, results = fit_search(name, model, params, groups["all_features"])
        validation.append(row)
        grid.append(results)
    model_cv = pd.DataFrame(validation).sort_values("cv_macro_f1", ascending=False)
    main_name = model_cv.iloc[0]["model"]
    save_table(model_cv, out / "model_validation.csv")
    save_json(out / "primary_model.json", {"name": main_name, "selection_metric": "mean grouped CV macro-F1"})

    main = models[main_name]
    variants = {"all_features": (main, groups["all_features"], float(model_cv.iloc[0]["cv_macro_f1"]))}
    for name in ("acceleration", "gyroscope", "inertial_no_angles", "time", "frequency"):
        columns = groups[name]
        candidate = clone(main)
        value = cross_val_score(candidate, x[columns], y, cv=cv, scoring="f1_macro", error_score="raise").mean()
        variants[name] = (candidate.fit(x[columns], y), columns, value)

    for name, columns, transformer, params in [
        ("anova_selected", groups["all_features"], SelectKBest(f_classif), {"reduce__k": [30, 60, 120]}),
        ("pca_95", groups["all_features"], PCA(n_components=0.95, svd_solver="full"), {}),
        ("acceleration_top40", groups["acceleration"], SelectKBest(f_classif, k=40), {}),
        ("gyroscope_top40", groups["gyroscope"], SelectKBest(f_classif, k=40), {}),
    ]:
        steps = [("scale", StandardScaler()), ("reduce", transformer), ("model", clone(main["model"]))]
        fitted, row, results = fit_search(name, Pipeline(steps), params, columns)
        variants[name] = (fitted, columns, row["cv_macro_f1"])
        grid.append(results)
    save_table(pd.concat(grid, ignore_index=True), out / "cv_grid.csv")
    selector = variants["anova_selected"][0]["reduce"]
    save_table(pd.DataFrame({"feature": x.columns[selector.get_support()]}), out / "selected_features.csv")
    return main_name, models, variants
