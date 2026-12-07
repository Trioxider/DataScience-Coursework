"""Run the six smartphone HAR experiments and write their evidence to disk."""

import argparse
import platform
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from smartphone_har.ablation import analyze_contributions
from smartphone_har.artifacts import save_json
from smartphone_har.constants import SEED
from smartphone_har.data import load_data
from smartphone_har.evaluation import evaluate_models
from smartphone_har.features import activity_profiles, feature_groups, feature_structure
from smartphone_har.models import train_models


BASE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE.parent / "dataset")
    parser.add_argument("--output-dir", type=Path, default=BASE / "results")
    parser.add_argument("--jobs", type=int, default=4, help="Random forest worker threads")
    args = parser.parse_args()
    matplotlib.use("Agg")
    out = args.output_dir
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    save_json(out / "run_environment.json", {
        "python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
        "pandas": pd.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__, "random_seed": SEED,
    })
    with threadpool_limits(limits=2):
        print("1/6 Data and preprocessing", flush=True)
        (x_train, y_train, subject_train), (x_test, y_test, subject_test) = load_data(args.data_dir, out)
        print("2/6 Activity features", flush=True)
        activity_profiles(x_train, y_train, out, figures)
        print("3/6 Feature selection and dimensionality reduction", flush=True)
        groups = feature_groups(x_train.columns)
        save_json(out / "feature_groups.json", groups)
        feature_structure(x_train, y_train, groups, out, figures)
        print("4/6 Activity recognition modeling", flush=True)
        main_name, models, variants = train_models(x_train, y_train, subject_train, groups, out, args.jobs)
        print("5/6 Model evaluation and comparison", flush=True)
        predictions = evaluate_models(x_test, y_test, subject_test, models, main_name, out, figures)
        print("6/6 Feature contribution and error analysis", flush=True)
        analyze_contributions(x_test, y_test, subject_test, variants, main_name, predictions, out, figures)
    print(f"Completed all six tasks. Results: {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
