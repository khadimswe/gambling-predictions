"""Step 5: tune the classifiers on the VALIDATION season only (never the test season).

Run it from the project folder:   .venv/bin/python scripts/tune.py
It prints a table sorted by validation log loss (lower is better) and saves the
same table to reports/results/tuning_val.csv.
"""

import itertools
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from soccer_predict import classifier, config, elo, evaluate, pipeline


def fit_and_score(
    name: str,
    model: Any,
    columns: list[str],
    train: pd.DataFrame,
    val: pd.DataFrame,
    results: list[dict[str, Any]],
) -> None:
    """Fit one model on the training season, score it on the validation season."""
    model.fit(train[columns], train["target"])
    pred = model.predict(val[columns])
    proba = model.predict_proba(val[columns])
    scores = evaluate.evaluate(val["target"], pred, proba)
    cm = scores["confusion_matrix"]
    draws_predicted = cm[0][1] + cm[1][1] + cm[2][1]  # how many times it said "draw"
    results.append(
        {
            "model": name,
            "accuracy": round(scores["accuracy"], 4),
            "macro_f1": round(scores["macro_f1"], 4),
            "log_loss": round(scores["log_loss"], 4),
            "draws_predicted": draws_predicted,
        }
    )
    print(results[-1], flush=True)


def run(df: pd.DataFrame) -> None:
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    base = classifier.feature_columns(use_tiers=True)  # the 25 midterm columns
    with_elo = base + elo.ELO_COLUMNS  # 25 + home_elo, away_elo, elo_diff
    results: list[dict[str, Any]] = []

    # 5a. Logistic Regression: try different C values (C small = stronger penalty).
    #     Also 5c: the same thing with Elo added.
    for cols_name, cols in [("25 cols", base), ("25 cols + Elo", with_elo)]:
        for C in [0.01, 0.1, 1, 10]:
            model = Pipeline(
                [("scaler", StandardScaler()), ("logreg", LogisticRegression(C=C, max_iter=1000))]
            )
            fit_and_score(f"logreg C={C} [{cols_name}]", model, cols, train, val, results)

    # 5d. Draws: class_weight="balanced" makes draws count more during training.
    for cols_name, cols in [("25 cols", base), ("25 cols + Elo", with_elo)]:
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("logreg", LogisticRegression(C=1, max_iter=1000, class_weight="balanced")),
            ]
        )
        fit_and_score(f"logreg C=1 balanced [{cols_name}]", model, cols, train, val, results)

    # 5b. Random Forest grid (this part takes a few minutes).
    for depth, leaf, feats in itertools.product([None, 8, 16], [1, 5, 20], ["sqrt", 0.5]):
        model = RandomForestClassifier(
            n_estimators=500,
            max_depth=depth,
            min_samples_leaf=leaf,
            max_features=feats,
            n_jobs=-1,
            random_state=config.RANDOM_SEED,
        )
        name = f"rf depth={depth} leaf={leaf} feats={feats}"
        fit_and_score(name, model, base, train, val, results)

    table = pd.DataFrame(results).sort_values("log_loss")
    print("\nSorted by validation log loss (lower is better):")
    print(table.to_string(index=False))
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.RESULTS_DIR / "tuning_val.csv", index=False)


if __name__ == "__main__":
    run(pipeline.load_features())
