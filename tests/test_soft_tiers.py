"""Soft tiers (Gaussian mixture): ordering, probabilities, and the soft lookup table."""

import numpy as np
import pandas as pd

from soccer_predict import soft_tiers, tiers


def test_soft_tiers_are_ordered_strongest_first(snapshots):
    model = soft_tiers.fit_soft_tier_model(snapshots, n_tiers=3, seed=0)
    hard = pd.Series(model.predict(snapshots))
    by_level = hard.groupby(snapshots["level"].to_numpy()).agg(lambda s: s.mode()[0])
    assert by_level.to_dict() == {"strong": 1, "middle": 2, "weak": 3}


def test_probabilities_sum_to_one(snapshots):
    model = soft_tiers.fit_soft_tier_model(snapshots, n_tiers=3, seed=0)
    proba = model.predict_proba(snapshots)
    assert proba.shape == (len(snapshots), 3)
    assert np.allclose(proba.sum(axis=1), 1)


def test_add_soft_tiers_columns(snapshots):
    model = soft_tiers.fit_soft_tier_model(snapshots, n_tiers=3, seed=0)
    one = snapshots.iloc[[0]]
    match = pd.DataFrame({"league": one["league"].to_numpy()})
    for side in ("home", "away"):
        match[f"{side}_team"] = "X"
        for col in tiers.TIER_FEATURES:
            match[f"{side}_{col}"] = one[col].to_numpy()
    out = soft_tiers.add_soft_tiers(match, model)
    assert list(out.columns[-6:]) == soft_tiers.soft_tier_columns()
    assert np.allclose(soft_tiers.side_proba(out, "home").sum(axis=1), 1)


def test_soft_table_with_hard_probabilities_matches_hard_table():
    rng = np.random.default_rng(0)
    n = 300
    train = pd.DataFrame(
        {
            "home_tier": rng.integers(1, 4, n),
            "away_tier": rng.integers(1, 4, n),
            "target": rng.integers(0, 3, n),
        }
    )
    hard = tiers.tier_pair_table(train, 3)
    eye = np.eye(3)
    soft = soft_tiers.soft_pair_table(
        eye[train["home_tier"] - 1], eye[train["away_tier"] - 1], train["target"].to_numpy()
    )
    assert np.allclose(hard, soft)
    proba = soft_tiers.soft_pair_proba(soft, eye[[0, 2]], eye[[1, 1]])
    assert np.allclose(proba, soft[[0, 2], [1, 1]])
