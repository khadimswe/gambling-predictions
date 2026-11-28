"""Demo logic on synthetic data: "as of" lookups, what-if rows, and predictions."""

import numpy as np
import pandas as pd
import pytest

from soccer_predict import demo, elo, features, pipeline, soft_tiers, tiers
from soccer_predict.mining_report import LinkModel
from tests.conftest import make_matches


@pytest.fixture
def models():
    matches = make_matches(seasons=("0809", "0910", "1011"), rounds=4)
    form = features.add_rolling_form(features.to_team_matches(matches))
    table = features.build_match_features(matches, form)
    snaps = form[form["split"] == "train"].dropna(subset=tiers.TIER_FEATURES)
    tier_model = tiers.fit_tier_model(snaps, n_tiers=3, seed=0)
    soft_model = soft_tiers.fit_soft_tier_model(snaps, n_tiers=3, seed=0)
    table = tiers.add_tiers(table, tier_model)
    table = soft_tiers.add_soft_tiers(table, soft_model)
    table = elo.add_elo(table, matches)
    built = pipeline.BuildOutput(matches, form, table, tier_model, soft_model)
    train = table[table["split"] == "train"]
    return demo.DemoModels(
        built=built,
        pair_table=tiers.tier_pair_table(train, 3),
        elo_link=LinkModel(["elo_diff"]).fit(train),
        elo_history=elo.rating_history(matches),
    )


def test_snapshot_as_of_uses_next_match(models):
    form = models.team_form.dropna(subset=features.FORM_COLUMNS)
    row = form[form["team"] == "Alpha"].iloc[3]
    snap = demo.snapshot_as_of(models.team_form, "E0", "Alpha", row["date"])
    assert snap is not None
    assert snap["match_id"] == row["match_id"]
    assert demo.snapshot_as_of(models.team_form, "E0", "Nobody", row["date"]) is None


def test_elo_as_of_falls_back_to_last_rating(models):
    late = pd.Timestamp("2030-01-01")
    last = models.elo_history[models.elo_history["team"] == "Alpha"]["elo"].iloc[-1]
    assert demo.elo_as_of(models.elo_history, "E0", "Alpha", late) == pytest.approx(last)


def test_hypothetical_match_has_feature_columns_and_predictions(models):
    date = models.features["date"].iloc[len(models.features) // 2]
    match = demo.hypothetical_match(models, "E0", "Alpha", "Delta", date)
    needed = {"home_tier", "away_tier", "tier_diff", "elo_diff", *soft_tiers.soft_tier_columns()}
    assert needed <= set(match.columns)
    assert match["home_tier"].iloc[0] <= match["away_tier"].iloc[0]  # Alpha is the strongest
    predictions = demo.predict_all(models, match)
    assert {"Tier-pair lookup (k-means)", "Elo rating difference"} <= set(predictions)
    for proba in predictions.values():
        assert np.isclose(np.sum(proba), 1)


def test_bookmaker_probabilities_remove_the_margin(models):
    match_id = models.built.matches["match_id"].iloc[0]
    book = demo.bookmaker(models, match_id)
    assert book is not None
    assert np.isclose(book.sum(), 1)
    assert demo.bookmaker(models, "missing") is None
