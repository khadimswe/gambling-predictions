"""Elo ratings: the update rule, the summer rules, and no leakage of the result."""

import numpy as np
import pandas as pd
import pytest

from soccer_predict import elo
from tests.conftest import STRENGTH, make_matches


def test_expected_score_is_half_for_equal_teams_without_home_advantage():
    assert elo.expected_home_score(1500, 1500, 0) == pytest.approx(0.5)
    assert elo.expected_home_score(1500, 1500, 50) > 0.5


def test_goal_margin_multiplier():
    assert [elo.goal_margin_multiplier(m) for m in (0, 1, -1, 2, 3, 5)] == [
        1.0,
        1.0,
        1.0,
        1.5,
        14 / 8,
        16 / 8,
    ]


def test_first_match_starts_at_initial_rating_and_is_pre_match(matches):
    ratings = elo.compute_elo(matches)
    first = ratings.iloc[0]
    assert first["home_elo"] == first["away_elo"] == 1500.0
    assert first["elo_diff"] == 0.0


def test_ratings_are_zero_sum_within_a_season(matches):
    """Points only move between teams, so the league mean stays at the start value."""
    params = elo.EloParams(season_regression=0.0)
    history = elo.rating_history(matches[matches["season"] == "0809"], params)
    last = history.groupby("team")["elo"].last()
    # The last stored ratings are pre-match, so check the mean stays close to 1500.
    assert last.mean() == pytest.approx(1500.0, abs=params.k * 2)


def test_stronger_teams_end_with_higher_ratings(matches):
    history = elo.rating_history(matches)
    last = history.groupby("team")["elo"].last()
    assert list(last.sort_values(ascending=False).index) == sorted(
        STRENGTH, key=STRENGTH.get, reverse=True
    )


def test_result_of_a_match_never_changes_its_own_rating(matches):
    """Flip one result: the ratings stored for that match must not move."""
    flipped = matches.copy()
    i = 18  # Charlie 1-3 Alpha, a decisive result
    flipped.loc[i, ["home_goals", "away_goals"]] = flipped.loc[
        i, ["away_goals", "home_goals"]
    ].to_numpy()
    before, after = elo.compute_elo(matches), elo.compute_elo(flipped)
    same = ["home_elo", "away_elo"]
    assert before.loc[:i, same].equals(after.loc[:i, same])  # up to and including match i
    assert not np.allclose(before.loc[i + 1 :, same], after.loc[i + 1 :, same])  # later ones move


def test_promoted_team_starts_at_mean_of_relegated_teams():
    first = make_matches(seasons=("0809",), teams={"A": 3, "B": 2, "C": 1, "Old": 0})
    second = make_matches(seasons=("0910",), teams={"A": 3, "B": 2, "C": 1, "New": 0})
    second["date"] = second["date"] + pd.Timedelta(days=400)
    second["match_id"] = "E0_s2_" + second["match_id"]
    both = pd.concat([first, second], ignore_index=True)
    params = elo.EloParams(season_regression=0.0)
    history = elo.rating_history(both, params)
    old_last = elo.compute_elo(first, params)  # pre-match ratings in season 1
    # Old's rating after its final match equals New's rating before its first match.
    s1 = first.merge(old_last, on="match_id")
    ratings = dict.fromkeys(["A", "B", "C", "Old"], 1500.0)
    for _, r in s1.iterrows():
        exp = elo.expected_home_score(r.home_elo, r.away_elo, params.home_advantage)
        act = 1.0 if r.home_goals > r.away_goals else 0.5 if r.home_goals == r.away_goals else 0.0
        delta = params.k * elo.goal_margin_multiplier(r.home_goals - r.away_goals) * (act - exp)
        ratings[r.home_team] = r.home_elo + delta
        ratings[r.away_team] = r.away_elo - delta
    final_old = ratings["Old"]
    new_first = history[(history["team"] == "New")].iloc[0]["elo"]
    assert new_first == pytest.approx(final_old)


def test_add_elo_keeps_rows_and_adds_columns(matches):
    table = matches[["match_id", "result"]].copy()
    out = elo.add_elo(table, matches)
    assert len(out) == len(table)
    assert set(elo.ELO_COLUMNS) <= set(out.columns)
    assert out["elo_diff"].equals(out["home_elo"] - out["away_elo"])
