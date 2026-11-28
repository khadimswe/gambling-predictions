"""Elo team ratings for each league (owner: Khadim).

Elo (1978) was designed for chess: every player has one number, the rating, and
the difference between two ratings says who is expected to win. After each game
the winner takes rating points from the loser. Hvattum and Arntzen (2010) showed
that the same idea predicts football results well.

How one match updates the ratings (all numbers in "rating points"):

    expected home score  E = 1 / (1 + 10 ** ((R_away - R_home - HFA) / 400))
    actual home score    S = 1 (home win), 0.5 (draw), 0 (away win)
    change               delta = K * G * (S - E)
    R_home += delta,  R_away -= delta          (points move, the total stays fixed)

HFA is the home-field advantage, K controls how fast ratings react, and G grows
with the goal margin (a 4-0 win moves more points than a 1-0 win).

Two rules handle the gaps between seasons:

  * every rating is pulled part of the way back to the league mean (teams change
    in the summer, so last season's gaps shrink a little);
  * a newly promoted team starts at the mean rating of the teams that were
    relegated that summer (it replaces them, so it is assumed to be about as good).

The rating stored for a match is the one each team had **before** kickoff, so it
never contains the result it is used to predict.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ELO_COLUMNS = ["home_elo", "away_elo", "elo_diff"]


@dataclass(frozen=True)
class EloParams:
    """Settings for one Elo run. Defaults were chosen on the validation season.

    See `soccer mining-report` (reports/results/final/elo_grid.csv): the
    validation log loss is flat around these values, so round numbers were kept.
    """

    k: float = 10.0  # update speed: rating points at stake per match (before G)
    home_advantage: float = 50.0  # HFA: rating points added to the home side
    season_regression: float = 0.3  # share of each gap to the league mean removed each summer
    goal_margin: bool = True  # scale updates by the goal margin multiplier G
    initial: float = 1500.0  # every team's rating at the very start of the data


def expected_home_score(home: float, away: float, home_advantage: float) -> float:
    """Elo expected score of the home side: the win probability with a draw counted as half."""
    return 1.0 / (1.0 + 10.0 ** ((away - home - home_advantage) / 400.0))


def goal_margin_multiplier(margin: int) -> float:
    """G: 1 for a one-goal game or a draw, 1.5 for two goals, (11 + margin) / 8 above that.

    This is the multiplier used by the World Football Elo Ratings.
    """
    margin = abs(int(margin))
    if margin <= 1:
        return 1.0
    if margin == 2:
        return 1.5
    return (11.0 + margin) / 8.0


def _start_of_season(
    ratings: dict[str, float], previous: set[str], current: set[str], params: EloParams
) -> None:
    """Apply the two summer rules in place: regress to the mean, seed promoted teams."""
    if not ratings:  # first season in the data: everyone starts equal
        for team in current:
            ratings[team] = params.initial
        return
    mean = float(np.mean([ratings[t] for t in previous]))
    for team in previous:
        ratings[team] = mean + (1.0 - params.season_regression) * (ratings[team] - mean)
    relegated = previous - current
    promoted = current - previous
    start = float(np.mean([ratings[t] for t in relegated])) if relegated else params.initial
    for team in promoted:
        ratings[team] = start


def compute_elo(matches: pd.DataFrame, params: EloParams | None = None) -> pd.DataFrame:
    """Pre-match Elo ratings for every match.

    matches needs: match_id, league, season, date, home_team, away_team,
    home_goals, away_goals. Each league is rated on its own, in date order.

    Returns one row per match: match_id, home_elo, away_elo, elo_diff
    (elo_diff = home_elo - away_elo, without the home advantage).
    """
    params = params or EloParams()
    ordered = matches.sort_values(["league", "date", "match_id"], kind="stable")
    home_elo = pd.Series(np.nan, index=ordered.index)
    away_elo = pd.Series(np.nan, index=ordered.index)

    for _, league_matches in ordered.groupby("league", sort=False):
        ratings: dict[str, float] = {}
        previous: set[str] = set()
        for _, season in league_matches.groupby("season", sort=True):
            current = set(season["home_team"]) | set(season["away_team"])
            _start_of_season(ratings, previous, current, params)
            rows = zip(
                season.index,
                season["home_team"],
                season["away_team"],
                season["home_goals"],
                season["away_goals"],
                strict=True,
            )
            for idx, home, away, home_goals, away_goals in rows:
                r_home, r_away = ratings[home], ratings[away]
                home_elo[idx], away_elo[idx] = r_home, r_away  # stored before the update
                expected = expected_home_score(r_home, r_away, params.home_advantage)
                actual = (
                    1.0 if home_goals > away_goals else 0.5 if home_goals == away_goals else 0.0
                )
                multiplier = (
                    goal_margin_multiplier(home_goals - away_goals) if params.goal_margin else 1.0
                )
                delta = params.k * multiplier * (actual - expected)
                ratings[home] = r_home + delta
                ratings[away] = r_away - delta
            previous = current

    out = pd.DataFrame(
        {"match_id": ordered["match_id"], "home_elo": home_elo, "away_elo": away_elo}
    )
    out["elo_diff"] = out["home_elo"] - out["away_elo"]
    return out.loc[matches.index].reset_index(drop=True)


def add_elo(
    features: pd.DataFrame, matches: pd.DataFrame, params: EloParams | None = None
) -> pd.DataFrame:
    """Attach home_elo, away_elo and elo_diff to a match-level feature table."""
    elo = compute_elo(matches, params)
    return features.merge(elo, on="match_id", how="left", validate="1:1")


def rating_history(matches: pd.DataFrame, params: EloParams | None = None) -> pd.DataFrame:
    """Long table (league, season, date, team, elo) of pre-match ratings, for plots."""
    elo = compute_elo(matches, params)
    joined = matches[["match_id", "league", "season", "date", "home_team", "away_team"]].merge(
        elo, on="match_id"
    )
    sides = [
        joined.rename(columns={f"{side}_team": "team", f"{side}_elo": "elo"})[
            ["league", "season", "date", "team", "elo"]
        ]
        for side in ("home", "away")
    ]
    return pd.concat(sides, ignore_index=True).sort_values(["league", "team", "date"])


__all__ = [
    "ELO_COLUMNS",
    "EloParams",
    "add_elo",
    "compute_elo",
    "expected_home_score",
    "goal_margin_multiplier",
    "rating_history",
]
