"""Logic behind the demo app (owner: Khadim; uses Ryann's classifier as is).

The proposal's stretch goal: pick two teams and a date, see each team's tier,
Elo rating, and every model's P(home win), P(draw), P(away win). The Streamlit
page (demo_app.py) only draws; everything it shows is computed here, so it can
be tested without a browser.

Every model is trained on the training seasons (2008/09 to 2013/14) only, so a
match from 2014/15 or 2015/16 is one the models have never seen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from soccer_predict import classifier, config, elo, pipeline, soft_tiers, tiers
from soccer_predict.features import FORM_COLUMNS
from soccer_predict.mining_report import LinkModel

TIER_NAMES = {1: "tier 1 (strong)", 2: "tier 2 (middle)", 3: "tier 3 (weak)"}
CLASSIFIER_NAMES = {
    "logreg": "Logistic Regression (Ryann)",
    "rf": "Random Forest (Ryann)",
}


@dataclass
class DemoModels:
    """Everything the demo needs, fitted once."""

    built: pipeline.BuildOutput
    pair_table: np.ndarray
    elo_link: LinkModel
    elo_history: pd.DataFrame
    classifiers: dict[str, Any] = field(default_factory=dict)

    @property
    def features(self) -> pd.DataFrame:
        return self.built.features

    @property
    def team_form(self) -> pd.DataFrame:
        return self.built.team_form


def load_models(kinds: tuple[str, ...] = ("logreg", "rf")) -> DemoModels:
    """Build the features in memory and fit every model on the training seasons."""
    built = pipeline.build(save=False)
    train = built.features[built.features["split"] == "train"]
    models = DemoModels(
        built=built,
        pair_table=tiers.tier_pair_table(train, config.N_TIERS),
        elo_link=LinkModel(["elo_diff"]).fit(train),
        elo_history=elo.rating_history(built.matches),
    )
    for kind in kinds:
        try:
            models.classifiers[kind] = classifier.train(train, kind=kind)
        except NotImplementedError:  # classifier kind not built yet
            continue
    return models


def snapshot_as_of(
    team_form: pd.DataFrame, league: str, team: str, date: pd.Timestamp
) -> pd.Series | None:
    """The team's form just before `date`: its next match's pre-match snapshot.

    The form stored with a match only uses earlier matches, so the first match on or
    after `date` holds exactly the form "as of" that date. After a team's last match
    in the data, the last snapshot is the best available.
    """
    rows = team_form[(team_form["league"] == league) & (team_form["team"] == team)]
    rows = rows.dropna(subset=FORM_COLUMNS).sort_values("date")
    if rows.empty:
        return None
    later = rows[rows["date"] >= date]
    return later.iloc[0] if not later.empty else rows.iloc[-1]


def elo_as_of(history: pd.DataFrame, league: str, team: str, date: pd.Timestamp) -> float | None:
    """Pre-match Elo rating at the team's first match on or after `date`."""
    rows = history[(history["league"] == league) & (history["team"] == team)].sort_values("date")
    if rows.empty:
        return None
    later = rows[rows["date"] >= date]
    return float((later.iloc[0] if not later.empty else rows.iloc[-1])["elo"])


def hypothetical_match(
    models: DemoModels, league: str, home: str, away: str, date: pd.Timestamp
) -> pd.DataFrame:
    """A one-row feature table for any two teams on any date (same columns as features.csv)."""
    row: dict[str, Any] = {
        "match_id": f"what_if_{home}_{away}",
        "league": league,
        "date": date,
        "home_team": home,
        "away_team": away,
        "split": "what-if",
    }
    for side, team in (("home", home), ("away", away)):
        snap = snapshot_as_of(models.team_form, league, team, date)
        if snap is None:
            raise ValueError(f"{team} has no form snapshot in {config.LEAGUES[league]}")
        for col in FORM_COLUMNS:
            row[f"{side}_{col}"] = float(snap[col])
        rating = elo_as_of(models.elo_history, league, team, date)
        row[f"{side}_elo"] = rating if rating is not None else elo.EloParams().initial
    out = pd.DataFrame([row])
    out = tiers.add_tiers(out, models.built.tier_model)
    out = soft_tiers.add_soft_tiers(out, models.built.soft_tier_model)
    out["elo_diff"] = out["home_elo"] - out["away_elo"]
    return out


def predict_all(models: DemoModels, match: pd.DataFrame) -> dict[str, np.ndarray]:
    """P(H), P(D), P(A) from every model for one match row."""
    row = match.iloc[0]
    out = {
        "Tier-pair lookup (k-means)": models.pair_table[
            int(row["home_tier"]) - 1, int(row["away_tier"]) - 1
        ],
        "Elo rating difference": models.elo_link.predict_proba(match)[0],
    }
    for kind, model in models.classifiers.items():
        _, proba = classifier.predict(model, match)
        out[CLASSIFIER_NAMES.get(kind, kind)] = proba[0]
    return out


def bookmaker(models: DemoModels, match_id: str) -> np.ndarray | None:
    """Bet365 implied probabilities for a real match (reference only, never a model input)."""
    matches = models.built.matches
    row = matches[matches["match_id"] == match_id]
    if row.empty or row[["odds_home", "odds_draw", "odds_away"]].isna().any(axis=None):
        return None
    inverse = 1.0 / row[["odds_home", "odds_draw", "odds_away"]].to_numpy(dtype=float)[0]
    return np.asarray(inverse / inverse.sum())


def fixture_label(row: pd.Series) -> str:
    return f"{row['date']:%Y-%m-%d}  {row['home_team']} vs {row['away_team']}"
