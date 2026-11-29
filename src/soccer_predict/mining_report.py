"""Final-phase data mining experiments (owner: Khadim).

`soccer mining-report` rebuilds the features and writes every number and figure
the final report cites for the data mining half into reports/results/final and
reports/figures/final. It answers the five "next steps" promised in the midterm:

  tier_variants.csv     the Leicester problem: other feature spaces for k-means
  gmm_sweep.csv         soft tiers: Gaussian mixtures for K = 2..6, two covariance types
  style_clusters.json   a second clustering on playing style instead of strength
  cold_start.json       the 721 matches dropped for promoted teams
  elo_grid.csv          Elo ratings: parameter search on the validation season
  strength_models.json  every strength summary scored on validation and test
  elo_example.json      one Elo update traced by hand (Man City vs Leicester)

Rules, same as the midterm: every setting is chosen on the validation season
(2014/15); the test season (2015/16) is scored once, after the choice is made.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score

from soccer_predict import config, elo, evaluate, pipeline, plots, soft_tiers, tiers

RESULTS = config.RESULTS_DIR / "final"
FIGURES = config.FIGURES_DIR / "final"
EXAMPLE_MATCH = "E0_1516_20160206_ManCity"

# Elo parameter grid searched on validation (EloParams defaults were picked from it).
ELO_GRID: dict[str, list[Any]] = {
    "k": [5, 7, 10, 12, 15, 20, 30, 40],
    "home_advantage": [25, 50, 75, 100],
    "season_regression": [0.0, 0.15, 0.3, 0.45, 0.6],
    "goal_margin": [False, True],
}

# Playing-style features: how a team plays rather than how good it is.
STYLE_FEATURES = ["form_fouls", "form_yellows", "corners_per_shot", "shot_accuracy"]


# ---------------------------------------------------------------- small helpers


def _write_json(name: str, payload: Any) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(json.dumps(payload, indent=2, default=float) + "\n")


def _scores(y: pd.Series | np.ndarray, proba: np.ndarray) -> dict[str, Any]:
    """Accuracy, macro-F1, log loss and confusion matrix, rounded for the report."""
    result = evaluate.evaluate(np.asarray(y), proba.argmax(axis=1), proba)
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in result.items()}


def _onehot(tier: np.ndarray, n_tiers: int) -> np.ndarray:
    return np.eye(n_tiers)[np.asarray(tier, dtype=int) - 1]


def _split(df: pd.DataFrame, name: str) -> pd.DataFrame:
    return df[df["split"] == name]


class LinkModel:
    """Turns a few strength numbers into P(H), P(D), P(A) with multinomial logistic regression.

    This is the "link" from a rating to probabilities (Hvattum and Arntzen, 2010,
    use an ordered logit for the same job). With only elo_diff as input it has 6
    parameters: one weight and one bias per outcome. It is deliberately not tuned:
    it measures how much outcome information a strength summary carries, it is not
    the project's classifier (that is Ryann's half).
    """

    def __init__(self, columns: list[str]) -> None:
        self.columns = columns
        self.model = LogisticRegression(max_iter=2000)

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.columns].to_numpy(dtype=float)
        # Elo points are on a scale of hundreds; divide so every input is order 1.
        scale = np.array([100.0 if "elo" in c else 1.0 for c in self.columns])
        return np.asarray(x / scale)

    def fit(self, df: pd.DataFrame) -> LinkModel:
        self.model.fit(self._x(df), df["target"])
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict_proba(self._x(df)))


# ---------------------------------------------------------------- 1. Leicester problem


def _kmeans_tiers(
    z_train: np.ndarray, ppg_train: np.ndarray, z_sides: list[np.ndarray], seed: int
) -> list[np.ndarray]:
    """k-means (K = 3) on any feature space; returns the tier of each side, 1 = strongest."""
    km = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=seed).fit(z_train)
    ppg = pd.Series(ppg_train).groupby(km.labels_).mean().sort_index().to_numpy()
    tier_of_cluster = np.empty(3, dtype=int)
    tier_of_cluster[np.argsort(-ppg)] = np.arange(1, 4)
    return [tier_of_cluster[km.predict(z)] for z in z_sides]


def _efficiency(snapshots: pd.DataFrame) -> np.ndarray:
    """Finishing and goalkeeping: goals per shot on target, for and against."""
    return np.c_[
        snapshots["form_goals_for"] / snapshots["form_sot_for"],
        snapshots["form_goals_against"] / snapshots["form_sot_against"],
    ]


def tier_variants(team_form: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """Try other feature spaces for k-means and score each like the midterm tiers.

    Columns: validation log loss of the tier-pair lookup, validation accuracy of the
    tier rule, and (for illustration only, from the test season) how many of
    Leicester's 2015/16 matches land in tier 1.
    """
    snaps = pipeline.training_snapshots(team_form)
    scaler = tiers.LeagueScaler.fit(snaps, tiers.TIER_FEATURES)
    side_snaps = [tiers.side_snapshots(feats, s) for s in ("home", "away")]
    z_train = scaler.transform(snaps)
    z_sides = [scaler.transform(s) for s in side_snaps]

    eff_train = _efficiency(snaps)
    eff_mu, eff_sd = eff_train.mean(axis=0), eff_train.std(axis=0)
    pca = PCA(n_components=0.9, random_state=config.RANDOM_SEED).fit(z_train)

    def weighted(w: float) -> Callable[[np.ndarray, pd.DataFrame], np.ndarray]:
        # Multiplying a column by sqrt(w) multiplies its share of the squared distance by w.
        weights = np.ones(len(tiers.TIER_FEATURES))
        weights[:3] = np.sqrt(w)  # ppg, goals for, goals against
        return lambda z, s: z * weights

    variants: dict[str, Callable[[np.ndarray, pd.DataFrame], np.ndarray]] = {
        "midterm: 9 form features": lambda z, s: z,
        "results weighted x2": weighted(2),
        "results weighted x3": weighted(3),
        "results only (ppg, goals)": lambda z, s: z[:, :3],
        "PCA, 90% of variance": lambda z, s: pca.transform(z),
        "9 features + goal efficiency": lambda z, s: np.c_[z, (_efficiency(s) - eff_mu) / eff_sd],
    }

    rows = []
    y, split = feats["target"].to_numpy(), feats["split"].to_numpy()
    train, val = split == "train", split == "val"
    for name, transform in variants.items():
        space_train = transform(z_train, snaps)
        space_sides = [transform(z, s) for z, s in zip(z_sides, side_snaps, strict=True)]
        home, away = _kmeans_tiers(
            space_train, snaps["form_ppg"].to_numpy(), space_sides, config.RANDOM_SEED
        )
        table = soft_tiers.soft_pair_table(
            _onehot(home[train], 3), _onehot(away[train], 3), y[train]
        )
        proba = soft_tiers.soft_pair_proba(table, _onehot(home[val], 3), _onehot(away[val], 3))
        rule = np.where(away < home, 2, 0)  # away side in a stronger tier -> away win
        is_lei_home = (feats["home_team"] == "Leicester") & (feats["season"].astype(str) == "1516")
        is_lei_away = (feats["away_team"] == "Leicester") & (feats["season"].astype(str) == "1516")
        lei = np.r_[home[is_lei_home.to_numpy()], away[is_lei_away.to_numpy()]]
        rows.append(
            {
                "variant": name,
                "n_dims": space_train.shape[1],
                "val_pair_log_loss": round(_scores(y[val], proba)["log_loss"], 4),
                "val_tier_rule_accuracy": round(float((rule[val] == y[val]).mean()), 4),
                "leicester_1516_tier1_matches": int((lei == 1).sum()),
                "leicester_1516_matches": len(lei),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2. soft tiers (GMM)


def gmm_sweep(team_form: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """BIC and validation scores of hard and soft GMM tiers for K = 2..6."""
    snaps = pipeline.training_snapshots(team_form)
    y, split = feats["target"].to_numpy(), feats["split"].to_numpy()
    train, val = split == "train", split == "val"
    sides = [tiers.side_snapshots(feats, s) for s in ("home", "away")]
    rows = []
    for cov, k in itertools.product(["diag", "full"], [2, 3, 4, 5, 6]):
        model = soft_tiers.fit_soft_tier_model(snaps, n_tiers=k, covariance_type=cov)
        p_home, p_away = (model.predict_proba(s) for s in sides)
        z = model.scaler.transform(snaps)
        row: dict[str, Any] = {"covariance": cov, "k": k, "bic": round(float(model.gmm.bic(z)))}
        hard_home, hard_away = (np.eye(k)[p.argmax(axis=1)] for p in (p_home, p_away))
        for label, (ph, pa) in {
            "soft": (p_home, p_away),
            "hard": (hard_home, hard_away),
        }.items():
            table = soft_tiers.soft_pair_table(ph[train], pa[train], y[train])
            proba = soft_tiers.soft_pair_proba(table, ph[val], pa[val])
            scores = _scores(y[val], proba)
            row[f"val_{label}_log_loss"] = scores["log_loss"]
            row[f"val_{label}_accuracy"] = scores["accuracy"]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. playing style


def _style_snapshots(team_form: pd.DataFrame) -> pd.DataFrame:
    out = team_form.dropna(subset=tiers.TIER_FEATURES).copy()
    out["corners_per_shot"] = out["form_corners_for"] / out["form_shots_for"]
    out["shot_accuracy"] = out["form_sot_for"] / out["form_shots_for"]
    return out


def style_clusters(team_form: pd.DataFrame, feats: pd.DataFrame) -> dict[str, Any]:
    """Cluster on style, then ask: does a style match-up add anything to the tiers?

    K is chosen by silhouette on training snapshots. The test is the validation log
    loss of a lookup table on (home tier, away tier, home style, away style) against
    the plain tier-pair table.
    """
    snaps = _style_snapshots(team_form)
    train_snaps = snaps[snaps["split"] == "train"]
    scaler = tiers.LeagueScaler.fit(train_snaps, STYLE_FEATURES)
    z_train = scaler.transform(train_snaps)
    sweep = []
    for k in (2, 3, 4, 5):
        km = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_SEED).fit(z_train)
        sil = silhouette_score(
            z_train, km.labels_, sample_size=5000, random_state=config.RANDOM_SEED
        )
        sweep.append({"k": k, "silhouette": round(float(sil), 3)})
    best_k = max(sweep, key=lambda r: r["silhouette"])["k"]
    km = KMeans(n_clusters=best_k, n_init=10, random_state=config.RANDOM_SEED).fit(z_train)
    profiles = train_snaps.assign(style=km.labels_).groupby("style")[STYLE_FEATURES].mean().round(3)

    # Style of each side at each match: look the snapshot up by (match_id, team).
    styled = snaps.assign(style=km.predict(scaler.transform(snaps)))
    key = styled.set_index(["match_id", "team"])["style"]
    y, split = feats["target"].to_numpy(), feats["split"].to_numpy()
    style_home = key.loc[list(zip(feats["match_id"], feats["home_team"], strict=True))].to_numpy()
    style_away = key.loc[list(zip(feats["match_id"], feats["away_team"], strict=True))].to_numpy()

    def cell_index(with_style: bool) -> np.ndarray:
        cell = (feats["home_tier"].to_numpy() - 1) * 3 + feats["away_tier"].to_numpy() - 1
        if with_style:
            cell = (cell * best_k + style_home) * best_k + style_away
        return np.asarray(cell)

    results = {}
    for name, with_style in {"tiers only": False, "tiers + style": True}.items():
        cells = cell_index(with_style)
        n_cells = int(9 * (best_k**2 if with_style else 1))
        counts = np.ones((n_cells, 3))
        np.add.at(counts, (cells[split == "train"], y[split == "train"]), 1)
        table = counts / counts.sum(axis=1, keepdims=True)
        results[name] = _scores(y[split == "val"], table[cells[split == "val"]])["log_loss"]
    return {
        "features": STYLE_FEATURES,
        "silhouette_by_k": sweep,
        "chosen_k": best_k,
        "style_profiles_raw_means": profiles.reset_index().to_dict(orient="records"),
        "val_log_loss": results,
    }


# ---------------------------------------------------------------- 4. cold start


def cold_start(
    matches: pd.DataFrame, team_form: pd.DataFrame, feats: pd.DataFrame, link: LinkModel
) -> dict[str, Any]:
    """Score the matches that features.csv drops (a side with fewer than 5 prior matches).

    Tiers: a side without form gets the weakest tier (3), the natural default for a
    promoted team. Elo needs no history window, so it rates these matches directly.
    """
    dropped = matches[~matches["match_id"].isin(feats["match_id"])].copy()
    dropped = elo.add_elo(dropped, matches)
    dropped["target"] = dropped["result"].map({"H": 0, "D": 1, "A": 2})
    tier_of = team_form.set_index(["match_id", "team"])["tier"]
    for side in ("home", "away"):
        keys = list(zip(dropped["match_id"], dropped[f"{side}_team"], strict=True))
        dropped[f"{side}_tier"] = tier_of.reindex(keys).fillna(3).astype(int).to_numpy()
    table = tiers.tier_pair_table(_split(feats, "train"), config.N_TIERS)
    out: dict[str, Any] = {
        "n_dropped": len(dropped),
        "dropped_by_split": dropped["split"].value_counts().to_dict(),
        "rule": "side without 5 prior matches gets tier 3",
    }
    held = dropped[dropped["split"].isin(["val", "test"])]
    prior = evaluate.class_prior_proba(_split(feats, "train"), held)
    out["held_out"] = {
        "n": len(held),
        "class_prior": _scores(held["target"], prior),
        "tier_pair_default_3": _scores(held["target"], tiers.tier_pair_proba(table, held)),
        "elo": _scores(held["target"], link.predict_proba(held)),
    }
    return out


# ---------------------------------------------------------------- 5. Elo


def elo_grid(matches: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """Validation log loss of the Elo link model for every parameter combination."""
    rows = []
    keys = list(ELO_GRID)
    for values in itertools.product(*ELO_GRID.values()):
        params = elo.EloParams(**dict(zip(keys, values, strict=True)))
        rated = elo.add_elo(feats.drop(columns=elo.ELO_COLUMNS, errors="ignore"), matches, params)
        link = LinkModel(["elo_diff"]).fit(_split(rated, "train"))
        val = _split(rated, "val")
        scores = _scores(val["target"], link.predict_proba(val))
        rows.append(
            {
                **dict(zip(keys, values, strict=True)),
                "val_log_loss": scores["log_loss"],
                "val_accuracy": scores["accuracy"],
            }
        )
    return pd.DataFrame(rows).sort_values("val_log_loss").reset_index(drop=True)


def elo_example(
    matches: pd.DataFrame, feats: pd.DataFrame, link: LinkModel, match_id: str
) -> dict[str, Any]:
    """One Elo update traced step by step, for the report's concrete example."""
    params = elo.EloParams()
    row = feats[feats["match_id"] == match_id].iloc[0]
    expected = elo.expected_home_score(row["home_elo"], row["away_elo"], params.home_advantage)
    actual = {"H": 1.0, "D": 0.5, "A": 0.0}[row["result"]]
    goals = matches.set_index("match_id").loc[match_id]
    margin = elo.goal_margin_multiplier(int(goals["home_goals"] - goals["away_goals"]))
    delta = params.k * margin * (actual - expected)
    proba = link.predict_proba(feats[feats["match_id"] == match_id])[0]
    return {
        "match_id": match_id,
        "home": row["home_team"],
        "away": row["away_team"],
        "score": f"{int(goals['home_goals'])}-{int(goals['away_goals'])}",
        "params": params.__dict__,
        "home_elo_before": round(float(row["home_elo"]), 1),
        "away_elo_before": round(float(row["away_elo"]), 1),
        "elo_diff": round(float(row["elo_diff"]), 1),
        "expected_home_score": round(expected, 3),
        "actual_home_score": actual,
        "goal_margin_multiplier": margin,
        "delta": round(delta, 2),
        "home_elo_after": round(float(row["home_elo"] + delta), 1),
        "away_elo_after": round(float(row["away_elo"] - delta), 1),
        "link_probabilities": dict(zip(evaluate.LABELS, np.round(proba, 3).tolist(), strict=True)),
        "link_coefficients_per_100_elo": dict(
            zip(evaluate.LABELS, np.round(link.model.coef_[:, 0], 4).tolist(), strict=True)
        ),
        "link_intercepts": dict(
            zip(evaluate.LABELS, np.round(link.model.intercept_, 4).tolist(), strict=True)
        ),
        "soft_tiers": {
            side: [round(float(row[f"{side}_tier_p{k}"]), 3) for k in (1, 2, 3)]
            for side in ("home", "away")
        },
        "hard_tiers": {"home": int(row["home_tier"]), "away": int(row["away_tier"])},
    }


# ---------------------------------------------------------------- comparison


def strength_models(feats: pd.DataFrame, odds: pd.DataFrame) -> dict[str, Any]:
    """Score every strength summary on validation and (once) test.

    All lookup tables and link models are fit on training seasons only.
    """
    train = _split(feats, "train")
    pair = tiers.tier_pair_table(train, config.N_TIERS)
    soft_home, soft_away = (soft_tiers.side_proba(train, s) for s in ("home", "away"))
    soft_table = soft_tiers.soft_pair_table(soft_home, soft_away, train["target"].to_numpy())
    soft_cols = soft_tiers.soft_tier_columns()
    links = {
        "elo": LinkModel(["elo_diff"]).fit(train),
        "elo_plus_soft_tiers": LinkModel(["elo_diff", *soft_cols]).fit(train),
    }
    out: dict[str, Any] = {}
    for split in ("val", "test"):
        part = _split(feats, split)
        y = part["target"]
        with_odds = part.join(odds, on="match_id").dropna(subset=list(odds.columns))
        out[split] = {
            "class_prior": _scores(y, evaluate.class_prior_proba(train, part)),
            "kmeans_tier_pair": _scores(y, tiers.tier_pair_proba(pair, part)),
            "gmm_soft_tier_pair": _scores(
                y,
                soft_tiers.soft_pair_proba(
                    soft_table,
                    soft_tiers.side_proba(part, "home"),
                    soft_tiers.side_proba(part, "away"),
                ),
            ),
            "elo": _scores(y, links["elo"].predict_proba(part)),
            "elo_plus_soft_tiers": _scores(y, links["elo_plus_soft_tiers"].predict_proba(part)),
            "bookmaker_reference": _scores(
                with_odds["target"], evaluate.bookmaker_proba(with_odds)
            ),
        }
    return out


# ---------------------------------------------------------------- figures


NICE_NAMES = {
    "class_prior": "Training class rates (baseline)",
    "kmeans_tier_pair": "k-means tier pair (midterm)",
    "gmm_soft_tier_pair": "GMM soft tier pair",
    "elo": "Elo rating difference",
    "elo_plus_soft_tiers": "Elo + soft tiers",
    "bookmaker_reference": "Bookmaker odds (reference)",
}


def _classifier_val_log_loss() -> dict[str, float]:
    """Ryann's validation results, if her runs exist, so the figure shows both halves."""
    found = {}
    names = {
        "classifier_logreg.json": "Ryann: Logistic Regression, 25 features",
        "classifier_rf.json": "Ryann: Random Forest, 25 features",
    }
    for file, label in names.items():
        path = config.RESULTS_DIR / file
        if path.exists():
            found[label] = float(json.loads(path.read_text())["val"]["log_loss"])
    return found


def plot_model_comparison(models: dict[str, Any]) -> None:
    """Dot plot of validation log loss (dots, not bars: the axis does not start at zero)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    val = {NICE_NAMES[k]: v["log_loss"] for k, v in models["val"].items()}
    val.update(_classifier_val_log_loss())
    reference = val.pop(NICE_NAMES["bookmaker_reference"])
    groups = {
        "Tier summaries (Khadim)": plots.SERIES[0],
        "Elo ratings (Khadim)": plots.SERIES[1],
        "Classifiers (Ryann)": plots.SERIES[2],
        "Baseline": plots.MUTED,
    }

    def group(name: str) -> str:
        if name.startswith("Ryann"):
            return "Classifiers (Ryann)"
        if "Elo" in name:
            return "Elo ratings (Khadim)"
        if "tier" in name:
            return "Tier summaries (Khadim)"
        return "Baseline"

    items = sorted(val.items(), key=lambda kv: -kv[1])
    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    for yi, (name, value) in enumerate(items):
        ax.plot([value], [yi], "o", markersize=8, color=groups[group(name)], zorder=3)
        ax.text(
            value + 0.0012, yi, f"{value:.4f}", va="center", fontsize=8, color=plots.INK_SECONDARY
        )
    ax.axvline(reference, color=plots.INK, linewidth=1, linestyle=(0, (3, 2)))
    ax.text(
        reference + 0.0008, -0.75, f"bookmaker odds {reference:.4f}", fontsize=8, color=plots.INK
    )
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([n for n, _ in items])
    ax.set_ylim(-1.1, len(items) - 0.4)
    ax.set_xlim(reference - 0.004, max(val.values()) + 0.01)
    ax.set_xlabel("validation log loss, 2014/15 (lower is better)")
    ax.grid(axis="y", visible=False)
    handles = [
        Line2D([], [], marker="o", linestyle="", color=c, markersize=7, label=g)
        for g, c in groups.items()
    ]
    ax.legend(handles=handles, ncol=4, loc="upper center", bbox_to_anchor=(0.4, -0.2), fontsize=7.5)
    ax.set_title("Validation log loss of every model, 2014/15")
    fig.tight_layout()
    plots.save(fig, FIGURES / "model_comparison.png")


def plot_tier_variants(variants: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    share = variants["leicester_1516_tier1_matches"] / variants["leicester_1516_matches"]
    ax.plot(share, variants["val_pair_log_loss"], "o", color=plots.SERIES[0], markersize=8)
    midterm = variants["variant"].str.startswith("midterm")
    ax.plot(
        share[midterm],
        variants.loc[midterm, "val_pair_log_loss"],
        "o",
        color=plots.SERIES[1],
        markersize=10,
    )
    for x, yv, name in zip(share, variants["val_pair_log_loss"], variants["variant"], strict=True):
        ax.annotate(name, (x, yv), xytext=(7, -3), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel("share of Leicester's 2015/16 matches in tier 1 (illustration)")
    ax.set_ylabel("validation log loss\n(tier-pair lookup)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlim(-0.02, 1.2)
    ax.set_title("Making Leicester tier 1 makes the tiers worse at prediction")
    fig.tight_layout()
    plots.save(fig, FIGURES / "tier_variants.png")


def plot_elo_history(matches: pd.DataFrame) -> None:
    """Leicester and Man City against the other big Premier League clubs (in gray)."""
    import matplotlib.pyplot as plt

    history = elo.rating_history(matches)
    epl = history[history["league"] == "E0"]
    highlight = {"Man City": plots.SERIES[0], "Leicester": plots.SERIES[1]}
    context = ["Arsenal", "Chelsea", "Liverpool", "Man United", "Tottenham"]
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    for team in [*context, *highlight]:
        color = highlight.get(team, "#c3c2b7")
        width = 2.0 if team in highlight else 1.1
        # One line per season, so the summer pull toward the mean shows as a gap.
        for _, season in epl[epl["team"] == team].groupby("season"):
            ax.plot(season["date"], season["elo"], color=color, linewidth=width)
    last = epl.groupby("team").tail(1).set_index("team")
    offsets = {"Man City": 8, "Leicester": -8}
    for team in highlight:
        ax.annotate(
            team,
            (last.loc[team, "date"], last.loc[team, "elo"]),
            xytext=(6, offsets[team]),
            textcoords="offset points",
            fontsize=8,
            va="center",
            color=plots.INK,
        )
    ax.text(
        0,
        1.02,
        "gray: " + ", ".join(context),
        transform=ax.transAxes,
        fontsize=8,
        color=plots.MUTED,
        va="bottom",
    )
    ax.set_ylabel("pre-match Elo rating")
    ax.set_title("Premier League Elo ratings, 2008/09 to 2015/16", pad=16)
    ax.set_xlim(epl["date"].min(), epl["date"].max() + pd.Timedelta(days=150))
    fig.tight_layout()
    plots.save(fig, FIGURES / "elo_history.png")


def plot_soft_tiers(feats: pd.DataFrame, team: str = "Leicester", season: str = "1516") -> None:
    import matplotlib.pyplot as plt

    rows = []
    for side in ("home", "away"):
        part = feats[(feats[f"{side}_team"] == team) & (feats["season"].astype(str) == season)]
        probs = part[[f"{side}_tier_p{k}" for k in (1, 2, 3)]].to_numpy()
        for date, p, hard in zip(part["date"], probs, part[f"{side}_tier"], strict=True):
            rows.append({"date": date, "p1": p[0], "p2": p[1], "p3": p[2], "hard": hard})
    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    ax.stackplot(
        x,
        df["p1"],
        df["p2"],
        df["p3"],
        colors=[plots.TIER_COLORS[1], plots.TIER_COLORS[2], plots.TIER_COLORS[3]],
        labels=["P(tier 1)", "P(tier 2)", "P(tier 3)"],
        edgecolor="white",
        linewidth=0.6,
    )
    ax.plot(
        x,
        np.where(df["hard"] == 1, 1.04, np.nan),
        "v",
        color=plots.INK,
        markersize=4,
        label="k-means says tier 1",
    )
    ax.set_xlim(0, len(df) - 1)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel(f"{team}'s matches in 2015/16 with a form snapshot, in date order")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(False)
    ax.set_title(f"Soft tiers: how sure the GMM is about {team}, match by match")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=8)
    fig.tight_layout()
    plots.save(fig, FIGURES / "soft_tiers_leicester.png")


# ---------------------------------------------------------------- entry point


def run() -> dict[str, Any]:
    plots.apply_style()
    built = pipeline.build(save=True)
    matches, team_form, feats = built.matches, built.team_form, built.features
    odds = matches.set_index("match_id")[["odds_home", "odds_draw", "odds_away"]]

    RESULTS.mkdir(parents=True, exist_ok=True)
    variants = tier_variants(team_form, feats)
    variants.to_csv(RESULTS / "tier_variants.csv", index=False)
    plot_tier_variants(variants)

    gmm_sweep(team_form, feats).to_csv(RESULTS / "gmm_sweep.csv", index=False)
    _write_json("style_clusters.json", style_clusters(team_form, feats))

    grid = elo_grid(matches, feats)
    grid.to_csv(RESULTS / "elo_grid.csv", index=False)

    link = LinkModel(["elo_diff"]).fit(_split(feats, "train"))
    _write_json("cold_start.json", cold_start(matches, team_form, feats, link))
    models = strength_models(feats, odds)
    _write_json("strength_models.json", models)
    _write_json("elo_example.json", elo_example(matches, feats, link, EXAMPLE_MATCH))

    plot_model_comparison(models)
    plot_elo_history(matches)
    plot_soft_tiers(feats)

    summary = {
        "best_elo_params_on_val": grid.iloc[0].to_dict(),
        "chosen_elo_params": elo.EloParams().__dict__,
        "val_log_loss": {k: v["log_loss"] for k, v in models["val"].items()},
        "test_log_loss": {k: v["log_loss"] for k, v in models["test"].items()},
    }
    _write_json("summary.json", summary)
    return summary


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(run(), indent=2, default=float))
