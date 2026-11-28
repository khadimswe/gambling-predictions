"""Soft team tiers with a Gaussian Mixture Model (owner: Khadim).

k-means (tiers.py) gives every team-match snapshot exactly one tier. A team that
sits halfway between two centroids is forced into one of them, and that choice
can flip from one week to the next. A Gaussian Mixture Model (GMM) instead says
how likely each tier is:

    P(tier = k | z) = pi_k N(z; mu_k, Sigma_k) / sum_j pi_j N(z; mu_j, Sigma_j)

pi_k is the share of snapshots in tier k, mu_k the tier's mean form vector and
Sigma_k its spread (diagonal here: one variance per feature). The parameters are
fit with the EM algorithm (Dempster, Laird and Rubin, 1977):

    E step: compute P(tier = k | z_n) for every snapshot n (the "responsibilities")
    M step: re-estimate pi_k, mu_k, Sigma_k as responsibility-weighted averages
    repeat until the log-likelihood stops improving

k-means is the special case where every Sigma_k is the same tiny sphere and the
responsibilities become 0 or 1. We reuse the same 9 standardized form features
and the same per-league scaling as the hard tiers, so the two are comparable.
As with k-means, components are reordered so tier 1 is the strongest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from soccer_predict import config, tiers

N_SOFT_TIERS = 3
COVARIANCE_TYPE = "diag"


def soft_tier_columns(n_tiers: int = N_SOFT_TIERS) -> list[str]:
    """home_tier_p1 .. home_tier_pK, then away_tier_p1 .. away_tier_pK."""
    return [f"{side}_tier_p{k}" for side in ("home", "away") for k in range(1, n_tiers + 1)]


@dataclass
class SoftTierModel:
    scaler: tiers.LeagueScaler
    gmm: GaussianMixture
    order: np.ndarray  # order[i] = GMM component that becomes tier i + 1

    @property
    def n_tiers(self) -> int:
        return int(self.gmm.n_components)

    def predict_proba(self, snapshots: pd.DataFrame) -> np.ndarray:
        """P(tier = k) for each snapshot, shape (n, K), column 0 = tier 1 (strongest)."""
        z = self.scaler.transform(snapshots)
        return np.asarray(self.gmm.predict_proba(z))[:, self.order]

    def predict(self, snapshots: pd.DataFrame) -> np.ndarray:
        """Most likely tier (1..K), the hard version of the soft assignment."""
        return self.predict_proba(snapshots).argmax(axis=1) + 1


def fit_soft_tier_model(
    snapshots: pd.DataFrame,
    n_tiers: int = N_SOFT_TIERS,
    covariance_type: str = COVARIANCE_TYPE,
    features: list[str] | None = None,
    seed: int = config.RANDOM_SEED,
) -> SoftTierModel:
    """Fit the GMM on training snapshots and order components by mean points per game."""
    features = features or tiers.TIER_FEATURES
    snapshots = snapshots.dropna(subset=features)
    scaler = tiers.LeagueScaler.fit(snapshots, features)
    z = scaler.transform(snapshots)
    gmm = GaussianMixture(
        n_components=n_tiers, covariance_type=covariance_type, n_init=5, random_state=seed
    ).fit(z)
    ppg = features.index("form_ppg")
    order = np.argsort(-gmm.means_[:, ppg])  # highest mean ppg first
    return SoftTierModel(scaler=scaler, gmm=gmm, order=order)


def add_soft_tiers(features: pd.DataFrame, model: SoftTierModel) -> pd.DataFrame:
    """Add home_tier_p1..pK and away_tier_p1..pK (each side's row sums to 1)."""
    out = features.copy()
    for side in ("home", "away"):
        proba = model.predict_proba(tiers.side_snapshots(features, side))
        for k in range(model.n_tiers):
            out[f"{side}_tier_p{k + 1}"] = proba[:, k]
    return out


def side_proba(matches: pd.DataFrame, side: str, n_tiers: int = N_SOFT_TIERS) -> np.ndarray:
    return matches[[f"{side}_tier_p{k}" for k in range(1, n_tiers + 1)]].to_numpy(dtype=float)


def soft_pair_table(
    p_home: np.ndarray, p_away: np.ndarray, target: np.ndarray, alpha: float = 1.0
) -> np.ndarray:
    """P(result | home tier i, away tier j) from soft counts, shape (K, K, 3).

    A training match adds P(home in i) * P(away in j) to cell (i, j) of its result,
    instead of a full count to one cell. With 0/1 probabilities this is exactly
    tiers.tier_pair_table.
    """
    n_tiers = p_home.shape[1]
    counts = np.full((n_tiers, n_tiers, 3), alpha)
    weights = p_home[:, :, None] * p_away[:, None, :]  # (n, K, K)
    for result in range(3):
        counts[:, :, result] += weights[target == result].sum(axis=0)
    return np.asarray(counts / counts.sum(axis=2, keepdims=True))


def soft_pair_proba(table: np.ndarray, p_home: np.ndarray, p_away: np.ndarray) -> np.ndarray:
    """Average the table over both sides' tier probabilities: sum_ij p_h(i) p_a(j) T[i, j]."""
    return np.asarray(np.einsum("ni,nj,ijc->nc", p_home, p_away, table))
