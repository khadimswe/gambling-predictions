# Spec: Data Pipeline and Team Tiers (Khadim)

**Owner:** Khadim Drame (kdrame1) · **Partner:** Ryann Ridgeway (rridgew4) · **Course:** AI 3642

## Your job in one paragraph

Own the data mining half: turn raw match results into leakage-safe rolling form
features, cluster each team's pre-match form with k-means into ordered
performance tiers, and hand Ryann a clean feature table with `home_tier`,
`away_tier`, and `tier_diff`. You also own the shared plumbing (data, evaluation,
CI) and the overall report.

## Status

| Piece | State | Where |
|---|---|---|
| Download + clean 5 leagues x 8 seasons (14,604 matches) | done | `data.py`, `soccer download` |
| Premier League shots-on-target fix (definition change in 2013/14) | done | `data.harmonize_shots_on_target` |
| Rolling form, previous 10 matches, spell reset for promoted teams | done | `features.py` |
| Per-league standardization + k-means + strength ordering | done | `tiers.py` |
| K and window chosen on validation (K = 3, window = 10) | done | `reports/results/k_sweep.csv`, `window_sensitivity.csv` |
| Baselines: home win, tier rule, tier-pair table, bookmaker | done | `reports/results/baselines.json` |
| Worked example + Lloyd's toy trace for the report | done | `worked_example.json`, `lloyd_toy.json` |
| Figures | done | `reports/figures/*.png` |
| CI: ruff, mypy, pytest, em dash check, pre-commit hygiene, gitleaks | done | `.github/workflows/ci.yml` |
| Midterm report: your sections | drafted | `reports/midterm/midterm-report.md` |
| Ryann's sections of the report | waiting on Ryann | `[RYANN: ...]` markers |
| Midterm submitted (97/100) | done | D2L |
| **Final:** Leicester variants, GMM soft tiers, style clusters, cold start, Elo | done | `mining_report.py`, `reports/results/final/` |
| **Final:** Elo + soft tier columns in `features.csv` | done | `elo.py`, `soft_tiers.py`, data contract |
| **Final:** demo app + backup screenshots | done | `demo.py`, `demo_app.py`, `reports/figures/demo/` |
| **Final:** report draft, your sections complete | done | `reports/final/Group5_SoccerPrediction_FinalReport.md` |
| **Final:** slides, your slides complete | done | `reports/final/Group5_SoccerPrediction_Presentation.pptx` |
| **Final:** Ryann's final-phase spec | done | `docs/specs/ryann-final.md` |

Reproduce everything with `make data features tiers` (about a minute after the download).

## Left for you (cannot be automated)

1. **Merge pull request #1** (Ryann's classifier, CI green), then review and merge the
   final-phase pull request.
2. **Share the slides with Ryann** (Google Slides copy in your Drive, or the `.pptx`) and
   send her [`docs/specs/ryann-final.md`](ryann-final.md).
3. **Rehearse together**, start `make demo` before class, and keep the screenshots in
   `reports/figures/demo/` as the backup.
4. **Upload the slides to D2L by Tue Dec 1, 4:10 PM.** Each member submits.
5. **Present Dec 1 (Group 5), attend Dec 3.**
6. **Final report:** after Ryann fills her `[RYANN: ...]` sections, delete the draft note,
   `make text && make pdf`, read the PDF, and **both submit by Mon Dec 7, 11:59 PM**.
7. Optional: the guideline asks for "KSUIDs"; we list NetIDs (accepted at the midterm).

## Design decisions to be able to defend

| Decision | Why | Evidence |
|---|---|---|
| football-data.co.uk instead of the Kaggle database | free direct download, the 5 biggest Kaggle leagues over the same seasons, clean per-match shots and corners; Kaggle needs an account and stores match events as XML | proposal named it as the fallback |
| Drop possession | not in football-data.co.uk | shots, shots on target, corners stand in for territory |
| Rescale Premier League shots on target before 2013/14 by 0.597 | on-target share drops from 55.6% to 33.2% in one summer while other leagues stay flat; factor uses training seasons only | `data.SOT_BREAKS`, report Section 2 |
| Window of 10 matches, at least 5 | window 5 is clearly worse on validation; 10, 15, 20 are within noise | `window_sensitivity.csv` |
| Reset form when a team misses a season | a promoted team's form from years ago is not its current level | `features.add_spells` |
| Standardize within each league, training data only | leagues differ in scoring; no test statistics leak in | `tiers.LeagueScaler` |
| K = 3 | best tier-rule accuracy on validation, second-best log loss (1.0070 vs. 1.0059 at K = 5), clean monotone profiles, 99.6% assignment agreement across seeds | `k_sweep.csv`, `summary.json` |
| Tier 1 = highest mean points per game | k-means labels are arbitrary; ordering makes the tier an ordinal feature | `tiers.fit_tier_model` |

## Final-phase results (validation unless noted)

| Next step from the midterm | Outcome |
|---|---|
| 1. Leicester problem | Weighting results or adding goal efficiency puts Leicester in tier 1 but raises val log loss from 1.007 to 1.013 to 1.026. Kept the midterm features. |
| 2. Soft tiers (GMM) | Soft 1.0067 vs hard GMM 1.0128 vs k-means 1.0070; test 1.019 vs k-means 1.025. BIC never stops falling, so K chosen on validation. |
| 3. Playing-style clusters | 2 styles (physical vs clean); adding them to the tier table makes val log loss worse (1.0091). |
| 4. Cold start | 721 dropped matches; default tier 3 gives 1.055 and Elo 1.053 on the held-out ones, vs 1.131 for class rates. |
| 5. Elo comparison | 0.9885 val, 0.9989 test (bookmaker 0.981): closes 80% of the gap vs 50% for tiers. |
| 6. Demo | Done (`make demo`). |
