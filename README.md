# Predicting Soccer Match Outcomes (AI 3642)

Predict home win / draw / away win for European top-flight matches by combining
**data mining** (k-means team tiers) with **machine learning** (an outcome classifier).

| Member | NetID | Owns |
|---|---|---|
| Khadim Drame | kdrame1 | Data pipeline, rolling form, k-means tiers, soft tiers (GMM), Elo ratings, demo, CI |
| Ryann Ridgeway | rridgew4 | Outcome classifier (Logistic Regression, Random Forest), ablations |

Group 5. Proposal: [`docs/proposal/AI-Project-Proposal.pdf`](docs/proposal/AI-Project-Proposal.pdf)

## Where to start

- **Ryann:** [`docs/specs/ryann-final.md`](docs/specs/ryann-final.md) lists what is left, with deadlines
  (midterm steps: [`docs/specs/ryann-classifier.md`](docs/specs/ryann-classifier.md)).
- **Khadim:** [`docs/specs/khadim-tiers.md`](docs/specs/khadim-tiers.md) tracks what is done.
- **Final report draft:** [`reports/final/Group5_SoccerPrediction_FinalReport.md`](reports/final/Group5_SoccerPrediction_FinalReport.md)
- **Slides:** [`reports/final/Group5_SoccerPrediction_Presentation.pptx`](reports/final/Group5_SoccerPrediction_Presentation.pptx)
- **Midterm report:** [`reports/midterm/midterm-report.md`](reports/midterm/midterm-report.md)
- **Column-by-column description of `features.csv`:** [`docs/data-contract.md`](docs/data-contract.md)

## Quickstart

Requires Python 3.11+ and git. Takes about 3 minutes, most of it downloading.

```bash
git clone https://github.com/khadimswe/gambling-predictions.git
cd gambling-predictions
make setup        # .venv + dependencies + git hooks
make data         # 40 CSVs from football-data.co.uk into data/raw/
make features     # data/processed/features.csv with tiers
make tiers        # rerun the midterm tier experiments (figures + numbers in reports/)
make mining       # final experiments: Elo, soft tiers, Leicester variants (reports/*/final)
make demo         # open the demo app in the browser
make check        # everything CI checks
```

No `make` (Windows)? Run the commands from the [Makefile](Makefile) directly, using
`.venv\Scripts\` instead of `.venv/bin/`. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Pipeline

```
football-data.co.uk CSVs (5 leagues x 8 seasons, 2008/09 to 2015/16)
  -> data.py          clean, harmonize Premier League shots on target
  -> features.py      rolling form over each team's previous 10 matches (no leakage)
  -> tiers.py         k-means on form snapshots -> tier 1 (strong) .. 3 (weak)   [Khadim]
  -> soft_tiers.py    Gaussian mixture -> P(tier = 1, 2, 3) for each side         [Khadim]
  -> elo.py           per-league pre-match Elo ratings                            [Khadim]
  -> features.csv     one row per match: form, tiers, soft tiers, Elo (34 columns)
  -> classifier.py    Logistic Regression / Random Forest -> P(H), P(D), P(A)   [Ryann]
  -> evaluate.py      accuracy, macro-F1, log loss, confusion matrix vs. baselines
  -> demo_app.py      pick any match or two teams, see every model's probabilities
```

Seasons 2008/09 to 2013/14 train, 2014/15 validates, 2015/16 is the held-out test.

## Results so far

Log loss (lower is better) and accuracy. Validation 2014/15 was used for every choice;
test 2015/16 is scored once.

| Model | Val accuracy | Val log loss | Test accuracy | Test log loss |
|---|---|---|---|---|
| Training class rates / always home win (proposal baseline) | 45.2% | 1.068 | 44.9% | 1.070 |
| k-means tier-pair lookup (midterm) | 50.2% | 1.007 | 49.4% | 1.025 |
| GMM soft tier-pair lookup | 50.7% | 1.007 | 49.6% | 1.019 |
| Elo rating difference | 52.7% | 0.989 | 50.0% | 0.999 |
| Ryann: Logistic Regression, 25 columns | 52.0% | 1.003 | after tuning | |
| Ryann: Random Forest, 25 columns | 50.8% | 1.009 | after tuning | |
| Bookmaker odds (reference ceiling, not a model) | 53.1% | 0.976 | 52.0% | 0.981 |

On the test season Elo closes 80% of the log-loss gap between the baseline and the
bookmaker; the k-means tiers close 50%. Full numbers: [`reports/results/`](reports/results).
Figures: [`reports/figures/`](reports/figures).

## Checks (CI runs these on every push and pull request)

| Check | Tool | Run locally |
|---|---|---|
| Lint and formatting | ruff | `make lint` (`make format` fixes) |
| Types | mypy | `make typecheck` |
| Tests + coverage | pytest | `make test` |
| No em dashes or invisible characters | `scripts/check_text.py` | `make text` |
| File hygiene (whitespace, YAML, large files, private keys, notebook outputs) | pre-commit | `pre-commit run --all-files` |
| Secret scan over full history | gitleaks | `make secrets` |

The same hooks run on every `git commit` once `make setup` has installed them.

## Layout

```
src/soccer_predict/   config, data, features, tiers, soft_tiers, elo, classifier, evaluate,
                      tiers_report, mining_report, demo, demo_app, cli
tests/                synthetic-data tests (no network needed)
scripts/              check_text.py (em dash check), build_pdf.py (Markdown -> PDF)
docs/                 proposal, plan, data contract, per-person specs
reports/              midterm and final reports, slides, generated results and figures
data/                 raw + processed CSVs (git-ignored; `make data` recreates them)
notebooks/            exploration only; outputs are stripped on commit
```
