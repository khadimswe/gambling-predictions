# Predicting Soccer Match Outcomes with Team Tiers, Elo Ratings, and Classification

**AI 3642 Final Project Report, Group 5**

| Group member | NetID | Part |
|---|---|---|
| Khadim Drame | kdrame1 | Data mining: data pipeline, k-means tiers, soft tiers, Elo ratings, demo |
| Ryann Ridgeway | rridgew4 | Machine learning: outcome classifiers (Logistic Regression, Random Forest) |

Code, data pipeline, and every number in this report:
<https://github.com/khadimswe/gambling-predictions>. Each table is produced by a command
(`make tiers`, `make mining`, `soccer train`), not typed by hand.

> **Draft status.** Sections marked `[RYANN: ...]` are Ryann's to write. Delete this note
> and every marker before submitting. `make text` must pass (no em dashes).

## Abstract

Before a soccer match kicks off, can we predict whether it ends in a home win, a draw, or
an away win? We built a two-part system on 14,604 matches from the five biggest European
leagues (2008/09 to 2015/16). The data mining half summarizes each team's strength before
every match in three ways: hard k-means tiers, soft tiers from a Gaussian mixture model,
and Elo ratings. The machine learning half trains Logistic Regression and Random Forest
classifiers on rolling form statistics plus those strength features. We train on six
seasons, tune on 2014/15, and test once on 2015/16. On the test season a single Elo rating
difference reaches a log loss of 0.999 and 50.0% accuracy, closing 80% of the gap between
a no-skill baseline (1.070) and the bookmaker's odds (0.981). k-means tiers close 50%.
`[RYANN: one or two sentences with the final classifier's test accuracy and log loss, and
whether adding Elo to the classifier helped.]` The hardest outcome is the draw, which no
strength summary ever predicts, and the hardest team is 2015/16 Leicester City, which
won the league while every model rated it below Manchester City.

## 1. Introduction

### 1.1 Background

People have tried to predict football results for as long as they have bet on them, and
the history of the problem is a history of better ways to measure team strength.
Maher (1982) modeled the goals each team scores as Poisson counts that depend on an
attack strength and a defense strength. Dixon and Coles (1997) corrected that model for
low-scoring games, weighted recent matches more, and showed it could find mistakes in the
betting market. In parallel, chess had solved a similar problem: Arpad Elo's rating system
(Elo, 1978) gives every player one number that moves after each game, and the gap between
two numbers predicts the result. Hvattum and Arntzen (2010) carried Elo ratings over to
football and found them to be strong predictors, though still behind the bookmakers. Since then, rating systems such as pi-ratings
(Constantinou & Fenton, 2013), public Elo tables for clubs and national teams
(Schiefler, 2015; World Football Elo Ratings, n.d.), and machine learning models
(Ren & Susnjak, 2022; Hubáček et al., 2019) have all competed on the same question.
Books and films about the analytics movement (Anderson & Sally, 2013; FourFourTwo, 2017)
made the idea mainstream: shots and chances say more about a team's quality than the
results table does.

### 1.2 Motivation

We both follow soccer, and the problem splits cleanly into the two course areas we
wanted to own: **data mining** (turn raw match statistics into a compact description of
how strong each team is right now) and **machine learning** (use those descriptions to
predict the outcome). It is also a hard, honest test. The bookmaker's favorite wins only about
half of all matches (52% in our test season), a quarter are draws, and the bookmakers set a public benchmark that is very
hard to beat. The 2015/16 season, our test season, contains one of the biggest surprises
in the sport: Leicester City, who had avoided relegation the year before, won the
Premier League. Any model has to deal with that.

### 1.3 Problem definition

For every league match m between home team h and away team a, using only information
available before kickoff, output three probabilities P(H), P(D), P(A) that sum to 1. The
target is y<sub>m</sub> in {H, D, A}, encoded 0, 1, 2. We score models with **log loss**
(the average of -log P(actual outcome), lower is better; it rewards honest probabilities),
**accuracy** (share of matches where the most likely outcome happened), and **macro-F1**
(the average F1 over the three outcomes, which punishes a model that never predicts draws).
Two references frame every result: always predicting the training class rates (the
proposal's baseline) and the bookmaker's closing odds, which are not a model we may train
on but the strongest public forecast there is.

## 2. Literature Review

**Statistical models of scores.** Maher (1982) and Dixon and Coles (1997) estimate an
attack and defense rating per team from goals, then compute outcome probabilities from
two Poisson distributions. They need only scores but take care to fit, and they treat a
team's strength as fixed within a window.

**Rating systems.** Elo (1978) updates a single rating after every game by an amount
proportional to how surprising the result was. Hvattum and Arntzen (2010) used the Elo
difference as the only input to an ordered logit model on English football and found it a
strong predictor, although bookmaker odds were still better. Constantinou and Fenton (2013) proposed pi-ratings, which
update separate home and away ratings from goal differences. The World Football Elo
Ratings (n.d.) and ClubElo (Schiefler, 2015) publish Elo tables with home advantage and
goal-margin adjustments; we borrow the goal-margin multiplier from the former.

**Clustering.** k-means was introduced by MacQueen (1967); the standard iterative
algorithm is Lloyd's (1982), and k-means++ seeding (Arthur & Vassilvitskii, 2007) gives it
a provably good start. The silhouette coefficient (Rousseeuw, 1987) measures how well
separated clusters are. Gaussian mixture models generalize k-means to soft, elliptical
clusters and are fit with the EM algorithm (Dempster et al., 1977; Bishop, 2006, Ch. 9);
the Bayesian information criterion (Schwarz, 1978) is a common way to choose the number of
components. Our course textbook covers clustering with mixture models and EM
(Russell & Norvig, 2021). To our knowledge, clustering team form into tiers as a feature for
outcome prediction is less common than ratings; Ren and Susnjak (2022) report that
engineered strength features such as Elo help classifiers, which is the idea our
proposal started from.

**Benchmarks.** Bookmaker odds contain a margin, so implied probabilities must be
normalized before use; Štrumbelj (2014) compares ways to do this, and we use the simple
proportional normalization. Our data comes from Football-Data.co.uk (n.d.-a, n.d.-b), the
fallback source named in our proposal, instead of the Kaggle European Soccer Database
(Mathien, 2016). All models use scikit-learn (Pedregosa et al., 2011).

`[RYANN: Machine learning for match prediction, about one paragraph with your 10+
references. Suggested, all verified: Breiman (2001), Cox (1958), Friedman (2001), Chen and
Guestrin (2016), He and Garcia (2009), Gneiting and Raftery (2007), Hastie et al. (2009),
Hubáček et al. (2019), Berrar et al. (2019), Bunker and Thabtah (2019), Dubitzky et al.
(2019), plus the four from our proposal: Ren and Susnjak (2022), Osman (2024), Beal et al.
(2021), Patel (2024). Full APA entries are in docs/specs/ryann-final.md.]`

## 3. Proposed Algorithms and Applications (Methodology)

### 3.1 System overview

```
football-data.co.uk CSVs (5 leagues x 8 seasons)
  -> clean, fix Premier League shots on target          data.py
  -> rolling form: each team's previous 10 matches      features.py
  -> Model A, data mining (Khadim)
       A1 k-means tiers      t in {1, 2, 3}             tiers.py
       A2 soft tiers (GMM)   P(t = 1), P(t = 2), P(t = 3)  soft_tiers.py
       A3 Elo ratings        R_home, R_away             elo.py
  -> features.csv: one row per match, 34 pre-match columns
  -> Model B, machine learning (Ryann)
       Logistic Regression, Random Forest -> P(H), P(D), P(A)   classifier.py
  -> evaluation on 2014/15 (tuning) and 2015/16 (test, once)   evaluate.py
  -> demo app: any match, every model side by side             demo_app.py
```

### 3.2 Data and preprocessing (Khadim)

We use the five largest leagues of the Kaggle database (Premier League, La Liga,
Bundesliga, Serie A, Ligue 1) for the same eight seasons, downloaded as 40 CSV files from
Football-Data.co.uk. We switched from Kaggle because its database needs an account and
stores shot statistics as XML inside SQLite; the CSVs give clean per-match shots, shots on
target, corners, fouls, and cards, and our code rebuilds everything with one command.
Possession is not available. Cleaning leaves **14,604 matches**.

**A setback found by data mining.** The Premier League's share of shots counted "on
target" drops from 55.6% (2008/09 to 2012/13) to 33.2% in 2013/14 and stays there, while
the other leagues stay between 32% and 37%. This is a change in how the provider counts
shots, not in how teams play. Left alone, it made strong Premier League teams look below
average in the test seasons. We rescale Premier League shots on target before 2013/14 by
0.332 / 0.556 = 0.597, a factor estimated on training seasons only.

**Split by time, never shuffled.** Train 2008/09 to 2013/14 (10,365 matches with
features), validation 2014/15 (1,758), test 2015/16 (1,760). Every split has 45 to
47% home wins, 26% draws, and 28 to 30% away wins.

### 3.3 Rolling form (the variables)

For team i just before match m, the form vector x<sub>i,m</sub> averages the team's
previous W = 10 matches (home and away), using only matches played before m:
points per game (ppg; win 3, draw 1), goals for and against, shots for and against, shots
on target for and against, corners for and against, fouls, and yellow cards (11 numbers).
At least 5 previous matches are required. A team that drops out of the league starts a new
*spell* with no history when it returns. 721 matches lack a full history for one side and
are left out of `features.csv` (Section 4.6 shows Elo can still rate them).

### 3.4 Model A1: hard tiers with k-means (Khadim)

The first 9 form variables (all except fouls and cards) are standardized within each
league using training means and standard deviations, z = (x - μ<sub>league</sub>) /
σ<sub>league</sub>, so each team is judged against its own league. The training seasons
give N = 21,056 team-match snapshots. k-means chooses centroids c<sub>1</sub>, c<sub>2</sub>,
c<sub>3</sub> to minimize J = Σ<sub>n</sub> ‖z<sub>n</sub> - c<sub>a(n)</sub>‖², the squared
distance from each snapshot to its assigned centroid. Lloyd's algorithm alternates two
steps until no assignment changes: assign every snapshot to its nearest centroid, then move
each centroid to the mean of its members. Both steps can only lower J, so it converges. We
start from k-means++ seeds, keep the best of 10 starts, and order clusters by mean ppg so
that tier 1 is the strongest. The centroids are then frozen; any later snapshot gets the
tier of its nearest centroid. Match features: `home_tier`, `away_tier`, and
`tier_diff` = away tier - home tier (positive when the home side is stronger).
K = 3 and W = 10 were chosen on the validation season (Section 4.2).

### 3.5 Model A2: soft tiers with a Gaussian mixture (Khadim)

A hard tier hides how close a team is to the boundary. A Gaussian mixture model (GMM)
describes the same standardized snapshots as a mix of K Gaussians and gives every snapshot
a probability for each tier:

  P(t = k | z) = π<sub>k</sub> N(z; μ<sub>k</sub>, Σ<sub>k</sub>) / Σ<sub>j</sub> π<sub>j</sub> N(z; μ<sub>j</sub>, Σ<sub>j</sub>)

The variables are the tier weights π<sub>k</sub>, means μ<sub>k</sub> (a 9-number form
profile per tier), and diagonal covariances Σ<sub>k</sub> (one variance per feature per
tier). EM fits them: the E step computes each snapshot's responsibilities
P(t = k | z<sub>n</sub>); the M step re-estimates π, μ, Σ as responsibility-weighted
averages; repeat until the log-likelihood stops improving (5 random starts). k-means is
the limit where every Σ<sub>k</sub> shrinks to the same tiny sphere and responsibilities
become 0 or 1. Components are ordered by mean ppg like the hard tiers. Each match gets six
columns, `home_tier_p1..p3` and `away_tier_p1..p3`.

To score soft tiers on their own we extend the tier-pair lookup table. With hard tiers,
each training match adds 1 to the cell (home tier, away tier, result). With soft tiers it
adds P(home in i) × P(away in j) to every cell (i, j, result). A new match is then
predicted by averaging the table over both sides' probabilities:
P(y) = Σ<sub>i,j</sub> p<sub>h</sub>(i) p<sub>a</sub>(j) T[i, j, y]. With 0/1
probabilities this is exactly the hard table (a unit test checks this).

### 3.6 Model A3: Elo ratings (Khadim)

Each league runs its own Elo system over all its matches in date order. Every team has a
rating R. For a match, the home side's expected score (win probability, a draw counting
half) is

  E = 1 / (1 + 10<sup>(R<sub>away</sub> - R<sub>home</sub> - HFA) / 400</sup>)

and after the match both ratings move by Δ = K × G × (S - E), the home side up and the away
side down, where S is 1, 0.5, or 0 for a home win, draw, or away win. **Variables and
settings:** K = 10 (update speed), HFA = 50 rating points (home advantage), and the goal
margin multiplier G = 1 for a margin of 0 or 1 goals, 1.5 for 2 goals, and (11 + margin) / 8
above that (World Football Elo Ratings, n.d.). Two rules handle the summer: every rating is
pulled 30% of the way back to the league mean, and a promoted team starts at the mean
rating of the teams relegated that summer. All teams start at 1500 in 2008/09. The rating
stored for a match is the one from **before** kickoff, so it never contains the result it
predicts; a unit test flips one result and checks that its stored ratings do not change.

To turn a rating into probabilities we fit a multinomial logistic link on the single input
d = (R<sub>home</sub> - R<sub>away</sub>) / 100 on training matches: P(y = k) ∝
exp(b<sub>k</sub> + w<sub>k</sub> d). It has 6 parameters and is not tuned; it only measures
how much outcome information the rating carries (Hvattum and Arntzen, 2010, use an ordered
logit for the same job). K, HFA, the summer pull, and G were chosen by a grid search on
validation log loss (Section 4.7).

### 3.7 Model B: the outcome classifier (Ryann)

`[RYANN: Describe the classifier precisely for this problem (from your midterm Section
3.3, updated): the input vector (which of the 34 columns you use in the final model), the
output, multinomial Logistic Regression (softmax formula, what is learned, loss,
regularization strength C, optimizer), Random Forest (number of trees, bootstrap, Gini,
max_features, min_samples_leaf, how votes become probabilities), why scaling, how you
handled draws and class imbalance, and what you tuned.]`

### 3.8 Concrete example: Manchester City vs Leicester, 6 February 2016

Leicester won this match 3-1 on their way to the title. It is in the test season and is
used only as an illustration, never for tuning.

**A1, hard tiers.** Man City's standardized form is closest to the tier 1 centroid
(squared distance 1.86, versus 6.25 and 23.07 to tiers 2 and 3). Leicester's form is
closest to tier 2 (9.96, versus 16.69 to tier 1). Leicester had the higher points per game
(2.1 vs 1.8 over the last 10 matches, z = +1.32), but allowed 14.1 shots and 7.7 corners
per game; corners against alone add 6.1 to its distance from tier 1. So `home_tier` = 1,
`away_tier` = 2, `tier_diff` = +1, and the tier-pair table gives H 68.7%, D 20.0%,
A 11.3%.

**A2, soft tiers.** The GMM is just as sure: Man City (0.918, 0.082, 0.000) for tiers
1, 2, 3, and Leicester (0.002, 0.982, 0.016). The soft table predicts a home win too.

**A3, Elo, one full update.**

| Step | Computation | Value |
|---|---|---|
| Ratings before kickoff | R<sub>City</sub>, R<sub>Leicester</sub> | 1621.2, 1529.9 |
| Rating difference | 1621.2 - 1529.9 | +91.3 |
| Expected home score | 1 / (1 + 10<sup>(1529.9 - 1621.2 - 50) / 400</sup>) | 0.693 |
| Actual home score | City lost | S = 0 |
| Goal margin multiplier | margin 2 goals | G = 1.5 |
| Rating change | 10 × 1.5 × (0 - 0.693) | Δ = -10.39 |
| Ratings after the match | 1621.2 - 10.39, 1529.9 + 10.39 | 1610.8, 1540.3 |

The link model turns d = 0.913 into scores b<sub>k</sub> + w<sub>k</sub> d with
w = (+0.585, -0.023, -0.562) and b = (+0.382, -0.164, -0.218) for (H, D, A):
z = (0.916, -0.185, -0.731). The softmax gives **P(H) = 65.6%, P(D) = 21.8%,
P(A) = 12.6%**. Elo also says home win, but it gives Leicester a little more chance than
the tiers do, and Leicester's rating is climbing: from 1454 at the start of 2015/16 to 1570
by the end (Figure 4). With K = 10, Elo reacts slowly by design, which helps on average
and hurts on a once-in-a-generation season.

**B, the classifier.** `[RYANN: the 25 (or more) inputs for this match, the three scores
w_k · x + b_k of your final Logistic Regression, the softmax probabilities, and the
prediction. The demo app already shows your current models give H 64.5% / D 20.7% /
A 14.9% (Logistic Regression) and H 60.6% / D 22.2% / A 17.2% (Random Forest).]`

### 3.9 Evaluation protocol

Every choice (K, W, the tier feature space, the GMM type, the Elo settings, and Ryann's
hyperparameters) is made on validation season 2014/15. Test season 2015/16 is scored once
at the end. Lookup tables and link models are fit on training seasons only.

## 4. Implementation, Experimental Results, and Demonstration

### 4.1 Implementation

The project is a Python package (`src/soccer_predict/`, about 2,600 lines) with one
module per step and a command line tool, `soccer`, with subcommands `download`, `build`,
`tiers-report`, `mining-report`, `train`, and `demo`. Every module starts with a plain
explanation of what it does and why, and every function has a docstring.
`docs/data-contract.md` documents each column of the feature table. 43 unit tests run on
synthetic data (no network needed) and check, among other things, that no feature uses the
match's own statistics, that tiers are ordered strongest first, that soft probabilities sum
to 1, and that Elo never sees the result it predicts. GitHub Actions runs linting (ruff),
type checking (mypy), the tests, a secret scan, and a check that bans em dashes on every
push. We worked on separate branches and merged through pull requests.

### 4.2 Choosing K and the window (midterm)

| K | Inertia J | Silhouette | Val log loss (tier pair) | Val accuracy (tier rule) |
|---|---|---|---|---|
| 2 | 125,298 | 0.290 | 1.0165 | 50.7% |
| **3** | **107,210** | **0.181** | **1.0070** | **51.7%** |
| 4 | 98,299 | 0.160 | 1.0115 | 50.1% |
| 5 | 91,226 | 0.144 | 1.0059 | 50.3% |
| 6 | 85,295 | 0.148 | 1.0123 | 49.5% |

The inertia curve has no sharp elbow and the silhouette is low: team form is a continuum,
not separate groups. We chose K = 3 by usefulness (best tier-rule accuracy, log loss within
noise of the best). A 5-match window is clearly worse (val log loss 1.0236); 10, 15, and 20
are within noise, and we keep 10 because it reacts faster and drops fewer matches.

![Tier profiles](../figures/tier_profiles.png){: style="width:48%"}

**What the tiers mean.** Tier 1 (21% of snapshots) averages 2.06 points per game and
dominates every statistic; tier 2 (44%) is close to the league average (1.35); tier 3 (35%)
is out-shot and concedes (1.01). On the held-out seasons a team's average tier and its
final points have a Spearman correlation of -0.83 (negative because tier 1 is best), so the
tiers track the league table even though k-means never sees it.

### 4.3 Setback: fixing the Leicester problem made the tiers worse

The midterm ended with a clear weakness: Leicester was tier 2 in most of its title-winning
matches, because 6 of the 9 clustering variables describe shot and corner volume. We tried
five other feature spaces for k-means, chose by validation log loss, and looked at
Leicester only as an illustration.

| Feature space for k-means (K = 3) | Dims | Val log loss | Val tier-rule acc. | Leicester 2015/16 in tier 1 |
|---|---|---|---|---|
| **Midterm: 9 form variables** | 9 | **1.0070** | **51.7%** | 14 of 37 |
| PCA, 90% of the variance | 5 | 1.0083 | 51.7% | 13 of 37 |
| 9 variables + goal efficiency | 11 | 1.0125 | 47.3% | 28 of 37 |
| Results weighted 2x (ppg, goals) | 9 | 1.0168 | 51.1% | 19 of 37 |
| Results weighted 3x | 9 | 1.0178 | 51.1% | 24 of 37 |
| Results only (ppg, goals) | 3 | 1.0263 | 50.3% | 35 of 37 |

![Tier variants](../figures/final/tier_variants.png){: style="width:72%"}

Every change that puts Leicester in tier 1 more often makes the tiers worse at predicting
everyone else. Clustering on results alone is the worst option. This matches the
analytics view (Anderson & Sally, 2013): over 10 matches, points and goals contain a lot of
luck, while shot and corner volume measure how a team actually plays. Leicester was the
rare team that kept winning while being out-shot. We kept the midterm feature space.

### 4.4 Soft tiers

| Covariance, K | BIC | Val log loss, soft | Val log loss, hard | Val accuracy, soft |
|---|---|---|---|---|
| diagonal, 2 | 480,102 | 1.0155 | 1.0187 | 50.5% |
| **diagonal, 3** | **464,502** | **1.0067** | **1.0128** | **50.7%** |
| diagonal, 4 | 457,006 | 1.0057 | 1.0097 | 51.3% |
| diagonal, 5 | 451,611 | 1.0059 | 1.0110 | 51.4% |
| full, 3 | 395,821 | 1.0118 | 1.0222 | 50.3% |
| full, 4 | 395,123 | 1.0130 | 1.0186 | 50.2% |

Three findings. First, **soft beats hard**: for every mixture, using the probabilities
instead of the most likely tier lowers validation log loss (by 0.006 for the chosen one). Second, the
GMM is not a better clusterer than k-means here: hard GMM tiers (1.0128) are worse than
k-means tiers (1.0070), and the soft GMM only ties them (1.0067). Third, BIC was no help
choosing K: it keeps falling as components are added, because with 21,056 points the
likelihood gain outweighs the penalty. We kept K = 3 with diagonal covariances so the soft
and hard tiers line up; K = 4 is 0.001 better, inside the noise of one season.

![Soft tiers for Leicester](../figures/final/soft_tiers_leicester.png){: style="width:85%"}

The soft view shows what the hard tiers hide. Leicester is never a clear tier 3 team, but
it swings between "almost certainly tier 2" and "probably tier 1" from week to week, and
k-means flips with it.

### 4.5 Playing-style clusters: a negative result

The proposal also mentions playing style. We clustered snapshots on fouls, yellow cards,
corners per shot, and shot accuracy (silhouette picked K = 2: a "physical" style with 16.2
fouls, 2.3 yellow cards, and 32.7% of shots on target per game, and a "clean" style with
13.4, 1.7, and 36.1%). A lookup table on (home tier, away tier, home style, away style) has
a validation log loss of 1.0091, worse than tiers alone (1.0070): the extra cells split the
data without adding signal. Style, as we measured it, does not predict outcomes.

### 4.6 Cold start: the 721 matches without a full history

These are mostly matches of newly promoted teams in their first five games. On the 133
held-out ones, giving a side without history the weakest tier (3) beats the class-rate
baseline (log loss 1.0553 vs 1.1313; accuracy 41.4% vs 34.6%). Elo needs no window and
starts promoted teams at the relegated teams' mean, and it does about as well (1.0525,
39.1%). Both are worse than on regular matches, as expected for teams the model has never
seen in this league.

### 4.7 Elo ratings

We searched 320 settings: K in {5, 7, 10, 12, 15, 20, 30, 40}, home advantage in
{25, 50, 75, 100}, summer pull in {0, 0.15, 0.3, 0.45, 0.6}, with and without the goal
margin multiplier. Validation log loss ranges from 0.9884 to 1.0051, and 38 settings are
within 0.001 of the best, so we picked round values (K = 10, HFA = 50, pull 0.3, margin
on: 0.9885). Each rule earns its place: without the goal margin the best is 0.9910,
without the summer pull 0.9896, and a fast K = 40 is never better than 0.9942.
As a sanity check, a team's average rating and its final points have a Spearman
correlation of +0.89 on the held-out seasons (between 0.84 and 0.96), compared with 0.83
for the tiers.

![Elo history](../figures/final/elo_history.png){: style="width:82%"}

### 4.8 Every strength summary, validation and test

| Model (inputs) | Val acc. | Val macro-F1 | Val log loss | Test acc. | Test macro-F1 | Test log loss |
|---|---|---|---|---|---|---|
| Training class rates (baseline) | 45.2% | 0.208 | 1.0677 | 44.9% | 0.207 | 1.0695 |
| k-means tier pair (A1) | 50.2% | 0.343 | 1.0070 | 49.4% | 0.337 | 1.0252 |
| GMM soft tier pair (A2) | 50.7% | 0.351 | 1.0067 | 49.6% | 0.338 | 1.0192 |
| Elo difference (A3) | 52.7% | 0.387 | 0.9885 | 50.0% | 0.362 | 0.9989 |
| Elo + soft tiers | 52.6% | 0.385 | 0.9876 | 50.3% | 0.361 | 0.9987 |
| Bookmaker odds (reference) | 53.1% | 0.390 | 0.9759 | 52.0% | 0.379 | 0.9811 |

![Model comparison](../figures/final/model_comparison.png){: style="width:82%"}

On test, the k-means tiers close 50% of the log-loss gap between the baseline and the
bookmaker, soft tiers 57%, and Elo 80%. Adding the soft tiers to Elo changes almost
nothing (0.9989 to 0.9987): once a team's whole history is summarized with opponent
strength taken into account, its last-10-match tier adds little. On validation, one Elo
number (0.9885) also beats both of Ryann's 25-feature classifiers (1.0028 and 1.0088),
which see form and tiers but not Elo. Like the tiers, Elo never predicts a draw: a draw is
never the single most likely outcome.

### 4.9 Classifier results (Ryann)

`[RYANN: Your final results. Suggested content: the 2 x 2 tier ablation on validation
(from the midterm: LR 52.0% / 1.0028 with tiers, 51.7% / 1.0033 without; RF 50.8% /
1.0088 with, 50.9% / 1.0121 without), your tuning results, what class_weight="balanced"
does to draws, accuracy and macro-F1, the effect of adding Elo and soft tier columns, the
final test numbers of your chosen model (run soccer train --test once), its confusion
matrix, and its top features or coefficients. Add your test row to the table in 4.8.]`

### 4.10 Demonstration

The demo (`make demo`) is a small web app. In the sidebar you pick a league, a season, and
either a real fixture or any two teams and a date. The page shows each team's last-10 form,
k-means tier, soft tier probabilities, and Elo rating, then every model's probabilities
side by side with the bookmaker and the actual result. All models are trained on the
training seasons only, so any 2014/15 or 2015/16 match is new to them.

![Demo: team cards](../figures/demo/demo_teams.jpg){: style="width:72%"}

![Demo: predictions](../figures/demo/demo_predictions.jpg){: style="width:72%"}

For Man City vs Leicester every model, including the bookmaker (60% home win), picks the
home side. The demo makes the limits of pre-match prediction visible as clearly as its
successes.

## 5. Discussion: Insights, Advantages, and Drawbacks

**Insights (data mining).**

- *History beats a window.* The biggest gain in the project came from changing how
  strength is summarized, not from a more complex model. Elo uses every past result and
  weights each by the opponent's strength; a 10-match form window treats a win over the
  champion and a win over the last-placed team the same.
- *Process beats results over short windows.* Shots and corners make better tiers than
  points and goals (Section 4.3), even though points are what decide the table.
- *Soft beats hard.* Keeping the uncertainty of a cluster assignment is worth more than
  the choice between k-means and a GMM.
- *Unsupervised quality is not predictive quality.* Silhouette preferred K = 2 and BIC
  preferred ever larger mixtures; neither matched what helped prediction.

**Advantages.** The data mining features are cheap, transparent, and leak-free: a tier or
a rating can be explained in one sentence, every number traces back to a command, and the
whole pipeline rebuilds in about a minute. Elo needs no history window, so it also covers
promoted teams.

**Drawbacks.** No model predicts draws, so macro-F1 stays below 0.40. Elo reacts slowly
(Leicester's rating trailed its results all season), the first season of ratings is a
warm-up from 1500, and each league is rated on its own, so ratings cannot compare a Spanish
team with an English one. We have no possession, injury, lineup, or transfer data, all of
which the bookmaker uses. Test results come from one season of 1,760 matches, so
differences of about 0.003 in log loss are within noise.

`[RYANN: insights, advantages, and drawbacks of the classifiers.]`

## 6. Summary and Conclusion

We built a complete, reproducible system that predicts home win, draw, or away win for
matches in five European leagues, combining three data mining summaries of team strength
with machine learning classifiers. The main discovery of the data mining half is that a
well-tuned Elo rating, one number per team, carries most of the predictable information:
it reaches a test log loss of 0.999 against the bookmaker's 0.981, while k-means tiers
reach 1.025. Soft GMM tiers improve on hard tiers, and the obvious fix for Leicester's
under-rating made the tiers worse for everyone else.
`[RYANN: one or two sentences on the classifier results.]`

**Future work.** Combine Elo with the classifier's form features (the most promising next
step), let ratings react faster early in a season or after big transfers, rate all five
leagues in one system using European competition results, predict draws with a separate
model or a draw-aware decision rule, and add expected-goals data, which measures chance
quality better than shot counts. The same pipeline, ratings plus clustering of recent
form, applies to any sport with repeated head-to-head games, such as basketball, tennis,
or esports.
`[RYANN: future work for the classifier.]`

## References

Anderson, C., & Sally, D. (2013). *The numbers game: Why everything you know about soccer
is wrong*. Penguin Books.

Arthur, D., & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. In
*Proceedings of the Eighteenth Annual ACM-SIAM Symposium on Discrete Algorithms*
(pp. 1027-1035). Society for Industrial and Applied Mathematics.
https://dl.acm.org/doi/10.5555/1283383.1283494

Beal, R., Middleton, S. E., Norman, T. J., & Ramchurn, S. D. (2021). Combining machine
learning and human experts to predict match outcomes in football: A baseline model.
*Proceedings of the AAAI Conference on Artificial Intelligence, 35*(17), 15447-15451.
https://doi.org/10.1609/aaai.v35i17.17815

Bishop, C. M. (2006). *Pattern recognition and machine learning*. Springer.

Constantinou, A. C., & Fenton, N. E. (2013). Determining the level of ability of football
teams by dynamic ratings based on the relative discrepancies in scores between
adversaries. *Journal of Quantitative Analysis in Sports, 9*(1), 37-50.
https://doi.org/10.1515/jqas-2012-0036

Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete
data via the EM algorithm. *Journal of the Royal Statistical Society: Series B
(Methodological), 39*(1), 1-22. https://doi.org/10.1111/j.2517-6161.1977.tb01600.x

Dixon, M. J., & Coles, S. G. (1997). Modelling association football scores and
inefficiencies in the football betting market. *Journal of the Royal Statistical
Society: Series C (Applied Statistics), 46*(2), 265-280. https://doi.org/10.1111/1467-9876.00065

Elo, A. E. (1978). *The rating of chessplayers, past and present*. Arco.

Football-Data.co.uk. (n.d.-a). *Historical football results and betting odds data*.
Retrieved November 28, 2026, from https://www.football-data.co.uk/data.php

Football-Data.co.uk. (n.d.-b). *Notes for football data*. Retrieved November 28, 2026,
from https://www.football-data.co.uk/notes.txt

FourFourTwo. (2017, December 22). *The numbers game: How data is changing football*
[Video]. YouTube. https://www.youtube.com/watch?v=lLcXH_4rwr4

Hubáček, O., Šourek, G., & Železný, F. (2019). Learning to predict soccer results from
relational data with gradient boosted trees. *Machine Learning, 108*(1), 29-47.
https://doi.org/10.1007/s10994-018-5704-6

Hvattum, L. M., & Arntzen, H. (2010). Using ELO ratings for match result prediction in
association football. *International Journal of Forecasting, 26*(3), 460-470.
https://doi.org/10.1016/j.ijforecast.2009.10.002

Lloyd, S. P. (1982). Least squares quantization in PCM. *IEEE Transactions on Information
Theory, 28*(2), 129-137. https://doi.org/10.1109/TIT.1982.1056489

MacQueen, J. (1967). Some methods for classification and analysis of multivariate
observations. In L. M. Le Cam & J. Neyman (Eds.), *Proceedings of the Fifth Berkeley
Symposium on Mathematical Statistics and Probability* (Vol. 1, pp. 281-297). University
of California Press.

Maher, M. J. (1982). Modelling association football scores. *Statistica Neerlandica,
36*(3), 109-118. https://doi.org/10.1111/j.1467-9574.1982.tb00782.x

Mathien, H. (2016). *European soccer database* (Version 10) [Data set]. Kaggle.
https://www.kaggle.com/datasets/hugomathien/soccer

Osman, O. (2024). *Predicting football matches outcomes using machine learning
approaches* [Master's dissertation, Hamad Bin Khalifa University].

Patel, D. (2024). *Predicting football match outcomes with ensemble machine learning
models* [Master's dissertation, Dublin Business School].

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel,
M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D.,
Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in
Python. *Journal of Machine Learning Research, 12*, 2825-2830.
https://jmlr.org/papers/v12/pedregosa11a.html

Ren, Y., & Susnjak, T. (2022). *Predicting football match outcomes with eXplainable
machine learning and the Kelly index* (arXiv:2211.15734). arXiv.
https://doi.org/10.48550/arXiv.2211.15734

Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and
validation of cluster analysis. *Journal of Computational and Applied Mathematics, 20*,
53-65. https://doi.org/10.1016/0377-0427(87)90125-7

Russell, S., & Norvig, P. (2021). *Artificial intelligence: A modern approach* (4th ed.).
Pearson.

Schiefler, L. (2015, August 8). *The system or how this works*. ClubElo. Retrieved
November 28, 2026, from http://web.archive.org/web/20260320012057/http://clubelo.com/System

Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics, 6*(2),
461-464. https://doi.org/10.1214/aos/1176344136

Štrumbelj, E. (2014). On determining probability forecasts from betting odds.
*International Journal of Forecasting, 30*(4), 934-943.
https://doi.org/10.1016/j.ijforecast.2014.02.008

World Football Elo Ratings. (n.d.). *About*. Retrieved November 28, 2026, from
https://www.eloratings.net/about

`[RYANN: add your 10+ references here, in alphabetical order with the rest.]`
