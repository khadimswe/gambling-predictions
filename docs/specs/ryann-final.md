# Spec: Final Phase for the Classifier (Ryann)

**Owner:** Ryann Ridgeway (rridgew4) · **Partner:** Khadim Drame (kdrame1) · **Group 5**, AI 3642

This picks up where [`ryann-classifier.md`](ryann-classifier.md) left off. Steps 1 to 4
(data, `make_model`, first results, tier ablation) are done and in pull request #1.
What is left is Step 5 (tuning), Step 6 (the one test run), your slides, and your report
sections.

## Deadlines (from D2L)

| When | What | Who submits |
|---|---|---|
| **Tue Dec 1, 4:10 PM** | Upload the presentation slides to D2L "Project Presentation" | **each of us**, the same file |
| **Tue Dec 1, 4:10 to 5:30 PM** | Group 5 presents in class (15 to 20 minutes, both speak) | both |
| Thu Dec 3, class time | Attend the other groups' presentations (required for full credit) | both |
| **Mon Dec 7, 11:59 PM** | Final report, one PDF, in D2L "Project Final Report" | **each of us**, the same file |

The rubric also wants the group number in both file names and at the top of both files,
group names at the top, and the code commented so a beginner can follow it. The files
are already named `Group5_SoccerPrediction_Presentation.pptx` and
`Group5_SoccerPrediction_FinalReport.pdf`.

## What is new since the midterm (Khadim)

- `features.csv` has nine new pre-match columns: `home_elo`, `away_elo`, `elo_diff`, and
  the soft tier probabilities `home_tier_p1..p3`, `away_tier_p1..p3`. Column guide:
  [`docs/data-contract.md`](../data-contract.md). Your 25 columns are unchanged, so your
  midterm numbers still reproduce exactly.
- One Elo number alone gets validation log loss **0.9885**, better than your Logistic
  Regression with 25 columns (1.0028). Adding Elo to your model is the most promising thing
  you can try (Step 5c).
- A demo app (`make demo`) shows your two models next to the tiers, Elo, and the
  bookmaker for any match.
- The final report draft and the slides are written; your parts are marked.

## Before the presentation (by Dec 1)

1. `git switch main && git pull`, then `make setup && make features`.
2. Open the deck (`reports/final/Group5_SoccerPrediction_Presentation.pptx`, or the
   Google Slides copy Khadim shares with you). Your slides have a blue **RYANN** chip:
   2 (the problem), 3 (pipeline), 12 (classifier), 13 (tier ablation), 14 (final results),
   and half of 16 and 17. The speaker notes have a suggested script; rewrite it in your words.
3. Fill slide 14 with whatever Step 5 results you have by then. If tuning is not done,
   show the tier ablation and say what you are tuning next.
4. Rehearse once together: about 8 minutes each plus a 3-minute demo.
5. Upload the final deck to D2L yourself (each member must submit it).

## Step 5. Tune and handle draws (validation only)

Tune on `val`, never on `test`. Suggested grid:

- **5a. Logistic Regression:** `C` in {0.01, 0.1, 1, 10}.
- **5b. Random Forest:** `max_depth` in {None, 8, 16}, `min_samples_leaf` in {1, 5, 20},
  `max_features` in {"sqrt", 0.5}.
- **5c. Add Khadim's new columns.** Example change to `feature_columns` in `classifier.py`:

  ```python
  from soccer_predict import elo, soft_tiers


  def feature_columns(use_tiers=True, use_elo=False, use_soft_tiers=False):
      cols = FORM_FEATURES + (TIER_FEATURES if use_tiers else [])
      if use_elo:
          cols += elo.ELO_COLUMNS  # home_elo, away_elo, elo_diff
      if use_soft_tiers:
          cols += soft_tiers.soft_tier_columns()
      return cols
  ```

  Then thread the flags through `train`, `predict`, and `soccer train` (for example
  `--elo`), keeping `test_ablation_drops_only_tier_columns` passing.
- **5d. Draws:** try `class_weight="balanced"` and report what it does to accuracy and
  macro-F1. No model so far ever predicts a draw.
- **5e. One-hot tiers** instead of integers, and optionally Gradient Boosting.

## Step 6. Final test run (once)

```bash
soccer train --model <best> --test        # plus your chosen flags
```

Report the test numbers, the confusion matrix, and the top coefficients or feature
importances. Add your row to the comparison table in report Section 4.8.

## Your report sections

The draft is [`reports/final/Group5_SoccerPrediction_FinalReport.md`](../../reports/final/Group5_SoccerPrediction_FinalReport.md).
Search for `[RYANN:`. There are markers in:

| Section | What |
|---|---|
| Abstract | one or two sentences on your final test result |
| 2, Literature Review | one paragraph on machine learning for match prediction with your 10+ references |
| 3.7 | the classifier, precisely (update your midterm 3.3 to the final settings) |
| 3.8 B | the Man City vs Leicester example through your final Logistic Regression |
| 4.9 | classifier results: ablation, tuning, draws, Elo, test, confusion matrix |
| 5 | insights, advantages, drawbacks of the classifiers |
| 6 | a sentence of conclusion and your future work |
| References | your entries, alphabetical with the rest |

Also make sure `classifier.py` has comments a beginner can follow (the rubric grades code
documentation). When done: delete every marker and the draft note, then
`make text && make pdf`. The PDF is `build/pdf/Group5_SoccerPrediction_FinalReport.pdf`.
Both of us submit it.

## Verified references you can use (APA 7)

Each was checked against its DOI record or publisher page. Pick at least 10. The four from
our proposal (Ren and Susnjak, Osman, Beal et al., Patel) are already in the reference list.

- Berrar, D., Lopes, P., & Dubitzky, W. (2019). Incorporating domain knowledge in machine learning for soccer outcome prediction. *Machine Learning, 108*(1), 97-126. https://doi.org/10.1007/s10994-018-5747-8
- Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5-32. https://doi.org/10.1023/A:1010933404324
- Bunker, R. P., & Thabtah, F. (2019). A machine learning framework for sport result prediction. *Applied Computing and Informatics, 15*(1), 27-33. https://doi.org/10.1016/j.aci.2017.09.005
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785-794). Association for Computing Machinery. https://doi.org/10.1145/2939672.2939785
- Cox, D. R. (1958). The regression analysis of binary sequences. *Journal of the Royal Statistical Society: Series B (Methodological), 20*(2), 215-232. https://doi.org/10.1111/j.2517-6161.1958.tb00292.x
- Dubitzky, W., Lopes, P., Davis, J., & Berrar, D. (2019). The Open International Soccer Database for machine learning. *Machine Learning, 108*(1), 9-28. https://doi.org/10.1007/s10994-018-5726-0
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189-1232. https://doi.org/10.1214/aos/1013203451
- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association, 102*(477), 359-378. https://doi.org/10.1198/016214506000001437
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The elements of statistical learning: Data mining, inference, and prediction* (2nd ed.). Springer. https://doi.org/10.1007/978-0-387-84858-7
- He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering, 21*(9), 1263-1284. https://doi.org/10.1109/TKDE.2008.239
- Hubáček, O., Šourek, G., & Železný, F. (2019). Learning to predict soccer results from relational data with gradient boosted trees. *Machine Learning, 108*(1), 29-47. https://doi.org/10.1007/s10994-018-5704-6 (already cited by Khadim; you can cite it too)

## Checklist

- [ ] Pull main, rebuild features
- [ ] Slides 2, 3, 12 to 14 reviewed and in your words; slide 14 filled
- [ ] Deck uploaded to D2L by Dec 1, 4:10 PM (you)
- [ ] Present Dec 1; attend Dec 3
- [ ] Step 5 tuning, including Elo and class weights
- [ ] Step 6 test run, once
- [ ] Report sections written, markers removed, `make text` passes
- [ ] Final report PDF submitted by Dec 7 (you)
